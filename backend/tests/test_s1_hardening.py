"""S1 hardening tests: bracket preservation, hard budget cap, monotonic SSE IDs,
Stage-2 static prefix cache invariance, true streaming + usage merge, Replay parity, /regenerate 409."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.adapters.voice_model_store import InMemoryVoiceModelStore
from backend.engine.layer2_context_rag.context_orchestrator import (
    ContextOrchestrator,
    estimate_tokens_cjk_v21,
)
from backend.engine.layer3_agent_loop.voice_rewriter import build_rewrite_messages
from backend.engine.layer4_post_gate.session_queue import PerSessionAsyncQueue
from backend.engine.layer4_post_gate.streaming_gate import StreamingBufferGate
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.replay import ReplayRequest
from backend.engine.shared.models import (
    CacheMetrics,
    GroupContext,
    GroupMessageItem,
    LlmChunk,
    Milestone,
    RelationshipEntry,
    TimeDeltaInfo,
    UserProfileSlot,
    VoiceGuidancePlan,
    VoicePolicy,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class _FakeEmbedder:
    async def warmup(self) -> None:
        return None

    async def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class _ChunkedTwoStageLLM:
    def __init__(self, stage1_text: str, stage2_chunks: list[str]) -> None:
        self._s1 = stage1_text
        self._s2_chunks = stage2_chunks
        self.call_count = 0

    async def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        self.call_count += 1
        if self.call_count % 2 == 1:
            yield LlmChunk(delta=self._s1)
            yield LlmChunk(
                delta="",
                usage=CacheMetrics(
                    prompt_tokens=100,
                    prompt_cache_hit_tokens=80,
                    prompt_cache_miss_tokens=20,
                    completion_tokens=12,
                ),
            )
        else:
            for ch in self._s2_chunks:
                yield LlmChunk(delta=ch)
            yield LlmChunk(
                delta="",
                usage=CacheMetrics(
                    prompt_tokens=200,
                    prompt_cache_hit_tokens=150,
                    prompt_cache_miss_tokens=50,
                    completion_tokens=18,
                ),
            )

    async def complete_text(self, **kwargs: Any) -> str:
        return "摘要"

    async def complete_json(self, **kwargs: Any) -> str:
        return json.dumps(
            {
                "profile_slot_updates": [],
                "new_milestones": [],
                "new_episodic_memories": [],
                "state_proposal": {},
                "ooc_review": {"ooc_detected": False, "issues": [], "next_turn_anchor": ""},
            }
        )


def test_streaming_gate_preserves_ordinary_leading_brackets() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    card = assets.get_character_card("fujita_kotone")

    # Ordinary leading bracket text must NOT be swallowed
    gate = StreamingBufferGate(config=cfg, card=card, execution_path="fast_path")
    gate.feed("[套餐A]挺划算的，真的值得买！")
    _, res = gate.finish()
    assert res.expr_parsed == "neutral"
    assert res.expr_fallback_used is True
    assert "[套餐A]" in res.flushed_body
    assert "挺划算的" in res.flushed_body

    # Malformed [expr:...] tag should still be stripped safely
    gate2 = StreamingBufferGate(config=cfg, card=card, execution_path="fast_path")
    gate2.feed("[expr:unknown_mood]今天天气真不错呀！")
    _, res2 = gate2.finish()
    assert res2.expr_parsed == "neutral"
    assert "[expr:" not in res2.flushed_body
    assert "今天天气真不错呀" in res2.flushed_body


def test_context_orchestrator_enforces_hard_budget_cap() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    card = assets.get_character_card("fujita_kotone")
    state = assets.get_initial_state(card.id, "s_cap")
    base_ctx = ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    static_sys, _ = base_ctx.build_static_system_prompt(card)
    max_cap = estimate_tokens_cjk_v21(static_sys) + 700
    budget = cfg.pipeline.context_budget.model_copy(update={"max_total_tokens": max_cap})
    ctx = ContextOrchestrator(
        budget_config=budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    td = TimeDeltaInfo(elapsed_seconds=0, gap_bucket="continuous", local_time_of_day="afternoon")
    big_group = GroupContext(
        mode="group",
        speaker_name="A",
        recent_messages=[
            GroupMessageItem(speaker_name=f"U{i}", content="这是一段很长的群聊历史消息内容" * 12)
            for i in range(12)
        ],
    )
    big_rels = [
        RelationshipEntry(
            id=f"rel_{i}",
            target_name=f"角色{i}",
            affiliation="某组织",
            relation_type="同学",
            how_met_or_interacted="某事件" * 40,
            attitude_and_vibe="还不错" * 40,
            explicit_boundaries=["边界" * 30],
        )
        for i in range(3)
    ]
    big_profiles = [
        UserProfileSlot(character_id=card.id, session_id="s_cap", key=f"k{i}", value="值" * 30)
        for i in range(10)
    ]
    big_milestones = [
        Milestone(id=f"m{i}", character_id=card.id, session_id="s_cap", title=f"T{i}", summary="摘要" * 40)
        for i in range(6)
    ]
    assembled = ctx.assemble(
        card=card,
        state=state,
        history=[],
        user_input="嗨",
        time_delta=td,
        time_delta_text="午后",
        execution_path="fast_path",
        lorebook_hits=[],
        episodic_hits=[],
        deflect_in_character=False,
        next_turn_anchor="",
        profile_slots=big_profiles,
        milestones=big_milestones,
        relationship_hits=big_rels,
        group_context=big_group,
    )
    assert assembled.estimated_tokens <= max_cap
    assert not assembled.exceeds_budget
    assert assembled.ephemeral_tail.count("<trusted_canon_context>") == assembled.ephemeral_tail.count(
        "</trusted_canon_context>"
    )
    assert "<user_message>" in assembled.ephemeral_tail
    assert "嗨" in assembled.ephemeral_tail
    assert len(assembled.trimmed_items) > 0


def test_session_queue_event_id_monotonic_across_restarts() -> None:
    q1 = PerSessionAsyncQueue()
    e1 = q1.publish_event("s1", "async_post_done", {"turn_index": 1})
    time.sleep(0.005)
    q2 = PerSessionAsyncQueue()
    e2 = q2.publish_event("s1", "async_post_done", {"turn_index": 2})
    assert e2.event_id > e1.event_id
    # Old low ID from pre-restart era still receives all new events
    assert len(q2.get_events_since("s1", 120)) == 1


def test_voice_rewriter_system_prompt_is_static_prefix_cache_friendly() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    card = assets.get_character_card("fujita_kotone")
    tpl = assets.get_prompt_template("voice_rewriter")
    p1 = VoiceGuidancePlan(
        policy=VoicePolicy(id="p1", label="闲聊", acting_beats=["短句留白"]),
        audience_key="group_public",
        audience_cue="公开亲和",
        director_cue="导演提示Alpha",
    )
    p2 = VoiceGuidancePlan(
        policy=VoicePolicy(id="p2", label="夸奖", acting_beats=["嘴硬破功"]),
        audience_key="peer",
        audience_cue="随性直爽",
        director_cue="导演提示Beta",
    )
    m1 = build_rewrite_messages(
        template=tpl, card=card, cultural_voice_rule="日式口语",
        plan=p1, user_input="嗨", brain_draft="你好。", brain_expr="neutral",
    )
    m2 = build_rewrite_messages(
        template=tpl, card=card, cultural_voice_rule="日式口语",
        plan=p2, user_input="真厉害", brain_draft="才没有呢。", brain_expr="shy",
    )
    # Message 0 (system) must be byte-identical across turns with different policies/audiences!
    assert m1[0]["content"] == m2[0]["content"]
    assert "导演提示Alpha" in m1[-1]["content"]
    assert "导演提示Beta" in m2[-1]["content"]


@pytest.mark.asyncio
async def test_stage2_true_streaming_usage_merge_and_replay_parity() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    card = assets.get_character_card("fujita_kotone")
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        tok = PerCharacterJiebaTokenizer()
        embed = _FakeEmbedder()
        voice_store = InMemoryVoiceModelStore(assets=assets, embedding_provider=embed, tokenizer=tok)
        # G1 locked A0 as default (voice_guidance off); opt in explicitly to test optional Stage 2.
        assets.get_config().pipeline.context_budget.voice_guidance.enabled = True
        llm = _ChunkedTwoStageLLM(
            "[expr:neutral]今天下午练完舞了，稍微休息一下。",
            [
                "[expr:happy]嗯——今天下午刚练完舞，",
                "稍微休息一下就好啦！",
                "晚上的风挺舒服的呢♪",
            ],
        )
        orch = TurnOrchestrator(
            assets=assets,
            store=store,
            llm_client=llm,
            embedding_provider=embed,
            voice_store=voice_store,
            style_rewrite_override=True,
        )
        await store.create_session(assets.get_initial_state(card.id, "s_stream_rw"))
        events = [
            evt async for evt in orch.run_turn_stream(session_id="s_stream_rw", user_input="下午在干嘛呀")
        ]
        await orch.async_queue.drain_session("s_stream_rw")

        token_evts = [e for e in events if e.event == "token"]
        # True streaming emits multiple incremental token chunks instead of 1 monolithic dump
        assert len(token_evts) >= 2
        trace = [e for e in events if e.event == "trace_complete"][-1].data
        # Stage 1 (100/80/20/12) + Stage 2 (200/150/50/18) merged accurately
        assert trace["cache_metrics"]["prompt_tokens"] == 300
        assert trace["cache_metrics"]["prompt_cache_hit_tokens"] == 230
        assert trace["cache_metrics"]["completion_tokens"] == 30
        assert trace["rag_retrieval"]["style_rewritten"] is True

        # Replay parity also runs Stage 2 rewrite when trace was rewritten
        rp = await orch.replay(ReplayRequest(session_id="s_stream_rw", turn_index=1))
        assert rp["a"]["style_rewritten"] is True
        assert "晚上的风挺舒服" in rp["a"]["output"]
        await orch.shutdown()
    finally:
        await store.close()
