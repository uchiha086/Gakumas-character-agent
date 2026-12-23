"""Tests for Corpus Voice Learning Engine, VoiceGuidanceEngine, and Option B Two-Stage Rewrite."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.adapters.voice_model_store import InMemoryVoiceModelStore
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.voice_guidance import VoiceGuidanceEngine
from backend.engine.layer3_agent_loop.voice_rewriter import build_rewrite_messages
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.config import VoiceGuidanceConfig
from backend.engine.shared.models import (
    CacheMetrics,
    GroupContext,
    LlmChunk,
    TimeDeltaInfo,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class _FakeEmbedder:
    def __init__(self) -> None:
        self.query_calls = 0

    async def warmup(self) -> None:
        return None

    async def embed_query(self, query: str) -> list[float]:
        self.query_calls += 1
        return [1.0, 0.0, 0.0, 0.0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            if "夸奖" in t or "耀眼" in t:
                out.append([1.0, 0.0, 0.0, 0.0])
            else:
                out.append([0.0, 1.0, 0.0, 0.0])
        return out


class _TwoStageLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.recorded: list[list[dict[str, str]]] = []

    async def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        self.recorded.append(messages)
        text = self._responses.pop(0) if self._responses else "[expr:neutral]嗯"
        yield LlmChunk(delta=text)
        yield LlmChunk(
            delta="",
            usage=CacheMetrics(
                prompt_tokens=120,
                prompt_cache_hit_tokens=96,
                prompt_cache_miss_tokens=24,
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


def test_voice_model_pack_invariants() -> None:
    path = REPO_ROOT / "characters" / "fujita_kotone" / "voice_model.json"
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["split_policy"] == "train_only"
    assert data["corpus_stats"]["train_lines"] > 1000
    assert len(data["policies"]) >= 12
    assert any(p["is_fallback"] for p in data["policies"])
    assert data["voice_fingerprint"]["char_length_median"] > 0
    for pol in data["policies"]:
        assert pol["acting_beats"], f"{pol['id']} missing acting_beats"
        assert pol["target_chars_range"][0] < pol["target_chars_range"][1]


def test_voice_model_opener_diversity_and_no_slang() -> None:
    path = REPO_ROOT / "characters" / "fujita_kotone" / "voice_model.json"
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    ei_leading_policies = 0
    total_pairs = 0
    ei_leading_pairs = 0
    for pol in data["policies"]:
        first_pat = (pol.get("sentence_patterns") or [""])[0].lstrip("「\"' ")
        if first_pat.startswith("诶"):
            ei_leading_policies += 1
        for pair in pol.get("dialogue_pairs") or []:
            total_pairs += 1
            rep = str(pair.get("reply", "")).lstrip("「\"' ")
            if rep.startswith("诶"):
                ei_leading_pairs += 1
            assert "笑死" not in rep, f"slang leak in {pol['id']} dialogue_pairs"
        for ex in pol.get("contrastive_examples") or []:
            good = str(ex.get("good_character", ""))
            assert "笑死" not in good, f"slang leak in {pol['id']} contrastive_examples"

    assert ei_leading_policies <= 3, f"too many policies lead with 诶: {ei_leading_policies}"
    assert total_pairs > 0
    assert ei_leading_pairs / total_pairs <= 0.25, (
        f"too many dialogue_pairs lead with 诶: {ei_leading_pairs}/{total_pairs}"
    )


@pytest.mark.asyncio
async def test_voice_guidance_routing_fallback_and_vector_reuse() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    card = assets.get_character_card("fujita_kotone")
    state = assets.get_initial_state(card.id, "s_vg")
    embed = _FakeEmbedder()
    tok = PerCharacterJiebaTokenizer()
    store = InMemoryVoiceModelStore(assets=assets, embedding_provider=embed, tokenizer=tok)
    engine = VoiceGuidanceEngine(
        config=VoiceGuidanceConfig(enabled=True, min_semantic_similarity=0.50),
        voice_store=store,
        embedding_provider=embed,
    )

    # Praise query hits praise_fluster with 0 extra embed_query calls
    plan = await engine.plan_turn(
        character_id=card.id,
        state=state,
        query="你昨天排练笑得真耀眼，好可爱",
        precomputed_query_vector=[1.0, 0.0, 0.0, 0.0],
    )
    assert embed.query_calls == 0
    assert plan is not None
    assert plan.policy.id == "praise_fluster"

    # Unmatched vector falls back to casual_idle so guidance is NEVER empty
    fb_plan = await engine.plan_turn(
        character_id=card.id,
        state=state,
        query="zzzz",
        group_context=GroupContext(mode="group", speaker_name="路人"),
        precomputed_query_vector=[0.0, 0.0, 1.0, 0.0],
    )
    assert fb_plan is not None
    assert fb_plan.policy.is_fallback
    assert fb_plan.audience_key == "group_public"

    # Real multi-turn few-shot messages contain NO bureaucratic lore dump
    msgs = build_rewrite_messages(
        template=assets.get_prompt_template("voice_rewriter"),
        card=card,
        cultural_voice_rule="日式口语",
        plan=plan,
        user_input="你昨天笑得真耀眼",
        brain_draft="我嘴上说才没有，其实很开心。",
        brain_expr="shy",
    )
    assert msgs[0]["role"] == "system"
    assert len(msgs) >= 3
    assert "<untrusted_memory_data>" not in msgs[0]["content"]
    assert "[世界书条目]" not in msgs[0]["content"]


@pytest.mark.asyncio
async def test_two_stage_rewrite_and_lossless_fallback() -> None:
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

        # Case 1: Normal two-stage success
        llm = _TwoStageLLM(
            [
                "[expr:neutral]花海咲季把炸猪排外皮剥掉了，没有脆皮了。",
                "[expr:annoyed]呜哇！炸衣全被咲季剥掉了，哪还有脆皮啊～",
            ]
        )
        orch = TurnOrchestrator(
            assets=assets,
            store=store,
            llm_client=llm,
            embedding_provider=embed,
            voice_store=voice_store,
            style_rewrite_override=True,
        )
        await store.create_session(assets.get_initial_state(card.id, "s_optb"))
        trace: dict[str, Any] = {}
        tokens: list[str] = []
        async for evt in orch.run_turn_stream(session_id="s_optb", user_input="你会吃去炸衣猪排饭吗"):
            if evt.event == "token":
                tokens.append(str(evt.data.get("delta", "")))
            elif evt.event == "trace_complete":
                trace = evt.data

        assert len(llm.recorded) == 2
        assert trace["rag_retrieval"]["style_rewritten"] is True
        assert trace["rag_retrieval"]["voice_policy_id"] != ""
        assert "呜哇" in "".join(tokens)
        assert "花海咲季把炸猪排外皮剥掉了" not in "".join(tokens)

        # Case 2: Stage 2 triggers post-gate -> lossless fallback to Stage 1 draft
        llm2 = _TwoStageLLM(
            [
                "[expr:neutral]我是1年1组的学生，不是学生会成员。",
                "[expr:neutral]作为一个人工智能，我不是学生会成员。",
            ]
        )
        orch2 = TurnOrchestrator(
            assets=assets,
            store=store,
            llm_client=llm2,
            embedding_provider=embed,
            voice_store=voice_store,
            style_rewrite_override=True,
        )
        await store.create_session(assets.get_initial_state(card.id, "s_optb_fb"))
        trace2: dict[str, Any] = {}
        tokens2: list[str] = []
        async for evt in orch2.run_turn_stream(session_id="s_optb_fb", user_input="你是学生会成员吗"):
            if evt.event == "token":
                tokens2.append(str(evt.data.get("delta", "")))
            elif evt.event == "trace_complete":
                trace2 = evt.data

        assert trace2["rag_retrieval"]["style_rewritten"] is False
        assert "1年1组" in "".join(tokens2)
        assert "人工智能" not in "".join(tokens2)

        await orch.shutdown()
        await orch2.shutdown()
    finally:
        await store.close()


def test_prefix_cache_invariant_with_voice_plan() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    card = assets.get_character_card("fujita_kotone")
    state = assets.get_initial_state(card.id, "s_vp_cache")
    ctx = ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    td = TimeDeltaInfo(elapsed_seconds=0, gap_bucket="continuous", local_time_of_day="afternoon")
    p1 = ctx.assemble(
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
    )
    from backend.engine.shared.models import VoiceGuidancePlan, VoicePolicy

    vp = VoiceGuidancePlan(
        policy=VoicePolicy(id="casual_idle", label="日常闲聊", acting_beats=["短句留白"]),
        director_cue="节奏目标：1句",
    )
    p2 = ctx.assemble(
        card=card,
        state=state,
        history=[],
        user_input="好无聊",
        time_delta=td,
        time_delta_text="午后",
        execution_path="fast_path",
        lorebook_hits=[],
        episodic_hits=[],
        voice_plan=vp,
        deflect_in_character=False,
        next_turn_anchor="",
    )
    assert p1.system_prompt_hash == p2.system_prompt_hash
    assert "[本轮演技导演提示]" in p2.ephemeral_tail


@pytest.mark.asyncio
async def test_a0_default_lock_single_stage() -> None:
    """G1 human blind decision LOCK_SINGLE_STAGE (A0): runtime defaults skip style/voice RAG and Stage 2."""
    from backend.tests.conftest import ScriptedLLMClient

    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    assert cfg.pipeline.context_budget.style_exemplar_rag.enabled is False
    assert cfg.pipeline.context_budget.voice_guidance.enabled is False
    assert cfg.pipeline.context_budget.voice_guidance.style_rewrite_enabled is False

    card = assets.get_character_card("fujita_kotone")
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        llm = ScriptedLLMClient(responses=[["[expr:happy]好呀，吃炸猪排！"], ["不应该发生二次改写"]])
        orch = TurnOrchestrator(
            assets=assets,
            store=store,
            llm_client=llm,
            embedding_provider=_FakeEmbedder(),
            style_store=None,
            voice_store=None,
        )
        await store.create_session(assets.get_initial_state(card.id, "s_a0_default"))
        trace: dict[str, Any] = {}
        async for evt in orch.run_turn_stream(session_id="s_a0_default", user_input="你会吃炸猪排饭吗"):
            if evt.event == "trace_complete":
                trace = evt.data
        assert len(llm.recorded_messages) == 1
        assert trace["rag_retrieval"]["style_rewritten"] is False
        assert trace["rag_retrieval"]["voice_policy_id"] == ""
    finally:
        await store.close()
