"""Phase 4.5 tests: Style Exemplar RAG, Group Willingness Gate, Multi-Bubble Splitter, API."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.style_store import InMemoryStyleStore
from backend.app.main import create_app
from backend.engine.layer1_perception.reply_willingness import ReplyWillingnessGate
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.style_retriever import StyleExemplarRetriever
from backend.engine.layer4_post_gate.bubble_splitter import split_reply_bubbles
from backend.engine.shared.config import (
    GroupChatConfig,
    OutputBubblesConfig,
    StyleExemplarRagConfig,
)
from backend.engine.shared.models import (
    CacheMetrics,
    CharacterCard,
    GroupContext,
    GroupMessageItem,
    LlmChunk,
    StyleExemplar,
    StyleExemplarsPack,
    TimeDeltaInfo,
)
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class _FakeEmbedder:
    def __init__(self, mapping: dict[str, list[float]] | None = None) -> None:
        self._map = mapping or {}
        self.query_calls = 0

    async def warmup(self) -> None:
        return None

    async def embed_query(self, query: str) -> list[float]:
        self.query_calls += 1
        for k, v in self._map.items():
            if k in query:
                return v
        return [1.0, 0.0, 0.0, 0.0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            matched = [0.0, 1.0, 0.0, 0.0]
            for k, v in self._map.items():
                if k in t:
                    matched = v
                    break
            out.append(matched)
        return out


class _FakeStreamLLM:
    def __init__(self, reply: str) -> None:
        self._reply = reply
        self.calls = 0

    async def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        self.calls += 1
        yield LlmChunk(delta=self._reply)
        yield LlmChunk(
            delta="",
            usage=CacheMetrics(
                prompt_tokens=100,
                prompt_cache_hit_tokens=80,
                prompt_cache_miss_tokens=20,
                completion_tokens=20,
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


def _sample_card() -> CharacterCard:
    assets = FileSystemAssetProvider(REPO_ROOT)
    return assets.list_characters()[0]


def _parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_raw = line[5:].strip()
        if data_raw:
            events.append((ev_name, json.loads(data_raw)))
    return events


def test_reply_willingness_gate_rules() -> None:
    card = _sample_card()
    gate = ReplyWillingnessGate(GroupChatConfig())
    now = datetime(2026, 12, 22, 12, 0, 0, tzinfo=UTC)

    # 1. DM mode always replies
    d_dm = gate.evaluate(card=card, text="随便聊聊", group_context=GroupContext(mode="dm"), now=now)
    assert d_dm.should_reply and d_dm.reason == "dm_mode"

    # 2. Force reply always replies
    d_force = gate.evaluate(
        card=card,
        text="完全无关",
        group_context=GroupContext(mode="group", speaker_name="路人甲", force_reply=True),
        now=now,
    )
    assert d_force.should_reply and d_force.reason == "force_reply"

    # 3. @mention or short name triggers mention
    d_at = gate.evaluate(
        card=card,
        text="中午吃啥呀",
        group_context=GroupContext(mode="group", speaker_name="路人甲", mentioned_bot=True),
        now=now,
    )
    assert d_at.should_reply and d_at.score == 1.0 and d_at.reason == "mentioned"

    d_name = gate.evaluate(
        card=card,
        text=f"{card.name[-2:]}今天排练累不累",
        group_context=GroupContext(mode="group", speaker_name="手毬"),
        now=now,
    )
    assert d_name.should_reply and d_name.reason == "mentioned"

    # 4. Direct reply to bot triggers reply
    d_reply = gate.evaluate(
        card=card,
        text="那挺不错的",
        group_context=GroupContext(mode="group", speaker_name="粉丝", reply_to_speaker=card.name),
        now=now,
    )
    assert d_reply.should_reply and d_reply.reason == "direct_reply"

    # 5. Unrelated banter between two other members is skipped
    d_skip = gate.evaluate(
        card=card,
        text="昨晚那个游戏boss太难打了",
        group_context=GroupContext(
            mode="group",
            speaker_name="路人甲",
            reply_to_speaker="路人乙",
            recent_messages=[
                GroupMessageItem(speaker_name="路人乙", content="对啊我卡了三小时", is_bot=False)
            ],
        ),
        lorebook_hit_count=0,
        embedding_top1_cosine=0.30,
        now=now,
    )
    assert not d_skip.should_reply and d_skip.reason.startswith("skipped:")

    # 6. Cooldown penalty reduces score after 3 consecutive bot messages
    recent_bot = [
        GroupMessageItem(
            speaker_name=card.name,
            content=f"msg{i}",
            timestamp=(now - timedelta(seconds=10 * (3 - i))).isoformat(),
            is_bot=True,
        )
        for i in range(3)
    ]
    d_cool = gate.evaluate(
        card=card,
        text="今天天气不错",
        group_context=GroupContext(mode="group", speaker_name="路人甲", recent_messages=recent_bot),
        lorebook_hit_count=0,
        embedding_top1_cosine=0.36,
        now=now,
    )
    assert not d_cool.should_reply
    assert "cooldown" in d_cool.reason


def test_split_reply_bubbles() -> None:
    cfg = OutputBubblesConfig(
        enabled=True, max_bubbles=3, min_split_chars=24, base_delay_ms=400, per_char_delay_ms=20, max_delay_ms=1200
    )

    # Short single line stays 1 bubble
    b1 = split_reply_bubbles("哼，才没有呢！", cfg)
    assert len(b1) == 1 and b1[0].delay_ms == 0

    # Explicit newlines become separate bubbles with bounded delay
    b2 = split_reply_bubbles("什、什么嘛！\n突然这么直球犯规啦～\n……算了勉强收下", cfg)
    assert len(b2) == 3
    assert b2[0].delay_ms == 0
    assert 400 <= b2[1].delay_ms <= 1200
    assert 400 <= b2[2].delay_ms <= 1200

    # Overflow > max_bubbles merges shortest adjacent pair with natural punctuation
    b3 = split_reply_bubbles("一\n二\n三\n四", cfg)
    assert len(b3) == 3
    assert b3[0].text == "一，二"
    assert b3[1].text == "三"
    assert b3[2].text == "四"

    # Long line overflow joins unpunctuated fragments cleanly with comma
    b3b = split_reply_bubbles("第一段有点长啦！\n第二段没有句尾标点\n第三段也没有标点\n第四段收尾", cfg)
    assert len(b3b) == 3
    assert "，" in b3b[1].text or "，" in b3b[2].text

    # Single long line splits at sentence boundary
    b4 = split_reply_bubbles("才没有害羞呢！我只是刚才练舞太热了所以脸有点红而已啦～", cfg)
    assert len(b4) == 2
    assert b4[0].text.endswith("！")
    assert b4[1].delay_ms >= 400


@pytest.mark.asyncio
async def test_style_exemplar_retriever_and_query_vector_reuse() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    card = assets.list_characters()[0]
    state = assets.get_initial_state(card.id, "s_style")
    state.mood = "shy"

    embedder = _FakeEmbedder({"夸奖": [0.9, 0.1, 0.0, 0.0], "便当": [0.0, 0.9, 0.1, 0.0]})
    tokenizer = PerCharacterJiebaTokenizer()
    tokenizer.load_character_terms(card.id, ["夸奖", "便当"])
    store = InMemoryStyleStore(assets=assets, embedding_provider=embedder, tokenizer=tokenizer)
    pack = StyleExemplarsPack(
        version="1.0.0",
        character_id=card.id,
        split_policy="train_only",
        exemplars=[
            StyleExemplar(
                id="ex_praise",
                story_id="train_s1",
                mood_gear="flustered_tsukkomi",
                situation="被夸奖时慌乱嘴硬",
                trigger_keywords=["夸奖", "脸红"],
                jp_source="て、照れる",
                zh_exemplar="什、什么嘛！\n别突然直球夸我啦",
                split="train",
            ),
            StyleExemplar(
                id="ex_bento",
                story_id="train_s2",
                mood_gear="casual_banter",
                situation="给朋友带便当拌嘴",
                trigger_keywords=["便当", "吃饭"],
                jp_source="弁当だよ",
                zh_exemplar="快吃吧，凉了就不好吃啦",
                split="train",
            ),
        ],
    )
    store.reload_character(card.id, pack)
    retriever = StyleExemplarRetriever(
        config=StyleExemplarRagConfig(enabled=True, top_k=2, min_semantic_similarity=0.45),
        style_store=store,
        embedding_provider=embedder,
    )

    hits, traces = await retriever.retrieve_with_metrics(
        character_id=card.id,
        state=state,
        query="你被夸奖会不会脸红",
        precomputed_query_vector=[0.9, 0.1, 0.0, 0.0],
    )
    # Reused precomputed vector -> ZERO embed_query calls
    assert embedder.query_calls == 0
    assert hits and hits[0].id == "ex_praise"
    assert traces[0].raw_cosine > 0.9


@pytest.mark.parametrize("bilingual", [False, True])
def test_prefix_cache_invariance_with_style_and_group_context(bilingual: bool) -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config().model_copy(deep=True)
    cfg.pipeline.context_budget.voice_anchor_rag.natural_bilingual = bilingual
    card = assets.list_characters()[0]
    state = assets.get_initial_state(card.id, "s_cache")
    ctx = ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    td = TimeDeltaInfo(elapsed_seconds=0, gap_bucket="continuous", local_time_of_day="afternoon")
    style_hit = StyleExemplar(
        id="ex1",
        story_id="train_1",
        mood_gear="playful_tease",
        situation="被逗时耍滑头",
        trigger_keywords=["逗"],
        jp_source="えへ",
        zh_exemplar="哼，才不上当呢～",
        split="train",
    )
    grp = GroupContext(
        mode="group",
        group_name="初星群",
        speaker_name="粉丝小凛",
        reply_to_speaker=card.name,
        recent_messages=[
            GroupMessageItem(
                speaker_name="路人甲",
                content="排练室空调好凉",
                timestamp="2026-12-22T14:30:00+08:00",
            )
        ],
    )

    p_dm = ctx.assemble(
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
    p_grp = ctx.assemble(
        card=card,
        state=state,
        history=[],
        user_input="你今天唱得超稳！",
        time_delta=td,
        time_delta_text="午后",
        execution_path="fast_path",
        lorebook_hits=[],
        episodic_hits=[],
        style_hits=[style_hit],
        group_context=grp,
        deflect_in_character=False,
        next_turn_anchor="",
    )
    assert p_dm.system_prompt_hash == p_grp.system_prompt_hash
    assert ("日语不用逐句翻译" if bilingual else "日本动画") in p_dm.messages[0]["content"]
    assert "[本轮口语语感参考" in p_grp.ephemeral_tail
    assert "发言人：粉丝小凛" in p_grp.ephemeral_tail
    assert "路人甲: 排练室空调好凉" in p_grp.ephemeral_tail


def test_api_group_chat_skip_and_bubbles(tmp_path: Path) -> None:
    llm = _FakeStreamLLM("[expr:shy]什、什么嘛！\n突然这么直球犯规啦～")
    embed = _FakeEmbedder()
    app = create_app(
        root=REPO_ROOT,
        db_path=tmp_path / "p45_test.db",
        llm_client=llm,
        embedding_provider=embed,
        warmup_embeddings=False,
    )
    with TestClient(app) as client:
        char_id = client.get("/api/characters").json()[0]["id"]
        sess_id = client.post("/api/sessions", json={"character_id": char_id}).json()["session_id"]

        # 1. Unrelated group message -> reply_skipped (0 LLM calls)
        resp_skip = client.post(
            "/api/chat/stream",
            json={
                "session_id": sess_id,
                "user_input": "昨晚那个游戏副本太难打了",
                "group_context": {
                    "mode": "group",
                    "speaker_name": "路人甲",
                    "reply_to_speaker": "路人乙",
                    "recent_messages": [],
                },
            },
        )
        assert resp_skip.status_code == 200
        ev_skip = _parse_sse(resp_skip.text)
        assert any(name == "reply_skipped" for name, _ in ev_skip)
        assert llm.calls == 0

        # 2. Mentioned group message -> bubbles + trace_complete
        resp_hit = client.post(
            "/api/chat/stream",
            json={
                "session_id": sess_id,
                "user_input": "今天副歌笑得好闪！",
                "group_context": {
                    "mode": "group",
                    "speaker_name": "粉丝小凛",
                    "mentioned_bot": True,
                    "recent_messages": [],
                },
            },
        )
        assert resp_hit.status_code == 200
        ev_hit = _parse_sse(resp_hit.text)
        bubble_evs = [data for name, data in ev_hit if name == "bubbles"]
        assert bubble_evs and len(bubble_evs[0]["bubbles"]) == 2
        trace_evs = [data for name, data in ev_hit if name == "trace_complete"]
        assert trace_evs
        assert trace_evs[0]["group_willingness"]["reason"] == "mentioned"
        assert len(trace_evs[0]["output_bubbles"]) == 2
        assert llm.calls == 1
