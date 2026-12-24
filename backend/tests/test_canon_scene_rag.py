"""Tests for Layer 2 scene windows and Layer 3 canon line evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer2_context_rag.canon_retriever import CanonStoryRetriever
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import (
    CanonDialogueTurn,
    CanonEpisode,
    CanonEpisodesPack,
    CanonScene,
    CanonScenesPack,
    CharacterState,
)
from backend.tests.conftest import ScriptedLLMClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class _FakeEmbedder:
    def __init__(self) -> None:
        self.query_calls = 0

    async def warmup(self) -> None:
        return None

    async def embed_query(self, query: str) -> list[float]:
        self.query_calls += 1
        if any(k in query for k in ("星南", "新曲", "赤裸々")):
            return [1.0, 0.0]
        return [0.0, 1.0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [
            [1.0, 0.0] if any(k in text for k in ("星南", "新曲", "赤裸々")) else [0.0, 1.0]
            for text in texts
        ]


def _make_episodes(char_id: str) -> CanonEpisodesPack:
    return CanonEpisodesPack(
        version="1.0.0",
        character_id=char_id,
        split_policy="train_only",
        episodes=[
            CanonEpisode(
                id="ep_sena_live",
                story_id="adv_test_sena",
                story_category="cidol",
                title="星南的新曲",
                summary="十王星南披露新曲《赤裸々》，琴音既感压力又被点燃斗志。",
                participants=["十王星南", "藤田琴音"],
                entities=["十王星南", "赤裸々"],
                keywords=["星南", "新曲"],
                emotional_arc="震撼→斗志",
                min_relationship_stage="stranger",
                required_flags=[],
                priority=85,
                split="train",
                enabled=True,
            ),
            CanonEpisode(
                id="ep_xmas",
                story_id="adv_test_xmas",
                story_category="dear",
                title="圣诞约会练习",
                summary="圣诞约会时琴音告诫制作人不要乱花钱。",
                participants=["藤田琴音", "制作人"],
                entities=["圣诞", "约会"],
                keywords=["圣诞", "约会", "礼物"],
                emotional_arc="认真叮嘱",
                min_relationship_stage="stranger",
                required_flags=["unlocked_xmas"],
                priority=80,
                split="train",
                enabled=True,
            ),
        ],
    )


def _make_scenes(char_id: str) -> CanonScenesPack:
    return CanonScenesPack(
        version="1.0.0",
        character_id=char_id,
        split_policy="all",
        scenes=[
            CanonScene(
                id="scene_sena_001",
                story_id="adv_test_sena",
                episode_id="ep_sena_live",
                story_category="cidol",
                title="星南的新曲",
                topics=["praise"],
                topic_labels=["被夸奖"],
                context_keywords=["十王星南", "新曲"],
                co_speakers=["藤田琴音", "十王星南"],
                start_line=10,
                end_line=12,
                turns=[
                    CanonDialogueTurn(
                        line_index=10,
                        speaker="十王星南",
                        jp_text="新曲、聴いてくれた？",
                        zh_ref="新曲，你听了吗？",
                    ),
                    CanonDialogueTurn(
                        line_index=11,
                        speaker="藤田琴音",
                        jp_text="もちろんです、星南さん！",
                        zh_ref="当然听了，星南小姐！",
                    ),
                ],
                source_ref="multi_turn_scenes:adv_test_sena",
                min_relationship_stage="stranger",
                required_flags=[],
                priority=85,
                split="train",
                enabled=True,
            ),
            CanonScene(
                id="scene_xmas_001",
                story_id="adv_test_xmas",
                episode_id="ep_xmas",
                story_category="dear",
                title="圣诞约会练习",
                topics=["slice_of_life"],
                topic_labels=["日常"],
                context_keywords=["圣诞", "约会", "礼物"],
                co_speakers=["藤田琴音", "制作人"],
                start_line=20,
                end_line=21,
                turns=[
                    CanonDialogueTurn(
                        line_index=20,
                        speaker="藤田琴音",
                        jp_text="絶対に高いプレゼントはダメだよ！",
                        zh_ref="绝对不可以买很贵的礼物哦！",
                    ),
                ],
                source_ref="multi_turn_scenes:adv_test_xmas",
                min_relationship_stage="stranger",
                required_flags=["unlocked_xmas"],
                priority=80,
                split="train",
                enabled=True,
            ),
        ],
    )


@pytest.mark.asyncio
async def test_scene_retriever_gating_picked_bonus_and_line_lookup() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    cid = assets.get_character_card("fujita_kotone").id
    embedder = _FakeEmbedder()
    tok = PerCharacterJiebaTokenizer()
    store = InMemoryCanonStore(assets=assets, embedding_provider=embedder, tokenizer=tok)
    store.reload_character(cid, _make_episodes(cid))
    retriever = CanonStoryRetriever(
        config=cfg.pipeline.context_budget.canon_story_rag,
        canon_store=store,
        embedding_provider=embedder,
        scene_pack_loader=lambda _cid: _make_scenes(cid),
    )

    stranger = CharacterState(character_id=cid, session_id="scene_s", relationship_stage="stranger")
    scenes, lines = retriever.retrieve_scene_evidence(
        character_id=cid,
        state=stranger,
        query="今天天气不错",
        config=cfg.pipeline.context_budget.canon_scene_rag,
        picked_episode_ids=["ep_sena_live"],
    )
    assert [hit.scene_id for hit in scenes] == ["scene_sena_001"]
    assert scenes[0].turns[0].jp_text == "新曲、聴いてくれた？"
    assert lines == []

    # Unpicked + no lexical overlap -> zero injection.
    scenes_casual, lines_casual = retriever.retrieve_scene_evidence(
        character_id=cid,
        state=stranger,
        query="今天天气不错",
        config=cfg.pipeline.context_budget.canon_scene_rag,
    )
    assert scenes_casual == [] and lines_casual == []

    # Flag-gated scene stays hidden until flag is unlocked.
    scenes_no_flag, _ = retriever.retrieve_scene_evidence(
        character_id=cid,
        state=stranger,
        query="圣诞约会时的礼物",
        config=cfg.pipeline.context_budget.canon_scene_rag,
    )
    assert scenes_no_flag == []
    with_flag = CharacterState(
        character_id=cid,
        session_id="scene_s",
        relationship_stage="stranger",
        custom_flags={"unlocked_xmas": True},
    )
    scenes_flag, _ = retriever.retrieve_scene_evidence(
        character_id=cid,
        state=with_flag,
        query="圣诞约会时的礼物",
        config=cfg.pipeline.context_budget.canon_scene_rag,
    )
    assert [hit.scene_id for hit in scenes_flag] == ["scene_xmas_001"]

    # Raw Japanese line lookup works without selecting a scene window first.
    _, lines_jp = retriever.retrieve_scene_evidence(
        character_id=cid,
        state=with_flag,
        query="絶対に高いプレゼントはダメだよ",
        config=cfg.pipeline.context_budget.canon_scene_rag,
    )
    assert [line.line_id for line in lines_jp] == ["scene_xmas_001:20"]
    assert lines_jp[0].jp_text == "絶対に高いプレゼントはダメだよ！"


@pytest.mark.asyncio
async def test_scene_evidence_injected_without_extra_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cid = assets.get_character_card("fujita_kotone").id
    embedder = _FakeEmbedder()
    tok = PerCharacterJiebaTokenizer()
    sqlite_store = SQLiteSessionStore(":memory:", wal_mode=False, tokenizer=tok)
    await sqlite_store.initialize()
    canon_store = InMemoryCanonStore(assets=assets, embedding_provider=embedder, tokenizer=tok)
    canon_store.reload_character(cid, _make_episodes(cid))
    monkeypatch.setattr(assets, "get_canon_scenes", lambda _cid: _make_scenes(cid))

    llm = ScriptedLLMClient(
        responses=[
            ["[expr:neutral]星南那首新曲确实很强。"],
            ["[expr:surprised]当然是星南さん新曲！"],
        ]
    )
    orch = TurnOrchestrator(
        assets=assets,
        store=sqlite_store,
        llm_client=llm,
        memory_store=sqlite_store,
        embedding_provider=embedder,
        canon_store=canon_store,
    )
    state = assets.get_initial_state(cid, "scene_s2")
    state.last_interaction_at = None
    await sqlite_store.create_session(state)

    ev1 = [
        ev
        async for ev in orch.run_turn_stream(
            session_id="scene_s2", user_input="十王星南的新曲《赤裸々》怎么样？"
        )
    ]
    await orch.async_queue.drain_session("scene_s2")
    trace1 = ev1[-1].data
    assert trace1["rag_retrieval"]["retrieval_status"]["canon"]["scene_hits"] == 1
    assert trace1["injected_context_counts"]["canon_scenes"] == 1
    assert trace1["injected_canon_scene_ids"] == ["scene_sena_001"]
    assert "[原作剧情场景与台词节选]" in trace1["ephemeral_tail"]
    assert "新曲、聴いてくれた？" in trace1["ephemeral_tail"]
    assert "新曲，你听了吗？" in trace1["ephemeral_tail"]
    assert "〔原文：新曲、聴いてくれた？〕" in trace1["ephemeral_tail"]
    assert embedder.query_calls == 1

    ev2 = [
        ev
        async for ev in orch.run_turn_stream(
            session_id="scene_s2", user_input="聴いてくれた？"
        )
    ]
    await orch.async_queue.drain_session("scene_s2")
    trace2 = ev2[-1].data
    assert trace2["rag_retrieval"]["retrieval_status"]["canon"]["line_hits"] >= 1
    assert trace2["injected_context_counts"]["canon_lines"] >= 1
    assert "新曲、聴いてくれた？" in trace2["ephemeral_tail"]
    assert embedder.query_calls == 2  # Still only the single canonical query embedding per turn.

    await orch.shutdown()
    await sqlite_store.close()


@pytest.mark.asyncio
async def test_scene_retriever_chinese_channel_and_japanese_alias_expansion() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    cid = assets.get_character_card("fujita_kotone").id
    embedder = _FakeEmbedder()
    tok = PerCharacterJiebaTokenizer()
    store = InMemoryCanonStore(assets=assets, embedding_provider=embedder, tokenizer=tok)
    store.reload_character(cid, _make_episodes(cid))
    scenes_pack = CanonScenesPack(
        version="1.0.0",
        character_id=cid,
        split_policy="all",
        scenes=[
            CanonScene(
                id="scene_cn_001",
                story_id="adv_cn",
                episode_id="ep_cn",
                story_category="cidol",
                title="合唱练习",
                topics=["praise"],
                topic_labels=["被夸奖"],
                context_keywords=["合唱", "练习"],
                co_speakers=["藤田琴音"],
                start_line=1,
                end_line=2,
                turns=[
                    CanonDialogueTurn(
                        line_index=1,
                        speaker="藤田琴音",
                        jp_text="一緒に歌おう！",
                        zh_ref="一起唱歌吧！",
                    )
                ],
                source_ref="multi_turn_scenes:adv_cn",
                min_relationship_stage="stranger",
                required_flags=[],
                priority=70,
                split="train",
                enabled=True,
            ),
            CanonScene(
                id="scene_alias_001",
                story_id="adv_alias",
                episode_id="ep_alias",
                story_category="cidol",
                title="合同練習",
                topics=["slice_of_life"],
                topic_labels=["日常"],
                context_keywords=["十王星南（十王星南）"],
                co_speakers=["十王星南"],
                start_line=5,
                end_line=6,
                turns=[
                    CanonDialogueTurn(
                        line_index=5,
                        speaker="十王星南",
                        jp_text="今日の練習は充実していた。",
                        zh_ref="今天的彩排很充实。",
                    )
                ],
                source_ref="multi_turn_scenes:adv_alias",
                min_relationship_stage="stranger",
                required_flags=[],
                priority=60,
                split="train",
                enabled=True,
            ),
        ],
    )
    retriever = CanonStoryRetriever(
        config=cfg.pipeline.context_budget.canon_story_rag,
        canon_store=store,
        embedding_provider=embedder,
        scene_pack_loader=lambda _cid: scenes_pack,
    )
    state = CharacterState(character_id=cid, session_id="bilingual_s", relationship_stage="stranger")
    scene_cfg = cfg.pipeline.context_budget.canon_scene_rag

    scenes_cn, _ = retriever.retrieve_scene_evidence(
        character_id=cid, state=state, query="合唱练习时被夸奖", config=scene_cfg
    )
    assert [hit.scene_id for hit in scenes_cn][:1] == ["scene_cn_001"]
    assert scenes_cn[0].turns[0].zh_ref == "一起唱歌吧！"

    # Chinese name 星南 is expanded to Japanese metadata 十王星南 only via alias terms.
    scenes_no_alias, _ = retriever.retrieve_scene_evidence(
        character_id=cid, state=state, query="星南的训练", config=scene_cfg
    )
    assert scenes_no_alias == []
    scenes_alias, _ = retriever.retrieve_scene_evidence(
        character_id=cid,
        state=state,
        query="星南的训练",
        config=scene_cfg,
        alias_terms=[("星南", "十王星南")],
    )
    assert [hit.scene_id for hit in scenes_alias] == ["scene_alias_001"]


@pytest.mark.asyncio
async def test_scene_retriever_chinese_line_lookup() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    cid = assets.get_character_card("fujita_kotone").id
    embedder = _FakeEmbedder()
    tok = PerCharacterJiebaTokenizer()
    store = InMemoryCanonStore(assets=assets, embedding_provider=embedder, tokenizer=tok)
    store.reload_character(cid, _make_episodes(cid))
    scenes_pack = CanonScenesPack(
        version="1.0.0",
        character_id=cid,
        split_policy="all",
        scenes=[
            CanonScene(
                id="scene_anchor_001",
                story_id="adv_anchor",
                episode_id="ep_anchor",
                story_category="cidol",
                title="特别训练",
                topics=["slice_of_life"],
                topic_labels=[],
                context_keywords=["绝对"],
                co_speakers=[],
                start_line=1,
                end_line=2,
                turns=[
                    CanonDialogueTurn(
                        line_index=1,
                        speaker="藤田琴音",
                        jp_text="頑張ろう！",
                        zh_ref="加油吧！",
                    )
                ],
                source_ref="multi_turn_scenes:adv_anchor",
                min_relationship_stage="stranger",
                required_flags=[],
                priority=90,
                split="train",
                enabled=True,
            ),
            CanonScene(
                id="scene_quote_001",
                story_id="adv_quote",
                episode_id="ep_quote",
                story_category="cidol",
                title="购物",
                topics=["slice_of_life"],
                topic_labels=[],
                context_keywords=["购物"],
                co_speakers=[],
                start_line=30,
                end_line=31,
                turns=[
                    CanonDialogueTurn(
                        line_index=30,
                        speaker="藤田琴音",
                        jp_text="絶対に無駄遣いしちゃダメ！",
                        zh_ref="绝对不能浪费钱！",
                    )
                ],
                source_ref="multi_turn_scenes:adv_quote",
                min_relationship_stage="stranger",
                required_flags=[],
                priority=80,
                split="train",
                enabled=True,
            ),
        ],
    )
    retriever = CanonStoryRetriever(
        config=cfg.pipeline.context_budget.canon_story_rag,
        canon_store=store,
        embedding_provider=embedder,
        scene_pack_loader=lambda _cid: scenes_pack,
    )
    state = CharacterState(character_id=cid, session_id="zh_line_s", relationship_stage="stranger")
    scene_cfg = cfg.pipeline.context_budget.canon_scene_rag.model_copy(update={"top_k": 1})
    scenes, lines = retriever.retrieve_scene_evidence(
        character_id=cid,
        state=state,
        query="特别训练时绝对不能浪费钱",
        config=scene_cfg,
    )
    assert [hit.scene_id for hit in scenes] == ["scene_anchor_001"]
    assert [line.line_id for line in lines] == ["scene_quote_001:30"]
    assert lines[0].zh_ref == "绝对不能浪费钱！"
    assert lines[0].jp_text == "絶対に無駄遣いしちゃダメ！"


@pytest.mark.asyncio
async def test_scene_retriever_rejects_common_bigram_line_false_positive() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    cid = assets.get_character_card("fujita_kotone").id
    embedder = _FakeEmbedder()
    tok = PerCharacterJiebaTokenizer()
    store = InMemoryCanonStore(assets=assets, embedding_provider=embedder, tokenizer=tok)
    store.reload_character(cid, _make_episodes(cid))
    scenes_pack = CanonScenesPack(
        version="1.0.0",
        character_id=cid,
        split_policy="all",
        scenes=[
            CanonScene(
                id="scene_weather_fp",
                story_id="adv_weather_fp",
                episode_id="ep_weather_fp",
                story_category="cidol",
                title="签名会",
                topics=["slice_of_life"],
                topic_labels=["日常"],
                context_keywords=["签名会"],
                co_speakers=["藤田琴音"],
                start_line=1,
                end_line=2,
                turns=[
                    CanonDialogueTurn(
                        line_index=1,
                        speaker="藤田琴音",
                        jp_text="藤田さん、今日のサイン会は……\nいい気分みたいね。",
                        zh_ref="藤田同学，今天的签名会……\n你心情相当不错呢。",
                    )
                ],
                source_ref="multi_turn_scenes:adv_weather_fp",
                min_relationship_stage="stranger",
                required_flags=[],
                priority=70,
                split="train",
                enabled=True,
            )
        ],
    )
    retriever = CanonStoryRetriever(
        config=cfg.pipeline.context_budget.canon_story_rag,
        canon_store=store,
        embedding_provider=embedder,
        scene_pack_loader=lambda _cid: scenes_pack,
    )
    state = CharacterState(character_id=cid, session_id="fp_s", relationship_stage="stranger")
    scenes, lines = retriever.retrieve_scene_evidence(
        character_id=cid,
        state=state,
        query="今天的天气不错",
        config=cfg.pipeline.context_budget.canon_scene_rag,
    )
    assert scenes == [] and lines == []


def test_real_kotone_scene_pack_is_loaded_and_valid() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cid = assets.get_character_card("fujita_kotone").id
    pack = assets.get_canon_scenes(cid)
    assert pack.character_id == cid
    assert pack.split_policy == "all"
    assert len(pack.scenes) == 1587
    assert all(scene.start_line >= 1 for scene in pack.scenes)
    assert all(turn.line_index >= 1 for scene in pack.scenes for turn in scene.turns)
    assert all(
        (turn.zh_ref or "").strip()
        for scene in pack.scenes
        for turn in scene.turns
    )
    assert {scene.split for scene in pack.scenes} <= {"train", "dev", "blind"}


def test_real_kotone_corpus_has_full_chinese_coverage() -> None:
    corpus_dir = REPO_ROOT / "corpus" / "fujita_kotone" / "dialogue"
    story_lines = 0
    for raw in (corpus_dir / "stories_full.jsonl").open(encoding="utf-8"):
        row = json.loads(raw)
        for line in row.get("lines") or []:
            story_lines += 1
            assert (line.get("zh_ref") or "").strip()
    assert story_lines == 18346
    all_lines = 0
    for raw in (corpus_dir / "story_lines_all.jsonl").open(encoding="utf-8"):
        row = json.loads(raw)
        all_lines += 1
        assert (row.get("zh_ref") or "").strip()
    assert all_lines == 6667
    scene_turns = 0
    for raw in (corpus_dir / "multi_turn_scenes.jsonl").open(encoding="utf-8"):
        row = json.loads(raw)
        for turn in row.get("turns") or []:
            scene_turns += 1
            assert (turn.get("zh_ref") or "").strip()
    assert scene_turns == 14587
