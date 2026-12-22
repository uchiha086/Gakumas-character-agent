"""Phase 3.6 tests for read-only Layer 2 Canon Story Semantic RAG."""

from __future__ import annotations

from pathlib import Path

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.embedding_provider import FastEmbedProvider
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.app.main import create_app
from backend.engine.layer2_context_rag.canon_retriever import CanonStoryRetriever
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import (
    CanonEpisode,
    CanonEpisodesPack,
    CharacterState,
)
from backend.tests.conftest import ScriptedLLMClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class CountingFakeEmbedder:
    """Deterministic unit-test embedder mapping keywords to orthogonal basis axes."""

    def __init__(self) -> None:
        self.query_calls = 0

    async def warmup(self) -> None:
        return None

    def _encode(self, text: str) -> list[float]:
        # Axis 0: sister idol; Axis 1: date frugal; Axis 2: sena live; Axis 3: casual weather
        v = [0.0, 0.0, 0.0, 0.0]
        if any(k in text for k in ("妹妹", "出道", "当偶像", "お姉ちゃん")):
            v[0] = 1.0
        if any(k in text for k in ("圣诞", "约会", "礼物", "贵重")):
            v[1] = 1.0
        if any(k in text for k in ("星南", "赤裸々", "新曲")):
            v[2] = 1.0
        if not any(v):
            v[3] = 1.0
        return v

    async def embed_query(self, query: str) -> list[float]:
        self.query_calls += 1
        return self._encode(query)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]


def _make_sample_pack(char_id: str) -> CanonEpisodesPack:
    return CanonEpisodesPack(
        version="1.0.0",
        character_id=char_id,
        split_policy="train_only",
        episodes=[
            CanonEpisode(
                id="ep_sister_idol",
                story_id="adv_test_sister",
                story_category="cidol",
                title="妹妹想成为偶像的烦恼",
                summary="制作人提到妹妹想变得像琴音一样出道，琴音因为深知偶像行业辛苦而嘴上反对却心里理解。",
                participants=["藤田琴音", "制作人"],
                entities=["妹妹", "偶像"],
                keywords=["妹妹", "出道", "当偶像"],
                emotional_arc="惊讶→担忧→纠结",
                min_relationship_stage="friend",
                required_flags=[],
                priority=90,
                split="train",
                enabled=True,
            ),
            CanonEpisode(
                id="ep_sena_live",
                story_id="adv_test_sena",
                story_category="cidol",
                title="星南的新曲《赤裸々》",
                summary="十王星南披露新曲《赤裸々》，坦言这是献给 H.I.F. 竞争对手的歌曲，琴音既感压力又被点燃斗志。",
                participants=["十王星南", "藤田琴音"],
                entities=["十王星南", "赤裸々"],
                keywords=["星南", "新曲"],
                emotional_arc="震撼→警觉→斗志",
                min_relationship_stage="stranger",
                required_flags=[],
                priority=85,
                split="train",
                enabled=True,
            ),
            CanonEpisode(
                id="ep_secret_flag",
                story_id="adv_test_secret",
                story_category="dear",
                title="圣诞约会练习",
                summary="在圣诞约会练习中琴音认真叮嘱制作人不许乱花钱买贵重礼物。",
                participants=["藤田琴音", "制作人"],
                entities=["圣诞", "约会"],
                keywords=["圣诞", "约会", "礼物"],
                emotional_arc="开心→认真叮嘱",
                min_relationship_stage="stranger",
                required_flags=["unlocked_xmas"],
                priority=80,
                split="train",
                enabled=True,
            ),
        ],
    )


@pytest.mark.asyncio
async def test_canon_retriever_stage_flag_and_zero_fp() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    cid = assets.get_character_card("fujita_kotone").id
    embedder = CountingFakeEmbedder()
    tok = PerCharacterJiebaTokenizer()
    store = InMemoryCanonStore(assets=assets, embedding_provider=embedder, tokenizer=tok)
    store.reload_character(cid, _make_sample_pack(cid))

    retriever = CanonStoryRetriever(
        config=cfg.pipeline.context_budget.canon_story_rag,
        canon_store=store,
        embedding_provider=embedder,
    )

    stranger = CharacterState(character_id=cid, session_id="s1", relationship_stage="stranger")
    # 1. Default knowledge_stage_gate_enabled=False unlocks public stage-gated knowledge at stranger
    hits_s, _ = await retriever.retrieve_with_metrics(
        character_id=cid, state=stranger, query="上次妹妹说想当偶像你挺担心的吧？"
    )
    assert [h.id for h in hits_s] == ["ep_sister_idol"]

    # 1b. Explicit knowledge_stage_gate_enabled=True restores stage gating
    gated_cfg = cfg.pipeline.context_budget.canon_story_rag.model_copy(
        update={"knowledge_stage_gate_enabled": True}
    )
    gated = CanonStoryRetriever(
        config=gated_cfg, canon_store=store, embedding_provider=embedder
    )
    hits_gated, _ = await gated.retrieve_with_metrics(
        character_id=cid, state=stranger, query="上次妹妹说想当偶像你挺担心的吧？"
    )
    assert hits_gated == []

    # 2. Unlocked at friend stage
    friend = CharacterState(character_id=cid, session_id="s1", relationship_stage="friend")
    hits_f, traces_f = await retriever.retrieve_with_metrics(
        character_id=cid, state=friend, query="上次妹妹说想当偶像你挺担心的吧？"
    )
    assert [h.id for h in hits_f] == ["ep_sister_idol"]
    assert traces_f[0].story_id == "adv_test_sister"

    # 3. Flag-gated episode blocked without flag, unlocked with flag
    hits_no_flag, _ = await retriever.retrieve_with_metrics(
        character_id=cid, state=stranger, query="圣诞约会练习时你是不是不让我买贵重礼物？"
    )
    assert hits_no_flag == []
    with_flag = CharacterState(
        character_id=cid,
        session_id="s1",
        relationship_stage="stranger",
        custom_flags={"unlocked_xmas": True},
    )
    hits_flag, _ = await retriever.retrieve_with_metrics(
        character_id=cid, state=with_flag, query="圣诞约会练习时你是不是不让我买贵重礼物？"
    )
    assert [h.id for h in hits_flag] == ["ep_secret_flag"]

    # 4. Unrelated casual chat -> zero false-positive injection
    hits_cas, _ = await retriever.retrieve_with_metrics(
        character_id=cid, state=friend, query="今天天气真不错呀"
    )
    assert hits_cas == []


@pytest.mark.asyncio
async def test_canon_rag_prefix_freeze_single_embed_and_isolation() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cid = assets.get_character_card("fujita_kotone").id
    embedder = CountingFakeEmbedder()
    tok = PerCharacterJiebaTokenizer()
    sqlite_store = SQLiteSessionStore(":memory:", wal_mode=False, tokenizer=tok)
    await sqlite_store.initialize()

    canon_store = InMemoryCanonStore(assets=assets, embedding_provider=embedder, tokenizer=tok)
    canon_store.reload_character(cid, _make_sample_pack(cid))

    llm = ScriptedLLMClient(
        responses=[
            ["[expr:neutral]今天天气确实挺舒服的，先歇一会儿吧。"],
            ["[expr:surprised]星南那首新曲确实很强，但我才不会认输呢！"],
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
    state = assets.get_initial_state(cid, "canon_s1")
    state.last_interaction_at = None
    await sqlite_store.create_session(state)

    # Turn 1: unrelated weather chat -> 0 canon hits, 1 embed_query call
    ev1 = [ev async for ev in orch.run_turn_stream(session_id="canon_s1", user_input="今天天气真不错呀")]
    await orch.async_queue.drain_session("canon_s1")
    trace1 = ev1[-1].data
    assert trace1["rag_retrieval"]["canon_story_hits"] == []
    assert "[原作过往剧情]" not in trace1["ephemeral_tail"]
    assert embedder.query_calls == 1

    # Turn 2: Sena canon episode -> hit injected into Ephemeral Tail, still only 1 embed_query call
    ev2 = [
        ev
        async for ev in orch.run_turn_stream(
            session_id="canon_s1", user_input="十王星南的新曲《赤裸々》怎么样？"
        )
    ]
    await orch.async_queue.drain_session("canon_s1")
    trace2 = ev2[-1].data
    assert [h["episode_id"] for h in trace2["rag_retrieval"]["canon_story_hits"]] == ["ep_sena_live"]
    assert "[原作过往剧情]" in trace2["ephemeral_tail"]
    assert "星南的新曲《赤裸々》" in trace2["ephemeral_tail"]
    assert embedder.query_calls == 2  # Exactly +1 across BOTH episodic and canon RAG

    # Prefix Cache byte-freeze invariant: Message 0 is identical regardless of canon hits
    assert trace1["system_prompt_hash"] == trace2["system_prompt_hash"]

    # Isolation: canon episodes are NEVER written to SQLite episodic_memories
    mems = await sqlite_store.list_episodic_memories(cid, "canon_s1", include_inactive=True)
    assert all("adv_test_" not in m.id for m in mems)

    # Rollback to turn 0 keeps canon pack intact
    await sqlite_store.rollback_to_turn("canon_s1", 0)
    hits_after_rb = await canon_store.search_canon_vectors(cid, [0.0, 0.0, 1.0, 0.0], top_k=1)
    assert hits_after_rb[0][0].id == "ep_sena_live"

    await orch.shutdown()
    await sqlite_store.close()


@pytest.mark.asyncio
async def test_canon_rag_real_bge_recall_and_casual_zero_fp() -> None:
    if not (REPO_ROOT / "data" / "models").exists():
        pytest.skip("requires local BGE model")
    assets = FileSystemAssetProvider(REPO_ROOT)
    cid = assets.get_character_card("fujita_kotone").id
    pack = assets.get_canon_episodes(cid)
    if not pack.episodes:
        pytest.skip("canon_episodes.json not populated yet")

    cfg = assets.get_config()
    embed = FastEmbedProvider(cfg.pipeline.embeddings, base_dir=REPO_ROOT)
    tok = PerCharacterJiebaTokenizer()
    canon_store = InMemoryCanonStore(
        assets=assets,
        embedding_provider=embed,
        tokenizer=tok,
        cache_dir=REPO_ROOT / cfg.pipeline.embeddings.local_cache_dir,
    )
    app = create_app(db_path=":memory:", llm_client=ScriptedLLMClient(), embedding_provider=embed)
    assert app is not None

    retriever = CanonStoryRetriever(
        config=cfg.pipeline.context_budget.canon_story_rag,
        canon_store=canon_store,
        embedding_provider=embed,
    )
    friend_state = CharacterState(character_id=cid, session_id="bge_t", relationship_stage="friend")
    # Pick a guaranteed train-split episode and query with its title + emotional cue
    sample_ep = pack.episodes[0]
    hits, _ = await retriever.retrieve_with_metrics(
        character_id=cid,
        state=friend_state,
        query=f"还记得「{sample_ep.title}」那件事吗？",
    )
    assert len(hits) >= 1
    assert any(h.id == sample_ep.id for h in hits)

    # Pure casual chat should stay clean
    cas_hits, _ = await retriever.retrieve_with_metrics(
        character_id=cid,
        state=friend_state,
        query="今天天气真不错呀",
    )
    assert cas_hits == []


def test_post_closure_full_455_canon_coverage() -> None:
    canon_path = REPO_ROOT / "characters" / "fujita_kotone" / "canon_episodes.json"
    if not canon_path.exists():
        pytest.skip("fujita_kotone canon_episodes.json missing")
    import json

    data = json.loads(canon_path.read_text(encoding="utf-8"))
    assert data["split_policy"] == "all"
    assert len(data["episodes"]) >= 455
    story_ids = {ep["story_id"] for ep in data["episodes"]}
    for required in ("adv_dear_fktn_018", "adv_dear_fktn_021", "adv_dear_fktn_037"):
        assert required in story_ids, f"missing required canon episode {required}"
