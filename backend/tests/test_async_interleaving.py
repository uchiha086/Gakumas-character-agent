"""R3-4 deterministic async interleaving & consistency tests (>=15 cases, zero network)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.layer4_post_gate.post_turn_analyzer import PostTurnAnalyzer
from backend.engine.layer4_post_gate.state_transition_gate import (
    canonicalize_profile_key,
    validate_profile_slot,
)
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import (
    CharacterState,
    EpisodicMemory,
    EpisodicMemoryProposal,
    LlmChunk,
    OocReviewProposal,
    PostTurnAnalysisResult,
    ProfileSlotUpdateProposal,
    StateProposal,
    UserProfileSlot,
)
from backend.tests.conftest import (
    REPO_ROOT,
    FakeEmbeddingProvider,
    ScriptedLLMClient,
)


class GatedEmbedder(FakeEmbeddingProvider):
    """Blocks embed_documents on docs containing gate_key until release_event is set."""

    def __init__(self, gate_key: str, release_event: asyncio.Event) -> None:
        super().__init__()
        self._gate_key = gate_key
        self._release = release_event
        self.started = asyncio.Event()

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if any(self._gate_key in t for t in texts):
            self.started.set()
            await self._release.wait()
        return await super().embed_documents(texts)


class ScriptedStreamLLM(ScriptedLLMClient):
    """Streams scripted chunk lists / Exception objects in order."""

    def __init__(self, items: list[Any]) -> None:
        super().__init__()
        self._items = list(items)

    async def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        self.recorded_messages.append([dict(m) for m in messages])
        item = self._items.pop(0) if self._items else ["[expr:happy]正常回复。"]
        if isinstance(item, Exception):
            raise item
        for part in item:
            if isinstance(part, Exception):
                raise part
            yield LlmChunk(delta=part)
        yield LlmChunk(delta="")


def _analyzer(assets: FileSystemAssetProvider, store: SQLiteSessionStore, embed: Any = None,
              llm: ScriptedLLMClient | None = None) -> PostTurnAnalyzer:
    return PostTurnAnalyzer(
        config=assets.get_config(),
        prompt_template=assets.get_prompt_template("post_turn_analyzer"),
        llm_client=llm or ScriptedLLMClient(),
        session_store=store,
        memory_store=store,
        embedding_provider=embed or FakeEmbeddingProvider(),
    )


def _strip_expr(text: str) -> str:
    import re

    return re.sub(r"^\[expr:[a-z_]+\]\s*", "", text)


@pytest.mark.asyncio
async def test_01_late_turn1_cannot_overwrite_turn2_state_via_cas() -> None:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        s = await store.create_session(_init_state("cas1"))
        assert s.session_id == "cas1"
        await store.update_state_columns(
            "cas1",
            {"mood": "happy", "affection": 25.0, "state_source_turn": 2},
            expected_min_source_turn=2,
        )
        after = await store.update_state_columns(
            "cas1",
            {"mood": "sad", "affection": 5.0, "state_source_turn": 1},
            expected_min_source_turn=1,
        )
        assert after.mood == "happy"
        assert after.affection == 25.0
        assert after.state_source_turn == 2
    finally:
        await store.close()


def _init_state(sid: str) -> CharacterState:
    assets = FileSystemAssetProvider(REPO_ROOT)
    return assets.get_initial_state("fujita_kotone", sid)


@pytest.mark.asyncio
async def test_02_asyncio_event_out_of_order_analyzers_keep_turn2_state_and_turn1_memory() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    release = asyncio.Event()
    embed = GatedEmbedder("团子猫", release)
    analyzer = _analyzer(assets, store, embed=embed)
    try:
        cid = "fujita_kotone"
        await store.create_session(assets.get_initial_state(cid, "oo1"))

        a1 = PostTurnAnalysisResult(
            profile_slot_updates=[ProfileSlotUpdateProposal(key="city", value="北京", evidence="我住北京")],
            new_episodic_memories=[
                EpisodicMemoryProposal(content="用户养了一只叫团子猫的小猫", source="user_fact", evidence="团子猫")
            ],
            state_proposal=StateProposal(mood="sad", affection_delta=-4.0),
        )
        a2 = PostTurnAnalysisResult(
            profile_slot_updates=[ProfileSlotUpdateProposal(key="user.city", value="上海", evidence="我搬上海")],
            new_episodic_memories=[
                EpisodicMemoryProposal(content="用户最近每天早起打工", source="user_fact", evidence="早起打工")
            ],
            state_proposal=StateProposal(mood="happy", affection_delta=2.0),
        )
        base_aff = (await store.get_state("oo1")).affection

        async def run_turn1() -> dict[str, Any]:
            return await analyzer.apply_analysis(
                session_id="oo1", card=assets.get_character_card(cid),
                lorebook=assets.get_lorebook(cid), turn_index=1, analysis=a1,
                now=datetime(2026, 12, 23, 12, 0, tzinfo=UTC),
            )

        t1 = asyncio.create_task(run_turn1())
        await asyncio.wait_for(embed.started.wait(), timeout=5)
        # Turn 1 blocked in embed OUTSIDE DB lock -> turn 2 proceeds and finishes first.
        r2 = await analyzer.apply_analysis(
            session_id="oo1", card=assets.get_character_card(cid),
            lorebook=assets.get_lorebook(cid), turn_index=2, analysis=a2,
            now=datetime(2026, 12, 23, 12, 5, tzinfo=UTC),
        )
        assert r2["state_cas_skipped"] is False
        release.set()
        r1 = await asyncio.wait_for(t1, timeout=5)
        assert r1["state_cas_skipped"] is True

        st = await store.get_state("oo1")
        assert st.mood == "happy"  # turn 2 mood not rolled back to turn 1 'sad'
        assert st.affection == round(base_aff + 1.0, 2)
        assert st.state_source_turn == 2
        slots = {s.key: s.value for s in await store.list_profile_slots(cid, "oo1")}
        assert slots["user.city"] == "上海"  # older source_turn slot write cannot clobber newer value
        mems = [m.content for m in await store.list_episodic_memories(cid, "oo1")]
        assert any("团子猫" in c for c in mems)  # turn 1 unique user fact preserved
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_03_late_anchor_targeting_past_turn_dropped_with_persistent_metric() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    analyzer = _analyzer(assets, store)
    try:
        cid = "fujita_kotone"
        await store.create_session(assets.get_initial_state(cid, "anch_late"))
        await store.update_state_columns("anch_late", {"turn_count": 3})
        res = await analyzer.apply_analysis(
            session_id="anch_late", card=assets.get_character_card(cid),
            lorebook=assets.get_lorebook(cid), turn_index=1,
            analysis=PostTurnAnalysisResult(
                ooc_review=OocReviewProposal(next_turn_anchor="第三轮才到的迟到锚点XYZ")
            ),
        )
        assert res["anchor_dropped_expired"] is True
        st = await store.get_state("anch_late")
        assert st.next_turn_anchor == ""
        assert await store.get_metric("anchor_dropped_expired_total") == 1
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_04_future_anchor_only_shown_on_exact_turn() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        llm = ScriptedLLMClient()
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        await store.create_session(assets.get_initial_state("fujita_kotone", "anch_exact"))
        await store.update_state_columns(
            "anch_exact", {"next_turn_anchor": "仅第3轮可见锚点", "next_turn_anchor_for_turn": 3}
        )
        for expected_turn, should_show in ((1, False), (2, False), (3, True), (4, False)):
            events = [
                ev async for ev in orch.run_turn_stream(session_id="anch_exact", user_input="继续聊")
            ]
            await orch.drain_session_jobs("anch_exact")
            trace = next(e.data for e in events if e.event == "trace_complete")
            assert trace["turn_index"] == expected_turn
            prompt = llm.recorded_messages[-1][-1]["content"]
            assert ("仅第3轮可见锚点" in prompt) is should_show
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_05_rollback_during_inflight_background_job_drains_safely() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    release = asyncio.Event()
    embed = GatedEmbedder("新养", release)
    llm = ScriptedLLMClient(
        responses=[["[expr:happy]第一条。"], ["[expr:happy]第二条。"]],
        json_responses=[
            "{}",
            json.dumps({
                "profile_slot_updates": [{"key": "pet_name", "value": "雪球", "evidence": "新养了猫雪球"}],
                "new_episodic_memories": [{"content": "用户新养了猫雪球", "evidence": "新养了猫雪球"}],
            }),
        ],
    )
    try:
        cid = "fujita_kotone"
        orch = TurnOrchestrator(
            assets=assets, store=store, llm_client=llm, memory_store=store, embedding_provider=embed
        )
        await store.create_session(assets.get_initial_state(cid, "rb_bg"))
        async for _ in orch.run_turn_stream(session_id="rb_bg", user_input="先随便聊聊"):
            pass
        await orch.drain_session_jobs("rb_bg")
        async for _ in orch.run_turn_stream(session_id="rb_bg", user_input="我新养了猫雪球"):
            pass
        # Wait until turn 2 analyzer is inside embed (holding memory_writer row, before DB batch)
        await asyncio.wait_for(embed.started.wait(), timeout=5)
        rb_task = asyncio.create_task(orch.rollback_session("rb_bg", 1))
        await asyncio.sleep(0.05)
        assert not rb_task.done()  # rollback must wait for drain rather than interleave
        release.set()
        restored = await asyncio.wait_for(rb_task, timeout=10)
        assert restored.turn_count == 1
        assert await store.list_profile_slots(cid, "rb_bg") == []
        assert not await store.list_episodic_memories(cid, "rb_bg")
        assert await store.get_metric("async_failed") == 0
        assert restored.state_source_turn <= 1
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_06_rollback_restores_matching_summary_window_checkpoint_not_future_summary() -> None:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        await store.create_session(_init_state("cp_rb"))
        # Simulate turn 10 committed with post-turn summary checkpoint A, then turns 11-20 summary B.
        for t in range(1, 19):
            fields: dict[str, Any] = {"turn_count": t}
            if t == 10:
                fields.update({"rolling_summary": "摘要到第10轮", "active_window_start_turn": 1})
            await store.update_state_columns("cp_rb", fields)
            await store.save_state_checkpoint("cp_rb", t)
        for t in (19, 20):
            await store.update_state_columns(
                "cp_rb",
                {"turn_count": t, "rolling_summary": "包含19-20轮秘密计划的未来摘要", "active_window_start_turn": 19}
                if t == 19 else {"turn_count": t},
            )
            await store.save_state_checkpoint("cp_rb", t)

        restored = await store.rollback_to_turn("cp_rb", 15)
        assert restored.turn_count == 15
        # Checkpoint at turn 15 inherited summary/window from turn 10 (last eviction before 15),
        # never the turn-19 eviction summary containing future 19-20 content.
        assert restored.rolling_summary == "摘要到第10轮"
        assert restored.active_window_start_turn == 1
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_07_midstream_read_error_after_partial_flush_saves_aborted_message_and_skips_memory() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    partial_chunks = ["[expr:happy]"] + ["今天心情特别不错"] * 4  # 40 chars body
    full_upstream = "".join(partial_chunks)
    llm = ScriptedStreamLLM([
        [*partial_chunks, httpx.ReadError("upstream connection reset")],
        ["[expr:happy]接着刚才的话说。"],
    ])
    try:
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        cid = "fujita_kotone"
        await store.create_session(assets.get_initial_state(cid, "st_abort"))
        events = [ev async for ev in orch.run_turn_stream(session_id="st_abort", user_input="聊聊今天")]
        traces = [e.data for e in events if e.event == "trace_complete"]
        assert len(traces) == 1 and traces[0]["aborted"] is True
        msgs = await store.get_messages("st_abort")
        asst = [m for m in msgs if m.role == "assistant"]
        assert len(asst) == 1 and asst[0].aborted is True
        body = _strip_expr(asst[0].content)
        assert body and body in full_upstream  # exact flushed prefix, no fallback text appended
        assert _strip_expr(traces[0]["final_output"]) == body
        assert llm.complete_json_calls == 0  # aborted turn skips async memory extraction
        assert await store.get_metric("async_failed") == 0

        # Next turn prompt history contains the saved partial assistant text.
        ev2 = [ev async for ev in orch.run_turn_stream(session_id="st_abort", user_input="我们接着聊")]
        assert any(e.event == "trace_complete" for e in ev2)
        hist_sent = "\n".join(m["content"] for m in llm.recorded_messages[-1][:-1] if m["role"] == "assistant")
        assert body in hist_sent
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_08_pre_flush_read_error_persists_nothing_and_emits_explicit_error() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    llm = ScriptedStreamLLM([["[expr:ha", httpx.ReadError("reset before first byte")]])
    try:
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        await store.create_session(assets.get_initial_state("fujita_kotone", "st_pre_abort"))
        events = [ev async for ev in orch.run_turn_stream(session_id="st_pre_abort", user_input="在吗")]
        errs = [e.data for e in events if e.event == "error"]
        assert errs and errs[0]["code"] == "stream_interrupted"
        assert not any(e.event == "trace_complete" for e in events)
        assert await store.get_messages("st_pre_abort") == []
        assert (await store.get_state("st_pre_abort")).turn_count == 0
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_09_profile_alias_canonicalized_before_regex_and_case_rule_kept() -> None:
    cfg = FileSystemAssetProvider(REPO_ROOT).get_config()
    aliases = cfg.pipeline.context_budget.user_profile_slots.canonical_aliases
    assert canonicalize_profile_key("喜欢的饮料", aliases) == "user.favorite_drink"
    assert canonicalize_profile_key("fav_drink", aliases) == "user.favorite_drink"
    assert canonicalize_profile_key("称呼", aliases) == "user.nickname"
    ok, reason = validate_profile_slot("喜欢的饮料", "桂花乌龙", cfg)
    assert ok and reason is None
    ok_bad, reason_bad = validate_profile_slot("user.FavoriteDrink", "奶茶", cfg)
    assert not ok_bad and reason_bad == "invalid_key"

    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    analyzer = _analyzer(FileSystemAssetProvider(REPO_ROOT), store)
    try:
        await store.create_session(_init_state("alias_s"))
        await analyzer.apply_analysis(
            session_id="alias_s", card=FileSystemAssetProvider(REPO_ROOT).get_character_card("fujita_kotone"),
            lorebook=FileSystemAssetProvider(REPO_ROOT).get_lorebook("fujita_kotone"), turn_index=1,
            analysis=PostTurnAnalysisResult(
                profile_slot_updates=[ProfileSlotUpdateProposal(key="喜欢的饮料", value="桂花乌龙")]
            ),
        )
        keys = [s.key for s in await store.list_profile_slots("fujita_kotone", "alias_s")]
        assert "user.favorite_drink" in keys and "喜欢的饮料" not in keys
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_10_full_32_slots_evicts_lowest_importance_nonpinned_and_protects_pinned() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    analyzer = _analyzer(assets, store)
    try:
        cid = "fujita_kotone"
        await store.create_session(assets.get_initial_state(cid, "cap32"))

        for i in range(32):
            key = "user.nickname" if i == 0 else f"user.slot_{i:02d}"
            await store.upsert_profile_slot(
                UserProfileSlot(
                    character_id=cid, session_id="cap32", key=key, value=f"v{i}",
                    importance=(0.01 if i == 0 else (0.05 if i == 7 else 0.5 + i * 0.01)),
                    pinned=(i == 0), source_turn=i,
                )
            )
        res = await analyzer.apply_analysis(
            session_id="cap32", card=assets.get_character_card(cid),
            lorebook=assets.get_lorebook(cid), turn_index=40,
            analysis=PostTurnAnalysisResult(
                profile_slot_updates=[
                    ProfileSlotUpdateProposal(key="user.allergy", value="花生", importance=0.8)
                ]
            ),
        )
        assert len(res["profile_evicted"]) == 1
        assert res["profile_evicted"][0]["key"] == "user.slot_07"  # lowest non-pinned importance 0.05
        slots = {s.key: s for s in await store.list_profile_slots(cid, "cap32")}
        assert len(slots) == 32
        assert "user.nickname" in slots  # pinned low-importance slot survives
        assert slots["user.allergy"].value == "花生"
        assert res["profile_rejected"] == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_11_superseded_memories_filtered_before_top_k_and_bm25() -> None:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        now = datetime.now(UTC)
        # Orthogonal-ish simple unit vectors: mem0 has highest cosine for query [1,0,0,0] but will be superseded.
        for i in range(8):
            vec = [1.0 - i * 0.08, i * 0.08, 0.0, 0.0]
            await store.add_episodic_memory(
                EpisodicMemory(
                    id=f"m{i}", character_id="c1", session_id="sup1",
                    content=f"用户喜欢的编号物品第{i}号", source_turn=i,
                    created_at=now, last_accessed_at=now,
                ),
                vec,
            )
        await store.mark_episodic_superseded("c1", "sup1", ["m0", "m1"], "m_new")
        vec_hits = await store.search_episodic_vectors(
            "c1", "sup1", [1.0, 0.0, 0.0, 0.0], top_k=4
        )
        ids = [m.id for m, _ in vec_hits]
        assert len(ids) == 4 and "m0" not in ids and "m1" not in ids
        bm_ids = await store.search_episodic_bm25("c1", "sup1", "编号物品", top_k=10)
        assert "m0" not in bm_ids and "m1" not in bm_ids
        listed = [m.id for m in await store.list_episodic_memories("c1", "sup1")]
        assert "m0" not in listed and "m1" not in listed
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_12_knowledge_stage_gate_decoupled_from_flag_gate() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    lore_cfg = cfg.pipeline.context_budget.lorebook
    assert lore_cfg.knowledge_stage_gate_enabled is False and lore_cfg.respect_flag_gates is True
    retriever = LorebookRetriever(config=lore_cfg)
    lore = assets.get_lorebook("fujita_kotone")
    stranger = assets.get_initial_state("fujita_kotone", "kg1")
    stranger.mood = "neutral"
    # Public lore with min_relationship_stage=acquaintance/friend has no required_flags -> visible at stranger.
    fam = retriever.retrieve(lorebook=lore, state=stranger, query="兼职打工房租", exact=False)
    titles = {e.title for e in fam}
    assert "家庭负担与兼职" in titles
    # Private lore requiring opened_up_about_family stays locked until flag is true.
    priv = retriever.retrieve(lorebook=lore, state=stranger, query="最近老是偷偷哭", exact=False)
    assert all(e.id != "lore_hidden_doubt" for e in priv)
    unlocked = stranger.model_copy(update={"custom_flags": {"opened_up_about_family": True}})
    priv2 = retriever.retrieve(lorebook=lore, state=unlocked, query="最近老是偷偷哭", exact=False)
    assert any(e.id == "lore_hidden_doubt" for e in priv2)
    assert cfg.pipeline.state_transition_gate.cooldown_seconds == 30.0
    assert cfg.pipeline.state_transition_gate.max_positive_gain_per_hour == 3.0


@pytest.mark.asyncio
async def test_13_synthetic_v1_db_online_backup_and_idempotent_migration(tmp_path: Path) -> None:
    db = tmp_path / "synthetic_v1.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        PRAGMA user_version = 1;
        CREATE TABLE sessions(session_id TEXT PRIMARY KEY, character_id TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE session_states(
            session_id TEXT PRIMARY KEY, character_id TEXT NOT NULL, state_version INTEGER NOT NULL DEFAULT 0,
            active_window_start_turn INTEGER NOT NULL DEFAULT 0, mood TEXT NOT NULL, expression TEXT NOT NULL,
            affection REAL NOT NULL, relationship_stage TEXT NOT NULL, scene_json TEXT NOT NULL,
            turn_count INTEGER NOT NULL DEFAULT 0, rolling_summary TEXT NOT NULL DEFAULT '',
            next_turn_anchor TEXT NOT NULL DEFAULT '', next_turn_anchor_for_turn INTEGER,
            custom_flags_json TEXT NOT NULL DEFAULT '{}', last_interaction_at TEXT,
            affection_gate_meta_json TEXT NOT NULL DEFAULT '{}', updated_at TEXT NOT NULL
        );
        CREATE TABLE user_profile_slots(
            character_id TEXT NOT NULL, session_id TEXT NOT NULL, speaker_id TEXT NOT NULL DEFAULT 'default',
            scope TEXT NOT NULL DEFAULT 'session', key TEXT NOT NULL, value TEXT NOT NULL,
            confidence REAL NOT NULL DEFAULT 0.8, source_turn INTEGER NOT NULL DEFAULT 0,
            supersedes TEXT, updated_at TEXT NOT NULL,
            PRIMARY KEY(character_id, session_id, speaker_id, key)
        );
        CREATE TABLE episodic_memories(
            id TEXT PRIMARY KEY, character_id TEXT NOT NULL, session_id TEXT NOT NULL,
            speaker_id TEXT NOT NULL DEFAULT 'default', scope TEXT NOT NULL DEFAULT 'session',
            content TEXT NOT NULL, category TEXT NOT NULL, source TEXT NOT NULL, event_date TEXT,
            importance REAL NOT NULL DEFAULT 0.6, mention_count INTEGER NOT NULL DEFAULT 1,
            entities_json TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL DEFAULT 'active',
            ttl_days INTEGER, consolidated_into_id TEXT, embedding_blob BLOB NOT NULL,
            created_at TEXT NOT NULL, last_accessed_at TEXT NOT NULL
        );
        INSERT INTO sessions VALUES('s1','c1','2026-01-01','2026-01-01');
        INSERT INTO session_states(session_id,character_id,mood,expression,affection,relationship_stage,scene_json,updated_at)
            VALUES('s1','c1','calm','neutral',10,'stranger','{}','2026-01-01');
        """
    )
    blob = np.zeros(4, dtype=np.float32).tobytes()
    for i in range(3):
        conn.execute(
            "INSERT INTO user_profile_slots(character_id, session_id, key, value, updated_at) VALUES(?,?,?,?,?)",
            ("c1", "s1", f"user.k{i}", f"v{i}", "2026-01-01"),
        )
        conn.execute(
            "INSERT INTO episodic_memories(id, character_id, session_id, content, category, source, embedding_blob, created_at, last_accessed_at) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (f"m{i}", "c1", "s1", f"记忆{i}", "shared_event", "user_fact", blob, "2026-01-01", "2026-01-01"),
        )
    conn.commit()
    conn.close()

    store = SQLiteSessionStore(db)
    await store.initialize()
    try:
        assert store.last_migration_backup is not None and store.last_migration_backup.exists()
        bconn = sqlite3.connect(store.last_migration_backup)
        assert bconn.execute("PRAGMA user_version").fetchone()[0] == 1
        assert bconn.execute("SELECT COUNT(*) FROM user_profile_slots").fetchone()[0] == 3
        bconn.close()
        slots = await store.list_profile_slots("c1", "s1")
        assert len(slots) == 3
        assert all(s.canonical_key == s.key for s in slots)
        assert len(await store.list_episodic_memories("c1", "s1")) == 3
        with sqlite3.connect(db) as migrated:
            assert migrated.execute("PRAGMA user_version").fetchone() == (2,)
            index = migrated.execute("PRAGMA index_info(idx_episodic_active_supersede)")
            assert [row[2] for row in index] == [
                "character_id", "session_id", "speaker_id", "status", "superseded_by_id",
            ]
            assert migrated.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        migrated.close()
    finally:
        await store.close()

    store2 = SQLiteSessionStore(db)
    await store2.initialize()
    try:
        assert store2.last_migration_backup is None  # already v2 -> no redundant migration backup
    finally:
        await store2.close()


@pytest.mark.asyncio
async def test_14_real_agent_db_copy_migrates_v1_to_v2_preserving_counts(tmp_path: Path) -> None:
    real = REPO_ROOT / "data" / "agent.db"
    if not real.exists():
        pytest.skip("repo data/agent.db not present")
    copy_path = tmp_path / "agent_copy.db"
    src = sqlite3.connect(f"file:{real}?mode=ro", uri=True)
    dst = sqlite3.connect(copy_path)
    src.backup(dst)
    src.close()
    dst.execute(
        "INSERT INTO user_profile_slots(character_id, session_id, speaker_id, key, value, updated_at) "
        "VALUES('fujita_kotone','mig_test','default','user.hobby','爬山','2026-01-01')"
    )
    dst.commit()
    before_counts = {
        t: dst.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        for t in ("session_states", "messages", "episodic_memories", "user_profile_slots")
    }
    version_before = dst.execute("PRAGMA user_version").fetchone()[0]
    dst.close()
    if version_before >= 2:
        pytest.skip("local data/agent.db already migrated past v1")
    assert version_before == 1

    store = SQLiteSessionStore(copy_path)
    await store.initialize()
    try:
        assert store.last_migration_backup is not None and store.last_migration_backup.exists()
        assert await store.get_metric("nonexistent_metric") == 0
        chk = sqlite3.connect(copy_path)
        try:
            for t, cnt in before_counts.items():
                assert chk.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == cnt
            assert chk.execute("PRAGMA user_version").fetchone()[0] == 2
        finally:
            chk.close()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_15_undo_journal_restores_evicted_slot_and_superseded_memory_on_rollback() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    analyzer = _analyzer(assets, store)
    try:
        cid = "fujita_kotone"
        await store.create_session(assets.get_initial_state(cid, "undo_r3"))
        for i in range(32):
            await store.upsert_profile_slot(
                UserProfileSlot(
                    character_id=cid, session_id="undo_r3", key=f"user.k{i:02d}",
                    value=f"val{i}", importance=0.01 if i == 3 else 0.9, source_turn=1,
                )
            )
        await analyzer.apply_analysis(
            session_id="undo_r3", card=assets.get_character_card(cid),
            lorebook=assets.get_lorebook(cid), turn_index=4,
            analysis=PostTurnAnalysisResult(
                new_episodic_memories=[
                    EpisodicMemoryProposal(content="用户喜欢旧茶甲独一份", source="user_fact")
                ],
            ),
        )
        await store.update_state_columns("undo_r3", {"turn_count": 4})
        await store.save_state_checkpoint("undo_r3", 4)

        async with store.memory_turn("undo_r3", 6):
            res = await analyzer.apply_analysis(
                session_id="undo_r3", card=assets.get_character_card(cid),
                lorebook=assets.get_lorebook(cid), turn_index=6,
                analysis=PostTurnAnalysisResult(
                    profile_slot_updates=[
                        ProfileSlotUpdateProposal(key="user.new_slot", value="newval", importance=0.9)
                    ],
                    new_episodic_memories=[
                        EpisodicMemoryProposal(
                            content="用户改喝新茶乙", source="user_fact",
                            supersedes="用户喜欢旧茶甲独一份",
                        )
                    ],
                ),
            )
            assert res["profile_evicted"][0]["key"] == "user.k03"

        await store.update_state_columns("undo_r3", {"turn_count": 6})
        rolled = await store.rollback_to_turn("undo_r3", 5)
        assert rolled.turn_count == 5
        keys = {s.key for s in await store.list_profile_slots(cid, "undo_r3")}
        assert "user.k03" in keys and "user.new_slot" not in keys  # evicted slot restored by undo journal
        contents = [m.content for m in await store.list_episodic_memories(cid, "undo_r3")]
        assert "用户喜欢旧茶甲独一份" in contents and "用户改喝新茶乙" not in contents
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_16_explicit_memory_supersede_and_undo_via_analyzer_journal() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    analyzer = _analyzer(assets, store)
    try:
        cid = "fujita_kotone"
        await store.create_session(assets.get_initial_state(cid, "sup_j"))
        await analyzer.apply_analysis(
            session_id="sup_j", card=assets.get_character_card(cid),
            lorebook=assets.get_lorebook(cid), turn_index=1,
            analysis=PostTurnAnalysisResult(
                new_episodic_memories=[
                    EpisodicMemoryProposal(content="用户喜欢旧口味甲", source="user_fact")
                ],
            ),
        )
        await analyzer.apply_analysis(
            session_id="sup_j", card=assets.get_character_card(cid),
            lorebook=assets.get_lorebook(cid), turn_index=2,
            analysis=PostTurnAnalysisResult(
                new_episodic_memories=[
                    EpisodicMemoryProposal(
                        content="用户改喜欢新口味乙", source="user_fact", supersedes="用户喜欢旧口味甲"
                    )
                ],
            ),
        )
        active = [m.content for m in await store.list_episodic_memories(cid, "sup_j")]
        assert active == ["用户改喜欢新口味乙"]
        await store.update_state_columns("sup_j", {"turn_count": 2})
        await store.rollback_to_turn("sup_j", 1)
        active_after = [m.content for m in await store.list_episodic_memories(cid, "sup_j")]
        assert active_after == ["用户喜欢旧口味甲"]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_17_group_prompt_speaker_label_no_window_eviction_and_db_history_tail() -> None:
    assets = FileSystemAssetProvider(
        REPO_ROOT,
        pipeline_overrides={"context_budget": {"short_term_window_high_watermark": 2, "evict_batch_turns": 1}},
    )
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    llm = ScriptedLLMClient(summary_text="群公共摘要不应生成")
    try:
        from backend.engine.shared.models import GroupContext

        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        cid = "fujita_kotone"
        await store.create_session(assets.get_initial_state(cid, "g_lab"))
        ga = GroupContext(mode="group", speaker_id="u1", speaker_name="小满", force_reply=True)
        gb = GroupContext(mode="group", speaker_id="u2", speaker_name="阿岚", force_reply=True)
        for text, ctx in (("我是小满喜欢喝豆乳", ga), ("我是阿岚喜欢爬山", gb)):
            async for _ev in orch.run_turn_stream(
                session_id="g_lab", user_input=text, group_context=ctx
            ):
                pass
            await orch.drain_session_jobs("g_lab")
        st = await store.get_state("g_lab")
        assert st.active_window_start_turn == 0 and st.rolling_summary == ""
        # Analyzer prompt for non-default speaker includes speaker_name + id label
        analyzer_llm = ScriptedLLMClient(json_responses=["{}"])
        analyzer = _analyzer(assets, store, llm=analyzer_llm)
        await analyzer.analyze_and_apply(
            session_id="g_lab", card=assets.get_character_card(cid), lorebook=assets.get_lorebook(cid),
            turn_index=1, user_input="我是小满喜欢喝豆乳", final_output="[expr:happy]豆乳不错呀",
            speaker_id="u1", speaker_name="小满",
        )
        prompt = analyzer_llm.recorded_json_messages[-1][-1]["content"]
        assert "用户（小满 / id=u1）" in prompt
        # Third turn from u2 with EMPTY client recent_messages still sees DB public room messages
        # (P1: rendered as native alternating user/assistant chat turns before ephemeral tail).
        gc = GroupContext(mode="group", speaker_id="u2", speaker_name="阿岚", force_reply=True)
        ev3 = [
            ev async for ev in orch.run_turn_stream(
                session_id="g_lab", user_input="还记得刚才聊啥", group_context=gc
            )
        ]
        next(e for e in ev3 if e.event == "trace_complete")
        final_msgs = llm.recorded_messages[-1]
        assert any("豆乳" in m["content"] and m["role"] == "user" for m in final_msgs[:-1])
        assert any(m["role"] == "assistant" for m in final_msgs[:-1])
        assert final_msgs[-1]["role"] == "user" and "发言人：阿岚" in final_msgs[-1]["content"]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_18_persistent_async_failed_counter_survives_db_reopen(tmp_path: Path) -> None:
    db_file = tmp_path / "fail_counter.db"
    store = SQLiteSessionStore(db_file)
    await store.initialize()
    await store.create_session(_init_state("fail_s"))

    async def boom_job() -> None:
        raise RuntimeError("simulated analyzer crash")

    # Use orchestrator-owned queue so failure hook is wired
    assets = FileSystemAssetProvider(REPO_ROOT)
    orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
    orch.async_queue.enqueue("fail_s", boom_job, turn_index=3)
    await orch.async_queue.drain_session("fail_s")
    assert await store.get_metric("async_failed") == 1
    # Ring buffer events can be discarded; persistent counter must survive close + reopen.
    orch.async_queue.discard_history("fail_s")
    log_lines = (tmp_path / "async_failures.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 1 and json.loads(log_lines[0])["turn_index"] == 3
    await store.close()

    store2 = SQLiteSessionStore(db_file)
    await store2.initialize()
    try:
        assert await store2.get_metric("async_failed") == 1
    finally:
        await store2.close()
