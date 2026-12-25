"""B6b characterization, CAS race, lock-order, and failure-injection tests for PostTurnAnalyzer."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer4_post_gate.post_turn_analyzer import PostTurnAnalyzer
from backend.engine.shared.models import (
    EpisodicMemoryProposal,
    MilestoneProposal,
    OocReviewProposal,
    PostTurnAnalysisResult,
    ProfileSlotUpdateProposal,
    SpeakerPolicy,
    StateProposal,
    UserProfileSlot,
)
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient

FIXED_NOW = datetime(2026, 12, 24, 15, 30, 0, tzinfo=UTC)
CHAR_ID = "fujita_kotone"


def _norm_ids(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _norm_ids(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_norm_ids(v) for v in obj]
    if isinstance(obj, str):
        if obj.startswith("ms_") and len(obj) == 13:
            return "<ms_id>"
        if obj.startswith("mem_") and len(obj) == 14:
            return "<mem_id>"
    return obj


async def _make_analyzer(
    *,
    session_id: str = "b6b_sess",
    embedder: FakeEmbeddingProvider | None = None,
) -> tuple[PostTurnAnalyzer, SQLiteSessionStore, Any, Any]:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config().model_copy(deep=True)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    state = assets.get_initial_state(CHAR_ID, session_id)
    state.turn_count = 1
    await store.create_session(state)
    analyzer = PostTurnAnalyzer(
        config=cfg,
        prompt_template=assets.get_prompt_template("post_turn_analyzer"),
        llm_client=ScriptedLLMClient(),
        session_store=store,
        memory_store=store,
        embedding_provider=embedder or FakeEmbeddingProvider(),
    )
    return analyzer, store, assets.get_character_card(CHAR_ID), assets.get_lorebook(CHAR_ID)


def _rich_analysis() -> PostTurnAnalysisResult:
    return PostTurnAnalysisResult(
        profile_slot_updates=[
            ProfileSlotUpdateProposal(
                key="user.drink", value="热乌龙茶", confidence=0.9, importance=0.8
            ),
            ProfileSlotUpdateProposal(
                key="INVALID KEY!", value="should_reject", confidence=0.9, importance=0.5
            ),
        ],
        forget_profile_keys=[],
        forget_memories=[],
        new_milestones=[
            MilestoneProposal(title="首次配合", summary="顺利完成排练")
        ],
        new_episodic_memories=[
            EpisodicMemoryProposal(
                content="喜欢吃拉面",
                category="preference",
                source="user_fact",
                importance=0.8,
            )
        ],
        state_proposal=StateProposal(
            mood="cheerful",
            affection_delta=1.0,
            flag_updates={"nonexistent_flag_xyz": True},
            reason="聊得开心",
            interaction="casual",
        ),
        ooc_review=OocReviewProposal(next_turn_anchor="保持轻快语调"),
    )


async def _run_full_replay() -> dict[str, Any]:
    analyzer, store, card, lore = await _make_analyzer()
    try:
        res1 = await analyzer.apply_analysis(
            session_id="b6b_sess",
            card=card,
            lorebook=lore,
            turn_index=1,
            analysis=_rich_analysis(),
            now=FIXED_NOW,
            speaker_id="default",
        )
        # Second turn: dedup existing "拉面" memory + drop expired anchor (turn_count=1 -> anchor_for=2, ok)
        # Advance turn_count to 3 first so anchor_for=2 is too_late!
        await store.update_state_columns("b6b_sess", {"turn_count": 3})
        res2 = await analyzer.apply_analysis(
            session_id="b6b_sess",
            card=card,
            lorebook=lore,
            turn_index=1,
            analysis=_rich_analysis(),
            now=FIXED_NOW,
            speaker_id="default",
        )
        # Speaker-locked non-owner policy
        res3 = await analyzer.apply_analysis(
            session_id="b6b_sess",
            card=card,
            lorebook=lore,
            turn_index=2,
            analysis=_rich_analysis(),
            now=FIXED_NOW,
            speaker_id="member_42",
            speaker_policy=SpeakerPolicy(
                is_owner=False,
                lock_relationship=True,
                max_affection=5.0,
                allow_new_milestones=False,
                allow_flag_updates=False,
                allow_long_term_memory=True,
            ),
        )
        st = await store.get_state("b6b_sess")
        slots_default = await store.list_profile_slots(CHAR_ID, "b6b_sess", speaker_id="default")
        slots_member = await store.list_profile_slots(CHAR_ID, "b6b_sess", speaker_id="member_42")
        return {
            "res1": _norm_ids(res1),
            "res2": _norm_ids(res2),
            "res3": _norm_ids(res3),
            "final_affection": st.affection,
            "final_mood": st.mood,
            "final_anchor": st.next_turn_anchor,
            "final_anchor_for_turn": st.next_turn_anchor_for_turn,
            "default_slots": [(s.key, s.value) for s in slots_default],
            "member_slots": [(s.key, s.value) for s in slots_member],
        }
    finally:
        await store.close()


async def _run_cas_race_replay() -> dict[str, Any]:
    analyzer, store, card, lore = await _make_analyzer(session_id="cas_sess")
    try:
        # Simulate a newer turn already committed (state_source_turn=5 > turn_index=2)
        await store.update_state_columns(
            "cas_sess", {"affection": 7.0, "mood": "calm"}, expected_min_source_turn=5
        )
        res = await analyzer.apply_analysis(
            session_id="cas_sess",
            card=card,
            lorebook=lore,
            turn_index=2,
            analysis=_rich_analysis(),
            now=FIXED_NOW,
        )
        st = await store.get_state("cas_sess")
        return {
            "state_cas_skipped": res["state_cas_skipped"],
            "gate_status": res["state_gate"]["status"],
            "applied_delta": res["state_gate"]["applied_affection_delta"],
            "affection_after": st.affection,
            "mood_after": st.mood,
        }
    finally:
        await store.close()


def collect_b6b_replays() -> dict[str, dict[str, Any]]:
    async def _all() -> dict[str, dict[str, Any]]:
        return {
            "full_ownership": await _run_full_replay(),
            "cas_race": await _run_cas_race_replay(),
        }

    return asyncio.run(_all())


def test_b6b_replay_and_ownership_invariants() -> None:
    replays = collect_b6b_replays()
    full = replays["full_ownership"]
    assert len(full["res1"]["profile_updates"]) == 1
    assert len(full["res1"]["profile_rejected"]) == 1
    assert len(full["res1"]["new_memories"]) == 1
    assert len(full["res2"]["deduped_memories"]) == 1
    assert full["res2"]["anchor_dropped_expired"] is True
    assert full["res3"]["relationship_locked"] is True
    assert full["res3"]["new_milestones"] == []
    assert full["default_slots"] == [("user.drink", "热乌龙茶")]
    assert full["member_slots"] == [("user.drink", "热乌龙茶")]

    cas = replays["cas_race"]
    assert cas["state_cas_skipped"] is True
    assert cas["gate_status"] == "cas_skipped"
    assert cas["applied_delta"] == 0.0
    assert cas["affection_after"] == 7.0
    assert cas["mood_after"] == "calm"


@pytest.mark.asyncio
async def test_b6b_embed_runs_outside_db_lock() -> None:
    order: list[str] = []

    class _OrderEmbed(FakeEmbeddingProvider):
        async def embed_documents(self, texts: list[str]) -> list[list[float]]:
            order.append("embed_start")
            out = await super().embed_documents(texts)
            order.append("embed_end")
            return out

    analyzer, store, card, lore = await _make_analyzer(session_id="lock_sess", embedder=_OrderEmbed())
    orig_mem_turn = store.memory_turn
    orig_batch = store.batch_write

    @asynccontextmanager
    async def _spy_mem_turn(sid: str, turn: int) -> Any:
        order.append("memory_turn_enter")
        async with orig_mem_turn(sid, turn):
            yield

    @asynccontextmanager
    async def _spy_batch(sid: str) -> Any:
        order.append("batch_write_enter")
        async with orig_batch(sid):
            yield

    store.memory_turn = _spy_mem_turn  # type: ignore[method-assign,assignment]
    store.batch_write = _spy_batch  # type: ignore[method-assign,assignment]
    try:
        await analyzer.apply_analysis(
            session_id="lock_sess",
            card=card,
            lorebook=lore,
            turn_index=1,
            analysis=_rich_analysis(),
            now=FIXED_NOW,
        )
        assert order[:4] == ["embed_start", "embed_end", "memory_turn_enter", "batch_write_enter"]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_b6b_mid_batch_failure_rolls_back_atomically() -> None:
    analyzer, store, card, lore = await _make_analyzer(session_id="rb_sess")
    orig_update = store.update_state_columns

    async def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("mid_batch_boom")

    store.update_state_columns = _boom  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="mid_batch_boom"):
            await analyzer.apply_analysis(
                session_id="rb_sess",
                card=card,
                lorebook=lore,
                turn_index=1,
                analysis=_rich_analysis(),
                now=FIXED_NOW,
            )
        store.update_state_columns = orig_update  # type: ignore[method-assign]
        assert await store.list_profile_slots(CHAR_ID, "rb_sess", speaker_id="default") == []
        assert await store.list_milestones(CHAR_ID, "rb_sess", speaker_id="default") == []
        assert await store.list_episodic_memories(CHAR_ID, "rb_sess", speaker_id="default") == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_b6b_speaker_isolation_on_forget() -> None:
    analyzer, store, card, lore = await _make_analyzer(session_id="spk_sess")
    try:
        await store.upsert_profile_slot(
            UserProfileSlot(speaker_id="alice", character_id=CHAR_ID, session_id="spk_sess", key="user.drink", value="绿茶")
        )
        await store.upsert_profile_slot(
            UserProfileSlot(speaker_id="bob", character_id=CHAR_ID, session_id="spk_sess", key="user.drink", value="红茶")
        )
        from backend.engine.shared.models import ForgetProposal

        res = await analyzer.apply_analysis(
            session_id="spk_sess",
            card=card,
            lorebook=lore,
            turn_index=1,
            analysis=PostTurnAnalysisResult(
                forget_profile_keys=[ForgetProposal(target="user.drink", evidence="忘掉绿茶")]
            ),
            now=FIXED_NOW,
            speaker_id="alice",
        )
        assert res["forgotten_slots"] == ["user.drink"]
        assert await store.list_profile_slots(CHAR_ID, "spk_sess", speaker_id="alice") == []
        bob_slots = await store.list_profile_slots(CHAR_ID, "spk_sess", speaker_id="bob")
        assert [(s.key, s.value) for s in bob_slots] == [("user.drink", "红茶")]
    finally:
        await store.close()


if __name__ == "__main__":
    out_path = Path(sys.argv[1])
    data = collect_b6b_replays()
    out_path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    print(f"Wrote {len(data)} B6b replays to {out_path}")
