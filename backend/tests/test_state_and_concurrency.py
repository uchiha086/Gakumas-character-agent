"""Tests for Time-Delta sync commit, Consume-Once anchor, FIFO ordering, disconnect & state gate."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer4_post_gate.session_queue import PerSessionAsyncQueue
from backend.engine.layer4_post_gate.streaming_gate import StateTransitionGate
from backend.engine.orchestrator import TurnOrchestrator
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient


@pytest.mark.asyncio
async def test_time_delta_sync_commit_on_low_info_and_consume_once_anchor() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        llm = ScriptedLLMClient()
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        char_id = assets.get_character_card("fujita_kotone").id
        init = assets.get_initial_state(char_id, "s_td")
        init.mood = "annoyed"
        init.last_interaction_at = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)
        init.next_turn_anchor = "上一轮太客气了，本轮多一点俏皮。"
        init.next_turn_anchor_for_turn = 1
        await store.create_session(init)

        # Turn 1: low-info "早安" across day boundary (>6h)
        now = datetime(2026, 12, 22, 1, 0, tzinfo=timezone.utc)  # 09:00 Asia/Shanghai
        events = [
            e
            async for e in orch.run_turn_stream(
                session_id="s_td", user_input="早安", now=now
            )
        ]
        await orch.async_queue.drain_session("s_td")

        # Prompt must have seen the Consume-Once anchor on Turn 1
        assert "上一轮太客气了" in llm.recorded_messages[0][-1]["content"]

        # DB must have committed decayed mood, refreshed morning scene, and cleared anchor!
        st_after = await store.get_state("s_td")
        assert st_after.mood == "neutral"
        assert st_after.scene.time_of_day == "morning"
        assert st_after.next_turn_anchor == ""
        assert st_after.next_turn_anchor_for_turn is None

        trace = [e.data for e in events if e.event == "trace_complete"][0]
        assert trace["time_delta"]["cross_day"] is True
        assert trace["time_delta"]["mood_decayed_from"] == "annoyed"

        # Turn 2 must NOT see the cleared anchor again
        async for _ in orch.run_turn_stream(session_id="s_td", user_input="嗯嗯", now=now):
            pass
        assert "上一轮太客气了" not in llm.recorded_messages[1][-1]["content"]
        await orch.shutdown()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_per_session_fifo_queue_strict_order_and_graceful_drain() -> None:
    q = PerSessionAsyncQueue()
    order: list[int] = []

    async def _job(idx: int, delay: float) -> None:
        await asyncio.sleep(delay)
        order.append(idx)

    # First job is slower than second; strict FIFO must still finish [1, 2, 3]
    q.enqueue("s1", lambda: _job(1, 0.05))
    q.enqueue("s1", lambda: _job(2, 0.01))
    q.enqueue("s1", lambda: _job(3, 0.0))
    await q.shutdown(timeout_seconds=5.0)
    assert order == [1, 2, 3]


@pytest.mark.asyncio
async def test_disconnect_pre_flush_discards_turn() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
        char_id = assets.get_character_card("fujita_kotone").id
        await store.create_session(assets.get_initial_state(char_id, "s_disc"))

        async def always_disc() -> bool:
            return True

        events = [
            e
            async for e in orch.run_turn_stream(
                session_id="s_disc", user_input="测试断连", is_disconnected=always_disc
            )
        ]
        # Only stage_update emitted; no token/trace_complete and turn_count untouched
        assert not any(e.event == "trace_complete" for e in events)
        assert (await store.get_state("s_disc")).turn_count == 0
        assert await store.get_messages("s_disc") == []
        await orch.shutdown()
    finally:
        await store.close()


def test_state_transition_gate_asymmetric_and_hysteresis() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    gate = StateTransitionGate(cfg)
    char_id = assets.get_character_card("fujita_kotone").id

    st = assets.get_initial_state(char_id, "s_gate")
    st.affection = 40.0
    st.relationship_stage = "friend"
    st.turn_count = 20
    st.affection_gate_meta.recent_gain_in_window = 0.0
    st.affection_gate_meta.last_affection_change_at = None

    # Positive delta clamped to +3
    out_pos = gate.evaluate_affection(state=st, proposed_delta=15)
    assert out_pos.applied_affection_delta == 3.0
    assert out_pos.clamped_reason == "positive_clamp"

    # Severe negative offense bypasses hourly cap and stays at -8
    st.affection_gate_meta.recent_gain_in_window = 6.0
    out_neg = gate.evaluate_affection(state=st, proposed_delta=-8)
    assert out_neg.applied_affection_delta == -8.0
    assert out_neg.exempt_hourly_cap is True
    # 40 - 8 = 32 >= (40 - 8 hysteresis buffer), so friend stage holds!
    assert out_neg.stage_after == "friend"
    assert out_neg.demoted is False

    # Dropping below 32 (40 - 9 = 31) triggers demotion
    out_drop = gate.evaluate_affection(state=st, proposed_delta=-9)
    assert out_drop.stage_after == "acquaintance"
    assert out_drop.demoted is True
