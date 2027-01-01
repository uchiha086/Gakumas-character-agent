"""File-backed crash, conflict and rollback tests. All inputs are synthetic."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from backend.adapters.qq_bot.bridge_delivery import TextDelivery
from backend.adapters.qq_bot.delivery_ledger import event_key
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import select_opener_cues
from backend.engine.shared.delivery import PendingTurn
from backend.engine.shared.models import OutputBubble, TurnTrace
from evals.run_v4_faults import FIRST, FIXED, LAST, Case, Rig, cases, run

CRASH = Case(1001, "restart", "accepted", "partial", False, "a", "blue")


async def crash_before_commit(root: Path) -> None:
    rig = Rig(root)
    await rig.open()
    item = rig.item(CRASH)
    sid = item.session_id
    state = await rig.b._ensure_session_exists(sid, rig.char)
    assert await rig.b.delivery.admit(rig.b, item)
    rig.api.fault = "last_timeout"
    send = TextDelivery(rig.b, item, rig.char, asyncio.Event())
    trace = TurnTrace(
        session_id=sid, trace_id="tr_crash", character_id=rig.char, user_input=item.clean_text,
        state_snapshot=state.model_dump(mode="json"), turn_index=1, timestamp=FIXED, memory_journal=True,
        final_output=FIRST + LAST, output_bubbles=[OutputBubble(text=FIRST), OutputBubble(text=LAST)],
    )
    pending = PendingTurn(trace, dict(turn_count=1, expression="happy", last_interaction_at=FIXED.isoformat()),
                          item.clean_text, True, False)
    assert await send.deliver(pending)
    assert trace.final_output == FIRST and not trace.delivery_complete and len(rig.api.calls) == 2
    assert (await rig.store.get_state(sid)).turn_count == 0
    os._exit(79)  # Deliberate process loss. No finally, worker shutdown, or graceful SQLite close.


@pytest.mark.asyncio
async def test_kill_before_commit_recovers_prefix_and_runs_analysis_once(tmp_path: Path) -> None:
    child = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c",
         "from backend.tests.test_v4_recovery import crash_before_commit;"
         "import sys, asyncio, pathlib; asyncio.run(crash_before_commit(pathlib.Path(sys.argv[1])))",
         str(tmp_path)], cwd=Path(__file__).resolve().parents[2], timeout=90, capture_output=True,
    )
    assert child.returncode == 79, child.stderr[-1000:]
    rig = Rig(tmp_path)
    for _ in range(2):
        await rig.open()
        try:
            item = rig.item(CRASH)
            sid = item.session_id
            assert not await rig.b.delivery.admit(rig.b, item)
            assert not rig.api.calls
            assert (await rig.store.get_state(sid)).turn_count == 1
            trace = await rig.store.get_trace_by_turn(sid, 1)
            assert trace and trace.delivery_phases == ["finished"] and trace.state_gate
            assert trace.final_output == FIRST and trace.delivery_key == event_key(item)
            assert [m.content for m in await rig.store.get_messages(sid)] == [item.clean_text, "[expr:happy]" + FIRST]
            assert [p[0] for p in rig.b.delivery.db.execute(
                "SELECT status FROM parts WHERE k=? ORDER BY seq", (event_key(item),))] == ["confirmed", "unknown"]
            assert rig.b.delivery.db.execute("SELECT payload FROM events").fetchone()[0] is None
        finally:
            await rig.close()


@pytest.mark.asyncio
async def test_damaged_journal_isolates_only_affected_scope(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    await rig.open()
    item = rig.item(CRASH)
    assert await rig.b.delivery.admit(rig.b, item)
    with rig.b.delivery.db:
        rig.b.delivery.db.execute("UPDATE events SET status='prepared', payload='damaged'")
    await rig.close()
    await rig.open()
    try:
        assert not await rig.b.delivery.admit(rig.b, rig.item(Case(1002, "", "", "", False, "a", "blue")))
        assert await rig.b.delivery.admit(rig.b, rig.item(Case(1003, "", "", "", False, "b", "blue")))
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_fault_manifest_and_each_branch() -> None:
    plan = cases()
    assert len(plan) == len({c.n for c in plan}) == 1000
    assert sum(c.category == "media" for c in plan) == 140
    assert {c.original for c in plan if c.original} == set(range(1, 51))
    assert [sum(c.category == "unknown" and c.group == g for c in plan) for g in (True, False)] == [50, 50]
    subset = {c.fault: c for c in plan}
    report = await run([plan[49], *subset.values()])
    assert report["passed"], [r for r in report["rows"] if not r["passed"]]


@pytest.mark.asyncio
async def test_bounded_reader_and_counts_at_scale(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    await rig.open()
    sid = "qq_grp_room"
    try:
        await rig.b._ensure_session_exists(sid, rig.char)
        conn = rig.store._require_conn()
        start = 0
        for stop in (30, 300, 3000, 10000):
            await conn.executemany(
                "INSERT INTO messages(session_id,turn_index,role,speaker_id,content,created_at) VALUES (?,?,?,?,?,?)",
                ((sid, i, role, ("a" if i % 3 else "b"), f"嗨，{i}", FIXED.isoformat())
                 for i in range(start + 1, stop + 1) for role in ("user", "assistant")))
            await conn.commit()
            start = stop
            history = await rig.store.get_messages(sid)
            tail = await rig.store.get_recent_messages(sid, limit=24)
            assert len(tail) == 24 and tail == history[-24:]
            assert select_opener_cues(tail, canon_lines=[], catchphrases=[]) == select_opener_cues(
                history, canon_lines=[], catchphrases=[])
            for actor in ("a", "b", "c"):
                assert await rig.store.speaker_turn_count(sid, actor) == sum(
                    m.role == "user" and m.speaker_id == actor for m in history)
        async with rig.store.batch_write(sid):
            await conn.execute("DELETE FROM messages WHERE turn_index > 300")
        assert await rig.store.speaker_turn_count(sid, "b") == 100
    finally:
        await rig.close()
    store = SQLiteSessionStore(rig.path)
    await store.initialize()
    try:
        assert await store.speaker_turn_count(sid, "a") == 200
        await store.delete_session(sid)
        assert await store.speaker_turn_count(sid, "b") == 0
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_duplicate_receipt_and_settlement_failure_are_not_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.engine.shared.errors import SessionConflictError

    rig = Rig(tmp_path)
    await rig.open()
    try:
        item = rig.item(CRASH)
        sid = item.session_id
        state = await rig.b._ensure_session_exists(sid, rig.char)
        assert await rig.b.delivery.admit(rig.b, item)
        monkeypatch.setattr(rig.sender, "send_reply", AsyncMock(return_value="repeated"))
        delivery = TextDelivery(rig.b, item, rig.char, asyncio.Event())
        trace = TurnTrace(
            session_id=sid, trace_id="tr_dup", character_id=rig.char, user_input=item.clean_text,
            state_snapshot=state.model_dump(mode="json"), turn_index=1, timestamp=FIXED,
            final_output=FIRST + LAST, output_bubbles=[OutputBubble(text=FIRST), OutputBubble(text=LAST)],
        )
        sync = dict(turn_count=1, expression="happy", last_interaction_at=FIXED.isoformat())
        turn = PendingTurn(trace, sync, item.clean_text, True, False)
        assert await delivery.deliver(turn)
        assert trace.final_output == FIRST and not trace.delivery_complete
        await rig.store.commit_turn(trace, "[expr:happy]" + trace.final_output, sync)
        delivery.committed()
        monkeypatch.setattr(rig.store, "finish_delivery", AsyncMock(side_effect=RuntimeError("fault")))
        rig.engine.resume_post_turn(turn, delivery)
        await rig.engine.drain_session_jobs(sid)
        assert not rig.b.delivery.active
        with pytest.raises(SessionConflictError):
            await rig.b.delivery.recover(rig.b, sid)
        assert sid in rig.b.delivery.paused
        assert rig.b.delivery.summary() == {"pending": 1, "processing": 0, "paused": 1}
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_simulated_commands_cannot_change_durable_sessions(tmp_path: Path) -> None:
    from backend.adapters.qq_bot.console import create_qq_console_app
    from backend.engine.shared.errors import SessionConflictError
    from fastapi.testclient import TestClient

    rig = Rig(tmp_path)
    await rig.open()
    try:
        item = rig.item(CRASH)
        item.msg.simulated = True
        item.msg.content = "/reset"
        with pytest.raises(SessionConflictError):
            await rig.b.handle_incoming(item.msg)
        app = create_qq_console_app(bridge=rig.b, telemetry=rig.b.telemetry, mode_label="live")
        with TestClient(
            app,
            base_url="http://127.0.0.1:8088",
            client=("127.0.0.1", 50000),
            headers={"X-QQ-Console": "console"},
        ) as client:
            response = client.post("/api/qq/simulate", json={"channel_type": "c2c", "actor_openid": "a",
                                                             "content": "/reset"})
            assert response.status_code == 200
            body = response.json()
            assert body["isolated"] is True and body["accepted"] == 1
        # Verify shutdown closed the isolated sim bridge cleanly.
        assert rig.b.ops._sim_bridge is None
        # Exercise a simulated chat turn in the current loop and inspect its telemetry and trace.
        from backend.adapters.qq_bot.session_router import QQIncomingMessage
        from backend.cli import MockLLMClient

        rig.engine._llm = MockLLMClient()  # type: ignore[assignment]
        await rig.b.ops.simulate_incoming(
            QQIncomingMessage(
                channel_type="c2c", msg_id="sim_live_1", content="早安呀",
                user_openid="a", simulated=True,
            )
        )
        assert rig.b.ops._sim_bridge is not None
        await rig.b.ops._sim_bridge.drain_all()
        assert not await rig.store.list_sessions()
        assert not rig.api.calls
        assert rig.b.telemetry.get_stats().total_calls == 0
        snap = rig.b.telemetry.get_snapshot()
        sim_replies = [r for r in snap["records"] if r["simulated"] and r["kind"] == "reply"]
        assert sim_replies and sim_replies[0]["body_hidden"] is False
        assert sim_replies[0]["reply_preview"]
        detail = await rig.b.ops.trace_detail(trace_id=sim_replies[0]["trace_id"])
        assert detail["trace"]["trace_id"] == sim_replies[0]["trace_id"]
    finally:
        await rig.b.ops.close_sandbox()
        await rig.close()
