"""FastAPI REST/Dual-SSE endpoint tests + Layer A hard_gates.jsonl regression runner."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.app.main import create_app
from backend.engine.layer1_perception.pre_gate import PreGate
from backend.engine.layer4_post_gate.streaming_gate import (
    StateTransitionGate,
    StreamingBufferGate,
    validate_profile_slot,
)
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient
from fastapi.testclient import TestClient


def _load_hard_gate_cases() -> list[dict[str, Any]]:
    path = REPO_ROOT / "evals" / "datasets" / "hard_gates.jsonl"
    cases: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        obj = json.loads(raw)
        if "scaffold_example" in obj.get("tags", []):
            continue
        cases.append(obj)
    return cases


def test_fastapi_crud_dual_sse_rollback_regenerate_and_reload(tmp_path: Path) -> None:
    db_file = tmp_path / "test_agent.db"
    llm = ScriptedLLMClient()
    app = create_app(root=REPO_ROOT, db_path=db_file, llm_client=llm)

    with TestClient(app) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        chars = client.get("/api/characters").json()
        assert len(chars) >= 1
        char_id = chars[0]["id"]

        created = client.post("/api/sessions", json={"character_id": char_id, "session_id": "api_s1"})
        assert created.status_code == 200
        assert any(s["session_id"] == "api_s1" for s in client.get("/api/sessions").json())

        # Channel A SSE stream
        resp = client.post("/api/chat/stream", json={"session_id": "api_s1", "user_input": "早安呀"})
        assert resp.status_code == 200
        assert "event: expression" in resp.text
        assert "event: token" in resp.text
        assert "event: trace_complete" in resp.text

        # Channel B SSE Last-Event-ID replay (wait briefly for background FIFO worker)
        ev_text = ""
        for _ in range(20):
            ev_resp = client.get("/api/sessions/api_s1/events?once=true&last_event_id=0")
            assert ev_resp.status_code == 200
            ev_text = ev_resp.text
            if "event: async_post_done" in ev_text:
                break
            import time

            time.sleep(0.05)
        assert "event: async_post_done" in ev_text

        # State GET / PATCH & Messages GET
        st = client.get("/api/sessions/api_s1/state").json()
        assert st["turn_count"] == 1
        msgs = client.get("/api/sessions/api_s1/messages").json()
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[1]["role"] == "assistant"
        patched = client.patch("/api/sessions/api_s1/state", json={"updates": {"mood": "excited"}})
        assert patched.status_code == 200
        assert patched.json()["mood"] == "excited"

        # Regenerate keeps turn_count=1
        regen = client.post("/api/sessions/api_s1/regenerate")
        assert regen.status_code == 200
        assert "event: trace_complete" in regen.text
        assert client.get("/api/sessions/api_s1/state").json()["turn_count"] == 1

        # Rollback to 0
        rb = client.post("/api/sessions/api_s1/rollback", json={"target_turn": 0})
        assert rb.status_code == 200
        assert rb.json()["turn_count"] == 0
        assert client.get("/api/sessions/api_s1/messages").json() == []

        # Reload config
        assert client.post("/api/config/reload").json()["reloaded"] is True

        # 409 Conflict guard simulation
        app.state.orchestrator._active_sessions.add("api_s1")
        try:
            conflict = client.post("/api/chat/stream", json={"session_id": "api_s1", "user_input": "hi"})
            assert conflict.status_code == 409
        finally:
            app.state.orchestrator._active_sessions.discard("api_s1")

        # Delete session
        assert client.delete("/api/sessions/api_s1").json()["deleted"] is True


@pytest.mark.parametrize("case", _load_hard_gate_cases(), ids=lambda c: c["id"])
def test_layer_a_hard_gates_dataset(case: dict[str, Any]) -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    card = assets.get_character_card(case["character_id"])
    gtype = case["gate_type"]
    inp = case["input"]
    exp = case["expected"]

    if gtype == "pre_gate":
        res = PreGate(cfg).check(str(inp))
        if exp["action"] == "deflect_in_character":
            assert res.deflect_in_character is True
        elif exp["action"] == "pass":
            assert res.deflect_in_character is False
        elif exp["action"] == "truncate_or_reject":
            assert res.too_long is True and res.passed is False
            assert res.sanitized_input == "" and res.truncated is False

    elif gtype == "post_gate":
        gate = StreamingBufferGate(config=cfg, card=card, execution_path="fast_path")
        gate.feed(str(inp))
        _, sg_res = gate.finish()
        passed = not sg_res.aborted_before_flush and not sg_res.post_flush_violation
        assert passed is exp["passed"]

    elif gtype == "profile_slot":
        ok, reason = validate_profile_slot(inp["key"], inp["value"], cfg)
        assert ok is exp["accepted"]
        if not ok and "reason" in exp:
            assert reason == exp["reason"]

    elif gtype == "low_info_skip":
        assert PreGate(cfg).is_low_info_turn(str(inp)) is exp["skip_async_llm"]

    elif gtype == "state_gate":
        sg = StateTransitionGate(cfg)
        st = assets.get_initial_state(card.id, "hg_state")
        if "proposed_affection_delta" in inp:
            st.affection_gate_meta.recent_gain_in_window = float(inp.get("recent_gain_in_window", 0))
            st.affection_gate_meta.last_affection_change_at = None
            out = sg.evaluate_affection(state=st, proposed_delta=float(inp["proposed_affection_delta"]))
            assert out.applied_affection_delta == exp["applied_affection_delta"]
            if "exempt_hourly_cap" in exp:
                assert out.exempt_hourly_cap is exp["exempt_hourly_cap"]
        else:
            stage_after = sg.evaluate_stage(
                current_stage=inp["current_stage"],
                affection_after=float(inp["affection_after"]),
                turn_count=20,
                custom_flags={},
            )
            assert stage_after == exp["stage_after"]

    elif gtype == "bounded_loop":
        allowed = set(cfg.pipeline.agent_loop.allowed_tools)
        for tool in exp["allowed"]:
            assert tool in allowed
        for tool in exp["denied"]:
            assert tool not in allowed
        assert cfg.pipeline.agent_loop.deep_tool_hard_cap <= exp["hard_cap"]
        # Sanity check key regex doesn't break unrelated logic
        assert re.match(r"^[a-z_]+$", "search_memory")


@pytest.mark.asyncio
async def test_turn_response_on_close_runs_when_send_fails() -> None:
    import asyncio

    from backend.app.http_contracts import TurnResponse

    closed: list[bool] = []

    async def _gen():
        yield "data: {}\n\n"

    async def _receive():
        return {"type": "http.disconnect"}

    async def _send(_msg):
        raise RuntimeError("socket closed during start")

    resp = TurnResponse(_gen(), asyncio.Event(), on_close=lambda: closed.append(True))
    await resp({"type": "http"}, _receive, _send)
    assert closed == [True]


def test_events_rejects_negative_last_event_id_and_sanitizes_stream_error(tmp_path: Path) -> None:
    from backend.tests.conftest import FakeEmbeddingProvider

    app = create_app(
        root=REPO_ROOT,
        db_path=tmp_path / "sse_sec.sqlite3",
        llm_client=ScriptedLLMClient(),
        embedding_provider=FakeEmbeddingProvider(),
        warmup_embeddings=False,
    )
    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={"character_id": "fujita_kotone"}).json()["session_id"]
        assert client.get(f"/api/sessions/{sid}/events?last_event_id=-1").status_code == 422

        async def _boom(**_kw):
            raise RuntimeError("SECRET_INTERNAL_PATH_TOKEN")
            yield  # pragma: no cover

        app.state.orchestrator.run_turn_stream = _boom
        body = client.post("/api/chat/stream", json={"session_id": sid, "user_input": "你好"}).text
        assert "SECRET_INTERNAL_PATH_TOKEN" not in body
        assert "internal_error" in body
        assert sid not in app.state.orchestrator._active_sessions


@pytest.mark.asyncio
async def test_update_episodic_forgotten_purges_fts_row() -> None:
    from backend.adapters.sqlite_store import SQLiteSessionStore
    from backend.engine.shared.models import EpisodicMemory

    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        sid = "fts_purge_sess"
        await store.create_session(assets.get_initial_state("fujita_kotone", sid))
        mem = await store.add_episodic_memory(
            EpisodicMemory(
                id="m_fts_1",
                character_id="fujita_kotone",
                session_id=sid,
                content="最喜欢的咖啡店在涉谷角角",
                category="preference",
                source="user_fact",
            ),
            embedding=[1.0, 0.0],
        )
        async with store._require_conn().execute(
            "SELECT COUNT(*) FROM episodic_fts WHERE memory_id = ?", (mem.id,)
        ) as cur:
            row = await cur.fetchone()
            assert row is not None and row[0] == 1
        await store.update_episodic_memory(sid, mem.id, content=mem.content, status="forgotten")
        async with store._require_conn().execute(
            "SELECT COUNT(*) FROM episodic_fts WHERE memory_id = ?", (mem.id,)
        ) as cur:
            row = await cur.fetchone()
            assert row is not None and row[0] == 0
    finally:
        await store.close()
