"""Offline tests of local policy switching, startup and diagnostic privacy."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.console_ops_sandbox import _ConsoleOpsSandboxMixin
from backend.adapters.qq_bot.console_reliability import restore_reliability
from backend.adapters.qq_bot.opencode_mode import standalone_go_client
from backend.adapters.qq_bot.reliability_diagnostics import feed_reliability, public_reliability
from backend.adapters.qq_bot.telemetry import (
    QQInvocationRecord,
    QQTelemetryHub,
    public_reader_trace,
)
from backend.tests.conftest import REPO_ROOT
from backend.tests.test_v45_strategy_hot import API, DS_KEY, GO_KEY, choose, console
from backend.tests.test_v45_strategy_hot import profile as profile

BASE = "http://127.0.0.1:8088"
URL = BASE + API + "/reliability"
HEADERS = {"X-QQ-Console": "reliability", "Origin": BASE}


async def change(http: httpx.AsyncClient, mode: str) -> httpx.Response:
    return await http.post(URL, headers=HEADERS, json={"mode": mode})


@pytest.mark.asyncio
async def test_live_switch_survives_reload_restart_and_rollback_without_touching_model_keys(profile: Path) -> None:
    file = profile.with_name("qq_web_reliability.json")
    async with console(profile) as (bridge, http, router):
        state = await choose(http, "fusion")
        assert state["reliability_mode"] == "balanced" and state["reliability_switchable"]
        saved = profile.read_bytes()
        routes = dict(router._routes)
        sim = await bridge.ops._ensure_sim_bridge()
        _, sandbox = await bridge.ops._ensure_sandbox()
        web = bridge.orchestrator._web_search
        for mode in ("observe", "enforce", "guide", "off", "balanced"):
            response = await change(http, mode)
            assert response.status_code == 200
            assert response.json() == {**state, "reliability_mode": mode}
            assert GO_KEY not in response.text and DS_KEY not in response.text
            assert profile.read_bytes() == saved
            assert json.loads(file.read_bytes()) == {"mode": mode}
            assert sim.assets.get_config().pipeline.web_search.reliability_mode == mode
            assert sandbox._assets.get_config().pipeline.web_search.reliability_mode == mode
            assert sandbox._web_search is None
            assert sim.orchestrator._web_search is web is bridge.orchestrator._web_search
            assert router._routes == routes
        bridge.orchestrator.reload_config()
        assert bridge.assets.get_config().pipeline.web_search.reliability_mode == "balanced"
        assert (await choose(http, "free"))["reliability_mode"] == "balanced"
        assert (await http.post(API + "/mode", json={"opencode_only": False})).json()["reliability_mode"] == "balanced"
    async with console(profile) as (bridge, http, _):
        assert (await http.get(API + "/config")).json()["reliability_mode"] == "balanced"
        _, sandbox = await bridge.ops._ensure_sandbox()
        assert sandbox._assets.get_config().pipeline.web_search.reliability_mode == "balanced"
        assert (await http.post(API + "/reset")).json()["reliability_mode"] == "balanced"
        assert (await change(http, "off")).status_code == 200
    # The CLI/HTTP projection works even in mixed mode without creating any new client.
    pipe = FileSystemAssetProvider(REPO_ROOT).get_config().pipeline
    assert standalone_go_client(profile.parent, pipe) is None
    assert pipe.web_search.reliability_mode == "off" and pipe.web_search._strategy == "free"


@pytest.mark.asyncio
async def test_refuse_cross_origin_extra_fields_busy_and_rollback_failed_write(profile: Path) -> None:
    file = profile.with_name("qq_web_reliability.json")
    async with console(profile) as (bridge, http, _):
        orig = profile.read_bytes()
        assert (await change(http, "observe")).status_code == 200
        prev = file.read_bytes()
        for headers in ({}, {**HEADERS, "Origin": "http://unrelated.invalid"},
                        {**HEADERS, "Host": "external.invalid"}, {**HEADERS, "sec-fetch-site": "cross-site"}):
            assert (await http.post(URL, headers=headers, json={"mode": "off"})).status_code == 403
        for payload in ({}, {"mode": True}, {"mode": "AUTO"}, {"mode": "guide", "strategy": "deep"}):
            assert (await http.post(URL, headers=HEADERS, json=payload)).status_code == 422
        sim = await bridge.ops._ensure_sim_bridge()
        _, sandbox = await bridge.ops._ensure_sandbox()
        for engine in (bridge.orchestrator, sim.orchestrator, sandbox):
            engine.acquire_session("synthetic")
            try:
                assert (await change(http, "enforce")).status_code == 400
            finally:
                engine.release_session("synthetic")
        with patch("backend.adapters.qq_bot.console_reliability._atomic_write_json", side_effect=OSError("secret")):
            failed = await change(http, "guide")
            assert failed.status_code == 400 and "secret" not in failed.text
        assert file.read_bytes() == prev and profile.read_bytes() == orig
        assert (await http.get(API + "/config")).json()["reliability_mode"] == "observe"
        assert bridge.assets.get_config().pipeline.web_search.reliability_mode == "observe"
        assert sandbox._assets.get_config().pipeline.web_search.reliability_mode == "observe"


def test_bad_policy_is_ignored_and_mock_root_is_separate(tmp_path: Path) -> None:
    pipe = FileSystemAssetProvider(REPO_ROOT, pipeline_overrides={"web_search": {"reliability_mode": "off"}})
    file = tmp_path / "qq_web_reliability.json"
    for bad in (b"{", b"[]" * 600, b'{"mode":"enforce","api_key":"bogus"}', b'{"mode":"n/a"}'):
        file.write_bytes(bad)
        restore_reliability(pipe.get_config().pipeline.web_search, tmp_path)
        assert pipe.get_config().pipeline.web_search.reliability_mode == "off"
        assert file.read_bytes() == bad
    file.write_text('{"mode":"enforce"}', encoding="utf8")
    restore_reliability(pipe.get_config().pipeline.web_search, tmp_path / "mock")
    assert pipe.reload().pipeline.web_search.reliability_mode == "off"
    restore_reliability(pipe.get_config().pipeline.web_search, tmp_path)
    assert pipe.reload().pipeline.web_search.reliability_mode == "enforce"


@pytest.mark.parametrize("summary", [False, True])
def test_balanced_diagnostics_keep_known_issue_codes_only(summary: bool) -> None:
    raw = {
        "mode": "balanced", "coverage": "partial", "action": "repair",
        "issue_codes": ["invalid_url", "uncertain_claim", "unrelated"],
    }
    clean = public_reliability(raw, summary=summary)
    assert clean["mode"] == "balanced" and clean["action"] == "repair"
    assert clean["issue_codes"] == ["invalid_url", "uncertain_claim"]


def test_diagnostics_never_repeat_raw_content_or_private_identifiers() -> None:
    raw = {
        "mode": "guide", "action": "observe", "coverage": "partial", "review_ms": 2.5, "text": "secret",
        "fields": [
            {"name": "date", "status": "supported", "source_ids": [1, False, "secret"], "scope": "PC版/日服"},
            {"name": "price", "status": "missing", "scope": "secret", "values": ["secret"]},
            {"name": "secret", "status": "unknown"}, None,
        ],
        "sources": [
            {"id": 1, "domain": "host.example", "kind": "inline", "delivered": True, "snippet": "secret"},
            {"id": 2, "domain": "https://secret.com/?key=secret", "kind": "secret", "delivered": 1},
            {"id": 3, "domain": "123456789.example", "kind": "snippet"},
        ],
        "issue_codes": ["unsupported_price", "secret", "unsupported_price", None, {}],
    }
    research = {"reliability": raw, "quality": "off_topic", "query": "provided-elsewhere"}
    trace: Any = SimpleNamespace(rag_retrieval=SimpleNamespace(retrieval_status={"research": research}))
    invocation = QQInvocationRecord(
        event_id=1, channel_type="group", session_id="synthetic", msg_id="synthetic",
        reliability=feed_reliability(trace), user_input="secret", reply_preview="secret",
    )
    telemetry = QQTelemetryHub()
    telemetry.record(invocation)
    view = telemetry.get_snapshot()["records"][0]
    assert view["body_hidden"] and "secret" not in json.dumps(view)
    assert view["reliability"] == {
        "mode": "guide", "action": "observe", "coverage": "partial", "review_ms": 2.5,
        "issue_codes": ["unsupported_price"], "quality": "off_topic",
    }
    trace_json = {"rag_retrieval": {"retrieval_status": {"research": research}}}
    clean = public_reader_trace(trace_json)["rag_retrieval"]["retrieval_status"]["research"]["reliability"]
    assert "secret" not in json.dumps(clean) and "123456789" not in json.dumps(clean)
    assert clean["fields"][0]["scope"] == "PC版/日服" and clean["fields"][0]["source_ids"] == [1]
    assert clean["sources"][0] == {"id": 1, "domain": "host.example", "kind": "inline", "delivered": True}
    assert not clean["sources"][1]["delivered"] and raw["text"] == "secret"
    assert public_reliability(None) == {}
    assert public_reliability({"action": "pass", "mode": "off"})["action"] == "not_checked"


@pytest.mark.asyncio
async def test_same_session_does_not_substitute_latest_live_turn_for_simulated_trace() -> None:
    main = AsyncMock()
    sim = AsyncMock()
    main.get_trace_by_id.return_value = None
    wanted = SimpleNamespace(trace_id="example", session_id="same-session")
    sim.get_trace_by_id.return_value = wanted
    ops: Any = SimpleNamespace(bridge=SimpleNamespace(store=main), _sim_store=sim, _sandbox_store=None)
    result = await _ConsoleOpsSandboxMixin._find_trace_in_stores(ops, "example", "same-session", None)
    assert result == (sim, wanted)
    main.get_traces.assert_not_called()
    _, absent = await _ConsoleOpsSandboxMixin._find_trace_in_stores(ops, "example", "another-session", None)
    assert absent is None
