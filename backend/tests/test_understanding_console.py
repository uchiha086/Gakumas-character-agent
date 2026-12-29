"""Content-free reader diagnostics across the QQ queue, SSE, snapshots and console."""
from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.qq_bot.console_page import console_page
from backend.adapters.qq_bot.console_ui_silence import SILENCE_DECISIONS_JS, SILENCE_LABELS_JS
from backend.adapters.qq_bot.group_social import Decision
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.qq_bot.telemetry import public_reader_trace, public_resilience
from backend.engine.shared.models import StreamEvent, TurnTrace
from backend.tests.test_qq_group_rhythm import (
    _FakeOrchestrator,
    _group_msg,
    _make_bridge,
    isolated_asset_root,  # noqa: F401
)

_READER = {
    "primary": "demo/main-model", "primary_status": "timeout", "primary_ms": 1300,
    "fallback": "demo/small-v2", "fallback_status": "ok", "fallback_ms": 312,
    "route": "fallback", "circuit": "open", "failures": 3, "retry_after_ms": 30000,
    "probe": False, "elapsed_ms": 1613,
}


class _ReaderStream(_FakeOrchestrator):
    silent = False

    async def run_turn_stream(self, **kwargs: Any) -> AsyncIterator[StreamEvent]:
        self.calls.append(kwargs)
        record = dict(_READER, detail="private exception", credential="private secret")
        if self.silent:
            yield StreamEvent(event="reply_skipped", data={
                "understanding": "timeout", "reason": "skipped:social",
                "silence_reason": "understanding_failed",
                "resilience": dict(record, fallback_status="invalid", route="degraded"),
            })
            return
        trace = TurnTrace(
            trace_id="this-test", session_id=kwargs["session_id"], character_id="test", turn_index=1,
            user_input=kwargs["user_input"], final_output="收到了。",
        )
        trace.rag_retrieval.retrieval_status["understanding"] = {
            "status": "ok", "query": "private query", "resilience": record,
        }
        yield StreamEvent(event="token", data={"delta": trace.final_output})
        yield StreamEvent(event="trace_complete", data=trace.model_dump(mode="json"))


@pytest.mark.asyncio
async def test_group_silence_and_success_and_dm_share_diagnostics(isolated_asset_root: Path):  # noqa: F811
    reader = _ReaderStream()
    bridge, sender, store = await _make_bridge(
        reader, isolated_asset_root, rhythm=False, random_enabled=True, random_probability=1.0,
    )
    queue = bridge.telemetry.subscribe()
    try:
        reader.silent = True
        await bridge.handle_incoming(_group_msg("silent", "突然想喝冰奶茶了", mentioned=False))
        await bridge.drain_all()
        assert not sender.sent
        silent = bridge.social.snapshot()[-1]
        assert silent["resilience"] == dict(_READER, route="degraded", fallback_status="invalid")
        assert silent["silence_reason"] == "understanding_failed"
        reader.silent = False
        await bridge.handle_incoming(_group_msg("reply", "你觉得呢？"))
        await bridge.drain_all()
        assert bridge.social.snapshot()[-1]["resilience"] == _READER
        await bridge.handle_incoming(QQIncomingMessage(
            channel_type="c2c", msg_id="dm", content="private message", user_openid="actor"))
        await bridge.drain_all()
        assert len(sender.sent) == 2
        records = {r["msg_id"]: r for r in bridge.telemetry.get_snapshot()["records"]}
        assert records["silent"]["resilience"] == silent["resilience"]
        assert records["reply"]["group_decision"]["resilience"] == _READER
        assert records["dm"]["resilience"] == _READER and not records["dm"]["group_decision"]
        assert all(r["body_hidden"] for r in records.values())
        events = {}
        while not queue.empty():
            item = queue.get_nowait()
            if item["type"] == "invocation":
                events[item["record"]["msg_id"]] = item["record"]
        assert events == records
        public = json.dumps([records, bridge.social.snapshot()], ensure_ascii=False)
        assert "private" not in public and "奶茶" not in public
    finally:
        bridge.telemetry.unsubscribe(queue)
        await bridge.shutdown()
        await store.close()


def test_reader_diagnostics_are_allowlisted_and_optional():
    bad = dict(_READER, primary="sk-test-secret", fallback="https://example.org/private",
               failures=-1, primary_ms="private", primary_status="private", query="private")
    clean = public_resilience(bad)
    assert not clean["primary"] and not clean["fallback"] and not clean["primary_status"]
    assert clean["primary_ms"] == clean["failures"] == 0
    assert not public_resilience(None)
    assert not public_resilience(dict(bad, route="private"))
    audit = Decision()
    audit.assessed({}, {"status": "ok"})
    assert "resilience" not in audit.public()
    trace = {"rag_retrieval": {"retrieval_status": {"understanding": {"resilience": bad}}},
             "group_willingness": {"resilience": bad}}
    filtered = public_reader_trace(trace)
    assert filtered["group_willingness"]["resilience"] == clean
    assert "private" not in json.dumps(filtered) and "secret" not in json.dumps(filtered)


def test_console_reader_outcomes_and_recovery():
    html = bytes(console_page("test").body).decode()
    assert "readerResilienceHtml(r.resilience" in html
    assert "readerResilienceHtml(u.resilience)" in html
    assert "readerResilienceText(d.resilience)" in html
    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable for console JS")
    script = SILENCE_LABELS_JS + "\n" + SILENCE_DECISIONS_JS + """
function esc(s) {return String(s).replaceAll('<', '&lt;')}
const d = """ + json.dumps(_READER) + """;
console.log(JSON.stringify([
  readerResilienceHtml(undefined), readerResilienceHtml({}), readerResilienceHtml(d),
  readerResilienceHtml({...d, route:'degraded', fallback_status:'invalid'}),
  readerResilienceHtml({...d, route:'primary', primary_status:'ok', fallback_status:'skipped',
                        circuit:'closed', failures:0, probe:true}),
  renderRecentDecisionsSection([{status:'skipped', resilience:{...d,primary:'<script>',primary_status:'open'}}])
]));
"""
    result = subprocess.run([node, "-"], input=script, capture_output=True, encoding="utf8", check=True)
    old, empty, fallback, degraded, probe, silence = json.loads(result.stdout)
    assert old == empty == ""
    for part in ("备用接管", "主 demo/main-model 超时 1300 ms", "备用 demo/small-v2 成功 312 ms",
                 "共 1613 ms", "熔断中", "30000 ms", "连续失败 3 次"):
        assert part in fallback
    assert "主备均失败" in degraded and "返回无效" in degraded
    assert "主模型已恢复" in probe and "备用" not in probe
    assert "熔断跳过" in silence and "<script>" not in silence
