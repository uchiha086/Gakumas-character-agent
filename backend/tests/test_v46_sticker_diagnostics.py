"""Bounded local history and accurate sticker workshop counters, no QQ or LLM."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.qq_bot import sticker_diagnostics
from backend.adapters.qq_bot.sticker_console import register_sticker_routes
from backend.adapters.qq_bot.sticker_diagnostics import StickerDiagnostics
from backend.tests.test_qq_sticker_bridge import chat  # noqa: F401
from fastapi import FastAPI
from fastapi.testclient import TestClient


def event(stamp: int, **extra: Any) -> dict[str, Any]:
    return {"time": stamp, "channel": "group", "mode": "prepend", "reason": "sent", **extra}


@pytest.mark.asyncio
async def test_bounded_restart_keeps_only_decision_metadata(tmp_path: Path) -> None:
    db = tmp_path / "agent.db"
    history = StickerDiagnostics(db)
    for stamp in range(1, 205):
        history.note(event(stamp, id="hidden", room="hidden", chat="hidden", tag="大笑"))
    await history.flush()
    archive = tmp_path / "agent.db.stickers.json"
    assert "hidden" not in archive.read_text(encoding="utf8")
    assert not db.exists()
    restored = StickerDiagnostics(db)
    restored.note(event(205, mode="solo", reason="sampled_out", strong=False, probability=0.3))
    result = await restored.snapshot()
    assert result["persistent"] and not result["problem"]
    assert [row["time"] for row in result["events"]] == list(range(205, 5, -1))
    assert result["stats"] == {"prepend.sent": 199, "solo.sampled_out": 1}
    assert result["events"][0]["probability"] == 0.3
    assert result["events"][-1]["tag"] == "大笑"


@pytest.mark.asyncio
async def test_malformed_history_or_unknown_fields_never_leak(tmp_path: Path) -> None:
    db = tmp_path / "agent.db"
    archive = tmp_path / "agent.db.stickers.json"
    archive.write_text(
        json.dumps([
            event(1, reason="unexpected-secret"),
            event(2, mode=["secret"]),
            event(3, tag="secret", selector="secret", selection_reason="secret", message="secret"),
        ]), encoding="utf8",
    )
    history = StickerDiagnostics(db)
    history.note(event(4, reason="secret"))
    assert (await history.snapshot())["events"] == [event(3)]
    archive.write_text("{", encoding="utf8")
    history = StickerDiagnostics(db)
    history.note(event(5))
    result = await history.snapshot()
    assert result["problem"] and not result["persistent"]
    assert result["events"] == [event(5)] and archive.read_text(encoding="utf8") == "{"


@pytest.mark.asyncio
async def test_busy_writer_never_blocks_decision_or_loses_next_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = threading.Event(), threading.Event()
    original = sticker_diagnostics._atomic_write

    def hold(path: Path, data: bytes) -> None:
        entered.set()
        assert release.wait(timeout=5)
        original(path, data)

    monkeypatch.setattr(sticker_diagnostics, "_atomic_write", hold)
    db = tmp_path / "temp.db"
    history = StickerDiagnostics(db)
    history.note(event(1))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        history.note(event(2))
    finally:
        release.set()
    await history.flush()
    assert (await StickerDiagnostics(db).snapshot())["events"] == [event(2), event(1)]


def test_memory_bridge_snapshot_preserves_current_stats_and_sanitizes_history(
    chat: Any,  # noqa: F811
) -> None:
    bridge, _, _ = chat
    bridge.stickers.note("prepend", "room", "sent", "大笑", "test-photo")
    app = FastAPI()
    register_sticker_routes(app, bridge)
    with TestClient(app, base_url="http://127.0.0.1:8088", client=("127.0.0.1", 51234)) as client:
        data = client.get("/api/qq/stickers").json()
    assert data["events"][0]["id"] == "test-photo"
    assert data["stats"] == {"prepend.sent": 1}
    archive = data["diagnostics"]
    assert not archive["persistent"] and not archive["problem"]
    assert archive["stats"] == data["stats"]
    assert set(archive["events"][0]) == {"time", "channel", "mode", "reason", "tag"}


def test_group_decisions_do_not_count_explicit_or_private_images(tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to exercise the workshop event log")
    source = Path(__file__).parents[1] / "adapters" / "qq_bot" / "sticker_ui.js"
    probe = tmp_path / "decisions.mjs"
    probe.write_text(
        source.read_text(encoding="utf8")
        + """
import assert from 'node:assert/strict';
const e = (mode, reason = 'sent', channel = 'group') => ({mode, reason, channel, time: 1});
const log = groupSummary([
  e('append'), e('prepend'), e('solo'), e('append', 'search_guard'), e('solo', 'unsafe_context'),
  e('request'), e('repeat'), e('native'), e('append', 'sent', 'c2c'),
]);
assert.match(log, /5 次判断，发出 3 张/);
assert.match(log, /先图后文.*先文后图.*独立表情/s);
assert.match(log, /搜索或查证限制 1 次/);
assert.match(log, /当前语境不宜配图 1 次/);
assert.equal(groupSummary([e('request')]), '');
for (const reason of ['quote_guard', 'unverified_image', 'text_incomplete', 'other_target', 'no_cue']) {
  const html = eventRow(e('prepend', reason), {});
  assert.ok(!html.includes(reason) && !html.includes('undefined'));
}
""", encoding="utf8",
    )
    subprocess.run([node, str(probe)], check=True)
