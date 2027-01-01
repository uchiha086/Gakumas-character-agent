"""Repeat settings stay independent of scene probabilities and sticker approval."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.qq_bot.config import load_qq_bot_config
from backend.adapters.qq_bot.console import create_qq_console_app
from backend.adapters.qq_bot.console_ui_html import CONSOLE_HTML
from backend.tests.test_qq_sticker_bridge import chat  # noqa: F401
from fastapi.testclient import TestClient


def test_old_or_invalid_repeat_settings_fall_back_to_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "settings.json"
    monkeypatch.setenv("QQ_RUNTIME_SETTINGS_FILE", str(path))
    for extra in ({}, {
        "group_repeat_enabled": 1,
        "collect_repeated_stickers": "false",
        "group_repeat_probability": True,
    }, {"group_repeat_probability": 1.2}):
        path.write_text(json.dumps({"reply_enabled": False, **extra}), encoding="utf-8")
        cfg = load_qq_bot_config()
        assert not cfg.reply_enabled
        assert not cfg.group_repeat_enabled
        assert not cfg.collect_repeated_stickers
        assert cfg.group_repeat_probability is None


def test_repeat_controls_roundtrip(
    chat: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    bridge, _, _ = chat
    path = tmp_path / "settings.json"
    monkeypatch.setenv("QQ_RUNTIME_SETTINGS_FILE", str(path))
    bridge.config.runtime_settings_file = str(path)
    opt = bridge.assets.get_config().pipeline.understanding
    opt.group_repeat_probability = 0.417
    initial = opt.probabilities.copy()
    app = create_qq_console_app(bridge=bridge, telemetry=bridge.telemetry)
    with TestClient(
        app,
        base_url="http://127.0.0.1:8088",
        client=("127.0.0.1", 50000),
        headers={"X-QQ-Console": "console"},
    ) as client:
        url = "/api/qq/settings"
        original = client.get(url).json()
        assert original["group_repeat_probability"] == 0.417
        assert not original["group_repeat_enabled"] and not original["collect_repeated_stickers"]
        collect = client.patch(url, json={"collect_repeated_stickers": True}).json()
        assert collect["collect_repeated_stickers"] and not collect["group_repeat_enabled"]
        assert load_qq_bot_config().group_repeat_probability is None
        for invalid in (-1, 1.01, True, "0.7"):
            result = client.patch(url, json={
                "group_repeat_probability": invalid, "group_repeat_enabled": True,
            })
            assert result.status_code == 422
            assert client.get(url).json() == collect
        for rate in (0, 1, 0.125):
            result = client.patch(url, json={"group_repeat_probability": rate})
            assert result.status_code == 200
            assert result.json()["group_repeat_probability"] == rate
            assert load_qq_bot_config().group_repeat_probability == rate
        client.patch(url, json={"group_repeat_enabled": True, "collect_repeated_stickers": False})
        saved = load_qq_bot_config()
        assert saved.group_repeat_enabled and not saved.collect_repeated_stickers
        assert saved.group_repeat_probability == 0.125
        assert opt.probabilities == initial


def test_repeat_controls_keep_unsaved_percentage_independent(tmp_path: Path) -> None:
    for field in ("btnGroupRepeat", "btnCollectRepeatedStickers", "groupRepeatRate", "saveGroupRepeat"):
        assert CONSOLE_HTML.count(f'id="{field}"') == 1
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to exercise repeat controls")
    script = CONSOLE_HTML[CONSOLE_HTML.index("let runtimeSettings"):CONSOLE_HTML.index("/*__DEBUG_JS__")]
    probe = tmp_path / "repeat.mjs"
    probe.write_text(script + """
import assert from 'node:assert/strict';
const fields = {};
const byId = id => fields[id] ??= {
  value:'', defaultValue:'', disabled:true,
  setAttribute(k, v) { this[k] = v; },
  get valueAsNumber() { return Number(this.value); }
};
const toast = () => {};
const saved = {reply_enabled:true, random_reply_enabled:true, group_repeat_enabled:false,
  group_repeat_probability:0.3, collect_repeated_stickers:false};
const writes = [];
let reject = false;
const fetch = async (url, options) => {
  assert.equal(url, '/api/qq/settings');
  assert.equal(options.method, 'PATCH');
  const patch = JSON.parse(options.body);
  writes.push(patch);
  if (!reject) Object.assign(saved, patch);
  return {ok:!reject, json:async()=>({...saved})};
};
renderRuntimeSettings({...saved});
const input = byId('groupRepeatRate'), button = byId('saveGroupRepeat');
assert.equal(input.value, '30');
assert.equal(button.disabled, true);
input.value = '12.5';
updateRepeatRate();
await toggleRuntimeSetting('collect_repeated_stickers');
assert.deepEqual(writes.pop(), {collect_repeated_stickers:true});
assert.equal(byId('btnCollectRepeatedStickers')['aria-checked'], 'true');
assert.equal(byId('btnGroupRepeat')['aria-checked'], 'false');
assert.equal(input.value, '12.5');
reject = true;
await saveRepeatRate();
assert.equal(button.disabled, false);
assert.equal(input.value, '12.5');
reject = false;
for (const rate of ['12.5','0','100']) {
  input.value = rate;
  updateRepeatRate();
  await saveRepeatRate();
  assert.deepEqual(writes.pop(), {group_repeat_probability:Number(rate)/100});
  assert.equal(button.disabled, true);
  assert.equal(input.value, rate);
}
await toggleRuntimeSetting('group_repeat_enabled');
assert.deepEqual(writes.pop(), {group_repeat_enabled:true});
assert.equal(byId('btnGroupRepeat')['aria-checked'], 'true');
""", encoding="utf-8")
    subprocess.run([node, str(probe)], check=True, timeout=15)
