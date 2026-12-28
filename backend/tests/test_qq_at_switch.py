"""Verify the positive QQ mention switch against the persisted opt-out setting."""

import re
import shutil
import subprocess

import pytest
from backend.adapters.qq_bot.console_ui_html import CONSOLE_HTML


def test_group_mention_switch_round_trip() -> None:
    assert "<b>回复时 @ 对方</b>" in CONSOLE_HTML
    button = re.search(
        r'<button[^>]*id="([^"]+)"[^>]*aria-label="回复时 @ 对方"[^>]*onclick="([^"]+)"',
        CONSOLE_HTML,
    )
    assert button and 'role="switch"' in button[0] and "disabled" in button[0]
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to exercise the QQ console switch")
    controls = CONSOLE_HTML[
        CONSOLE_HTML.index("let runtimeSettings =") : CONSOLE_HTML.index("function percentText(")
    ]
    script = f"""
{controls}
import assert from 'node:assert/strict';
const elements = {{}};
const byId = id => elements[id] ??= {{
  setAttribute(key, value) {{ this[key] = value; }}
}};
const btn = byId('{button[1]}');
const click = () => {button[2]};
const saved = {{avoid_group_at_reply: false, reply_enabled: true}};
const writes = [];
const toast = () => {{}};
const fetch = async (url, options) => {{
  assert.equal(url, '/api/qq/settings');
  assert.equal(options.method, 'PATCH');
  const patch = JSON.parse(options.body);
  writes.push(patch);
  Object.assign(saved, patch);
  return {{ok: true, json: async () => ({{...saved}})}};
}};
function check(on) {{
  assert.equal(btn.disabled, false);
  assert.equal(btn['aria-checked'], String(on));
  assert.equal(btn.title, on ? '已开启，点击立即关闭' : '已关闭，点击立即开启');
  assert.equal(byId('btnReplyEnabled')['aria-checked'], 'true');
}}
renderRuntimeSettings({{...saved}});
check(true);
for (const on of [false, true]) {{
  await click();
  assert.deepEqual(writes.pop(), {{avoid_group_at_reply: !on}});
  check(on);
  renderRuntimeSettings({{...saved}});
  check(on);
}}
"""
    result = subprocess.run(
        [node, "--input-type=module"],
        input=script,
        capture_output=True,
        encoding="utf-8",
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
