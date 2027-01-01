"""Exercise the mode API and console controls with no HTTP transport or model credentials."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any
from unittest.mock import Mock

import pytest
from backend.adapters.qq_bot import console_llm_routes
from backend.adapters.qq_bot.console_llm_ui import LLM_SETTINGS_HTML, LLM_SETTINGS_JS
from fastapi import FastAPI
from fastapi.testclient import TestClient

BASE = "/api/qq/ops/llm"


class _Service:
    available = True
    only = False

    def get_public_state(self) -> dict[str, Any]:
        return {
            "opencode_only": self.only,
            "opencode_available": self.available,
            "search_mode": "public" if self.only else "standard",
        }

    def set_opencode_only(self, enabled: bool) -> dict[str, Any]:
        if enabled and not self.available:
            raise ValueError("请先保存 OpenCode Go 配置。")
        self.only = enabled
        return self.get_public_state()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    app = FastAPI()
    monkeypatch.setattr(console_llm_routes, "LLMProviderService", lambda bridge: _Service())
    console_llm_routes.register_llm_routes(app, Mock())
    return TestClient(
        app,
        base_url="http://127.0.0.1:8088",
        client=("127.0.0.1", 50000),
        headers={"X-QQ-Console": "llm"},
    )


def test_mode_api_blocks_stale_mixed_console_and_can_restore(client: TestClient) -> None:
    assert client.get(BASE + "/config").json()["opencode_only"] is False
    response = client.post(BASE + "/mode", json={"opencode_only": True})
    assert response.json() == client.get(BASE + "/config").json()
    assert response.json()["search_mode"] == "public"
    for path in ("/config", "/providers", "/routing", "/test", "/models", "/reset"):
        denied = client.post(BASE + path, json={})
        assert denied.status_code == 409 and "混合模式" in denied.json()["detail"]
    assert client.delete(BASE + "/providers/deepseek").status_code == 409
    assert isinstance(client.app, FastAPI)
    client.app.state.llm_service.available = False
    assert client.post(BASE + "/mode", json={"opencode_only": False}).json()["search_mode"] == "standard"
    error = client.post(BASE + "/mode", json={"opencode_only": True})
    assert error.status_code == 400 and "请先保存" in error.json()["detail"]
    assert client.get(BASE + "/config").json()["opencode_only"] is False


@pytest.mark.parametrize(
    "payload",
    [{}, {"opencode_only": "true"}, {"opencode_only": 1}, {"opencode_only": True, "extra": 1}],
)
def test_mode_api_rejects_ambiguous_requests(client: TestClient, payload: dict[str, Any]) -> None:
    assert client.post(BASE + "/mode", json=payload).status_code == 422
    assert client.get(BASE + "/config").json()["opencode_only"] is False


def test_mode_ui_enable_lock_restore_and_errors() -> None:
    assert 'id="llmModeToggle"' in LLM_SETTINGS_HTML
    assert "主备模型共用同一网关" in LLM_SETTINGS_HTML
    assert LLM_SETTINGS_HTML.count("<fieldset ") == 3
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for console JavaScript tests")
    harness = r"""
import assert from 'node:assert/strict';
const nodes = new Map(), field = {}, editor = {style: {}}, requests = [];
const get = id => {
  if (!nodes.has(id)) nodes.set(id, {value:'', textContent:'', innerHTML:'', style:{}});
  return nodes.get(id);
};
const document = {
  getElementById:get, querySelectorAll:s => s.endsWith('fieldset') ? [field] : [editor],
};
const esc = s => s.replaceAll('<','&lt;'), toast = () => {};
let state = {
  opencode_only:false, opencode_available:false, supports_hot_reload:true,
  effective_models:{dialogue_generator:'Kimi', understanding:'<primary>'},
  fallback_model:'Backup', vision_model:'Vision', search_mode:'standard',
};
let fail = 0;
const fetch = async (url, opts) => {
  requests.push([url,opts]);
  if (fail === 500) throw new Error('offline');
  if (fail) return {ok:false, status:fail, json:async()=>({detail:'<配置无效>'})};
  if (url.endsWith('/mode')) {
    const only = JSON.parse(opts.body).opencode_only;
    state = {...state, opencode_only:only, search_mode:only?'public':'standard'};
  }
  return {ok:true, status:200, json:async()=>({...state})};
};
"""
    checks = r"""
const btn = get('llmModeToggle'), error = get('llmModeError');
await llmLoadConfig();
assert(btn.disabled && !field.disabled);
await llmSwitchMode();
assert.equal(requests.length, 1);
state.opencode_available = true;
await llmLoadConfig();
assert(!btn.disabled);
fail = 400;
await llmSwitchMode();
assert(!error.hidden && !btn.disabled && !field.disabled);
assert.equal(error.textContent, '<配置无效>');
fail = 0;
get('llmApiKey').value = 'fake';
get('llmOpenCodeInput').value = 'fake';
const pending = llmSwitchMode();
assert(btn.disabled && field.disabled);
await llmSwitchMode();
await pending;
assert.equal(requests.length, 4);
const [url, opts] = requests.at(-1);
assert.equal(url, '/api/qq/ops/llm/mode');
assert.equal(opts.method, 'POST');
assert.deepEqual(JSON.parse(opts.body), {opencode_only:true});
assert(error.hidden && field.disabled && editor.style.display === 'none');
assert.equal(get('llmApiKey').value + get('llmOpenCodeInput').value, '');
const summary = get('llmModeSummary').innerHTML;
for (const text of ['Kimi', '&lt;primary>', 'Backup', 'Vision', '免费公共搜索']) assert(summary.includes(text));
for (const fn of [llmTestConnection, llmFetchModels, llmSaveRouting, llmSaveProvider, llmResetConfig]) await fn();
assert.equal(requests.length, 4);
state.opencode_available = false;
state.supports_hot_reload = false;
await llmLoadConfig();
assert(get('llmModeResult').textContent.includes('重启'));
assert(!btn.disabled && btn.textContent.includes('混合模式'));
await llmSwitchMode();
assert.deepEqual(JSON.parse(requests.at(-1)[1].body), {opencode_only:false});
assert(!field.disabled && editor.style.display === '');
fail = 500;
await llmLoadConfig();
assert(btn.disabled && field.disabled && !get('llmModeRefresh').disabled && !error.hidden);
fail = 0;
await llmLoadConfig();
assert(!field.disabled && error.hidden);
state.opencode_available = true;
await llmLoadConfig();
fail = 409;
const stale = llmTestConnection();
assert(btn.disabled && field.disabled);
await llmSwitchMode();
await stale;
assert.equal(requests.at(-1)[0], '/api/qq/ops/llm/test');
assert(btn.disabled && field.disabled && !get('llmModeRefresh').disabled);
assert(get('llmModeResult').textContent.includes('重新读取'));
"""
    result = subprocess.run(
        [node, "--input-type=module", "-"],
        input=harness + LLM_SETTINGS_JS + checks,
        encoding="utf-8",
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
