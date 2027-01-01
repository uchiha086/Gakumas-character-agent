"""Search strategy controls are separate from the model editor. No external requests."""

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


def test_search_strategy_post_is_separate_from_model_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    service = Mock()
    service.get_public_state.return_value = {"opencode_only": True}
    monkeypatch.setattr(console_llm_routes, "LLMProviderService", lambda bridge: service)
    app = FastAPI()
    console_llm_routes.register_llm_routes(app, Mock())
    with TestClient(
        app,
        base_url="http://127.0.0.1:8088",
        client=("127.0.0.1", 50000),
        headers={"X-QQ-Console": "llm"},
    ) as client:
        assert client.post(BASE + "/routing", json={}).status_code == 409
        for strategy in ("free", "fusion", "deep", "official", "auto"):
            service.set_search_strategy.return_value = {"search_strategy": strategy, "opencode_only": True}
            response = client.post(BASE + "/search-mode", json={"strategy": strategy})
            assert response.status_code == 200
            assert response.json() == service.set_search_strategy.return_value
            service.set_search_strategy.assert_called_once_with(strategy)
            service.set_search_strategy.reset_mock()
        invalid: list[Any] = [
            {}, {"strategy": "legacy"}, {"strategy": "disabled"}, {"strategy": "DEEP"},
            {"strategy": 1}, {"strategy": None}, {"strategy": "official", "api_key": "invalid"},
            {"strategy": "fusion", "opencode_only": False},
        ]
        for payload in invalid:
            assert client.post(BASE + "/search-mode", json=payload).status_code == 422
        service.set_search_strategy.assert_not_called()
        service.set_search_strategy.side_effect = ValueError("当前正在处理消息。")
        denied = client.post(BASE + "/search-mode", json={"strategy": "fusion"})
        assert denied.status_code == 400
        assert denied.json() == {"detail": "当前正在处理消息。"}
        service.set_opencode_only.assert_not_called()
        service.update_routing.assert_not_called()
        service.test_connection.assert_not_called()


def test_console_search_mode_controls_are_independent_and_fail_closed() -> None:
    section = LLM_SETTINGS_HTML.split('aria-labelledby="llmSearchHeading"')[1].split("</section>")[0]
    assert "data-llm-editor" not in section and "¥0.005" in section
    assert "公开查询词" in section and "目标网址" in section and "最多额外调用一次理解模型" in section
    for id_ in ("auto", "free", "official", "fusion", "deep"):
        button = section.split(f'id="llmSearch-{id_}"')[1].split("</button>")[0]
        assert "disabled" in button and f"llmSwitchSearch('{id_}')" in button
        if id_ in {"official", "fusion", "deep"}:
            assert "付费" in button
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for console JavaScript tests")
    env = r"""
import assert from 'node:assert/strict';
const nodes = new Map(), field = {}, requests = [];
function get(id) {
  if (!nodes.has(id)) nodes.set(id, {textContent:'', value:'', innerHTML:'', style:{}});
  return nodes.get(id);
}
const document = {
  getElementById:get, querySelectorAll:s => s.endsWith('fieldset') ? [field] : [],
};
const esc = String, toast = () => {};
const state = {
  opencode_only:true, opencode_available:true, supports_hot_reload:true, search_switchable:true,
  search_strategy:'auto', effective_search_strategy:'free', official_search_available:false,
};
let error = 0;
const fetch = async (url, opts) => {
  requests.push([url,opts]);
  if (error === 400) return {ok:false,status:400,json:async()=>({detail:'<busy>'})};
  if (error === 500) throw new Error('offline');
  if (opts.method === 'POST') {
    const body = JSON.parse(opts.body);
    if (url.endsWith('/search-mode')) {
      assert.deepEqual(Object.keys(body), ['strategy']);
      state.search_strategy = body.strategy;
    } else {
      assert(url.endsWith('/mode'));
      assert.deepEqual(Object.keys(body), ['opencode_only']);
      state.opencode_only = body.opencode_only;
    }
    state.effective_search_strategy = state.search_strategy === 'auto'
        ? (state.opencode_only ? 'free' : 'legacy') : state.search_strategy;
  }
  return {ok:true, status:200, json:async()=>({...state})};
};
"""
    checks = r"""
const button = id => get('llmSearch-' + id);
const badge = get('llmSearchBadge'), mode = get('llmModeToggle');
const status = get('llmSearchResult'), errorBox = get('llmSearchError');
await llmLoadConfig();
assert(field.disabled && button('auto').disabled && !button('free').disabled);
assert(status.textContent.includes('DEEPSEEK_API_KEY'));
for (const id of ['official','fusion','deep','bogus']) {
  if (id !== 'bogus') assert(button(id).disabled);
  await llmSwitchSearch(id);
}
assert.equal(requests.length, 1);
state.official_search_available = true;
await llmLoadConfig();
assert(!button('fusion').disabled);
const pending = llmSwitchSearch('fusion');
assert(mode.disabled && button('free').disabled);
await llmSwitchSearch('deep');
await llmSwitchMode();
await pending;
assert.equal(requests.length, 3);
assert.equal(requests.at(-1)[0], '/api/qq/ops/llm/search-mode');
assert.deepEqual(JSON.parse(requests.at(-1)[1].body), {strategy:'fusion'});
assert.equal(button('fusion').ariaPressed, 'true');
assert(field.disabled && button('fusion').disabled && !mode.disabled);
assert(badge.textContent.includes('融合搜索'));
assert(get('llmModeSummary').innerHTML.includes('融合搜索'));
await llmSwitchMode();
assert(!field.disabled && button('fusion').disabled && !button('auto').disabled);
get('llmApiKey').value = 'unfinished';
await llmSwitchSearch('deep');
assert.equal(get('llmApiKey').value, 'unfinished');
assert(button('deep').disabled && !field.disabled);
await llmSwitchSearch('auto');
assert(status.textContent.includes('跟随模型') && badge.textContent.includes('标准联网研究'));
error = 400;
await llmSwitchSearch('official');
assert(!errorBox.hidden && errorBox.textContent === '<busy>' && !button('official').disabled);
assert(button('auto').disabled && !field.disabled);
error = 500;
await llmSwitchSearch('free');
assert(!errorBox.hidden && badge.textContent.includes('未知'));
assert(field.disabled && mode.disabled && button('free').disabled);
assert(!get('llmModeRefresh').disabled);
error = 0;
Object.assign(state, {search_strategy:'deep',effective_search_strategy:'free',official_search_available:false});
await llmLoadConfig();
assert(errorBox.hidden && status.textContent.includes('深度研究') && status.textContent.includes('兜底'));
assert(badge.textContent.includes('免费公共搜索') && !button('free').disabled && !button('auto').disabled);
Object.assign(state, {search_strategy:'official',effective_search_strategy:'disabled',search_enabled:true});
await llmLoadConfig();
assert(status.textContent.includes('官方搜索已暂停') && !status.textContent.includes('全局联网已关闭'));
assert(!button('free').disabled && !button('auto').disabled && button('fusion').disabled);
Object.assign(state, {search_strategy:'auto',official_search_available:true,search_enabled:false});
await llmLoadConfig();
assert(button('fusion').disabled && !button('free').disabled);
Object.assign(state, {search_switchable:false});
await llmLoadConfig();
const before = requests.length;
for (const id of ['free', 'official', 'fusion', 'deep', 'auto']) {
  assert(button(id).disabled);
  await llmSwitchSearch(id);
}
assert.equal(requests.length, before);
assert(badge.textContent.includes('已关闭') && status.textContent.includes('全局联网已关闭'));
"""
    result = subprocess.run(
        [node, "--input-type=module", "-"],
        input=env + LLM_SETTINGS_JS + checks,
        encoding="utf-8",
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
