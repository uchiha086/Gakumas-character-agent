"""Execute the console JavaScript in Node with synthetic payloads and no browser network."""

from __future__ import annotations

import shutil
import subprocess

import pytest
from backend.adapters.qq_bot.console_llm_ui import LLM_SETTINGS_HTML, LLM_SETTINGS_JS
from backend.adapters.qq_bot.console_ui_html import CONSOLE_HTML
from backend.tests.test_v45_trace_ui import _run


def test_no_verification_is_not_a_pass_and_partial_delivery_is_visible() -> None:
    _run(r"""
const records = [{trace_id:'test',session_id:'test',delivery_result:'partial'}];
const trace = {trace_id:'test', session_id:'test', post_gate:{decision:'pass'}};
const web = {status:'ok',reason:'public_search',attempted:true,quality:'sourced',delivered:true};
const old = render(web,trace);
assert.ok(old.includes('回答核验 · 未核验') && old.includes('问题覆盖 · 未评估'));
assert.ok(render({...web,searched:false},trace).includes('资料可用，未确认本轮新搜索'));
assert.ok(!old.includes('回复检查 · 通过'));
const reliability = {
  mode:'guide',coverage:'partial',action:'observe',review_ms:1.25,
  issue_codes:['unsupported_price','unverified_official','<img onerror=evil>'],
  fields:[{name:'date',status:'supported',scope:'日服/PC版',source_ids:[1,2]},
          {name:'price',status:'missing',scope:'<img src=x>'}, null],
  sources:[{id:1,domain:'notice.example',kind:'inline',delivered:true},
           {id:2,domain:'<img src=x>',kind:'fetch',delivered:false}, null],
};
const output = render({...web,reliability}, trace).split('查询记录、来源和裁剪')[0];
for (const label of ['请求成功','问题覆盖 · 部分有据','日期','日服/PC版','#1、#2','价格','缺少依据',
  'notice.example','随搜索返回的正文','补读正文','未注入','回答核验 · 仅记录','1.25 ms',
  '价格缺少依据','官方身份未证实','最终投递 · 部分送达']) assert.ok(output.includes(label),label);
assert.ok(!output.includes('<img') && !output.includes('onerror'));
records[0].simulated = true;
assert.ok(render({...web,reliability},trace).includes('模拟回复，未发送至 QQ'));
records.length = 0;
const saved = renderTraceDetailHtml({summary:{trace_origin:'simulation',retrieval_status:{research:web}},
  trace:{...trace,delivery_complete:true,delivery_key:'example'}});
assert.ok(saved.includes('模拟回复，未发送至 QQ') && !saved.includes('已完成投递'));
assert.ok(render({...web,reliability:{mode:'off',action:'pass',coverage:'not_checked'}},trace)
  .includes('回答核验 · 未核验'));
assert.ok(render({...web,reliability:{mode:'guide',coverage:'full',action:'pass'}},trace)
  .includes('回答核验 · 已核对指定断言'));
""")


def test_live_feed_filters_are_independent_of_original_chat_text() -> None:
    assert 'id="feedFactFilter"' in CONSOLE_HTML and "matchFactFilter(r, factFilter)" in CONSOLE_HTML
    _run(r"""
const record = {body_hidden:true, search_status:'ok', reliability:{
  mode:'enforce',coverage:'partial',action:'repair',issue_codes:['unsupported_price','wrong_scope']
}};
for (const key of ['partial','changed','unsupported','wrong_subject','unsupported_price','']) {
  assert.ok(matchFactFilter(record,key), key);
}
for (const key of ['full','unchecked','not_requested','trimmed','error','empty','missing']) {
  assert.ok(!matchFactFilter(record,key), key);
}
assert.ok(matchFactFilter({search_status:'skipped'},'not_requested'));
assert.ok(matchFactFilter({search_status:'ok'},'unchecked'));
assert.ok(matchFactFilter({search_status:'empty'},'empty'));
assert.ok(matchFactFilter({reliability:{quality:'off_topic'}},'wrong_subject'));
assert.ok(!matchFactFilter({search_status:'empty',reliability:{quality:'off_topic'}},'empty'));
assert.ok(matchFactFilter({trimmed_items:['research:budget']},'trimmed'));
assert.ok(renderFactBadge(record).includes('部分有据 · 局部修正'));
assert.ok(renderFactBadge({search_status:'ok',review_decision:'pass'}).includes('未核验'));
assert.equal(renderFactBadge({search_status:'not_requested'}),'');
""")


def test_balanced_trace_and_issue_filters() -> None:
    assert 'value="invalid_url"' in CONSOLE_HTML and 'value="uncertain_claim"' in CONSOLE_HTML
    _run(r"""
const reliability = {mode:'balanced',coverage:'partial',action:'repair',
  issue_codes:['invalid_url','uncertain_claim']};
const result = render({status:'ok',reliability});
for (const label of ['平衡校验','局部修正','链接无效','说法尚未证实']) assert.ok(result.includes(label),label);
for (const key of ['invalid_url','uncertain_claim','changed']) assert.ok(matchFactFilter({reliability},key));
assert.ok(!matchFactFilter({reliability},'unchecked'));
""")


def test_policy_ui_keeps_unfinished_model_edits_and_requires_verified_state() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for the console renderer")
    section = LLM_SETTINGS_HTML.split('aria-labelledby="llmReliabilityHeading"')[1].split("</section>")[0]
    assert "data-llm-editor" not in section
    for mode in ("off", "observe", "guide", "balanced", "enforce"):
        assert f"llmSwitchReliability('{mode}')" in section
    js = r"""
import assert from 'node:assert/strict';
const nodes = new Map(), calls = [];
function get(id) {
  if (!nodes.has(id)) nodes.set(id,{textContent:'',innerHTML:'',value:'',style:{}});
  return nodes.get(id);
}
const esc = String, toast = () => {};
const document = {getElementById:get,querySelectorAll:() => []};
const state = {opencode_only:true,opencode_available:true,reliability_mode:'guide',
  reliability_switchable:true,search_strategy:'free',search_switchable:true,official_search_available:false};
let status = 200;
const fetch = async (url,options) => {
  calls.push(url);
  if (status === 400) return {ok:false,status,json:async()=>({detail:'<busy>'})};
  if (status === 500) throw Error();
  if (options.method === 'POST') {
    assert.equal(url,'/api/qq/ops/llm/reliability');
    assert.equal(options.headers['X-QQ-Console'],'reliability');
    assert.deepEqual(Object.keys(JSON.parse(options.body)),['mode']);
    state.reliability_mode = JSON.parse(options.body).mode;
  }
  return {ok:true,status:200,json:async()=>({...state})};
};
"""
    checks = r"""
await llmLoadConfig();
const button = mode => get('llmReliability-'+mode);
assert.ok(button('guide').disabled && !button('enforce').disabled);
await llmSwitchReliability('invalid');
await llmSwitchReliability('guide');
assert.equal(calls.length,1);
get('llmApiKey').value = 'unfinished';
const pending = llmSwitchReliability('enforce');
assert.ok(get('llmModeToggle').disabled && button('off').disabled);
await llmSwitchReliability('off');
await llmSwitchSearch('auto');
await pending;
assert.equal(calls.length,2);
assert.equal(get('llmApiKey').value,'unfinished');
assert.equal(button('enforce').ariaPressed,'true');
assert.ok(button('enforce').disabled && !button('observe').disabled);
status = 400;
await llmSwitchReliability('observe');
assert.equal(get('llmReliabilityError').textContent,'<busy>');
assert.ok(!get('llmReliabilityError').hidden && button('enforce').disabled);
status = 500;
await llmSwitchReliability('off');
assert.ok(button('off').disabled && get('llmReliabilityBadge').textContent.includes('未知'));
status = 200;
await llmLoadConfig();
assert.ok(get('llmReliabilityError').hidden && !button('off').disabled);
await llmSwitchReliability('balanced');
assert.equal(button('balanced').ariaPressed,'true');
assert.ok(get('llmReliabilityBadge').textContent.includes('平衡校验'));
assert.ok(get('llmReliabilityResult').textContent.includes('高风险事实'));
await llmLoadConfig();
assert.ok(button('balanced').disabled);
await llmSwitchReliability('off');
assert.equal(button('off').ariaPressed,'true');
"""
    result = subprocess.run(
        [node, "--input-type=module", "-"], input=js + LLM_SETTINGS_JS + checks,
        capture_output=True, encoding="utf8", timeout=15,
    )
    assert result.returncode == 0, result.stderr
