"""Execute the console's actual renderer against synthetic traces without any network."""

from __future__ import annotations

import shutil
import subprocess

import pytest
from backend.adapters.qq_bot.console_debug_ui import DEBUG_JS
from backend.adapters.qq_bot.console_ui_html import CONSOLE_HTML


def _run(js: str) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for the console renderer")
    esc = CONSOLE_HTML[CONSOLE_HTML.index("function esc(s)") : CONSOLE_HTML.index("function shortId(")]
    preamble = """
import assert from 'node:assert/strict';
globalThis.fetch = () => { throw Error('Unexpected network access'); };
function render(research, trace={}) {
  return renderTraceDetailHtml({trace:{rag_retrieval:{retrieval_status:{research}}, ...trace}});
}
"""
    result = subprocess.run(
        [node, "--input-type=module", "-"],
        input="\n".join([esc, DEBUG_JS, preamble, js]),
        encoding="utf8",
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_multiround_selection_and_reading_are_distinct_from_recall() -> None:
    _run("""
const rounds = [{
  query:'甲', ms:712, channels:{
    deepseek:{count:3, status:'ok', cache:true}, duckduckgo:{count:0,status:'timeout'},
    bing:{count:2, status:'ok'}
  }, selected_channels:{deepseek:1, duckduckgo:0, bing:1}, matches:1,
  domains:['one.example'], pages:[{host:'one.example',status:'inline'}, {host:'two.example',status:'timeout'}]
},{
  query:'乙', ms:0, channels:{
    deepseek:{count:0, status:'quota'}, duckduckgo:{count:4,status:'ok'}, bing:{count:0,status:'empty'}
  }, selected_channels:{deepseek:1, duckduckgo:1, bing:1}, matches:2,
  domains:['one.example','three.example'], review:'supported', review_ms:19,
  pages:[{host:'one.example',status:'cached'}, {host:'three.example',status:'ok'}]
}];
const html = render({mode:'web_deep', reason:'public_search', quality:'sourced', rounds, delivered:true},
                    {search_sources:[{url:'https://one.example/page'}], search_query_sent:'甲'});
const summary = html.split('查询记录、来源和裁剪')[0];
for (const label of ['联网来源诊断','深度研究','第 1 轮','甲 · 712 ms','乙 · 0 ms','命中缓存',
  '本轮召回 3 · 入选 1','本轮召回 0 · 入选 1','去重入选 2 条','one.example、three.example',
  'one.example · 自带正文','two.example · 抓取超时','one.example · 正文缓存','three.example · 抓取成功',
  '模型核验','证据支持','19 ms','额度不足','DeepSeek','Bing','DuckDuckGo','已送达模型','截至该轮']) {
  assert.ok(summary.includes(label), label);
}
assert.ok(!summary.includes('群聊') && !summary.includes('https://'));
assert.ok(html.includes('查询记录、来源和裁剪') && html.includes('https://one.example/page'));
assert.ok(html.includes('完整 TurnTrace JSON') && html.includes('selected_channels'));
""")


def test_partial_results_review_failure_and_cutoff_are_not_mislabeled() -> None:
    _run("""
const channel = status => ({status, count:0});
const row = {channels:{deepseek:channel('circuit_open'), bing:channel('cutoff'), duckduckgo:channel('empty')},
             selected_channels:{deepseek:0,bing:0,duckduckgo:0}, pages:[], matches:0};
for (const [review,label] of Object.entries({insufficient:'证据不足', conflict:'来源冲突',
  unavailable:'核验不可用，沿用排序', invalid:'核验结果无效，沿用排序', skipped:'已跳过'})) {
  const html = render({mode:'web_fusion', rounds:[{...row,review}], reason:'public_search'},
                      {trimmed_items:['research:budget']}).split('查询记录、来源和裁剪')[0];
  for (const token of [label, '融合搜索','来源充足，提前结束','无结果','熔断冷却中','预算不足，已移除','去重入选 0 条']) {
    assert.ok(html.includes(token),token);
  }
  assert.ok(!html.includes('超时') && !html.includes('抓取成功') && !html.includes('证据支持'));
}
""")


def test_legacy_and_empty_traces_keep_raw_data_without_fabricated_counts() -> None:
    _run("""
for (const research of [undefined, {}, {rounds:null}, {rounds:{}}, {rounds:[null,{}, {channels:[]}]},
                        {rounds:[{query:'旧查询',domains:['old.example'], quality:'sourced'}]}]) {
  const html = render(research);
  assert.ok(!html.includes('联网来源诊断') && !html.includes('undefined'));
  if (research?.rounds?.[0]?.query) assert.ok(html.includes('old.example') && html.includes('附有来源'));
}
const row = {channels:{bing:{count:2,status:'ok'}}, matches:1};
const html = renderTraceDetailHtml({summary:{retrieval_status:{
  research:{rounds:[row],group_messages_kept:2,mode:'web_free'}
}}});
assert.ok(html.includes('免费公共搜索') && html.includes('保留 2 条'));
assert.ok(html.includes('本轮召回 2') && !html.includes('本轮召回 2 · 入选'));
assert.ok(!html.includes('模型核验'));
""")


def test_untrusted_trace_fields_are_escaped_and_sandbox_opens_only_its_own_trace() -> None:
    _run("""
const tag = '<img src=x onerror="bad()">';
const row = {channels:{[tag]:{count:tag,status:tag}}, selected_channels:{[tag]:tag}, domains:[tag],
             review:tag, query:tag, pages:[{host:tag, status:tag}], ms:tag, review_ms:tag, matches:tag};
const research = {reason:tag, query:tag, quality:tag, mode:tag, rounds:[row]};
const html = render(research, {search_sources:[{url:tag}], final_output:tag});
assert.ok(!html.includes('<img') && html.includes('&lt;img src=x onerror=&quot;bad()&quot;&gt;'));
assert.equal(sandboxTraceButton({}), '');
const bubbles = [], box = {appendChild:el=>bubbles.push(el)}, body = {};
const nodes = {sandboxTranscript:box, scriptJson:{value:'[]'}, scriptResultBox:{}, scriptResetFirst:{},
               traceModalMask:{classList:{remove(){}},open:true}, traceModalBody:body};
globalThis.document = {createElement:()=>({}),getElementById:key=>nodes[key]};
const turn = {trace_id:'"'+tag, step_index:1, turn_index:1, session_id:'live', reply:tag};
opsRenderSandboxTurns([turn]);
globalThis.fetch = async url => ({ok:true, json:async()=>{
  if (url.endsWith('/sandbox/script')) return {steps:[turn]};
  const params = new URL(url,'http://localhost').searchParams;
  assert.deepEqual([...params], [['trace_id',turn.trace_id]]);
  return {summary:{retrieval_status:{research}}};
}});
await opsRunScript();
for (const bubble of [bubbles[1],nodes.scriptResultBox]) {
  assert.ok(!bubble.innerHTML.includes('<img'));
  assert.ok(bubble.innerHTML.includes('data-trace="&quot;&lt;img'));
  assert.ok(bubble.innerHTML.includes("openTraceModal('',this.dataset.trace)"));
}
await openTraceModal('',turn.trace_id);
assert.ok(body.innerHTML.includes('联网来源诊断') && !body.innerHTML.includes('<img'));
""")
