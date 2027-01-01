
const WEB_FIELD_NAMES = __WEB_FIELDS__, WEB_ISSUE_NAMES = __WEB_ISSUES__;
const WEB_COVERAGE = {
  full:'资料齐全', partial:'部分有据', missing:'缺少依据', conflict:'资料冲突',
  stale:'资料过期', unknown:'无法判断', not_checked:'未评估', trimmed:'资料被裁剪',
};
const WEB_ACTIONS = {
  not_checked:'未核验', pass:'已核对指定断言', observe:'仅记录', repair:'局部修正', withhold:'暂缓输出',
};
const WEB_POLICIES = {off:'关闭', observe:'只记录', guide:'证据提示', balanced:'平衡校验', enforce:'局部校验'};
function factLabel(map, key, fallback='未记录') {
  return typeof key === 'string' && Object.hasOwn(map, key) ? map[key] : fallback;
}
function webAction(facts) {
  return factLabel(WEB_POLICIES, facts.mode, '') && facts.mode !== 'off' &&
    factLabel(WEB_COVERAGE, facts.coverage, '') && facts.coverage !== 'not_checked' &&
    factLabel(WEB_ACTIONS, facts.action, '') ? facts.action : 'not_checked';
}
function webIssues(facts) {
  return Array.isArray(facts.issue_codes)
    ? facts.issue_codes.filter(code => factLabel(WEB_ISSUE_NAMES, code, '')) : [];
}
function matchFactFilter(record, key) {
  if (!key) return true;
  const facts = record.reliability || {};
  const status = record.search_status;
  if (key === 'not_requested') return ['not_requested','skipped'].includes(status);
  if (key === 'empty') return facts.quality === 'empty' || status === 'empty' && !facts.quality;
  if (key === 'error') return [status,facts.quality].some(x => ['timeout','unavailable','client_error','budget'].includes(x));
  if (key === 'wrong_subject') return status === 'off_topic' || facts.quality === 'off_topic' || webIssues(facts).includes('wrong_scope');
  if (key === 'missing') return facts.coverage === 'missing' || facts.quality === 'insufficient' || webIssues(facts).includes(key);
  if (key === 'trimmed') return facts.coverage === 'trimmed' || record.trimmed_items?.includes('research:budget');
  if (key === 'unchecked') return webAction(facts) === 'not_checked' &&
    (!!facts.mode || !!status && !['not_requested','skipped'].includes(status));
  if (key === 'unsupported') return webIssues(facts).some(code => code.startsWith('unsupported_'));
  if (key === 'changed') return ['repair','withhold'].includes(webAction(facts));
  return facts.coverage === key || webIssues(facts).includes(key);
}
function renderFactBadge(record) {
  const facts = record.reliability || {};
  if ((!facts.coverage || facts.coverage === 'not_checked') &&
      !webIssues(facts).length && (!record.search_status || ['not_requested','skipped'].includes(record.search_status)))
    return '';
  const coverage = factLabel(WEB_COVERAGE, facts.coverage, '未评估');
  const warning = webIssues(facts).length || ['partial','missing','stale','conflict','trimmed'].includes(facts.coverage);
  return '<span class="badge ' + (warning ? 'warn' : 'info') + '">' + esc(coverage) + ' · ' +
    esc(WEB_ACTIONS[webAction(facts)]) + '</span>';
}
function renderWebFacts(t, web, origin) {
  const fact = web.reliability || {};
  const fields = Array.isArray(fact.fields) ? fact.fields : [];
  const sources = Array.isArray(fact.sources) ? fact.sources : [];
  const fieldStates = {supported:'有依据', missing:'缺少依据', stale:'已过期', conflict:'有冲突',
    trimmed:'已裁剪', unknown:'无法判断'};
  const sourceTypes = {snippet:'搜索摘要',inline:'随搜索返回的正文',fetch:'补读正文',brief:'研究摘要',
    local:'本地资料',canon:'原作资料',weather:'天气服务',image:'图片证据'};
  const id = n => Number.isInteger(n) && n > 0 && n <= 999 ? '#' + n : '';
  const valid = fields.filter(f => f && typeof f === 'object');
  const items = valid.map(f => {
    const refs = (Array.isArray(f.source_ids) ? f.source_ids : []).map(id).filter(Boolean);
    return '<div class="ops-fact-row"><b>' + esc(factLabel(WEB_FIELD_NAMES, f.name, '其他事实')) +
      '</b>' + (f.scope ? esc(f.scope) : '') + '<span class="badge ' + (f.status === 'supported' ? 'ok' : 'warn') +
      '">' + esc(factLabel(fieldStates, f.status)) + '</span>' + esc(refs.join('、')) + '</div>';
  }).join('');
  const links = sources.filter(s => id(s?.id)).map(s =>
    '<div class="ops-fact-row"><b>' + id(s.id) + '</b>' + esc(s.domain || '') + ' · ' +
    esc(factLabel(sourceTypes,s.kind)) + ' · ' + (s.delivered === true ? '已送达模型' : '未注入') + '</div>'
  ).join('');
  const request = {ok:'请求成功',researched:'研究完成',timeout:'超时',unavailable:'不可用',empty:'查无结果',
    skipped:'跳过',not_requested:'未请求',budget:'预算不足',off_topic:'偏离主题',client_error:'请求异常',
    needs_entity:'待明确对象',needs_detail:'待补细节',insufficient:'证据不足'};
  const action = WEB_ACTIONS[webAction(fact)];
  const issues = webIssues(fact).map(code => WEB_ISSUE_NAMES[code]).join('、');
  const event = typeof records !== 'undefined' && t.trace_id && Array.isArray(records)
    ? records.find(r => r.trace_id === t.trace_id && r.session_id === t.session_id) : null;
  const outcomes = {confirmed:'平台已接受',partial:'部分送达',unknown:'平台结果未知',unconfirmed:'未收到确认',
    silent:'保持静默',rejected:'平台拒绝',stale_before_send:'会话变更，未发送'};
  const result = event?.simulated || origin === 'simulation' ? '模拟回复，未发送至 QQ'
    : origin === 'sandbox' ? '沙盒回复，未发送至 QQ' : t.dry_run ? '预演，未投递'
    : factLabel(outcomes, event?.delivery_result, t.delivery_key ?
        (t.delivery_complete === true ? '该轮已完成投递' : '投递未完成') : '未记录');
  const status = web.status || t.search_status;
  const reasons = {
    explicit_trigger:'明确要求查询', public_followup:'接续公开话题', public_search:'公开信息查询',
    lyrics_lookup:'查找引文', image_verification:'核对图片', local_event:'本地资料可答',
    excluded:'当前条件未放行', disabled:'策略已关闭', dry_run:'仅预演', phatic_skip:'寒暄跳过',
    needs_entity:'需要明确对象', meta_or_deflect_skip:'跳过本轮查询',
  };
  const intent = typeof web.needed === 'boolean' ? (web.needed ? '需要查证' : '无需查证')
    : factLabel(reasons,web.reason || t.search_reason,web.attempted ? '已尝试查证' : '未明确');
  const transport = web.searched === false && ['ok','researched'].includes(status)
    ? '资料可用，未确认本轮新搜索' : factLabel(request,status);
  const timing = Number.isFinite(fact.review_ms) && fact.review_ms >= 0 ? ' · ' + fact.review_ms + ' ms' : '';
  return '<section class="card ops-research" aria-label="联网回答核验">' +
    '<div><b>事实检查</b> · ' + esc(factLabel(WEB_POLICIES,fact.mode,'未评估')) + '</div>' +
    '<div>查询判断 · ' + esc(intent) + '　请求 · ' + esc(transport) + '</div>' +
    '<div>问题覆盖 · ' + esc(factLabel(WEB_COVERAGE,fact.coverage,'未评估')) + '</div>' + items +
    (links ? '<div class="ops-round"><b>本轮来源</b>' + links + '</div>' : '') +
    '<div class="ops-round"><div>回答核验 · ' + esc(action) + timing + '</div>' +
    (issues ? '<div class="ops-hint">原因 · ' + esc(issues) + '</div>' : '') +
    '<div>最终投递 · ' + esc(result) + '</div></div></section>';
}

function renderResearchRounds(web, rounds) {
  const modes = {web_free:'免费公共搜索', web_official:'官方搜索', web_fusion:'融合搜索', web_deep:'深度研究'};
  const names = {deepseek:'DeepSeek', duckduckgo:'DuckDuckGo', bing:'Bing'};
  const states = {
    ok:'成功', empty:'无结果', timeout:'超时', unavailable:'服务不可用', cutoff:'来源充足，提前结束',
    disabled:'已停用', no_key:'未配置密钥', circuit_open:'熔断冷却中', auth:'认证失败', quota:'额度不足',
    rate_limit:'请求限流', network:'网络异常', policy:'访问受限', not_found:'页面不存在', bad_request:'请求无效',
    bad_payload:'返回格式异常', too_large:'响应过大', unsafe_url:'网址被拦截', unsafe_query:'查询被拦截'
  };
  const reviews = {
    supported:'证据支持', insufficient:'证据不足', conflict:'来源冲突', skipped:'已跳过',
    invalid:'核验结果无效，沿用排序', unavailable:'核验不可用，沿用排序'
  };
  const label = (map, key) => esc(Object.hasOwn(map, key) ? map[key] : key || '未记录');
  const count = n => Number.isInteger(n) && n >= 0 ? n : '—';
  const time = ms => Number.isFinite(ms) && ms >= 0 ? ` · ${ms} ms` : '';
  const badge = (key, text) => {
    const color = ['ok','inline','cached','supported'].includes(key) ? 'ok'
      : ['cutoff','skipped','disabled'].includes(key) ? 'info' : 'warn';
    return `<span class="badge ${color}">${text}</span>`;
  };
  const rows = rounds.map((r, i) => {
    if (!r?.channels || typeof r.channels !== 'object' || Array.isArray(r.channels)) return '';
    const channels = Object.entries(r.channels).map(([key, ch]) => {
      const selected = r.selected_channels?.[key];
      return `<div class="row"><b>${label(names, key)}</b>
        ${badge(ch?.status, label(states, ch?.status))}${ch?.cache ? '<span class="badge info">命中缓存</span>' : ''}
        <span>本轮召回 ${count(ch?.count)}${selected == null ? '' : ' · 入选 ' + count(selected)}</span></div>`;
    }).join('');
    if (!channels) return '';
    const pages = Array.isArray(r.pages) ? r.pages.filter(p => p?.host).map(p => {
      const action = p.status === 'inline' ? (i ? '已有正文' : '自带正文')
        : p.status === 'cached' ? '正文缓存' : '抓取' + label(states, p.status);
      return badge(p.status, `${esc(p.host)} · ${action}`);
    }).join('') : '';
    const domains = Array.isArray(r.domains) ? [...new Set(r.domains.filter(Boolean))].map(esc).join('、') : '';
    return `<div class="ops-round">
      <div><b>第 ${i+1} 轮</b>　${esc(r.query || web.query)}${time(r.ms)}</div>
      ${channels}
      ${pages ? `<div class="row">正文 ${pages}</div>` : ''}
      ${r.review ? `<div class="row">模型核验 ${badge(r.review, label(reviews, r.review))}${time(r.review_ms)}</div>` : ''}
      <div>去重入选 ${count(r.matches)} 条${domains ? ' · ' + domains : ''}</div>
    </div>`;
  }).join('');
  if (!rows) return '';
  return `<section class="card ops-research" aria-label="联网来源诊断">
    <div><b>联网来源诊断</b>${web.mode ? ' · ' + label(modes, web.mode) : ''}</div>
    ${rows}
    <div class="ops-hint">${rounds.length > 1 ? '入选统计合并截至该轮的结果。' : ''}同一网址可能由多路召回，去重后只算一条。</div>
  </section>`;
}

function renderResearchTrace(t, web, origin) {
  if (!web && !t.search_status) return '';
  web = web || {};
  const rounds = Array.isArray(web?.rounds) ? web.rounds : [];
  const quality = web?.quality || rounds[rounds.length-1]?.quality;
  const webLabels = {off_topic:'偏离主题',incomplete:'缺少关键结果',stale:'资料过期',official_source:'有官方来源',sourced:'附有来源',unverified:'无可核实来源',conflict:'证据冲突',insufficient:'证据不足',inconclusive:'说法不一',empty:'未返回资料',none:'无摘要',timeout:'搜索超时',unavailable:'搜索不可用',budget:'预算不足'};
  const participation = {silent:'保持沉默',react:'轻量接话',engage:'直接参与'};
  return `<div>${t.group_context || t.group_willingness || web.group_messages_kept ? `群聊 · ${esc(participation[(t.group_willingness||{}).participation] || '常规')} · 保留 ${esc(web.group_messages_kept ?? '—')} 条 · ` : ''}联网 ${esc(web.reason)} · ${rounds.length} 轮 · ${esc(webLabels[quality] || quality || '未记录')}</div>
  <div>联网证据 · ${web.delivered?'已送达模型':(t.trimmed_items||[]).includes('research:budget')?'预算不足，已移除':'未注入'} · 查询词 ${esc(web.query||'无')}</div>
  ${renderWebFacts(t, web, origin)}
  ${renderResearchRounds(web, rounds)}
  <details><summary>查询记录、来源和裁剪</summary><pre class="ops-pre">${esc(JSON.stringify({research:web,queries:t.search_query_sent,sources:t.search_sources,trimmed:t.trimmed_items},null,2))}</pre></details>`;
}
