"""Read-only web evidence diagnostics shared by the trace modal and inspector."""

SEARCH_TRACE_CSS = r"""
  .ops-research { display:grid; gap:8px; padding:12px; overflow-wrap:anywhere; }
  .ops-research .ops-round { display:grid; gap:5px; border-top:1px solid var(--border); padding-top:8px; min-width:0; }
"""

SEARCH_TRACE_JS = r"""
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

function renderResearchTrace(t, web) {
  if (!web) return '';
  const rounds = Array.isArray(web?.rounds) ? web.rounds : [];
  const quality = web?.quality || rounds[rounds.length-1]?.quality;
  const webLabels = {off_topic:'偏离主题',incomplete:'缺少关键结果',stale:'资料过期',official_source:'有官方来源',sourced:'附有来源',unverified:'无可核实来源',conflict:'证据冲突',insufficient:'证据不足',inconclusive:'说法不一',empty:'未返回资料',none:'无摘要',timeout:'搜索超时',unavailable:'搜索不可用',budget:'预算不足'};
  const participation = {silent:'保持沉默',react:'轻量接话',engage:'直接参与'};
  return `<div>${t.group_context || t.group_willingness || web.group_messages_kept ? `群聊 · ${esc(participation[(t.group_willingness||{}).participation] || '常规')} · 保留 ${esc(web.group_messages_kept ?? '—')} 条 · ` : ''}联网 ${esc(web.reason)} · ${rounds.length} 轮 · ${esc(webLabels[quality] || quality || '未记录')}</div>
  <div>联网证据 · ${web.delivered?'已送达模型':(t.trimmed_items||[]).includes('research:budget')?'预算不足，已移除':'未注入'} · 查询词 ${esc(web.query||'无')}</div>
  ${renderResearchRounds(web, rounds)}
  <details><summary>查询记录、来源和裁剪</summary><pre class="ops-pre">${esc(JSON.stringify({research:web,queries:t.search_query_sent,sources:t.search_sources,trimmed:t.trimmed_items},null,2))}</pre></details>`;
}
"""
