"""Static inline JS fragments for QQ Bot console group silence diagnostics."""

SILENCE_LABELS_JS = r"""let recentDecisionFilter = 'all';
const SILENCE_REASON_LABELS = {
  low_confidence: '低置信度',
  understanding_failed: '理解未成功',
  understanding_skipped: '理解已跳过',
  image_evidence_unusable: '图片证据不可用',
  target_unclear: '对象不明',
  target_not_room: '非面向全群',
  directed_other: '明确其他对象',
  other_bot: '其他机器人',
  recent_bot_turn: '刚有机器人发言',
  unsuitable_intent: '意图不合适',
  unsuitable_links: '关联行不合适',
  missing_participation: '缺少参与表态',
  model_hold: '模型保留',
  model_silent: '模型主动沉默',
  no_motive: '缺少接话切入点',
  unlinked_continuation: '续聊未关联',
  no_opening: '无合适开场',
  quiet_mode: '安静模式',
  muted: '群聊回复关闭',
  passive_disabled: '主动接话关闭',
  topic_closed: '话题已收尾',
  image_disabled: '公开识图关闭',
  image_not_public: '非公开图片',
  cooldown: '冷却拦截',
  quota_limit: '配额上限拦截',
  pending_candidate: '并发候选处理中',
  candidate_quota: '候选配额拦截',
  sampled_out: '抽样未命中',
  stale: '上下文已过时',
  duplicate: '重复事件',
  expired: '消息已过期',
  source_revoked: '来源已撤回',
  social_rejected: '社交门禁沉默',
};
function silenceReasonLabel(code) {
  if (!code) return '';
  return SILENCE_REASON_LABELS[code] ? SILENCE_REASON_LABELS[code] + ' (' + code + ')' : code;
}

function readerResilienceText(d) {
  if (!d || !['primary','fallback','degraded'].includes(d.route)) return '';
  const states = {ok:'成功', timeout:'超时', unavailable:'不可用', invalid:'返回无效', skipped:'未调用',
    budget:'预算不足', open:'熔断跳过', disabled:'无独立备用'};
  const attempt = (label, name, status, ms) =>
    [label, name, states[status] || '未知', ms + ' ms'].filter(Boolean).join(' ');
  const bothFailed = ['timeout','unavailable','invalid'].includes(d.primary_status) &&
    ['timeout','unavailable','invalid'].includes(d.fallback_status);
  const route = d.route === 'degraded' ? (bothFailed ? '主备均失败，已降级' : '已降级')
    : d.route === 'fallback' ? '备用接管' : '主模型成功';
  const parts = ['前置理解 · ' + route + ' · 共 ' + d.elapsed_ms + ' ms',
    attempt('主', d.primary, d.primary_status, d.primary_ms)];
  if (d.fallback_status !== 'skipped') parts.push(attempt('备用', d.fallback, d.fallback_status, d.fallback_ms));
  if (d.gateway === 'open') parts.push('共享通道暂时不可用，等待下一次合格请求探测');
  if (d.primary_fault || d.fallback_fault) parts.push('原因 '+[d.primary_fault,d.fallback_fault].filter(Boolean).join(' / '));
  if (d.probe) parts.push(d.primary_status === 'ok' ? '探测成功，主模型已恢复' : '主模型恢复探测未成功');
  if (d.circuit === 'open') parts.push('熔断中，' + d.retry_after_ms + ' ms 后可重试');
  if (d.circuit === 'half_open') parts.push('半开探测中');
  if (d.failures) parts.push('连续失败 ' + d.failures + ' 次');
  return parts.join(' · ');
}

function readerResilienceHtml(d) {
  const text = readerResilienceText(d);
  if (!text) return '';
  const badge = d.route === 'primary' ? 'ok' : d.route === 'fallback' ? 'warn' : 'danger';
  const [label, status, ...detail] = text.split(' · ');
  return '<div class="context-line" data-reader-route="' + esc(d.route) + '">' +
    '<span class="badge ' + badge + '">' + esc(label + ' · ' + status) + '</span> ' +
    esc(detail.join(' · ')) + '</div>';
}"""

SILENCE_DECISIONS_JS = r"""function setRecentDecisionFilter(val) {
  recentDecisionFilter = val || 'all';
  renderV60(extra.v60);
}

function renderRecentDecisionsSection(decisions) {
  const list = Array.isArray(decisions) ? decisions.slice().reverse() : [];
  const counts = {};
  for (const d of list) {
    if (d.status === 'skipped' && d.silence_reason) {
      counts[d.silence_reason] = (counts[d.silence_reason] || 0) + 1;
    }
  }
  const summaryBits = Object.entries(counts)
    .sort((x, y) => y[1] - x[1])
    .map(([code, n]) => `<span class="badge" title="${esc(code)}">${esc(SILENCE_REASON_LABELS[code] || code)} ×${esc(n)}</span>`)
    .join(' ');
  const options = [
    ['all', `全部 (${list.length})`],
    ['skipped', `仅沉默 (${list.filter(d => d.status === 'skipped').length})`],
    ['skipped:social', `仅 skipped:social (${list.filter(d => d.detail === 'skipped:social').length})`],
    ...Object.entries(counts)
      .sort((x, y) => y[1] - x[1])
      .map(([code, n]) => ['sr:' + code, `${silenceReasonLabel(code)} (${n})`]),
  ];
  const validFilter = options.some(([k]) => k === recentDecisionFilter) ? recentDecisionFilter : 'all';
  recentDecisionFilter = validFilter;
  const filtered = list.filter(d => {
    if (validFilter === 'skipped') return d.status === 'skipped';
    if (validFilter === 'skipped:social') return d.detail === 'skipped:social';
    if (validFilter.startsWith('sr:')) return d.silence_reason === validFilter.slice(3);
    return true;
  });
  const rows = filtered.slice(0, 50).map(d => {
    const ts = new Date(d.at);
    const when = isNaN(ts) ? (d.at || '') : ts.toLocaleTimeString('zh-CN', {hour12:false});
    const route = [d.reason, d.detail].filter(Boolean).join(' / ') || '—';
    const sub = d.silence_reason ? silenceReasonLabel(d.silence_reason) : '—';
    const modelBits = [
      readerResilienceText(d.resilience),
      d.understanding ? 'u:' + d.understanding : '',
      d.model_target ? 't:' + d.model_target : '',
      d.model_participation ? 'p:' + d.model_participation : '',
      d.model_confidence ? 'c:' + d.model_confidence : '',
      d.social_hold ? 'h:' + d.social_hold : '',
    ].filter(Boolean).join(' · ') || '—';
    return '<tr>' + [when, d.status || '—', route, sub, modelBits, (d.elapsed_ms ?? 0) + ' ms']
      .map(x => '<td>' + esc(x) + '</td>').join('') + '</tr>';
  }).join('');
  const selectHtml = '<select id="recentDecisionFilter" aria-label="筛选近期决策" onchange="setRecentDecisionFilter(this.value)">' +
    options.map(([k, label]) => `<option value="${esc(k)}" ${k === validFilter ? 'selected' : ''}>${esc(label)}</option>`).join('') +
    '</select>';
  return '<details data-v60-panel="recent_decisions"><summary>近期群聊决策诊断（recent_decisions · ' + esc(list.length) + ' 条）</summary>' +
    (summaryBits ? '<div class="row" style="margin:6px 0;flex-wrap:wrap;gap:4px;">' + summaryBits + '</div>' : '') +
    '<div class="row" style="margin:6px 0;gap:8px;"><label for="recentDecisionFilter">筛选</label>' + selectHtml +
    '<small>仅展示无隐私枚举诊断，不含用户信息与原文</small></div>' +
    (rows
      ? '<div style="overflow:auto"><table><thead><tr><th>时间</th><th>状态</th><th>路由 / detail</th><th>沉默子原因</th><th>理解 / 模型判定</th><th>耗时</th></tr></thead><tbody>' + rows + '</tbody></table></div>'
      : '<div style="color:var(--muted);font-size:12px;">暂无匹配的决策记录</div>') +
    '<details data-v60-panel="recent_decisions_raw"><summary>recent_decisions 原始数据</summary><pre>' +
    esc(JSON.stringify(filtered.slice(0, 50), null, 2)) + '</pre></details></details>';
}"""
