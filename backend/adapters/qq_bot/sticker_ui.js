const api = '/api/qq/stickers';
const instances = new WeakMap();
const sources = { builtin: '内置', group: '本群', repeated: '群聊热图', web: '网络', local: '本机' };
const titles = { pending: '待审核', library: '表情库', discover: '发现素材', log: '发送记录' };
const chances = {
  reaction_probability: '轻量互动',
  append_probability: '普通回复配图',
  strong_probability: '强情绪回复配图',
  solo_probability: '群聊单发表情',
};
const actions = {
  approve: '通过', reject: '拒绝', delete: '删除', enable: '启用', disable: '停用', retag: '改标签',
};
const modes = {
  request: '点名要图', prepend: '先图后文', append: '先文后图', solo: '独立表情', quote: '引用回复', native: '原生表态',
  repeat: '群聊复读',
};
const reasons = {
  unsupported: '平台未开放', missing_reference: '缺少引用编号', sampled_out: '未抽中',
  other_target: '无法确认互动对象', media_context: '涉及图片、引用或卡片',
  unsafe_history: '上一条消息不适合配图', no_cue: '没有匹配当前语气的表情',
  model_skip: '模型决定只回文字',
  context: '语境不适合', guard: '回复未通过配图检查', group_cooldown: '会话冷却中', speaker_cooldown: '同一人冷却中',
  hourly: '小时配额已满', duplicate: '重复消息', pending: '会话中正在发送', no_match: '无可用表情',
  participation: '群聊参与限制', sent: '已发送', upload_failed: '上传失败',
  uncertain: '发送结果未知', skipped: '已跳过', error: '异常，保留文字',
  claim_blocked: '已拦截未确认的发图说法', repeat: '同图仍在冷却',
  search_guard: '搜索或查证限制', unsafe_context: '当前语境不宜配图', quote_guard: '引用内容不适合配图',
  unverified_image: '图片内容未经确认', disabled: '表情互动已关闭', unavailable: '当前无法发图',
  text_incomplete: '文字未完整送达',
};
const selectors = { model: '模型选图', fallback: '改用本地规则', local: '本地规则' };
const selectionReasons = {
  timeout: '模型超时', invalid: '模型返回无效', unavailable: '模型不可用', error: '模型调用失败',
};

const escapeMap = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => escapeMap[c]);
const imageUrl = id => `${api}/image/${encodeURIComponent(id)}`;

async function request(url = '', body = null) {
  const init = { cache: 'no-store', credentials: 'same-origin' };
  if (body !== null) {
    const file = body instanceof File;
    init.method = 'POST';
    init.headers = {
      'X-QQ-Console': 'stickers',
      'Content-Type': file ? 'application/octet-stream' : 'application/json',
    };
    init.body = file ? body : JSON.stringify(body);
  }
  const response = await fetch(api + url, init);
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    throw Error(typeof data?.detail === 'string' ? data.detail : '操作失败，请检查本机服务');
  }
  return data;
}

function options(pairs, first = '') {
  const placeholder = first ? `<option value="">${esc(first)}</option>` : '';
  return placeholder + pairs.map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`).join('');
}

function fill(el, pairs, first, value = el.value) {
  el.innerHTML = options(pairs, first);
  if (pairs.some(([k]) => k === value)) el.value = value;
}

function origin(item) {
  if (!/^https:\/\/www\.bilibili\.com\/opus\/[0-9]{8,24}$/.test(item.origin)) return '';
  return `<a href="${esc(item.origin)}" target="_blank" rel="noopener noreferrer">${esc(item.author || '查看')} · 原页 ↗</a>`;
}

function rows(content) {
  return `<div class="rows">${content}</div>`;
}

function empty(title, info) {
  return `<div class="empty"><h2>${esc(title)}</h2><p>${esc(info)}</p></div>`;
}

function button(action, id) {
  const cls = action === 'approve' ? 'primary' : action === 'delete' ? 'danger' : '';
  return `<button data-action="${action}" data-id="${esc(id)}" class="${cls}">${actions[action]}</button>`;
}

function eventRow(event, limits) {
  const time = new Date(event.time * 1000).toLocaleString('zh-CN', {
    month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit',
  });
  const selection = [
    Object.hasOwn(selectionReasons, event.selection_reason) && selectionReasons[event.selection_reason],
    Object.hasOwn(selectors, event.selector) && selectors[event.selector],
  ].filter(Boolean).join('，');
  let reason = reasons[event.reason] || event.reason;
  if (event.reason === 'group_cooldown' || event.reason === 'speaker_cooldown') {
    reason += `（间隔 ${limits[event.reason]} 秒）`;
  } else if (event.reason === 'sampled_out' && typeof event.strong === 'boolean' && Number.isFinite(event.probability)) {
    reason = `${event.strong ? '强情绪' : '普通回复'} · ${Math.round(event.probability * 100)}% 未抽中`;
  }
  return `<div class="entry">
    <small>${esc(time)}</small><span class="ref">${event.channel === 'c2c' ? '私聊' : '群聊'}${event.room ? ' · ' + esc(event.room) : ''}</span>
    <div class="event-choice"><strong>${esc(modes[event.mode] || event.mode)} ${esc(event.tag)}</strong>
      ${selection ? `<div class="mini">${esc(selection)}</div>` : ''}
    </div>
    <span class="pill${event.reason === 'sent' ? ' delivered' : ''}">${esc(reason)}</span>
    ${event.id ? `<span class="ref">${esc(event.id)}</span>` : ''}
  </div>`;
}

function groupSummary(events) {
  const auto = ['prepend', 'append', 'solo'];
  const group = events.filter(e => e.channel === 'group' && auto.includes(e.mode));
  if (!group.length) return '';
  const sent = group.filter(e => e.reason === 'sent');
  const counts = new Map();
  for (const e of group) {
    if (e.reason !== 'sent') counts.set(e.reason, (counts.get(e.reason) || 0) + 1);
  }
  const top = [...counts].sort((a, b) => b[1] - a[1]).slice(0, 3)
    .map(([key, count]) => `${esc(reasons[key] || key)} ${count} 次`);
  return `<section class="summary panel" aria-label="群聊自动配图统计">
    <h3>群聊自动配图 · ${group.length} 次判断，发出 ${sent.length} 张</h3>
    <div class="row">${auto.map(mode =>
      `<span>${modes[mode]} <b>${sent.filter(e => e.mode === mode).length}</b></span>`).join('')}</div>
    ${top.length ? `<p>未发图的主要原因　${top.join(' · ')}</p>` : ''}
    <p class="hint">一次回复可能先判断独立表情，再判断文字配图。统计按决策次数计算，不代表全部群消息的发图比例。</p>
  </section>`;
}

/** Attach one workshop per host. The shell owns navigation, theme and count polling. */
export function mountWorkshop(host, markup, onCount) {
  if (instances.has(host)) return instances.get(host);
  const root = host.attachShadow({ mode: 'open' });
  // Only the static workshop fragment supplied by the same-origin shell goes here.
  root.innerHTML = markup;
  const $ = id => root.getElementById(id);
  const dialog = $('review');
  const grid = $('grid');
  const drafts = new Map();
  const labelDrafts = new Map();
  const albums = new Map();
  const charName = id => state.characters.find(c => c.id === id)?.name || id || '通用';
  const tagOptions = () => state.tags.map(t => [t, t]);
  let state, timer, lastMarkup, deferred, loadedPending = null;
  let tab = 'pending', discoveryRole = '', listRole = '';
  let dirty = false, busy = false, revision = 0, readId = 0;
  $('settings').open = (host.clientWidth || window.innerWidth) > 800;
  $('sliders').innerHTML = Object.entries(chances).map(([key, label]) => `
    <div class="slider">
      <label for="${key}" class="between">${label}<output id="v-${key}" for="${key}"></output></label>
      <input id="${key}" type="range" min="0" max="100"
        ${key === 'append_probability' || key === 'strong_probability' ? 'aria-describedby="probabilityHint"' : ''}>
    </div>`).join('');

  function toast(message) {
    $('toast').textContent = message;
    $('toast').hidden = false;
    clearTimeout(timer);
    timer = setTimeout(() => { $('toast').hidden = true; }, 3600);
  }

  function updateControls() {
    const mode = $('reaction_mode').value;
    let hint = '平台支持时才贴原生表情。';
    if (mode === 'quote') hint = '会额外发一条引用消息。仅在允许随机接话、原消息有引用编号且未选中文字回复时触发。';
    else if (mode === 'native' && !state.native) hint = '当前普通 QQ 群没有原生表态接口，此模式保持静默。可改用引用回复。';
    else if (mode === 'off') hint = '不进行轻量互动。';
    if (!state.random || !state.reply) hint += ' 当前群聊回复或随机接话已关闭。';
    $('nativeHint').textContent = hint;
    const noReaction = mode === 'off' || (mode === 'native' && !state.native);
    for (const k of Object.keys(chances)) {
      $('v-' + k).value = $(k).value + '%';
      $(k).disabled = !$('enabled').checked || (k === 'reaction_probability' && noReaction);
    }
    $('save').textContent = dirty ? '保存设置 · 未保存' : '保存设置';
    $('save').disabled = busy || state.problem;
  }

  function updateSidebar() {
    const { controls, limits, stats } = state;
    if (!dirty) {
      $('enabled').checked = controls.enabled;
      $('learning').checked = controls.learning;
      $('reaction_mode').value = controls.reaction_mode;
      for (const k of Object.keys(chances)) $(k).value = Math.round(controls[k] * 100);
    }
    updateControls();
    $('limits').textContent = `各私聊和群聊单独计时。同一会话间隔 ${limits.group_cooldown} 秒，其中对同一人间隔 ${limits.speaker_cooldown} 秒。每个会话每小时最多 ${limits.sticker_hourly} 张图，群内轻量互动最多 ${limits.reaction_hourly} 次。同图 ${limits.repeat_seconds / 3600} 小时内不重复。`;
    const muted = !state.reply || !controls.enabled || state.problem;
    $('status').textContent = muted ? '已暂停' : '已启用';
    $('status').classList.toggle('muted', muted);
    $('strategy').textContent = state.group_expression_enabled ?
      '群聊可以先图后文、先文后图，或在简短互动中单发表情。私聊仍在文字后配图。' :
      '当前使用旧版群聊策略，文字回复完成后再判断是否配图。';
    const count = reason => Object.entries(stats).reduce((n, [k, v]) => n + (k.endsWith('.' + reason) ? v : 0), 0);
    $('kpis').innerHTML = [
      ['图片', (stats['prepend.sent'] || 0) + (stats['append.sent'] || 0) + (stats['solo.sent'] || 0) + (stats['request.sent'] || 0) + (stats['repeat.sent'] || 0)],
      ['轻量互动', (stats['native.sent'] || 0) + (stats['quote.sent'] || 0)],
      ['需检查', count('upload_failed') + count('uncertain') + count('error')],
    ].map(([label, value]) => `<div><b>${esc(value)}</b><small>${label}</small></div>`).join('');
  }

  function scope(item) {
    if (item.source === 'repeated') {
      const status = item.state === 'pending' ? '审核通过后' : item.state === 'disabled' ? '重新启用后' : '';
      return `<span>${esc(charName(item.character))} · 来源群 ${esc(item.room)} · ${status}所有群可用，私聊不可用</span>`;
    }
    const where = item.room ? ` · 群 ${item.room}` : item.character ? ' · 私聊及所有群' : ' · 全角色';
    return `<span>${esc(charName(item.character) + where)}</span>`;
  }

  function card(item) {
    const built = item.source === 'builtin';
    const off = item.state === 'disabled';
    const id = esc(item.id);
    const label = esc(item.label || item.tag || '待标注表情');
    const choices = item.state === 'pending' ? ['approve', 'reject'] : [off ? 'enable' : 'disable'];
    if (item.state !== 'pending') {
      if (!built) choices.push('retag');
      choices.push('delete');
    }
    return `<div class="card${off ? ' off' : ''}">
      <button class="frame" data-id="${id}" data-action="view" aria-label="查看大图 ${label}">
        <img loading="lazy" alt="${label}" src="${imageUrl(item.id)}">
        <span class="pill">${esc(sources[item.source])}${item.format === 'gif' ? ' · GIF' : ''}${off ? ' · 已停用' : ''}</span>
      </button>
      <div class="info">
        <div class="between"><b>${label}</b>${built ? '' : `<span class="ref">${id}</span>`}</div>
        <div class="mini">${scope(item)}</div>${origin(item)}
        ${built ? '' : `<select aria-label="用途标签" id="tag-${id}" data-tag="${id}">${options(tagOptions(), '选择用途')}</select>`}
        ${built ? '' : `<input type="text" class="label-in" aria-label="人物或关键词备注" id="label-${id}" data-label="${id}" maxlength="48" placeholder="人物/关键词（如 有村麻央）">`}
        <div class="actions">${choices.map(action => button(action, item.id)).join('')}</div>
      </div>
    </div>`;
  }

  function discovery() {
    const target = $('role').value;
    if (target !== discoveryRole) {
      discoveryRole = target;
      $('file').value = '';
      $('album').value = albums.get(target) || '';
    }
    $('targetName').textContent = charName(target);
    const disabled = !target || !state.controls.learning;
    $('scan').disabled = $('upload').disabled = busy || disabled;
    const recent = state.recent.filter(it => it.character === target).map(it =>
      `<div class="entry"><strong>本群标记的表情</strong>${scope(it)}
        <button data-import="${esc(it.key)}">提取待审</button></div>`).join('');
    const web = state.web.filter(it => it.character === target).map(it =>
      `<div class="entry"><strong>${esc(it.label)}</strong><span class="pill">${esc(it.tag || '待标注')}</span>
        ${esc(charName(it.character))}${origin(it)}
        <button data-import="${esc(it.key)}"${disabled ? ' disabled' : ''}>获取待审</button></div>`).join('');
    return '<h3>群内发现</h3>' + (recent ? rows(recent) : empty('暂无近期表情',
      `只显示 QQ 标记的表情，短时引用 ${state.limits.reference_seconds} 秒后失效。`)) +
      '<h3>公开图集</h3>' + rows(web || '<div class="entry">没有符合条件的来源</div>');
  }

  function drawGrid(html) {
    // Same data on re-entry must not replace focused controls or reload thumbnails.
    if (html === lastMarkup) return;
    lastMarkup = html;
    grid.innerHTML = html;
  }

  function render() {
    if (!state) return;
    for (const el of $('nav').querySelectorAll('[data-tab]')) {
      el.setAttribute('aria-pressed', String(el.dataset.tab === tab));
    }
    const browsing = tab === 'pending' || tab === 'library';
    $('type').hidden = $('tag').hidden = !browsing;
    $('role').hidden = tab === 'log';
    $('logWindow').hidden = tab !== 'log' || !state.diagnostics?.persistent;
    $('logScope').hidden = tab !== 'log';
    const archive = state.diagnostics?.persistent && $('logWindow').value === 'history';
    $('importer').hidden = tab !== 'discover';
    $('notice').hidden = false;
    $('notice').classList.toggle('error', state.problem);
    $('notice').textContent = state.problem ? '索引异常。已停止发送和收录，请检查本地目录。' : ({
      pending: '审核通过才可从库中选用。同群复读只用当轮图片，无需审核。点击图片可放大，GIF 动图请看完一轮。核对用途、来源与使用权限后再通过。拒绝会删除文件并拦截重复投稿。',
      library: '优先使用本群已审核的表情，其次是角色专属表情。停用可恢复，删除会从当前表情库移除。',
      discover: state.controls.learning ? '不会向网络提交群聊、成员资料或聊天图片。重复素材会复用现有记录。' : '学习已暂停，请在发送设置中开启。',
      log: state.diagnostics?.problem ? '本地记录读写失败，仅展示当前内存中的决策。' :
        archive ? `本机保留最近 ${state.diagnostics.limit} 条决策，重启后可查看。历史不保存聊天正文、账号、群号或图片。` :
        '仅显示本次运行最近 100 条决策。群号和账号均已隐藏。',
    })[tab];
    $('headline').textContent = titles[tab];
    if (tab === 'discover') {
      drawGrid(discovery());
    } else if (tab === 'log') {
      const scope = $('logScope').value;
      const events = (archive ? state.diagnostics.events : state.events)
        .filter(event => !scope || event.channel === scope);
      drawGrid(events.length ? groupSummary(events) + rows(events.map(event => eventRow(event, state.limits)).join('')) :
        empty('暂无记录', '发生互动或跳过互动时，这里会显示原因。'));
    } else {
      const items = state.items.filter(it =>
        (it.state === 'pending') === (tab === 'pending') &&
        (!$('type').value || it.source === $('type').value) &&
        (!$('role').value || !it.character || it.character === $('role').value) &&
        (!$('tag').value || it.tag === $('tag').value));
      $('headline').textContent = `${tab === 'pending' ? '待审核' : '库内'} · ${items.length} 张`;
      drawGrid(items.map(card).join('') || empty('暂无匹配的表情', '可以更换筛选条件，或前往发现素材。'));
      for (const it of items) {
        const select = $('tag-' + it.id);
        if (select) select.value = drafts.get(it.id) ?? it.tag;
        const labelInput = $('label-' + it.id);
        if (labelInput) labelInput.value = labelDrafts.get(it.id) ?? (it.label || '');
      }
    }
  }

  function fillRole() {
    const roles = state.characters.map(c => [c.id, c.name]);
    if (tab === 'discover') {
      const valid = id => roles.some(([k]) => k === id);
      const preferred = [discoveryRole, listRole, state.web.find(it => valid(it.character))?.character];
      fill($('role'), roles, '', preferred.find(valid));
    } else {
      fill($('role'), roles, '全部角色', listRole);
    }
  }

  function applySnapshot(snapshot) {
    state = snapshot;
    const pending = state.items.filter(it => it.state === 'pending').length;
    $('pendingCount').textContent = state.problem ? '—' : pending;
    $('libraryCount').textContent = state.problem ? '—' : state.items.length - pending;
    for (const [id, tag] of drafts) {
      if (!state.items.some(it => it.id === id) || (tag && !state.tags.includes(tag))) drafts.delete(id);
    }
    for (const id of labelDrafts.keys()) {
      if (!state.items.some(it => it.id === id)) labelDrafts.delete(id);
    }
    const available = new Set(state.items.map(item => item.source));
    fill($('type'), Object.entries(sources).filter(([key]) => available.has(key)), '全部来源');
    fill($('tag'), tagOptions(), '全部用途');
    fillRole();
    updateSidebar();
    render();
    loadedPending = state.problem ? null : pending;
    onCount?.(loadedPending);
  }

  async function refresh() {
    const ticket = ++readId;
    $('refresh').disabled = true;
    try {
      const snapshot = await request();
      if (ticket !== readId) return;
      $('error').hidden = true;
      // Never replace the review target, its consent checkbox or its focus mid-dialog.
      if (dialog.open) deferred = snapshot;
      else applySnapshot(snapshot);
    } catch (error) {
      if (ticket !== readId) return;
      $('error').textContent = error.message || '读取表情失败，请重试。';
      $('error').hidden = false;
      if (!state) $('headline').textContent = '暂时无法读取表情';
    } finally {
      if (ticket === readId) $('refresh').disabled = false;
    }
  }

  async function run(trigger, work) {
    if (busy || !state) return;
    busy = true;
    trigger.disabled = true;
    try {
      const message = await work();
      await refresh();
      toast(message || '已完成');
    } catch (error) {
      if (dialog.open) {
        $('dialogError').textContent = error.message;
        $('dialogError').hidden = false;
      } else toast(error.message);
    } finally {
      busy = false;
      trigger.disabled = false;
      updateControls();
      if (tab === 'discover') $('scan').disabled = $('upload').disabled = !state.controls.learning || !$('role').value;
    }
  }

  function inspect(item, action) {
    if (!item || busy || dialog.open) return;
    const tag = $('tag-' + item.id)?.value || '';
    const label = $('label-' + item.id)?.value ?? item.label ?? '';
    const approve = action === 'approve';
    const view = action === 'view';
    if (approve && !tag) {
      $('tag-' + item.id)?.focus();
      return toast('请先选择用途标签');
    }
    if (action === 'retag' && !tag && label === (item.label || '')) {
      $('tag-' + item.id)?.focus();
      return toast('请先选择用途标签或修改备注');
    }
    $('dlgtitle').textContent = view ? '查看表情' : `${actions[action]}表情 · ${tag || item.tag || '待标注'}`;
    $('meta').innerHTML = scope(item) + '　' + origin(item);
    $('prompt').textContent = ({
      approve: item.source === 'repeated'
        ? `通过后，${charName(item.character)} 可以在所有群发送这张「${tag}」表情。请确认有权跨群使用。`
        : `仅在以上范围内启用，使用标签「${tag}」。`,
      reject: '将删除这张待审图片并阻止相同内容再次提交。',
      delete: item.source === 'builtin'
        ? '将从当前表情库删除这张通用图。重启后也不会恢复。若只想临时关闭，请使用停用。'
        : '将删除本地图片及收录记录，无法撤销。',
      disable: '停用后不会再选用这张图片，可在库内重新启用。',
      enable: `将按原标签「${item.tag}」恢复使用。`,
      retag: `将用途改为「${tag}」。`,
    })[action] || '';
    $('dialogError').hidden = true;
    $('agreement').hidden = !approve;
    $('agree').checked = false;
    $('agree').disabled = true;
    $('commit').disabled = approve;
    $('commit').hidden = view;
    $('commit').textContent = '确认' + (actions[action] || '');
    $('large').onload = () => { if (approve && !busy) $('agree').disabled = false; };
    $('large').onerror = () => {
      $('dialogError').textContent = '无法加载这张表情，请刷新后核对。';
      $('dialogError').hidden = false;
      $('agree').disabled = true;
      if (approve) $('commit').disabled = true;
    };
    $('large').src = imageUrl(item.id);
    $('commit').onclick = async () => {
      if (view || busy || (approve && (!$('agree').checked || $('agree').disabled))) return;
      $('close').disabled = $('agree').disabled = true;
      await run($('commit'), async () => {
        await request('/review', {
          id: item.id, action, tag: approve || action === 'retag' ? tag : '',
          label: approve || action === 'retag' ? label : null,
          confirmed: $('agree').checked,
        });
        drafts.delete(item.id);
        labelDrafts.delete(item.id);
        deferred = null;
        dialog.close();
        return '已' + actions[action];
      });
      $('close').disabled = $('agree').disabled = false;
      if (dialog.open && approve) $('commit').disabled = !$('agree').checked;
    };
    dialog.showModal();
  }

  $('agree').onchange = () => { $('commit').disabled = !$('agree').checked; };
  $('close').onclick = () => dialog.close();
  dialog.oncancel = event => { if (busy) event.preventDefault(); };
  dialog.onclose = () => {
    if (dialog.open) return;
    $('large').onload = $('large').onerror = null;
    $('large').removeAttribute('src');
    if (deferred) {
      const snapshot = deferred;
      deferred = null;
      applySnapshot(snapshot);
    }
  };
  $('nav').onclick = event => {
    const next = event.target.closest('[data-tab]')?.dataset.tab;
    if (!state || !next || next === tab) return;
    tab = next;
    fillRole();
    render();
  };
  $('type').onchange = $('tag').onchange = $('logWindow').onchange = $('logScope').onchange = render;
  $('role').onchange = () => {
    if (tab !== 'discover') {
      listRole = $('role').value;
      // An explicit list filter takes precedence over a previous discovery visit.
      if (listRole && listRole !== discoveryRole) discoveryRole = '';
    }
    render();
  };
  $('album').oninput = () => albums.set(discoveryRole, $('album').value);
  $('refresh').onclick = refresh;
  $('autoLabel').onclick = () => run($('autoLabel'), async () => {
    const res = await request('/auto-label', {});
    return `已自动标注 ${res.updated} 张（共 ${res.total_labeled} 张有备注）`;
  });
  $('settings').oninput = () => {
    if (!state) return;
    dirty = true;
    revision++;
    updateControls();
  };
  $('save').onclick = () => run($('save'), async () => {
    const savedRevision = revision;
    const controls = {
      enabled: $('enabled').checked,
      learning: $('learning').checked,
      reaction_mode: $('reaction_mode').value,
    };
    for (const key of Object.keys(chances)) controls[key] = Number($(key).value) / 100;
    await request('/controls', controls);
    if (savedRevision === revision) dirty = false;
    return '已保存，立即生效';
  });
  grid.oninput = event => {
    const id = event.target.dataset.label;
    if (id) labelDrafts.set(id, event.target.value);
  };
  grid.onchange = event => {
    const id = event.target.dataset.tag;
    if (id) drafts.set(id, event.target.value);
  };
  grid.onclick = event => {
    const trigger = event.target.closest('button');
    if (!trigger || !state) return;
    const { action, id } = trigger.dataset;
    if (action) return inspect(state.items.find(it => it.id === id), action);
    if (trigger.dataset.import) run(trigger, async () => {
      const result = await request('/import', { key: trigger.dataset.import });
      return (result.state === 'pending' ? '已在待审核列表中' : '表情库中已有这张图') + ' · ' + result.id;
    });
  };
  $('scan').onclick = () => run($('scan'), async () => {
    const url = $('album').value.trim();
    if (!url) throw Error('请先粘贴公开图集地址');
    const result = await request('/search', { url, character: $('role').value });
    return `找到 ${result.count} 个公开候选`;
  });
  $('upload').onclick = () => run($('upload'), async () => {
    const file = $('file').files[0];
    if (!file) throw Error('请先选择静态图片或 GIF 动图');
    if (file.size > state.limits.max_bytes) {
      throw Error('文件太大，单张图片不能超过 ' + state.limits.max_bytes.toLocaleString() + ' 字节');
    }
    const result = await request('/upload?character=' + encodeURIComponent($('role').value), file);
    if ($('file').files[0] === file) $('file').value = '';
    return '已处理 · ' + result.id;
  });

  const workshop = {
    activate: refresh, refresh,
    get pendingCount() { return loadedPending; },
  };
  instances.set(host, workshop);
  return workshop;
}
