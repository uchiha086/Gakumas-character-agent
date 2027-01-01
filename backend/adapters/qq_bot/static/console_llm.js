
// ---------------- Multi-provider LLM API / Routing / OpenCode config ----------------
const LLM_PRESETS = {
  deepseek: { id: 'deepseek', name: 'DeepSeek', api_format: 'openai_chat', base_url: 'https://api.deepseek.com', model: 'deepseek-chat' },
  opencode_go: { id: 'opencode-go', name: 'OpenCode Go', api_format: 'opencode_zen', base_url: 'https://opencode.ai/zen/go/v1', model: '' },
  opencode_zen: { id: 'opencode', name: 'OpenCode Zen', api_format: 'opencode_zen', base_url: 'https://opencode.ai/zen/v1', model: 'claude-sonnet-4-5' },
  openai: { id: 'openai', name: 'OpenAI', api_format: 'openai_responses', base_url: 'https://api.openai.com/v1', model: 'gpt-4o' },
  anthropic: { id: 'anthropic', name: 'Anthropic', api_format: 'anthropic', base_url: 'https://api.anthropic.com', model: 'claude-sonnet-4-5' },
};
const LLM_SLOT_DEFS = [
  ['dialogue_generator', '主对话 (dialogue_generator)'],
  ['understanding', '前置理解 (understanding)'],
  ['post_turn_analyzer', '后处理 (post_turn_analyzer)'],
  ['router', '路由 (router)'],
  ['planner_and_tools', '工具规划 (planner_and_tools)'],
  ['critic_gate', '审核 (critic_gate)'],
  ['canon_selector', '剧情精排 (canon_selector)'],
];
let llmState = null;
let llmModeBusy = false;
let llmSelectedProviderId = 'deepseek';
let llmDraftModels = [];
let llmParsedProviders = [];

const LLM_FACT_MODES = {
  off:['关闭', '不执行新版事实检查。'],
  observe:['只记录', '记录证据缺口及可疑说法，不改变生成与发送。'],
  guide:['证据提示', '向角色提示哪些部分有依据，保留原本的表达方式。'],
  balanced:['平衡校验', '保留角色互动和自然语气，只对高风险事实做局部处理。'],
  enforce:['局部校验', '在支持的入口处理缺乏依据的具体断言，保留其他表达。'],
};

function llmReliabilityControls() {
  const mode = llmState?.reliability_mode;
  const known = Object.hasOwn(LLM_FACT_MODES, mode);
  for (const id of Object.keys(LLM_FACT_MODES)) {
    const button = document.getElementById('llmReliability-' + id);
    button.disabled = llmModeBusy || !known || !llmState?.reliability_switchable || mode === id;
    button.ariaPressed = String(mode === id);
    button.className = mode === id ? 'primary sm' : 'sm';
  }
  const badge = document.getElementById('llmReliabilityBadge');
  badge.textContent = known ? '当前 · ' + LLM_FACT_MODES[mode][0] : (llmModeBusy ? '读取中' : '状态未知');
  badge.className = 'badge ' + (known && mode !== 'off' ? 'info' : 'warn');
  document.getElementById('llmReliabilityResult').textContent = known
    ? LLM_FACT_MODES[mode][1] + (llmState.reliability_switchable ? '' : '当前服务不可切换。')
    : '请重新读取配置。';
}

function llmSwitchReliability(mode) {
  if (!llmModeBusy && llmState?.reliability_switchable && Object.hasOwn(LLM_FACT_MODES, mode)
      && Object.hasOwn(LLM_FACT_MODES, llmState.reliability_mode) && mode !== llmState.reliability_mode)
    return llmRequestMode(undefined, undefined, mode);
}

const LLM_SEARCH_CHOICES = ['free', 'official', 'fusion', 'deep', 'auto'];
const LLM_SEARCH_NAMES = {
  free:'免费公共搜索', official:'官方搜索', fusion:'融合搜索', deep:'深度研究',
  auto:'跟随模型', legacy:'标准联网研究', disabled:'已关闭',
};

function llmSearchName(st) {
  return LLM_SEARCH_NAMES[st.effective_search_strategy] ||
    (st.search_mode === 'disabled' ? '已关闭' : st.search_mode === 'public' ? '免费公共搜索' : '标准联网研究');
}

function llmCanSwitchSearch(strategy) {
  return !llmModeBusy && !!llmState?.search_switchable && LLM_SEARCH_CHOICES.includes(strategy) &&
    llmState.search_strategy !== strategy &&
    (strategy === 'auto' || strategy === 'free' ||
      (llmState.search_enabled !== false && llmState.official_search_available === true));
}

function llmSearchControls() {
  for (const id of LLM_SEARCH_CHOICES) {
    const button = document.getElementById('llmSearch-' + id);
    const selected = id === llmState?.search_strategy;
    button.disabled = !llmCanSwitchSearch(id);
    button.ariaPressed = String(selected);
    button.className = selected ? 'primary sm' : 'sm';
  }
  const badge = document.getElementById('llmSearchBadge');
  const status = document.getElementById('llmSearchResult');
  if (!llmState) {
    badge.textContent = llmModeBusy ? '读取中' : '状态未知';
    badge.className = 'badge warn';
    status.textContent = '请重新读取配置。';
    return;
  }
  badge.textContent = '当前 · ' + llmSearchName(llmState);
  const hints = ['已选 · ' + (LLM_SEARCH_NAMES[llmState.search_strategy] || '跟随模型')];
  const unavailable = !llmState.official_search_available;
  const paused = llmState.search_strategy === 'official' && unavailable;
  const disabled = llmState.search_enabled === false ||
    (llmState.effective_search_strategy === 'disabled' && !paused);
  if (disabled) hints.push('全局联网已关闭');
  else if (paused) hints.push('官方搜索已暂停，可切换至免费搜索');
  if (!llmState.search_switchable) hints.push('当前服务不可切换搜索策略');
  if (unavailable) {
    hints.push('官方搜索不可用，请检查本机 DEEPSEEK_API_KEY');
    if (!disabled && ['fusion','deep'].includes(llmState.search_strategy)) hints.push('已降级，由免费来源兜底');
  }
  badge.className = 'badge ' + (disabled || (unavailable &&
    ['official','fusion','deep'].includes(llmState.search_strategy)) ? 'warn' : 'ok');
  status.textContent = hints.join(' · ');
}

function llmCanEdit() {
  return !!llmState && !llmModeBusy && !llmState.opencode_only;
}

function llmModeControls() {
  llmSearchControls();
  llmReliabilityControls();
  const only = !!llmState?.opencode_only;
  const btn = document.getElementById('llmModeToggle');
  btn.textContent = only ? '切回混合模式' : '启用 OpenCode Only';
  btn.disabled = llmModeBusy || (!only && !llmState?.opencode_available);
  document.getElementById('llmModeRefresh').disabled = llmModeBusy;
  document.querySelectorAll('#ops-llm [data-llm-editor]').forEach(el => {
    el.style.display = only ? 'none' : '';
  });
  document.querySelectorAll('#ops-llm [data-llm-editor] fieldset').forEach(el => {
    el.disabled = !llmCanEdit();
  });
}

function llmRenderMode(st) {
  const badge = document.getElementById('llmModeBadge');
  badge.textContent = st.opencode_only ? 'OpenCode Only' : '混合模式';
  badge.className = 'badge ' + (st.opencode_only ? 'ok' : 'info');
  const hints = [st.supports_hot_reload ? '支持热更新' : '配置更改需重启后生效'];
  if (!st.opencode_available) {
    hints.push(st.opencode_only ? 'OpenCode Go 当前不可用，可切回混合模式' : '请先在下方配置并保存 OpenCode Go');
  }
  document.getElementById('llmModeResult').textContent = hints.join(' · ');
  const rows = LLM_SLOT_DEFS.map(([slot, label]) => [label.split(' ')[0], st.effective_models?.[slot]]);
  rows.splice(2, 0, ['理解备用', st.fallback_model]);
  rows.push(['识图', st.vision_model], ['联网', llmSearchName(st)]);
  document.getElementById('llmModeSummary').innerHTML = rows.map(([name, model]) =>
    '<div class="ops-hint" style="overflow-wrap:anywhere"><b>' + esc(name) + '</b> · ' + esc(model || '未配置') + '</div>'
  ).join('');
  llmModeControls();
}

function llmFindProvider(id) {
  return ((llmState && llmState.providers) || []).find(p => p.id === id) || null;
}

function llmToggleKeyVisibility(btn) {
  const inp = document.getElementById('llmApiKey');
  const show = inp.type === 'password';
  inp.type = show ? 'text' : 'password';
  btn.textContent = show ? '隐藏' : '显示';
}

function llmRenderSlotVisibility() {
  const mode = document.getElementById('llmSlotMode').value;
  document.getElementById('llmPerSlotBox').hidden = mode !== 'per_slot';
}

function llmReadHeadersJson() {
  const raw = (document.getElementById('llmHeadersJson').value || '').trim();
  if (!raw) return {};
  const obj = JSON.parse(raw);
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) throw new Error('Headers 必须是 JSON 对象');
  return obj;
}

function llmRenderActiveModelList(models, preferred) {
  llmDraftModels = Array.from(new Set((models || []).map(x => String(x || '').trim()).filter(Boolean)));
  document.getElementById('llmActiveModelList').innerHTML =
    llmDraftModels.map(m => `<option value="${esc(m)}"></option>`).join('');
  const sel = document.getElementById('llmProbeModelSelect');
  if (sel) {
    const head = llmDraftModels.length
      ? `（共 ${llmDraftModels.length} 个模型，点此选择）`
      : '（暂无，请点「拉取模型列表」）';
    sel.innerHTML = `<option value="">${head}</option>` +
      llmDraftModels.map(m => `<option value="${esc(m)}">${esc(m)}</option>`).join('');
    if (preferred && llmDraftModels.includes(preferred)) sel.value = preferred;
  }
  const allDl = document.getElementById('llmAllModelList');
  if (allDl) {
    const provModels = ((llmState && llmState.providers) || []).flatMap(p => p.saved_models || []);
    const merged = Array.from(new Set(provModels.concat(llmDraftModels)));
    allDl.innerHTML = merged.map(m => `<option value="${esc(m)}"></option>`).join('');
  }
}

function llmSelectProvider(id, isNew) {
  llmSelectedProviderId = id;
  const p = isNew ? null : llmFindProvider(id);
  document.getElementById('llmProviderId').value = p ? p.id : (isNew ? '' : id);
  document.getElementById('llmProviderId').readOnly = !!(p && p.builtin);
  document.getElementById('llmProviderName').value = p ? (p.name || p.id) : '';
  document.getElementById('llmApiFormat').value = p ? p.api_format : 'openai_chat';
  document.getElementById('llmBaseUrl').value = p ? (p.base_url || '') : '';
  document.getElementById('llmApiKey').value = '';
  document.getElementById('llmApiKey').placeholder = p && p.has_api_key
    ? `已设置（${p.api_key_masked}，留空保留）` : '请输入 API Key (sk-...)';
  const mb = document.getElementById('llmKeyMaskBadge');
  mb.textContent = p && p.has_api_key
    ? `${p.api_key_source === 'stored' ? '已保存' : '来自 .env'} · ${p.api_key_masked}` : '未设置';
  mb.className = 'badge ' + (p && p.has_api_key ? 'ok' : 'warn');
  document.getElementById('llmHeadersJson').value =
    p && p.headers && Object.keys(p.headers).length ? JSON.stringify(p.headers) : '';
  const models = p ? (p.saved_models || []) : [];
  llmRenderActiveModelList(models, models[0] || '');
  document.getElementById('llmProbeModel').value = models[0] || '';
  document.getElementById('llmDeleteProviderBtn').hidden = !(p && !p.builtin);
  llmRenderProviderTabs();
}

function llmRenderProviderTabs() {
  const box = document.getElementById('llmProviderTabs');
  const provs = (llmState && llmState.providers) || [];
  const activeSet = new Set((llmState && llmState.active_providers) || []);
  box.innerHTML = provs.map(p => {
    const cls = p.id === llmSelectedProviderId ? 'primary sm' : 'sm';
    const dot = activeSet.has(p.id) ? '● ' : '';
    return `<button type="button" class="${cls}" data-provider-id="${esc(p.id)}" onclick="llmSelectProvider(this.dataset.providerId, false)">${dot}${esc(p.name || p.id)} (${esc(p.id)})</button>`;
  }).join('') + `<button type="button" class="sm" onclick="llmSelectProvider('', true)">+ 新增供应商</button>`;
}

function llmRenderRoutingGrid() {
  const provs = (llmState && llmState.providers) || [];
  const defSel = document.getElementById('llmDefaultProvider');
  defSel.innerHTML = provs.map(p => `<option value="${esc(p.id)}">${esc(p.name || p.id)} (${esc(p.id)})</option>`).join('');
  defSel.value = (llmState && llmState.default_provider) || 'deepseek';

  const allModels = Array.from(new Set(provs.flatMap(p => p.saved_models || [])));
  document.getElementById('llmAllModelList').innerHTML =
    allModels.map(m => `<option value="${esc(m)}"></option>`).join('');

  const slotProvs = (llmState && llmState.slot_providers) || {};
  const slots = (llmState && llmState.slots) || {};
  const provOpts = provs.map(p => `<option value="${esc(p.id)}">${esc(p.id)}</option>`).join('');
  const box = document.getElementById('llmPerSlotBox');
  box.innerHTML = LLM_SLOT_DEFS.map(([k, label]) => {
    const curProv = slotProvs[k] || defSel.value;
    const curModel = slots[k] || '';
    const opts = provOpts.replace(`value="${esc(curProv)}"`, `value="${esc(curProv)}" selected`);
    return `<div class="row" style="gap:6px;flex-wrap:wrap;align-items:center;">
      <span class="ops-label" style="min-width:190px;margin:0;">${esc(label)}</span>
      <select id="llmSlotProv_${k}" class="ops-select" style="width:130px;">${opts}</select>
      <input id="llmSlot_${k}" list="llmAllModelList" class="ops-input" style="flex:1;min-width:160px;" value="${esc(curModel)}" placeholder="留空则用主模型"/>
    </div>`;
  }).join('');
}

function llmRenderState(st) {
  llmState = st;
  document.getElementById('llmModeError').hidden = true;
  document.getElementById('llmSearchError').hidden = true;
  llmRenderMode(st);
  if (st.opencode_only) {
    llmParsedProviders = [];
    for (const id of ['llmApiKey', 'llmHeadersJson', 'llmOpenCodeInput']) document.getElementById(id).value = '';
    document.getElementById('llmOpenCodeProviderSel').hidden = true;
    document.getElementById('llmOpenCodeStatus').textContent = '';
    return;
  }
  const activeCount = (st.active_providers || []).length;
  const status = document.getElementById('llmStatusBadge');
  status.textContent = activeCount > 1
    ? `多供应商并行 (${st.active_providers.join(' + ')})`
    : (st.enabled ? `已启用 · ${st.default_provider}` : '使用默认 (.env)');
  status.className = 'badge ' + (activeCount > 1 || st.enabled ? 'ok' : 'info');
  const reload = document.getElementById('llmReloadBadge');
  reload.textContent = st.supports_hot_reload ? '热更新就绪' : '重启后生效';
  reload.className = 'badge ' + (st.supports_hot_reload ? 'ok' : 'warn');
  document.getElementById('llmSlotMode').value = st.slot_mode || 'per_slot';
  document.getElementById('llmUnifiedModel').value = st.unified_model || '';
  document.getElementById('llmKeepDeepseekExtras').checked = !!st.keep_deepseek_for_research_and_vision;
  if (!llmFindProvider(llmSelectedProviderId)) llmSelectedProviderId = st.default_provider || 'deepseek';
  llmRenderRoutingGrid();
  llmRenderSlotVisibility();
  llmSelectProvider(llmSelectedProviderId, false);
}

function llmLoadConfig() {
  document.getElementById('llmReliabilityError').hidden = true;
  return llmRequestMode();
}

function llmSwitchMode() {
  if (!llmState || (!llmState.opencode_only && !llmState.opencode_available)) return;
  return llmRequestMode(!llmState.opencode_only);
}

function llmSwitchSearch(strategy) {
  if (llmCanSwitchSearch(strategy)) return llmRequestMode(undefined, strategy);
}

async function llmRequestMode(target, strategy, mode) {
  if (llmModeBusy) return;
  const search = strategy !== undefined;
  const policy = mode !== undefined;
  const switching = target !== undefined || search || policy;
  const panel = policy ? 'llmReliability' : search ? 'llmSearch' : 'llmMode';
  const error = document.getElementById(panel + 'Error');
  error.hidden = true;
  error.textContent = '';
  llmModeBusy = true;
  llmModeControls();
  const badge = document.getElementById(panel + 'Badge');
  badge.textContent = switching ? '切换中…' : '读取中…';
  try {
    const r = switching ? await fetch('/api/qq/ops/llm/' + (policy ? 'reliability' : search ? 'search-mode' : 'mode'), {
      method: 'POST', headers: {'Content-Type': 'application/json', 'X-QQ-Console': policy ? 'reliability' : 'llm'},
      body: JSON.stringify(policy ? {mode} : search ? {strategy} : {opencode_only: target}),
    }) : await fetch('/api/qq/ops/llm/config', {cache: 'no-store'});
    const data = await r.json();
    if (switching && (r.status === 400 || (policy && r.status === 403))) {
      llmRenderMode(llmState);
      error.textContent = typeof data.detail === 'string' ? data.detail : '切换失败，请检查供应商配置。';
      error.hidden = false;
      return;
    }
    if (!r.ok || typeof data.opencode_only !== 'boolean') throw new Error();
    if (search && data.search_strategy !== strategy) throw new Error();
    if (policy && data.reliability_mode !== mode) throw new Error();
    // Search and reliability changes must leave unfinished provider edits intact.
    if ((search || policy) && data.opencode_only === llmState.opencode_only) {
      llmState = data;
      llmRenderMode(data);
    } else llmRenderState(data);
    if (policy) toast('事实检查已更新 · ' + LLM_FACT_MODES[mode][0]);
    else if (search) toast('搜索策略已保存 · ' + llmSearchName(data));
    else if (switching) toast(badge.textContent + (data.supports_hot_reload ? ' 已热生效' : ' 已保存，重启后生效'));
  } catch {
    llmState = null;
    document.getElementById('llmModeBadge').textContent = '状态未知';
    document.getElementById('llmModeBadge').className = 'badge warn';
    document.getElementById('llmModeSummary').innerHTML = '';
    document.getElementById('llmModeResult').textContent = '';
    error.textContent = policy ? '无法确认事实检查设置，请重新读取配置。'
      : search ? '无法确认搜索策略，请重新读取配置。' : '无法确认模型调用模式，请重新读取配置。';
    error.hidden = false;
  } finally {
    llmModeBusy = false;
    llmModeControls();
  }
}

function llmCollectProviderDraft() {
  return {
    id: (document.getElementById('llmProviderId').value || '').trim(),
    name: (document.getElementById('llmProviderName').value || '').trim(),
    api_format: document.getElementById('llmApiFormat').value,
    base_url: (document.getElementById('llmBaseUrl').value || '').trim(),
    api_key: document.getElementById('llmApiKey').value || '',
    headers: llmReadHeadersJson(),
    saved_models: llmDraftModels,
    model: (document.getElementById('llmProbeModel').value || '').trim(),
  };
}

// Finish any pending edit, probe or discovery before allowing a mode switch.
async function llmEditRequest(path, payload, method = 'POST') {
  llmModeBusy = true;
  llmModeControls();
  try {
    const headers = {'X-QQ-Console': 'llm'};
    if (payload !== undefined) headers['Content-Type'] = 'application/json';
    const options = payload === undefined ? {method, headers} : {
      method, headers, body: JSON.stringify(payload),
    };
    const r = await fetch('/api/qq/ops/llm/' + path, options);
    const data = await r.json().catch(() => ({}));
    if (r.status === 409) {
      llmState = null;
      document.getElementById('llmModeBadge').textContent = '配置已变更';
      document.getElementById('llmModeSummary').innerHTML = '';
      document.getElementById('llmModeResult').textContent = '请重新读取配置。';
    }
    return [r, data];
  } catch {
    return [{ok:false}, {detail:'请求失败，请检查连接后重新读取配置。'}];
  } finally {
    llmModeBusy = false;
    llmModeControls();
  }
}

function llmApplyPreset(name) {
  const p = LLM_PRESETS[name];
  if (!p) return;
  llmSelectedProviderId = p.id;
  document.getElementById('llmProviderId').value = p.id;
  document.getElementById('llmProviderId').readOnly = p.id === 'deepseek';
  document.getElementById('llmProviderName').value = p.name;
  document.getElementById('llmApiFormat').value = p.api_format;
  document.getElementById('llmBaseUrl').value = p.base_url;
  document.getElementById('llmProbeModel').value = p.model;
  if (p.model) {
    toast('已填入预设 ' + p.name + '，请填写 API Key 后测试或点击「保存此供应商」');
  } else {
    toast('已填入预设 ' + p.name + '，请填写 API Key 后点击「拉取模型列表」选择可用模型');
  }
}

async function llmSaveProvider() {
  if (!llmCanEdit()) return;
  let payload;
  try { payload = llmCollectProviderDraft(); } catch (e) { toast(e.message, true); return; }
  const [r, data] = await llmEditRequest('providers', payload);
  if (!r.ok) { toast(data.detail || '保存供应商失败', true); return; }
  llmSelectedProviderId = payload.id || llmSelectedProviderId;
  llmRenderState(data);
  toast('已保存供应商 ' + llmSelectedProviderId);
}

async function llmDeleteProvider() {
  if (!llmCanEdit()) return;
  const pid = (document.getElementById('llmProviderId').value || '').trim();
  if (!pid || pid === 'deepseek') return;
  if (!window.confirm(`确定删除供应商「${pid}」？相关槽位将自动切回 deepseek。`)) return;
  const [r, data] = await llmEditRequest('providers/' + encodeURIComponent(pid), undefined, 'DELETE');
  if (!r.ok) { toast(data.detail || '删除失败', true); return; }
  llmSelectedProviderId = 'deepseek';
  llmRenderState(data);
  toast('已删除供应商 ' + pid);
}

function llmApplyRecommendedSplit() {
  const provs = (llmState && llmState.providers) || [];
  const other = provs.find(p => p.id !== 'deepseek');
  if (!other) { toast('请先新增并保存 OpenCode 或其他第三方供应商', true); return; }
  document.getElementById('llmSlotMode').value = 'per_slot';
  llmRenderSlotVisibility();
  const otherModel = (other.saved_models && other.saved_models[0]) || '';
  for (const [k] of LLM_SLOT_DEFS) {
    const provSel = document.getElementById('llmSlotProv_' + k);
    const modInp = document.getElementById('llmSlot_' + k);
    if (!provSel || !modInp) continue;
    if (k === 'dialogue_generator') {
      provSel.value = other.id;
      if (otherModel) modInp.value = otherModel;
    } else {
      provSel.value = 'deepseek';
      modInp.value = 'deepseek-chat';
    }
  }
  toast(`已填入推荐分工：主对话→${other.id}，理解/后处理等→deepseek，点击「保存分工并热生效」应用`);
}

async function llmSaveRouting() {
  if (!llmCanEdit()) return;
  const slots = {};
  const slot_providers = {};
  for (const [k] of LLM_SLOT_DEFS) {
    const pv = document.getElementById('llmSlotProv_' + k);
    const mv = document.getElementById('llmSlot_' + k);
    if (pv && pv.value) slot_providers[k] = pv.value;
    if (mv && mv.value.trim()) slots[k] = mv.value.trim();
  }
  const payload = {
    slot_mode: document.getElementById('llmSlotMode').value,
    default_provider: document.getElementById('llmDefaultProvider').value,
    unified_model: (document.getElementById('llmUnifiedModel').value || '').trim(),
    slots,
    slot_providers,
    keep_deepseek_for_research_and_vision: document.getElementById('llmKeepDeepseekExtras').checked,
  };
  const [r, data] = await llmEditRequest('routing', payload);
  if (!r.ok) { toast(data.detail || '保存分工失败', true); return; }
  llmRenderState(data);
  toast(data.supports_hot_reload ? '多供应商分工已热生效' : '分工已保存（重启后生效）');
}

async function llmTestConnection() {
  if (!llmCanEdit()) return;
  const box = document.getElementById('llmProbeResult');
  let payload;
  try { payload = llmCollectProviderDraft(); payload.provider_id = payload.id; } catch (e) { box.textContent = '配置格式有误：' + e.message; return; }
  box.textContent = '正在测试连通性…';
  const [r, data] = await llmEditRequest('test', payload);
  if (!r.ok) { box.textContent = '测试失败：' + (data.detail || r.status); return; }
  if (data.ok) {
    box.textContent = `连通成功！延迟 ${data.latency_ms} ms · 协议 ${data.api_format} · 模型 ${data.model} · 回复：${data.reply_preview || '(空)'}`;
    toast('API 连通成功');
  } else {
    box.textContent = `连通失败（${data.latency_ms} ms）：${data.error || '未知错误'}`;
    toast('API 连通失败', true);
  }
}

async function llmFetchModels() {
  if (!llmCanEdit()) return;
  const box = document.getElementById('llmProbeResult');
  let payload;
  try { payload = llmCollectProviderDraft(); payload.provider_id = payload.id; } catch (e) { box.textContent = '配置格式有误：' + e.message; return; }
  box.textContent = '正在拉取模型列表…';
  const [r, data] = await llmEditRequest('models', payload);
  if (!r.ok) { box.textContent = '拉取失败：' + (data.detail || r.status); return; }
  if (data.ok) {
    const modelInp = document.getElementById('llmProbeModel');
    const curVal = (modelInp.value || '').trim();
    const nextVal = (data.models.length && (!curVal || !data.models.includes(curVal)))
      ? data.models[0] : curVal;
    llmRenderActiveModelList(data.models, nextVal);
    if (nextVal !== curVal) {
      modelInp.value = nextVal;
      const sel = document.getElementById('llmProbeModelSelect');
      if (sel && data.models.includes(nextVal)) sel.value = nextVal;
    }
    const preview = data.models.slice(0, 5).join(', ') + (data.models.length > 5 ? ' …' : '');
    box.textContent = `已拉取 ${data.fetched_count} 个模型（列表共 ${data.models.length} 个）：${preview}。可直接从上方下拉框选择，保存此供应商后可于分工下拉使用。`;
    toast(`已拉取 ${data.fetched_count} 个模型`);
  } else {
    box.textContent = '拉取模型列表失败（可手动填写模型名）：' + (data.error || '');
  }
}

async function llmResetConfig() {
  if (!llmCanEdit()) return;
  if (!window.confirm('确定清除全部自定义供应商与分工，恢复 .env / pipeline.config.yaml 默认值？')) return;
  const [r, data] = await llmEditRequest('reset');
  if (!r.ok) { toast(data.detail || '恢复失败', true); return; }
  llmSelectedProviderId = 'deepseek';
  llmRenderState(data);
  toast('已恢复默认配置');
}

function llmApplyParsedProvider(idx) {
  const p = llmParsedProviders[idx];
  if (!p) return;
  const pid = p.id || 'opencode';
  llmSelectedProviderId = pid;
  document.getElementById('llmProviderId').value = pid;
  document.getElementById('llmProviderId').readOnly = false;
  document.getElementById('llmProviderName').value = p.name || pid;
  document.getElementById('llmApiFormat').value = p.api_format || 'openai_chat';
  document.getElementById('llmBaseUrl').value = p.base_url || '';
  if (p.api_key) document.getElementById('llmApiKey').value = p.api_key;
  document.getElementById('llmHeadersJson').value =
    p.headers && Object.keys(p.headers).length ? JSON.stringify(p.headers) : '';
  const mids = (p.models || []).map(m => m.id);
  llmRenderActiveModelList(mids);
  if (p.default_model) document.getElementById('llmProbeModel').value = p.default_model;
  document.getElementById('llmDeleteProviderBtn').hidden = true;
  const envHint = p.env_vars && p.env_vars.length ? `（Key 引用环境变量：${p.env_vars.join(', ')}）` : '';
  document.getElementById('llmOpenCodeStatus').textContent =
    `已填入 ${p.name || pid}（ID=${pid}，协议 ${p.api_format}，${mids.length} 个模型）${envHint}，请点击「保存此供应商」与 DeepSeek 并存。`;
}

async function llmParseOpenCode() {
  if (!llmCanEdit()) return;
  const raw = (document.getElementById('llmOpenCodeInput').value || '').trim();
  const status = document.getElementById('llmOpenCodeStatus');
  if (!raw) { status.textContent = '请先粘贴 OpenCode JSON/JSONC 配置。'; return; }
  const [r, data] = await llmEditRequest('parse-opencode', {raw_text: raw});
  if (!r.ok) { status.textContent = data.detail || '解析失败'; return; }
  llmParsedProviders = data.providers || [];
  const sel = document.getElementById('llmOpenCodeProviderSel');
  if (llmParsedProviders.length > 1) {
    sel.innerHTML = llmParsedProviders.map((p, i) => `<option value="${i}">${esc(p.name || p.id)} (${esc(p.id)})</option>`).join('');
    sel.hidden = false;
  } else {
    sel.hidden = true;
  }
  llmApplyParsedProvider(0);
  toast('已解析 OpenCode 配置');
}
