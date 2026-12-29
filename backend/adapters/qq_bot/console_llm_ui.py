"""HTML and JS fragments for multi-provider console LLM API, routing & OpenCode import panel."""

LLM_SETTINGS_HTML = r"""
    <div class="ops-grid" id="ops-llm" data-ops-section hidden>
      <p class="ops-notice"><b>模型与 API 配置（多供应商并发）</b> 可同时配置 <code>DeepSeek</code>、<code>OpenCode Zen</code>、OpenAI、Anthropic 等多个 API，并按槽位分配不同供应商同时工作。配置写入本地 <code>data/qq_llm_provider.json</code>，Key 始终脱敏显示。</p>

      <section class="card">
        <div class="card-head">
          <span>供应商列表与编辑</span>
          <span id="llmStatusBadge" class="badge info">未加载</span>
        </div>
        <div class="card-body ops-stack">
          <div id="llmProviderTabs" class="row" style="flex-wrap:wrap;gap:6px;"></div>
          <div class="row" style="flex-wrap:wrap;">
            <span class="ops-subtitle">快捷预设</span>
            <button type="button" class="sm" onclick="llmApplyPreset('deepseek')">DeepSeek</button>
            <button type="button" class="sm" onclick="llmApplyPreset('opencode_go')">OpenCode Go</button>
            <button type="button" class="sm" onclick="llmApplyPreset('opencode_zen')">OpenCode Zen</button>
            <button type="button" class="sm" onclick="llmApplyPreset('openai')">OpenAI</button>
            <button type="button" class="sm" onclick="llmApplyPreset('anthropic')">Anthropic</button>
          </div>
          <div class="form-grid">
            <label class="ops-label">供应商 ID（英文/数字/-/_）
              <input id="llmProviderId" class="ops-input" placeholder="例如 deepseek / opencode"/>
            </label>
            <label class="ops-label">显示名称
              <input id="llmProviderName" class="ops-input" placeholder="例如 DeepSeek / OpenCode Zen"/>
            </label>
          </div>
          <label class="ops-label">协议格式
            <select id="llmApiFormat" class="ops-select">
              <option value="openai_chat">OpenAI Chat Completions (/chat/completions)</option>
              <option value="openai_responses">OpenAI Responses (/responses)</option>
              <option value="anthropic">Anthropic Messages (/v1/messages)</option>
              <option value="opencode_zen">OpenCode Zen (按模型自动路由)</option>
            </select>
          </label>
          <label class="ops-label">API Base URL
            <input id="llmBaseUrl" class="ops-input" placeholder="https://api.deepseek.com"/>
          </label>
          <div class="row" style="flex-wrap:wrap;align-items:flex-end;">
            <label class="ops-label" style="flex:1;min-width:220px;">API Key（留空保留已保存或 .env 的 Key）
              <input id="llmApiKey" type="password" autocomplete="off" class="ops-input" placeholder="sk-..."/>
            </label>
            <button type="button" class="sm" onclick="llmToggleKeyVisibility(this)">显示</button>
            <span id="llmKeyMaskBadge" class="badge">未设置</span>
          </div>
          <div class="row" style="flex-wrap:wrap;align-items:flex-end;">
            <label class="ops-label" style="flex:1;min-width:200px;">测试/默认模型名
              <input id="llmProbeModel" list="llmActiveModelList" class="ops-input" placeholder="deepseek-chat / claude-sonnet-4-5"/>
            </label>
            <label class="ops-label" style="min-width:200px;">从已拉取列表直接选
              <select id="llmProbeModelSelect" class="ops-select" onchange="if(this.value){document.getElementById('llmProbeModel').value=this.value;}">
                <option value="">（先点下方「拉取模型列表」）</option>
              </select>
            </label>
            <datalist id="llmActiveModelList"></datalist>
          </div>
          <details class="ops-fold">
            <summary>自定义请求头 Headers（JSON，可选）</summary>
            <textarea id="llmHeadersJson" class="ops-ta" rows="2" placeholder='{"X-Custom-Header":"value"}'></textarea>
          </details>
          <div class="row" style="flex-wrap:wrap;justify-content:space-between;">
            <div class="row" style="flex-wrap:wrap;">
              <button type="button" class="sm" onclick="llmTestConnection()">测试连通性</button>
              <button type="button" class="sm" onclick="llmFetchModels()">拉取模型列表</button>
              <span id="llmReloadBadge" class="badge ok">热更新就绪</span>
            </div>
            <div class="row" style="flex-wrap:wrap;">
              <button type="button" id="llmDeleteProviderBtn" class="danger sm" hidden onclick="llmDeleteProvider()">删除此供应商</button>
              <button type="button" class="primary sm" onclick="llmSaveProvider()">保存此供应商</button>
            </div>
          </div>
          <div id="llmProbeResult" class="ops-hint" aria-live="polite">尚未执行连通性测试。</div>
        </div>
      </section>

      <section class="card">
        <div class="card-head">
          <span>模型分工与槽位路由</span>
          <span class="badge info">多 API 并行</span>
        </div>
        <div class="card-body ops-stack">
          <div class="row" style="flex-wrap:wrap;">
            <button type="button" class="sm" onclick="llmApplyRecommendedSplit()">推荐分工：OpenCode/第三方主对话 + DeepSeek 理解与后处理</button>
          </div>
          <div class="form-grid">
            <label class="ops-label">切换范围
              <select id="llmSlotMode" class="ops-select" onchange="llmRenderSlotVisibility()">
                <option value="per_slot">按槽位分工（可同时用 DS + OpenCode）</option>
                <option value="unified">统一切换全部槽位</option>
              </select>
            </label>
            <label class="ops-label">默认回退供应商
              <select id="llmDefaultProvider" class="ops-select"></select>
            </label>
          </div>
          <div class="row" style="flex-wrap:wrap;align-items:flex-end;">
            <label class="ops-label" style="flex:1;min-width:200px;">主模型（unified / 未填槽位回退）
              <input id="llmUnifiedModel" list="llmAllModelList" class="ops-input" placeholder="例如 deepseek-chat / claude-sonnet-4-5"/>
            </label>
            <datalist id="llmAllModelList"></datalist>
          </div>
          <div id="llmPerSlotBox" class="ops-stack" style="gap:8px;"></div>
          <label class="ops-hint"><input type="checkbox" id="llmKeepDeepseekExtras" checked/> 联网研究与识图继续保留原 DeepSeek 配置</label>
          <div class="row" style="justify-content:space-between;flex-wrap:wrap;">
            <button type="button" class="danger sm" onclick="llmResetConfig()">恢复默认 (.env)</button>
            <button type="button" class="primary sm" onclick="llmSaveRouting()">保存分工并热生效</button>
          </div>
        </div>
      </section>

      <section class="card" style="grid-column:1 / -1;">
        <div class="card-head">
          <span>OpenCode 配置一键导入（V1 / V2 JSONC）</span>
          <span class="badge info">导入后与 DeepSeek 并存</span>
        </div>
        <div class="card-body ops-stack">
          <div class="ops-hint">粘贴 <code>opencode.json</code> / <code>opencode.jsonc</code> 全文或单个 provider 对象，解析后自动填入上方「供应商编辑」，点击「保存此供应商」即可与 DeepSeek 共存。</div>
          <textarea id="llmOpenCodeInput" class="ops-ta" rows="5" placeholder='{"providers":{"opencode":{"package":"@opencode/ai/providers/openai-compatible","settings":{"baseURL":"https://opencode.ai/zen/v1","apiKey":"sk-..."},"models":{"claude-sonnet-4-5":{"name":"Sonnet 4.5"}}}},"model":"opencode/claude-sonnet-4-5"}'></textarea>
          <div class="row" style="flex-wrap:wrap;">
            <button type="button" class="primary sm" onclick="llmParseOpenCode()">解析并填入编辑器</button>
            <select id="llmOpenCodeProviderSel" class="ops-select" style="width:auto;" hidden onchange="llmApplyParsedProvider(Number(this.value))"></select>
            <span id="llmOpenCodeStatus" class="ops-hint" aria-live="polite"></span>
          </div>
        </div>
      </section>
    </div>
"""

LLM_SETTINGS_JS = r"""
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
let llmSelectedProviderId = 'deepseek';
let llmDraftModels = [];
let llmParsedProviders = [];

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

async function llmLoadConfig() {
  try {
    const r = await fetch('/api/qq/ops/llm/config');
    if (r.ok) llmRenderState(await r.json());
  } catch (e) { toast('读取模型配置失败：' + e, true); }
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
  let payload;
  try { payload = llmCollectProviderDraft(); } catch (e) { toast(e.message, true); return; }
  const r = await fetch('/api/qq/ops/llm/providers', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) { toast(data.detail || '保存供应商失败', true); return; }
  llmSelectedProviderId = payload.id || llmSelectedProviderId;
  llmRenderState(data);
  toast('已保存供应商 ' + llmSelectedProviderId);
}

async function llmDeleteProvider() {
  const pid = (document.getElementById('llmProviderId').value || '').trim();
  if (!pid || pid === 'deepseek') return;
  if (!window.confirm(`确定删除供应商「${pid}」？相关槽位将自动切回 deepseek。`)) return;
  const r = await fetch('/api/qq/ops/llm/providers/' + encodeURIComponent(pid), { method: 'DELETE' });
  const data = await r.json().catch(() => ({}));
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
  const r = await fetch('/api/qq/ops/llm/routing', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) { toast(data.detail || '保存分工失败', true); return; }
  llmRenderState(data);
  toast(data.supports_hot_reload ? '多供应商分工已热生效' : '分工已保存（重启后生效）');
}

async function llmTestConnection() {
  const box = document.getElementById('llmProbeResult');
  let payload;
  try { payload = llmCollectProviderDraft(); payload.provider_id = payload.id; } catch (e) { box.textContent = '配置格式有误：' + e.message; return; }
  box.textContent = '正在测试连通性…';
  const r = await fetch('/api/qq/ops/llm/test', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
  });
  const data = await r.json().catch(() => ({}));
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
  const box = document.getElementById('llmProbeResult');
  let payload;
  try { payload = llmCollectProviderDraft(); payload.provider_id = payload.id; } catch (e) { box.textContent = '配置格式有误：' + e.message; return; }
  box.textContent = '正在拉取模型列表…';
  const r = await fetch('/api/qq/ops/llm/models', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload),
  });
  const data = await r.json().catch(() => ({}));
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
  if (!window.confirm('确定清除全部自定义供应商与分工，恢复 .env / pipeline.config.yaml 默认值？')) return;
  const r = await fetch('/api/qq/ops/llm/reset', { method: 'POST' });
  const data = await r.json().catch(() => ({}));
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
  const raw = (document.getElementById('llmOpenCodeInput').value || '').trim();
  const status = document.getElementById('llmOpenCodeStatus');
  if (!raw) { status.textContent = '请先粘贴 OpenCode JSON/JSONC 配置。'; return; }
  const r = await fetch('/api/qq/ops/llm/parse-opencode', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ raw_text: raw }),
  });
  const data = await r.json().catch(() => ({}));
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
"""
