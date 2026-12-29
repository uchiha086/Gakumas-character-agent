let runtimeSettings = null;
let sceneSampling = true;
let inheritedRates = {};
let quietGroup = false;
const controlKeys = {
  btnSplitBubbles:'send_bubbles_separately', btnMentionSender:'avoid_group_at_reply',
  btnReplyEnabled:'reply_enabled', btnRandomReply:'random_reply_enabled',
  btnGroupRepeat:'group_repeat_enabled', btnCollectRepeatedStickers:'collect_repeated_stickers',
};
const replyScenes = {
  conversation: {direct:'叫名字或引用', continuation:'接着聊'},
  related: {personal:'重要事件', familiar:'熟悉人物'},
  casual: {ambient:'闲聊', meme:'玩梗', open:'开放提问'},
};

function renderReplyNote() {
  if (!runtimeSettings) return;
  byId('repeatStatus').textContent = !runtimeSettings.reply_enabled ? '群聊回复已关闭，复读和自动收录均暂停。'
    : !runtimeSettings.random_reply_enabled ? '开启「主动接话」后才能复读。'
    : quietGroup ? '安静模式下暂停复读。' : '';
  byId('replyNote').textContent = !runtimeSettings.reply_enabled ? '群聊回复已关闭。可先保存设置，开启群聊回复后生效。'
    : !runtimeSettings.random_reply_enabled ? '主动接话已关闭。群里仍可 @ 机器人。'
    : !sceneSampling ? '当前未启用场景判断，所有未 @ 的消息共用一个概率。'
    : quietGroup ? '安静模式下，未 @ 时只考虑叫名字或引用机器人的消息。'
    : '未 @ 时按场景接话，明确邀约等单独判断。';
}

function renderRuntimeSettings(settings, rateSaved = false) {
  runtimeSettings = settings;
  for (const [id, key] of Object.entries(controlKeys)) {
    const btn = byId(id);
    btn.disabled = false;
    const enabled = key === 'avoid_group_at_reply' ? !settings[key] : settings[key];
    btn.setAttribute('aria-checked',String(enabled));
    btn.title = enabled ? '已开启，点击立即关闭' : '已关闭，点击立即开启';
  }
  if (Number.isFinite(settings.group_repeat_probability)) {
    const input = byId('groupRepeatRate');
    // Saving a switch should not submit or replace an unfinished percentage.
    const dirty = input.value !== input.defaultValue;
    input.disabled = false;
    input.defaultValue = percentText(settings.group_repeat_probability);
    if (!dirty || rateSaved) input.value = input.defaultValue;
    updateRepeatRate();
  }
  renderReplyNote();
}

function toggleRuntimeSetting(key) {
  const id = Object.keys(controlKeys).find(k => controlKeys[k] === key);
  if (!id || byId(id).disabled) return;
  return patchRuntimeSetting(key, !runtimeSettings[key]);
}

function updateRepeatRate() {
  const input = byId('groupRepeatRate');
  byId('saveGroupRepeat').disabled = input.disabled || input.value === input.defaultValue;
}

function saveRepeatRate() {
  const input = byId('groupRepeatRate');
  const rate = input.valueAsNumber;
  if (byId('saveGroupRepeat').disabled || !Number.isFinite(rate) || rate < 0 || rate > 100) return;
  return patchRuntimeSetting('group_repeat_probability', rate / 100);
}

async function patchRuntimeSetting(key, value) {
  const rate = key === 'group_repeat_probability';
  // A PATCH returns the whole snapshot. Serialize edits to avoid stale toggle states.
  for (const id of Object.keys(controlKeys)) byId(id).disabled = true;
  byId('groupRepeatRate').disabled = byId('saveGroupRepeat').disabled = true;
  try {
    const r = await fetch('/api/qq/settings', {
      method:'PATCH', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({[key]:value})
    });
    if (!r.ok) throw new Error('settings');
    renderRuntimeSettings(await r.json(), rate);
    toast(rate ? '复读概率已保存' : '开关已即时生效');
  } catch {
    renderRuntimeSettings(runtimeSettings);
    toast('未能保存设置，请检查本机服务', true);
  }
}

function percentText(probability) {
  return String(Number((probability * 100).toFixed(10)));
}

function renderReplySettings(data) {
  const {participation, understanding, runtime_settings} = data;
  sceneSampling = participation.enabled && participation.social_enabled;
  quietGroup = data.group_chat.mode === 'quiet';
  const rates = understanding.probabilities;
  const ambient = rates.ambient ?? understanding.passive_baseline;
  // Sparse legacy tables inherit the casual rate. Keep other scenes at their
  // previous effective rate if the user changes only the casual group.
  inheritedRates = {};
  const form = byId('replyForm');
  let hasMixed = false;
  for (const [group, scenes] of Object.entries(replyScenes)) {
    const input = byId(group+'Rate');
    const visible = sceneSampling || group === 'casual';
    input.closest('.scene-rate').hidden = input.disabled = !visible;
    if (!visible) continue;
    const entries = Object.entries(scenes);
    if (sceneSampling && group !== 'casual') {
      for (const [key] of entries) if (rates[key] == null) inheritedRates[key] = ambient;
    }
    const values = sceneSampling ? entries.map(([key]) => rates[key] ?? ambient)
      : [runtime_settings.random_reply_probability];
    const mixed = new Set(values).size > 1;
    hasMixed ||= mixed;
    // A mixed group has no single editable value until the user supplies one.
    input.required = !mixed;
    input.placeholder = mixed ? '分项' : '';
    input.defaultValue = mixed ? '' : percentText(values[0]);
    const hint = byId(group+'Hint');
    if (!sceneSampling) hint.textContent = '';
    else if (mixed) {
      const parts = entries.map(([,name], i) => name+'\u00a0'+percentText(values[i])+'%');
      hint.textContent = parts.join(' · ');
    } else {
      hint.textContent = group === 'conversation' ? '包括引用机器人的消息' : Object.values(scenes).join('、');
    }
  }
  byId('casualLabel').textContent = sceneSampling ? '日常闲聊' : '接话概率';
  byId('casualRate').setAttribute('aria-label', byId('casualLabel').textContent+'（%）');
  byId('mixedNote').hidden = !hasMixed;
  byId('replyLimits').hidden = !sceneSampling;
  for (const input of form.querySelectorAll('#replyLimits input')) {
    input.disabled = !sceneSampling;
    input.defaultValue = understanding[input.name];
  }
  byId('replyFields').hidden = byId('replyFields').disabled = false;
  resetReplyForm();
  renderReplyNote();
}

function resetReplyForm() {
  byId('replyForm').reset();
  updateReplyForm();
}

function replyChanges() {
  const probabilities = {}, understanding = {};
  for (const [group, scenes] of Object.entries(replyScenes)) {
    const input = byId(group+'Rate');
    if (input.disabled || !input.value || input.value === input.defaultValue) continue;
    const rate = input.valueAsNumber / 100;
    if (!sceneSampling) return {runtime_settings:{random_reply_probability:rate}};
    for (const key of Object.keys(scenes)) probabilities[key] = rate;
  }
  if (Object.keys(probabilities).length) {
    understanding.probabilities = 'ambient' in probabilities ? {...inheritedRates, ...probabilities} : probabilities;
  }
  for (const input of byId('replyLimits').querySelectorAll('input')) {
    if (!input.disabled && input.value !== input.defaultValue) understanding[input.name] = input.valueAsNumber;
  }
  return {understanding};
}

function replyLimitText(seconds, windowSeconds, limit) {
  const duration = windowSeconds % 60 ? windowSeconds+' 秒' : (windowSeconds/60)+' 分钟';
  return '至少间隔 '+seconds+' 秒，'+duration+'内最多 '+limit+' 次';
}

function updateReplyForm() {
  const form = byId('replyForm');
  const dirty = [...form.querySelectorAll('input')].some(input =>
    !input.disabled && (input.value !== input.defaultValue || input.validity.badInput));
  byId('discardReply').hidden = !dirty;
  byId('applyReply').disabled = !dirty;
  if (!sceneSampling) return;
  const limits = byId('replyLimits');
  byId('limitSummary').textContent = limits.querySelector(':invalid') ? '时间和次数都需要填写正整数'
    : replyLimitText(byId('ppCooldown').valueAsNumber, byId('ppWindow').valueAsNumber, byId('ppQuota').valueAsNumber);
}

async function loadSettings() {
  byId('retrySettings').hidden = true;
  try {
    const data = await opsApi('/group-params');
    renderRuntimeSettings(data.runtime_settings);
    renderReplySettings(data);
  } catch {
    byId('replyNote').textContent = '无法读取回复设置，请检查本机服务。';
    byId('retrySettings').hidden = false;
  }
}

async function saveReplySettings() {
  const fields = byId('replyFields');
  if (fields.disabled || byId('applyReply').disabled) return;
  const data = replyChanges();
  fields.disabled = true;
  try {
    const saved = await opsApi('/group-params', 'POST', {data});
    renderReplySettings(saved);
    toast('接话设置已保存并生效');
  } catch {
    toast('接话设置未保存，请检查输入或连接后重试',true);
  } finally { fields.disabled = false; }
}
