// Icons are static paths in a 24-unit view box. No third-party fonts or assets.
const consoleGlyphs = {
  live: 'M2 12h5l3-8 4 16 3-8h5',
  stickers: 'M10 3h6a5 5 0 0 1 5 5v6l-7 7H8a5 5 0 0 1-5-5V8a5 5 0 0 1 5-5Zm11 11h-4a3 3 0 0 0-3 3v4M8 9v1m6-1v1m-5 3q2 2 4 0',
  groups: 'M15 20v-2a5 5 0 0 0-5-5H7a5 5 0 0 0-5 5v2M12 7a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0Zm4-3a3.5 3.5 0 0 1 0 7m1 2a5 5 0 0 1 5 5v2',
  kb: 'M3 5q5-2.5 9 1 4-3.5 9-1v14q-5-2.5-9 1-4-3.5-9-1ZM12 6v14',
  gmem: 'M20 6a8 3 0 1 1-16 0 8 3 0 1 1 16 0ZM4 6v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0',
  lab: 'M8 3h8M10 3v7L4 19q-.5 2 2 2h12q2.5 0 2-2l-6-9V3M7.5 14h9',
  ops: 'M14.5 4a5.5 5.5 0 0 0-3 7L4 18a2 2 0 0 0 3 3l7-7.5a5.5 5.5 0 0 0 7-7l-4.5 4.2-3-3L17.8 3Q16 3 14.5 4Z',
  settings:'M12 8.5a3.5 3.5 0 1 0 .01 0M10 3l-1 2-2.5 1H4l-2 4 2 2-2 2 2 4h2.5L9 19l1 2h4l1-2 2.5-1H20l2-4-2-2 2-2-2-4h-2.5L15 5l-1-2Z',
  sliders:'M3 6h18M3 12h18M3 18h18M8 4v4m9 2v4m-11 2v4',
  reload:'M20 11A8 8 0 1 0 19 16M20 5v6h-6',
  repeat:'M16 2l4 4-4 4M20 6H8a5 5 0 0 0-5 5m5 11-4-4 4-4m-4 4h12a5 5 0 0 0 5-5',
  sun:'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0ZM12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.3 1.3M18 18l1.3 1.3M5 19l1.3-1.3M18 6l1.3-1.3',
  moon:'M20.5 15.2A9 9 0 0 1 8.8 3.5a9 9 0 1 0 11.7 11.7Z',
  lines:'M4 6h16M4 12h14M4 18h10',
  queue:'M4 5h16v14H4zM8 10h8m-8 4h5',
  chat:'M3 6q0-3 3-3h12q3 0 3 3v9q0 3-3 3h-7l-6 3v-3q-2-.5-2-3ZM8 9h8m-8 4h5',
  arrow:'M5 12h14m-6-6 6 6-6 6',
  timer:'M20 14a8 8 0 1 1-16 0 8 8 0 1 1 16 0Zm-8 0 3-4M9 2h6m-3 0v4m6 2 2-2',
  token:'M12 2l9 5v10l-9 5-9-5V7L12 2Zm0 10 9-5m-9 5L3 7m9 5v10M7.5 4.5l9 5',
  sheets:'M12 3L2 8l10 5L22 8 12 3ZM2 12l10 5 10-5M2 16l10 5 10-5',
  shield:'M12 2l8 3v6q0 7-8 11-8-4-8-11V5l8-3Zm-4 10 3 3 5-6',
  inbox:'M3 12l3-8h12l3 8v7a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1Z M3 12h6q3 6 6 0h6',
};
function uiIcon(name) {
  return '<svg class="glyph" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="' + consoleGlyphs[name] + '"/></svg>';
}
const panels = {
  live: ['实时监控', '本次启动以来的消息、响应速度与模型用量'],
  stickers: ['表情工坊', '审核投稿、整理表情，按角色管理群聊中的互动方式'],
  groups: ['群聊与成员', '查看群聊和私聊记录，管理成员状态与角色绑定'],
  kb: ['知识库', '按成员查看记忆、角色关系与已解锁的剧情'],
  gmem: ['群聊记忆', '按群或发言人查找记忆，核对每条内容的可见范围'],
  lab: ['调试实验室', '使用隔离沙盒复现问题，检查检索结果和对话处理过程'],
  ops: ['运行维护', '查看队列、运行记录和配置，管理备份与恢复'],
};
const byId = id => document.getElementById(id);
const stickerApi = '/api/qq/stickers';
const workshopHost = byId('stickerHost');
const consoleThemeKey = 'qq.console.theme';
const pagePositions = new Map();
let countRevision = 0;
let workshopModule;
let workshopActivation;

function systemTheme(value) {
  const dark = value === 'dark';
  const name = dark ? 'dark' : 'light';
  document.documentElement.classList.toggle('dark', dark);
  document.documentElement.classList.toggle('light', !dark);
  workshopHost.dataset.theme = name;
  const button = byId('themeToggle');
  button.innerHTML = uiIcon(dark ? 'sun' : 'moon');
  button.title = dark ? '切换浅色模式' : '切换深色模式';
  button.setAttribute('aria-label', button.title);
}
function showPending(n) {
  countRevision++;
  const badge = byId('pendingCount');
  const valid = Number.isInteger(n) && n >= 0;
  badge.hidden = !valid;
  badge.textContent = valid ? String(n) : '';
  badge.setAttribute('aria-label', valid ? n+' 张待审' : '待审数不可用');
  badge.title = valid ? '待审核 '+n+' 张' : '';
}
async function updatePending() {
  if (document.hidden) return;
  const rev = ++countRevision;
  try {
    const res = await fetch(stickerApi+'/count', {cache: 'no-store'});
    const n = res.ok ? (await res.json()).pending : null;
    if (rev !== countRevision) return;
    showPending(n);
    // A group submission or a review in another window may have changed the queue.
    if (activeTab === 'stickers' && workshopModule && !workshopActivation &&
        Number.isInteger(n) && n !== workshopModule.pendingCount) {
      await workshopModule.refresh();
    }
  } catch {
    if (rev === countRevision) showPending(null);
  }
}
async function activateWorkshop() {
  if (workshopActivation) return workshopActivation;
  const loading = byId('stickerLoading');
  const retry = byId('retryWorkshop');
  retry.hidden = true;
  loading.querySelector('span').textContent = '正在打开表情工坊…';
  workshopActivation = (async () => {
    if (!workshopModule) {
      const res = await fetch(stickerApi+'/workshop', {cache:'no-store'});
      if (!res.ok) {
        if (res.status === 403) throw new Error('local-only');
        throw new Error('unavailable');
      }
      const markup = await res.text();
      const {mountWorkshop} = await import('/api/qq/stickers/workshop.js');
      workshopModule = mountWorkshop(workshopHost, markup, showPending);
    }
    await workshopModule.activate();
    loading.hidden = true;
  })().catch(error => {
    loading.hidden = false;
    loading.querySelector('span').textContent = error.message === 'local-only'
      ? '表情审核仅限本机访问，请从运行 QQ 服务的电脑打开控制台。'
      : '暂时无法加载工坊，请检查本机连接后重试。';
    retry.hidden = false;
  }).finally(() => { workshopActivation = null; });
  return workshopActivation;
}

function routeTab() {
  const key = location.hash.slice(1);
  if (Object.hasOwn(panels, key)) return key;
  return location.pathname === '/stickers' ? 'stickers' : 'live';
}
function switchTab(tab, {historyEntry = true, initial = false} = {}) {
  if (!Object.hasOwn(panels, tab)) return;
  if (!initial && activeTab === tab) return;
  if (!initial) pagePositions.set(activeTab, window.scrollY);
  if (activeTab === 'stickers' && tab !== 'stickers') {
    workshopHost.shadowRoot?.querySelector('dialog[open]')?.close();
  }
  activeTab = tab;
  byId('systemMenu').open = false;
  for (const k of Object.keys(panels)) {
    const link = byId('tab-btn-'+k);
    byId('tab-'+k).classList.toggle('hidden', k !== tab);
    link.classList.toggle('active', k === tab);
    if (k === tab) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  if (historyEntry && routeTab() !== tab) {
    history.pushState(null, '', tab === 'stickers' ? '/stickers' : tab === 'live' ? '/' : '/#'+tab);
  }
  const nav = document.querySelector('.tabs');
  const link = byId('tab-btn-'+tab);
  if (link.offsetLeft < nav.scrollLeft || link.offsetLeft + link.offsetWidth > nav.scrollLeft + nav.clientWidth) {
    nav.scrollLeft = Math.max(0, link.offsetLeft - (nav.clientWidth - link.offsetWidth)/2);
  }
  const [title, note] = panels[tab];
  document.title = title+' · QQ Bot 控制台';
  byId('pageTitle').textContent = title;
  byId('pageNote').textContent = note;
  byId('liveActions').hidden = tab !== 'live';
  if (tab === 'stickers') activateWorkshop();
  else updatePending();
  if (!initial && tab === 'live') {
    renderKPIs(); renderFeed(); renderLiveSessions();
  }
  if (tab === 'gmem') initGroupMemTab();
  if (tab === 'lab') initLabTab();
  if (tab === 'ops') initOpsTab();
  if (tab === 'groups' || tab === 'kb') {
    loadGroups().then(() => selectedSid && loadMemberDetail(selectedSid))
      .catch(() => toast('无法加载会话，请稍后刷新', true));
  }
  if (!initial) window.scrollTo(0, pagePositions.get(tab) || 0);
}

function openSimulator() {
  const tool = byId('simulationTools');
  tool.open = true;
  tool.scrollIntoView({block:'center'});
  byId('simText').focus({preventScroll:true});
}
function filterSessionCards() {
  const query = byId('groupSearch').value.trim().toLocaleLowerCase();
  let shown = 0;
  for (const block of byId('groupsTree').querySelectorAll('.grp-box')) {
    const found = block.querySelector('.grp-head').textContent.toLocaleLowerCase().includes(query);
    let matches = 0;
    for (const member of block.querySelectorAll('.member-card')) {
      member.hidden = !found && !member.textContent.toLocaleLowerCase().includes(query);
      if (!member.hidden) matches++;
    }
    block.hidden = !matches;
    shown += matches;
  }
  byId('noSessionMatch')?.remove();
  if (!shown && query) byId('groupsTree').insertAdjacentHTML('beforeend','<p id="noSessionMatch" class="empty-panel">没有匹配的会话，请换个关键词。</p>');
}
async function refreshOverview() {
  const button = byId('refreshLive');
  button.disabled = true;
  try {
    await Promise.all([loadSnapshot(),updatePending()]);
    if (!consoleStream) connectSSE();
  } catch {
    toast('监控数据加载失败，请检查服务后重试', true);
  } finally { button.disabled = false; }
}

let consoleStream = null;
function startQQConsole() {
  let preference;
  try { preference = localStorage.getItem(consoleThemeKey); } catch { /* Storage can be disabled. */ }
  systemTheme(preference);
  byId('themeToggle').onclick = () => {
    const theme = document.documentElement.classList.contains('dark') ? 'light' : 'dark';
    systemTheme(theme);
    try { localStorage.setItem(consoleThemeKey,theme); } catch { /* Session theme still applies. */ }
  };
  window.addEventListener('storage', e => {
    if (e.key === consoleThemeKey) systemTheme(e.newValue);
  });
  document.querySelectorAll('[data-icon]').forEach(el => el.innerHTML = uiIcon(el.dataset.icon));
  Object.keys(panels).forEach(tab=>{
    const link = byId('tab-btn-'+tab);
    link.insertAdjacentHTML('afterbegin',uiIcon(tab));
    link.setAttribute('aria-controls', 'tab-'+tab);
    byId('tab-'+tab).setAttribute('aria-labelledby', link.id);
  });
  const env = byId('modeBadge');
  env.textContent = ({live:'正式环境',mock:'模拟环境'})[env.textContent] || env.textContent;
  byId('retryWorkshop').onclick = activateWorkshop;
  byId('tab-btn-stickers').addEventListener('click', e => {
    if (e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    switchTab('stickers');
  });
  const info = byId('systemMenu');
  document.addEventListener('click', e => { if(!info.contains(e.target)) info.open=false; });
  document.addEventListener('keydown', e => {
    if ((e.key === 'Enter' || e.key === ' ') && e.target.matches?.('[role="button"][data-session]')) {
      e.preventDefault();
      if (!e.repeat) e.target.click();
    }
    if(e.key === 'Escape' && info.open) {
      info.open = false;
      info.querySelector('summary').focus();
    }
  });
  const followLocation = () => switchTab(routeTab(), {historyEntry: false});
  window.addEventListener('popstate', followLocation);
  window.addEventListener('hashchange', followLocation);
  if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
  document.addEventListener('visibilitychange', updatePending);
  window.addEventListener('focus', updatePending);
  setInterval(updatePending, 30000);
  switchTab(routeTab(), {initial: true, historyEntry: false});
  loadSnapshot().catch(() => toast('暂时不能读取监控数据，可稍后刷新',true)).finally(connectSSE);
  byId('replyForm').addEventListener('input', updateReplyForm);
  byId('replyLimits').addEventListener('invalid', () => { byId('replyLimits').open = true; }, true);
  loadSettings();
  if (activeTab !== 'groups' && activeTab !== 'kb' && activeTab !== 'stickers') {
    loadGroups().catch(() => {});
  }
}
startQQConsole();
