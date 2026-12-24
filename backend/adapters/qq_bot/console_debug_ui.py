"""HTML/CSS/JS fragments for the console debug & ops toolkit."""

DEBUG_NAV_BUTTONS = """    <button class="tab-btn" id="tab-btn-gmem" onclick="switchTab('gmem')">群聊记忆管理</button>
    <button class="tab-btn" id="tab-btn-lab" onclick="switchTab('lab')">调试实验室</button>
    <button class="tab-btn" id="tab-btn-ops" onclick="switchTab('ops')">运行维护</button>
"""

DEBUG_CSS = r"""
  .ops-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(430px, 1fr)); gap:14px; }
  .ops-sub { background:var(--panel2); border:1px solid var(--border); border-radius:8px; padding:10px; margin-top:8px; }
  .ops-label { font-size:11px; color:var(--muted); display:block; margin-bottom:4px; }
  .ops-input, .ops-select, .ops-ta { width:100%; background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 8px; font-size:12px; }
  .ops-ta { font-family:ui-monospace, Consolas, monospace; min-height:62px; }
  .ops-checks { display:flex; flex-wrap:wrap; gap:8px 14px; font-size:12px; align-items:center; }
  .ops-checks label { display:inline-flex; align-items:center; gap:5px; cursor:pointer; }
  .ops-table { width:100%; border-collapse:collapse; font-size:11px; }
  .ops-table th, .ops-table td { border-bottom:1px solid var(--border); padding:5px 6px; text-align:left; vertical-align:top; }
  .ops-table th { color:var(--muted); font-weight:600; }
  .ops-modal-mask { position:fixed; inset:0; background:rgba(0,0,0,.6); z-index:100; display:flex; align-items:center; justify-content:center; padding:24px; }
  .ops-modal { background:var(--panel); border:1px solid var(--border); border-radius:12px; width:min(1180px, 96vw); max-height:90vh; display:flex; flex-direction:column; overflow:hidden; }
  .ops-modal-body { padding:14px; overflow:auto; display:flex; flex-direction:column; gap:10px; }
  .ops-pre { background:var(--bg); border:1px solid var(--border); border-radius:8px; padding:8px; font-size:11px; white-space:pre-wrap; word-break:break-word; max-height:420px; overflow:auto; }
  .sandbox-bubble { border:1px solid var(--border); border-radius:8px; padding:8px 10px; margin-bottom:8px; background:var(--panel2); }
  .sandbox-bubble.user { border-left:3px solid var(--accent); }
  .sandbox-bubble.bot { border-left:3px solid var(--ok); }
  .sandbox-bubble.err { border-left:3px solid var(--danger); }
"""

DEBUG_TABS_HTML = r"""
  <!-- TAB 4: DEBUG LAB -->
  <div id="tab-lab" class="hidden" style="display:flex;flex-direction:column;gap:14px;">
    <section class="card">
      <div class="card-body" style="display:flex;flex-direction:column;gap:8px;">
        <div class="row" style="flex-wrap:wrap;">
          <b style="font-size:13px;">调试目标会话：</b>
          <select id="opsSessionSelect" class="ops-select" style="width:auto;min-width:280px;" onchange="opsPickSession(this.value)"></select>
          <input id="opsSessionManual" class="ops-input" style="width:240px;" placeholder="或手填 session_id (如 qq_c2c_xxx)"/>
          <button class="sm" onclick="opsUseManualSession()">使用手填</button>
          <button class="sm" onclick="opsUseSelectedMember()">用当前检视成员</button>
          <button class="sm" onclick="opsRefreshSessionPicker()">刷新列表</button>
          <label style="font-size:11px;color:var(--muted);"><input type="checkbox" id="opsFullIdToggle" checked onchange="opsRenderSessionOptions()"/> 下拉显示完整 openid</label>
          <button class="sm" onclick="opsCopyTargetId('openid')">复制 openid</button>
          <button class="sm" onclick="opsCopyTargetId('session')">复制 session_id</button>
          <span id="opsTargetBadge" class="badge info">未选择</span>
        </div>
        <div style="font-size:11px;color:var(--muted);">读写开关与强制注入针对目标会话在真实 Bridge 管道生效（不删数据）；沙盒对话与多人剧本只在独立内存沙盒执行，不发 QQ、不写正式 DB。</div>
      </div>
    </section>

    <div class="ops-grid">
      <!-- #1 #2 #3 #15 + rollback -->
      <section class="card">
        <div class="card-head"><span>会话记忆重置 / 开关 / 状态预设</span><span class="badge warn">真实会话 · 有审计</span></div>
        <div class="card-body" style="display:flex;flex-direction:column;gap:8px;">
          <div class="ops-sub">
            <b style="font-size:12px;">1. 选择性重置（可只清某一类，不整会话清零）</b>
            <div class="ops-checks" style="margin:8px 0;">
              <label><input type="checkbox" class="resetScope" value="history" checked/>历史对话与轮次</label>
              <label><input type="checkbox" class="resetScope" value="relationship"/>好感度与关系阶段</label>
              <label><input type="checkbox" class="resetScope" value="profile"/>用户画像槽位</label>
              <label><input type="checkbox" class="resetScope" value="episodic"/>情景记忆</label>
              <label><input type="checkbox" class="resetScope" value="milestones"/>羁绊里程碑</label>
              <label><input type="checkbox" class="resetScope" value="flags"/>自定义 flags</label>
            </div>
            <div class="row" style="justify-content:space-between;">
              <label style="font-size:11px;color:var(--muted);"><input type="checkbox" id="resetBackupFirst" checked/>重置前先做在线备份（仅文件库）</label>
              <button class="danger sm" onclick="opsSelectiveReset()">执行选择性重置</button>
            </div>
          </div>
          <div class="ops-sub">
            <b style="font-size:12px;">2. 读取开关（关=本轮检索不读，不删除数据）与写入开关</b>
            <div id="opsSwitchChecks" class="ops-checks" style="margin-top:6px;"></div>
            <div class="row" style="justify-content:space-between;margin-top:8px;">
              <span style="font-size:11px;color:var(--muted);">锁关系开关只收紧不放宽，群友封顶始终有效</span>
              <button class="primary sm" onclick="opsSaveSwitches()">保存开关</button>
            </div>
          </div>
          <div class="ops-sub">
            <b style="font-size:12px;">3. 一键状态预设</b>
            <div class="row" style="flex-wrap:wrap;margin-top:6px;">
              <button class="sm" onclick="opsApplyPreset('stranger')">陌生人初遇 Lv0</button>
              <button class="sm" onclick="opsApplyPreset('acquaintance')">普通朋友 Lv10</button>
              <button class="sm" onclick="opsApplyPreset('friend')">朋友 Lv15</button>
              <button class="sm" onclick="opsApplyPreset('close')">挚友 close Lv20</button>
              <button class="gold sm" onclick="opsApplyPreset('intimate')">唯一制作人·亲密 Lv30</button>
            </div>
            <label style="font-size:11px;color:var(--muted);display:block;margin-top:6px;"><input type="checkbox" id="presetForce"/> 强制越过非 Owner 封顶（默认遵守群友 close/Lv20 上限）</label>
          </div>
          <div class="ops-sub">
            <b style="font-size:12px;">15. 下轮锚点 / Flag 编辑 & 回退</b>
            <div class="form-grid" style="margin-top:6px;">
              <label class="ops-label">next_turn_anchor<textarea id="opsAnchorInput" class="ops-ta" rows="2" placeholder="留空则不修改；填文字可设下轮锚点"></textarea></label>
              <label class="ops-label">anchor_for_turn（留空=自动下一轮）<input id="opsAnchorForTurn" class="ops-input" placeholder="如 26"/></label>
            </div>
            <div class="row" style="margin-top:6px;">
              <button class="sm" onclick="opsSaveAnchor()">保存锚点</button>
              <button class="sm" onclick="opsRollbackLast()">回退上一轮（群聊限最后1轮）</button>
            </div>
            <div class="row" style="margin-top:6px;">
              <input id="opsFlagKey" class="ops-input" style="width:130px;" placeholder="flag 名称"/>
              <input id="opsFlagVal" class="ops-input" style="width:110px;" placeholder="值 (true/数字/文本)"/>
              <button class="sm" onclick="opsSetFlag(false)">设 Flag</button>
              <button class="danger sm" onclick="opsSetFlag(true)">删 Flag</button>
            </div>
          </div>
          <div id="opsSessionResult" style="font-size:11px;color:var(--muted);"></div>
        </div>
      </section>

      <!-- #4 #5 #6 #8 memory tools -->
      <section class="card">
        <div class="card-head"><span>测试记忆注入 / 迁移 / Flag 门禁</span><span class="badge info">KB 页可直接置顶/停用</span></div>
        <div class="card-body" style="display:flex;flex-direction:column;gap:8px;">
          <div class="ops-sub">
            <b style="font-size:12px;">5. 高级测试记忆注入器</b>
            <div class="form-grid" style="margin-top:6px;">
              <label class="ops-label">类型<select id="injKind" class="ops-select"><option value="episodic">情景记忆 episodic</option><option value="profile">画像槽位 profile</option><option value="milestone">里程碑 milestone</option></select></label>
              <label class="ops-label">类别 category<select id="injCat" class="ops-select"><option value="shared_event">shared_event</option><option value="promise">promise</option><option value="preference">preference</option><option value="user_profile">user_profile</option><option value="emotional_milestone">emotional_milestone</option></select></label>
              <label class="ops-label">正文 / 摘要<textarea id="injContent" class="ops-ta" rows="2"></textarea></label>
              <label class="ops-label">画像 Key（仅 profile）<input id="injKey" class="ops-input"/></label>
            </div>
            <div class="form-grid" style="margin-top:4px;">
              <label class="ops-label">event_date<input id="injDate" class="ops-input" placeholder="YYYY-MM-DD 可选"/></label>
              <label class="ops-label">可见说话人 speaker_id<input id="injSpeaker" class="ops-input" placeholder="default 或某群友openid，*=群共享"/></label>
              <label class="ops-label">可见范围 scope<select id="injScope" class="ops-select"><option value="session">session（仅本会话）</option><option value="character_global">character_global（角色全局）</option></select></label>
              <label class="ops-label">ttl_days / importance<input id="injTtl" class="ops-input" placeholder="ttl 天数 如 7"/></label>
            </div>
            <div class="row" style="margin-top:6px;justify-content:space-between;">
              <label style="font-size:11px;color:var(--muted);">重要性 <input id="injImp" type="number" step="0.1" min="0" max="1" value="0.8" style="width:64px;"/> · 置顶 <input type="checkbox" id="injPinned"/></label>
              <button class="primary sm" onclick="opsInjectMemory()">注入到目标会话</button>
            </div>
          </div>
          <div class="ops-sub">
            <b style="font-size:12px;">6. 会话间复制 / 导出导入 JSON</b>
            <div class="row" style="flex-wrap:wrap;margin-top:6px;">
              <input id="copyTargetSid" class="ops-input" style="width:220px;" placeholder="目标 session_id"/>
              <input id="copyTargetSpeaker" class="ops-input" style="width:160px;" placeholder="目标 speaker_id (留空保留)"/>
              <button class="sm" onclick="opsCopyMemories()">复制记忆到目标</button>
            </div>
            <div class="row" style="flex-wrap:wrap;margin-top:6px;">
              <button class="sm" onclick="opsExportBundle()">导出目标会话 JSON</button>
              <label class="sm" style="border:1px solid var(--border);padding:4px 8px;border-radius:6px;cursor:pointer;">导入 JSON 到目标<input type="file" id="importBundleFile" accept=".json" style="display:none;" onchange="opsImportBundleFile(this)"/></label>
              <select id="importMode" class="ops-select" style="width:auto;"><option value="merge">merge 合并</option><option value="replace">replace 覆盖所选层</option></select>
            </div>
          </div>
          <div class="ops-sub">
            <b style="font-size:12px;">8. Flag 与知识门禁一览</b>
            <div class="row" style="justify-content:space-between;margin-top:4px;"><span style="font-size:11px;color:var(--muted);">列出 Lorebook/剧情所需 required_flags 与当前解锁状态</span><button class="sm" onclick="opsLoadFlags()">加载门禁</button></div>
            <div id="opsFlagsBox" style="margin-top:6px;max-height:260px;overflow:auto;font-size:11px;">点「加载门禁」查看。</div>
          </div>
        </div>
      </section>
    </div>

    <div class="ops-grid">
      <!-- #7 force/block + canon browser -->
      <section class="card">
        <div class="card-head"><span>强制注入 / 屏蔽 & 原作剧情浏览器</span><span class="badge ok">分离检索漏 vs 模型不听</span></div>
        <div class="card-body" style="display:flex;flex-direction:column;gap:8px;">
          <div class="ops-sub">
            <b style="font-size:12px;">7. 下一轮起强制注入 / 屏蔽指定知识（作用于真实目标会话）</b>
            <div class="form-grid" style="margin-top:6px;">
              <label class="ops-label">强制剧情 ID（逗号分隔）<input id="ovForceCanon" class="ops-input" placeholder="跳过向量/阶段门控直接注入"/></label>
              <label class="ops-label">屏蔽剧情 ID<input id="ovExcludeCanon" class="ops-input"/></label>
              <label class="ops-label">强制世界书 ID<input id="ovForceLore" class="ops-input"/></label>
              <label class="ops-label">屏蔽世界书 ID<input id="ovExcludeLore" class="ops-input"/></label>
              <label class="ops-label">屏蔽情景记忆 ID<input id="ovExcludeMem" class="ops-input"/></label>
              <label class="ops-label">临时 temperature（留空默认）<input id="ovTemp" class="ops-input" placeholder="如 0.2"/></label>
            </div>
            <div class="row" style="margin-top:6px;justify-content:space-between;">
              <button class="sm" onclick="opsClearOverrides()">清空强制/屏蔽</button>
              <button class="primary sm" onclick="opsSaveOverrides()">应用强制/屏蔽</button>
            </div>
          </div>
          <div class="ops-sub">
            <div class="row" style="justify-content:space-between;">
              <b style="font-size:12px;">原作剧情库浏览器（canon_episodes）</b>
              <div class="row">
                <label style="font-size:11px;"><input type="checkbox" id="canonProdOnly"/> 只看制作人相关</label>
                <input id="canonQuery" class="ops-input" style="width:140px;" placeholder="标题/关键词" onkeydown="if(event.key==='Enter')opsLoadCanon()"/>
                <button class="sm" onclick="opsLoadCanon()">查询</button>
              </div>
            </div>
            <div id="canonBrowserBox" style="margin-top:6px;max-height:300px;overflow:auto;font-size:11px;">点「查询」加载（若选了目标会话会结合该会话 flags/阶段判定门禁）。</div>
          </div>
        </div>
      </section>

      <!-- #9 dry-run & touchstone -->
      <section class="card">
        <div class="card-head"><span>RAG 只检索预演 & 试金石批量预演</span><span class="badge ok">0 LLM Token · 0 写库</span></div>
        <div class="card-body" style="display:flex;flex-direction:column;gap:8px;">
          <div class="row">
            <input id="dryQuery" class="ops-input" placeholder="输入测试问题，如：你忘了你和我约会吗宝宝" onkeydown="if(event.key==='Enter')opsDryRun()"/>
            <button class="primary sm" onclick="opsDryRun()">只检索不生成</button>
          </div>
          <label style="font-size:11px;color:var(--muted);"><input type="checkbox" id="drySandboxInit"/> 无目标会话时用角色初始状态做独立预演（不依赖线上会话）</label>
          <div id="dryResultBox" style="font-size:11px;">结果会显示剧情/记忆/世界书命中、候选池 Top 余弦与各库检索原因。</div>
          <div class="ops-sub">
            <b style="font-size:12px;">试金石回归清单（保存可重复跑，全部走只检索预演）</b>
            <div class="form-grid" style="margin-top:6px;">
              <label class="ops-label">用例名<input id="tcName" class="ops-input"/></label>
              <label class="ops-label">指定会话（留空=初始状态沙盒）<input id="tcSid" class="ops-input"/></label>
              <label class="ops-label">测试问题<input id="tcQuery" class="ops-input"/></label>
              <label class="ops-label">期望注入剧情 ID（逗号分隔）<input id="tcExpectCanon" class="ops-input"/></label>
              <label class="ops-label">禁止注入剧情 ID<input id="tcForbidCanon" class="ops-input"/></label>
              <label class="ops-label">期望世界书 ID<input id="tcExpectLore" class="ops-input"/></label>
            </div>
            <div class="row" style="margin-top:6px;justify-content:space-between;">
              <button class="sm" onclick="opsSaveTestCase()">保存用例</button>
              <button class="primary sm" onclick="opsRunTestCases()">批量预演全部试金石</button>
            </div>
            <div id="tcListBox" style="margin-top:8px;max-height:240px;overflow:auto;font-size:11px;">加载中…</div>
          </div>
        </div>
      </section>
    </div>

    <div class="ops-grid">
      <!-- #11 #12 #16 sandbox -->
      <section class="card">
        <div class="card-head"><span>内置隔离沙盒对话 & 故障注入</span><span class="badge pink">内存沙盒 · 不发 QQ</span></div>
        <div class="card-body" style="display:flex;flex-direction:column;gap:8px;">
          <div class="row" style="flex-wrap:wrap;">
            <span style="font-size:12px;">沙盒故障注入：</span>
            <select id="sandboxFaultSel" class="ops-select" style="width:auto;" onchange="opsSetFault(this.value)">
              <option value="">关闭故障（正常调用 LLM）</option>
              <option value="llm_timeout">LLM 超时 TimeoutError</option>
              <option value="llm_500">LLM 500 RuntimeError</option>
              <option value="llm_400_risk">LLM 400 风控 ContentModerationError</option>
              <option value="embed_fail">Embedding 服务故障</option>
            </select>
            <span id="faultBadge" class="badge ok">故障关闭</span>
          </div>
          <div class="row" style="flex-wrap:wrap;">
            <label style="font-size:11px;">身份：
              <select id="sbOwnerSel" class="ops-select" style="width:auto;">
                <option value="auto">按下方 openid 匹配 Owner 锁</option>
                <option value="true">强制以制作人身份</option>
                <option value="false">强制以普通群友身份</option>
              </select>
            </label>
            <input id="sbSpeakerOpenid" class="ops-input" style="width:180px;" placeholder="说话人 openid（可留空）"/>
            <input id="sbSpeakerName" class="ops-input" style="width:110px;" placeholder="昵称（可选）"/>
          </div>
          <div class="row" style="flex-wrap:wrap;">
            <label style="font-size:11px;">temperature <input id="sbTemp" type="number" step="0.1" min="0" max="2" value="0.7" style="width:60px;"/></label>
            <label style="font-size:11px;color:var(--muted);"><input type="checkbox" id="sbSyncReal"/> 每次发送前从真实目标会话同步好感/flags 到沙盒</label>
          </div>
          <div id="sandboxTranscript" style="max-height:340px;overflow:auto;border:1px solid var(--border);border-radius:8px;padding:8px;"><div style="color:var(--muted);font-size:11px;">沙盒记录（互不污染正式会话）：</div></div>
          <div class="row">
            <textarea id="sbInput" class="ops-ta" rows="2" placeholder="输入沙盒消息…"></textarea>
          </div>
          <div class="row" style="justify-content:space-between;flex-wrap:wrap;">
            <div class="row">
              <button class="primary sm" onclick="opsSandboxSend(false)">发送到沙盒</button>
              <button class="sm" onclick="opsSandboxSend(true)">换温度重新生成上句</button>
            </div>
            <div class="row">
              <button class="sm" onclick="opsSandboxRollback()">沙盒回退上轮</button>
              <button class="danger sm" onclick="opsSandboxReset()">清空沙盒</button>
            </div>
          </div>
        </div>
      </section>

      <!-- #12 script simulator -->
      <section class="card">
        <div class="card-head"><span>多人混合群聊剧本模拟器</span><span class="badge pink">验证说话人记忆边界</span></div>
        <div class="card-body" style="display:flex;flex-direction:column;gap:8px;">
          <div style="font-size:11px;color:var(--muted);">在沙盒群聊中按顺序模拟 A / B 交替发言，观察角色会不会把 A 的事安到 B 头上、非制作人能不能冒充制作人。可一键载入示例：</div>
          <div class="row">
            <button class="sm" onclick="opsFillScriptPreset()">载入示例：制作人 vs 群友</button>
          </div>
          <textarea id="scriptJson" class="ops-ta" style="min-height:170px;"></textarea>
          <div class="row" style="justify-content:space-between;">
            <label style="font-size:11px;"><input type="checkbox" id="scriptResetFirst" checked/> 开跑前重置该剧本沙盒</label>
            <button class="primary sm" onclick="opsRunScript()">顺序执行剧本</button>
          </div>
          <div id="scriptResultBox" style="max-height:340px;overflow:auto;font-size:12px;"></div>
        </div>
      </section>
    </div>

    <div class="ops-grid">
      <!-- #10 trace inspector + #14 state gate -->
      <section class="card">
        <div class="card-head"><span>组装 / Prefix Cache / Trace 深度检查</span><span class="badge info">完整 TurnTrace</span></div>
        <div class="card-body" style="display:flex;flex-direction:column;gap:8px;">
          <div class="row">
            <input id="traceLookupId" class="ops-input" placeholder="trace_id（留空查目标会话最新一轮）"/>
            <button class="sm" onclick="opsLookupTrace()">检查</button>
            <button class="sm" onclick="opsInspectLatestTrace()">查目标会话最新</button>
          </div>
          <div id="traceInspectorBox" style="font-size:11px;color:var(--muted);">可对比相邻轮 system_prompt_hash、查看 state_diff、检索状态、门控与完整 ephemeral_tail。</div>
          <div class="ops-sub">
            <b style="font-size:12px;">14. 状态门控试算器（纯函数，不写库）</b>
            <div class="row" style="margin-top:6px;">
              <span style="font-size:12px;">假设好感变化 delta = </span>
              <input id="sgDelta" type="number" step="0.5" value="2" style="width:80px;"/>
              <button class="sm" onclick="opsStateGateTrial()">试算</button>
            </div>
            <div id="sgTrialBox" style="margin-top:6px;font-size:11px;"></div>
          </div>
        </div>
      </section>

      <!-- #13 async post-turn audit -->
      <section class="card">
        <div class="card-head"><span>后台异步分析审计（记忆/好感到底写没写）</span><span class="badge ok">事件监听器</span></div>
        <div class="card-body" style="display:flex;flex-direction:column;gap:8px;">
          <div class="row" style="justify-content:space-between;">
            <label style="font-size:11px;"><input type="checkbox" id="auditOnlyTarget"/> 只看当前目标会话</label>
            <button class="sm" onclick="opsLoadAsyncAudit()">刷新后台审计</button>
          </div>
          <div id="asyncAuditBox" style="max-height:420px;overflow:auto;font-size:11px;"></div>
        </div>
      </section>
    </div>
  </div>

  <!-- TAB 5: OPS & MAINTENANCE -->
  <div id="tab-ops" class="hidden" style="display:flex;flex-direction:column;gap:14px;">
    <div class="ops-grid">
      <section class="card">
        <div class="card-head"><span>队列查看与会话中止</span><button class="sm" onclick="opsLoadQueue()">刷新队列</button></div>
        <div class="card-body" style="display:flex;flex-direction:column;gap:8px;">
          <div style="font-size:11px;color:var(--muted);">取消排队消息：worker 取到后丢弃且正常 task_done；中止正在生成的会话：置位断连 Event 中断流式输出。</div>
          <div id="queueBox" style="font-size:11px;">加载中…</div>
        </div>
      </section>

      <section class="card">
        <div class="card-head"><span>三级恢复（软恢复 / 热重载 / 优雅重启）</span><span class="badge warn">生产级操作</span></div>
        <div class="card-body" style="display:flex;flex-direction:column;gap:10px;">
          <div class="row" style="justify-content:space-between;">
            <div><b style="font-size:12px;">一级：软恢复</b><div style="font-size:11px;color:var(--muted);">排空各会话队列 + 清空 Lorebook/世界事实向量缓存，不重启进程</div></div>
            <button class="sm" onclick="opsSoftRecovery()">软恢复</button>
          </div>
          <div class="row" style="justify-content:space-between;">
            <div><b style="font-size:12px;">二级：热重载配置与 Prompt</b><div style="font-size:11px;color:var(--muted);">先在独立 Provider 预校验全部 YAML/角色卡/Prompt，通过后热载并保留群参数覆盖</div></div>
            <button class="primary sm" onclick="opsHotReload()">热重载</button>
          </div>
          <div class="row" style="justify-content:space-between;">
            <div><b style="font-size:12px;">三级：优雅重启进程</b><div style="font-size:11px;color:var(--muted);">守护进程等待本进程优雅退出后自动拉起；不带 --open-browser 重复弹窗</div></div>
            <button class="danger sm" onclick="opsGracefulRestart()">优雅重启</button>
          </div>
          <pre id="recoveryResultBox" class="ops-pre" style="max-height:200px;">尚未执行恢复操作。</pre>
        </div>
      </section>
    </div>

    <div class="ops-grid">
      <section class="card">
        <div class="card-head"><span>群聊实时参数面板</span><span class="badge ok">Pydantic 校验 · 落盘保留</span></div>
        <div class="card-body" style="display:flex;flex-direction:column;gap:8px;">
          <div class="form-grid">
            <label class="ops-label">group_chat.mode<select id="gcMode" class="ops-select"><option value="quiet">quiet</option><option value="normal">normal</option><option value="active">active</option></select></label>
            <label class="ops-label">reply_threshold<input id="gcReplyTh" class="ops-input"/></label>
            <label class="ops-label">active_reply_threshold<input id="gcActiveTh" class="ops-input"/></label>
            <label class="ops-label">max_recent_group_messages<input id="gcMaxRecent" class="ops-input"/></label>
            <label class="ops-label">continuation_window_seconds<input id="gcContWin" class="ops-input"/></label>
            <label class="ops-label">continuation_bonus<input id="gcContBonus" class="ops-input"/></label>
          </div>
          <div class="ops-checks">
            <label><input type="checkbox" id="gcNativeHist"/> native_history_enabled（原生 user/assistant 交替历史）</label>
            <label><input type="checkbox" id="gcEnabled"/> group_chat.enabled</label>
          </div>
          <div class="row" style="justify-content:space-between;flex-wrap:wrap;">
            <button class="primary sm" onclick="opsSaveGroupParams()">应用并保存群参数</button>
            <button class="sm" onclick="opsClearGroupOverrides()">清除覆盖恢复 YAML 默认</button>
          </div>
          <div class="section-title" style="margin-top:6px;">Bridge 运行时开关（与实时页联动）</div>
          <div class="ops-checks" id="rtSettingsBox"></div>
          <pre id="groupParamsJson" class="ops-pre" style="max-height:200px;"></pre>
        </div>
      </section>

      <section class="card">
        <div class="card-head"><span>在线数据库备份快照</span><button class="sm" onclick="opsLoadBackups()">刷新备份列表</button></div>
        <div class="card-body" style="display:flex;flex-direction:column;gap:8px;">
          <div class="row">
            <input id="backupLabel" class="ops-input" value="console_manual" placeholder="备份标签（英文/数字）"/>
            <button class="primary sm" onclick="opsCreateBackup()">创建在线备份</button>
          </div>
          <div style="font-size:11px;color:var(--muted);">使用 SQLite Online Backup API 写入 data/backups/，不阻塞读写锁；单会话级恢复请用「调试实验室 → 导出/导入 JSON」。</div>
          <div id="backupsBox" style="max-height:240px;overflow:auto;font-size:11px;">加载中…</div>
        </div>
      </section>
    </div>

    <section class="card">
      <div class="card-head"><span>控制台操作审计日志</span><button class="sm" onclick="opsLoadAudit()">刷新审计</button></div>
      <div class="card-body scroll" style="max-height:340px;">
        <table class="ops-table" id="auditTable"><thead><tr><th>时间</th><th>动作</th><th>目标</th><th>变更摘要（已脱敏）</th></tr></thead><tbody></tbody></table>
      </div>
    </section>
  </div>

  <!-- TAB 6: WHOLE GROUP MEMORY MANAGEMENT -->
  <div id="tab-gmem" class="hidden" style="display:flex;flex-direction:column;gap:14px;">
    <section class="card">
      <div class="card-body" style="display:flex;flex-direction:column;gap:10px;">
        <div class="row" style="flex-wrap:wrap;">
          <b style="font-size:13px;">选择群聊：</b>
          <select id="gmGroupSelect" class="ops-select" style="width:auto;min-width:340px;" onchange="gmOnGroupChange(this.value)"></select>
          <input id="gmGroupManual" class="ops-input" style="width:280px;" placeholder="或粘贴完整群 group_openid"/>
          <button class="sm" onclick="gmUseManualGroup()">使用手填群 ID</button>
          <button class="sm" onclick="gmLoadGroups(true)">刷新群列表</button>
          <span id="gmGroupBadge" class="badge info">未选择群</span>
        </div>
        <div id="gmScopeNote" style="font-size:11px;color:var(--muted);"></div>
      </div>
    </section>

    <div class="ops-grid">
      <section class="card">
        <div class="card-head"><span>群成员范围勾选 & 批量重置</span><span class="badge gold">默认保护制作人</span></div>
        <div class="card-body" style="display:flex;flex-direction:column;gap:8px;">
          <div class="row" style="flex-wrap:wrap;">
            <button class="sm" onclick="gmSelectAll(true)">全选</button>
            <button class="sm" onclick="gmSelectAll(false)">全不选</button>
            <button class="sm" onclick="gmSelectNonOwner()">仅选非制作人</button>
            <span style="font-size:11px;color:var(--muted);">勾选谁就只操作谁，不会碰未勾选的会话</span>
          </div>
          <div id="gmMembersBox" style="max-height:260px;overflow:auto;border:1px solid var(--border);border-radius:8px;padding:8px;font-size:11px;">请选择群聊。</div>
          <div class="ops-sub">
            <b style="font-size:12px;">对勾选成员批量清理以下范围：</b>
            <div class="ops-checks" style="margin:8px 0;">
              <label><input type="checkbox" class="gmResetScope" value="episodic" checked/>情景记忆</label>
              <label><input type="checkbox" class="gmResetScope" value="profile"/>画像槽位</label>
              <label><input type="checkbox" class="gmResetScope" value="milestones"/>里程碑</label>
              <label><input type="checkbox" class="gmResetScope" value="flags"/>custom_flags</label>
              <label><input type="checkbox" class="gmResetScope" value="relationship"/>好感与阶段</label>
              <label><input type="checkbox" class="gmResetScope" value="history"/>历史对话轮次</label>
            </div>
            <div class="row" style="justify-content:space-between;flex-wrap:wrap;">
              <label style="font-size:11px;color:var(--muted);"><input type="checkbox" id="gmBackupFirst" checked/>操作前在线备份整库</label>
              <button class="danger sm" onclick="gmBatchReset()">对勾选成员批量清理</button>
            </div>
          </div>
        </div>
      </section>

      <section class="card">
        <div class="card-head"><span>写入全群共同回忆（广播到成员）</span><span class="badge info">两种可见范围</span></div>
        <div class="card-body" style="display:flex;flex-direction:column;gap:8px;">
          <div style="font-size:11px;color:var(--muted);">用途：比如一次全群线下活动、大家共同的梗，想让她对群里每个人都记得。</div>
          <textarea id="gmBcContent" class="ops-ta" rows="3" placeholder="例如：2026年圣诞前夕，群里大家一起在初星学园排练厅陪琴音做了通宵加练。"></textarea>
          <div class="form-grid">
            <label class="ops-label">类别 category<select id="gmBcCat" class="ops-select"><option value="shared_event">shared_event 共同事件</option><option value="emotional_milestone">emotional_milestone 羁绊节点</option><option value="preference">preference 喜好</option></select></label>
            <label class="ops-label">日期 event_date（可选）<input id="gmBcDate" class="ops-input" placeholder="YYYY-MM-DD"/></label>
            <label class="ops-label">重要度 importance<input id="gmBcImp" class="ops-input" value="0.85"/></label>
            <label class="ops-label">写入方式<select id="gmBcMode" class="ops-select"><option value="member_copy">按成员各自写入（推荐，严格归属 speaker_id 不串人）</option><option value="character_global">角色全局共享（1 条，该角色所有会话含私聊/别群均可见）</option></select></label>
          </div>
          <div class="row" style="justify-content:space-between;flex-wrap:wrap;">
            <label style="font-size:11px;color:var(--muted);"><input type="checkbox" id="gmBcIncludeOwner" checked/> 也包含制作人</label>
            <button class="primary sm" onclick="gmBroadcast()">写入共同回忆到勾选成员</button>
          </div>
          <pre id="gmActionResult" class="ops-pre" style="max-height:220px;">批量操作结果会显示在这里。</pre>
        </div>
      </section>
    </div>

    <section class="card">
      <div class="card-head">
        <span>全群成员记忆总览（跨成员检索与逐条管理）</span>
        <div class="row" style="flex-wrap:wrap;">
          <select id="gmFilterKind" class="ops-select" style="width:auto;" onchange="gmLoadOverview()">
            <option value="all">全部类型</option><option value="episodic">情景记忆</option><option value="profile">画像槽位</option><option value="milestone">里程碑</option>
          </select>
          <select id="gmFilterSpeaker" class="ops-select" style="width:auto;" onchange="gmLoadOverview()"><option value="">全部成员</option></select>
          <input id="gmFilterQuery" class="ops-input" style="width:180px;" placeholder="搜索内容/关键词" onkeydown="if(event.key==='Enter')gmLoadOverview()"/>
          <button class="primary sm" onclick="gmLoadOverview()">查询</button>
          <button class="sm" onclick="gmLoadOverview()">刷新</button>
        </div>
      </div>
      <div class="card-body" style="display:flex;flex-direction:column;gap:10px;">
        <div id="gmOverviewSummary" style="font-size:11px;color:var(--muted);"></div>
        <div id="gmItemsBox" style="max-height:520px;overflow:auto;font-size:11px;">请选择群聊查看全群记忆。</div>
        <details>
          <summary>角色全局共享记忆（scope=character_global，影响该角色全部会话）<span id="gmGlobalCount" class="badge warn">0</span></summary>
          <div id="gmGlobalBox" style="margin-top:6px;font-size:11px;"></div>
        </details>
      </div>
    </section>
  </div>
"""

DEBUG_MODAL_HTML = r"""
<div id="traceModalMask" class="ops-modal-mask hidden" onclick="if(event.target===this)closeTraceModal()">
  <div class="ops-modal">
    <div class="card-head"><b>TurnTrace / 消息组装与 Prefix Cache 详情</b><button class="sm" onclick="closeTraceModal()">关闭</button></div>
    <div class="ops-modal-body" id="traceModalBody">加载中…</div>
  </div>
</div>
"""

DEBUG_JS = r"""
// ---------------- Debug toolkit shared helpers ----------------
let opsTargetSid = '';
const READ_SWITCH_LABELS = [
  ['read_episodic', '读情景记忆'],
  ['read_profile', '读画像槽位'],
  ['read_milestones', '读羁绊里程碑'],
  ['read_lorebook', '读世界书 Lorebook'],
  ['read_canon', '读原作剧情 Canon'],
  ['read_world', '读世界事实 Canon'],
  ['write_long_term_memory', '允许写入长期记忆(画像+情景)'],
  ['write_milestones', '允许写新里程碑'],
  ['write_flags', '允许更新 custom_flags'],
  ['lock_relationship', '锁定好感/关系不变(仅收紧)'],
];

async function opsApi(path, method, body) {
  const opts = {method: method || 'GET'};
  if (body !== undefined) {
    opts.headers = {'Content-Type': 'application/json'};
    opts.body = JSON.stringify(body);
  }
  const r = await fetch('/api/qq/ops' + path, opts);
  const data = await r.json().catch(() => ({detail: r.status}));
  if (!r.ok) {
    const msg = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail || data);
    toast(msg, true);
    throw new Error(msg);
  }
  return data;
}

function opsShow(elId, obj) {
  const el = document.getElementById(elId);
  if (el) el.innerHTML = `<pre class="ops-pre" style="margin:0;">${esc(typeof obj === 'string' ? obj : JSON.stringify(obj, null, 2))}</pre>`;
}

let opsSessionCache = [];

function nickOf(x) {
  const alias = (x.member_alias || '').trim();
  const nick = (x.sender_name || '').trim();
  if (alias && nick && alias !== nick) return `${alias}(${nick})`;
  if (alias || nick) return alias || nick;
  return '群友' + ((x.actor_openid || x.sid || '').slice(-4) || '');
}

async function opsRefreshSessionPicker() {
  try { await loadGroups(); } catch (e) {}
  const list = [];
  (groupsData.groups || []).forEach(g => (g.members || []).forEach(m => {
    const gname = g.group_alias || ('群' + (g.group_openid || '').slice(-4));
    list.push({sid: m.session_id, actor_openid: m.actor_openid || '', group: gname, member_alias: m.member_alias, sender_name: m.sender_name});
  }));
  (groupsData.c2c || []).forEach(c => list.push({sid: c.session_id, actor_openid: c.actor_openid || '', group: '私聊', member_alias: c.member_alias, sender_name: c.sender_name}));
  Object.values(liveSessions || {}).forEach(s => {
    if (!list.find(x => x.sid === s.session_id)) list.push({sid: s.session_id, actor_openid: '', group: '实时会话', member_alias: '', sender_name: ''});
  });
  opsSessionCache = list;
  opsRenderSessionOptions();
}

function opsRenderSessionOptions() {
  const full = document.getElementById('opsFullIdToggle') ? document.getElementById('opsFullIdToggle').checked : true;
  const sel = document.getElementById('opsSessionSelect');
  sel.innerHTML = '<option value="">-- 选择会话（昵称 / 完整 openid / session_id）--</option>' + opsSessionCache.map(x => {
    const oid = full ? (x.actor_openid || '(无 openid)') : (x.actor_openid ? x.actor_openid.slice(0,6) + '…' + x.actor_openid.slice(-4) : '-');
    const label = `${x.group} ｜ ${nickOf(x)} ｜ openid: ${oid} ｜ ${x.sid}`;
    return `<option value="${esc(x.sid)}" title="${esc(x.sid)}">${esc(label)}</option>`;
  }).join('');
  if (opsTargetSid) sel.value = opsTargetSid;
}

async function copyText(s) {
  if (!s) return toast('没有可复制的内容', true);
  try {
    await navigator.clipboard.writeText(s);
  } catch (e) {
    const ta = document.createElement('textarea');
    ta.value = s; document.body.appendChild(ta); ta.select();
    document.execCommand('copy'); ta.remove();
  }
  toast('已复制: ' + (s.length > 36 ? s.slice(0, 18) + '…' + s.slice(-6) : s));
}

function opsCopyTargetId(kind) {
  const sid = opsRequireTarget();
  if (kind === 'session') return copyText(sid);
  const found = opsSessionCache.find(x => x.sid === sid);
  const oid = found && found.actor_openid ? found.actor_openid : (sid.startsWith('qq_c2c_') ? sid.slice(7) : '');
  if (!oid) return toast('未能从会话解析 openid（群共享会话请直接复制 session_id）', true);
  copyText(oid);
}

async function opsPickSession(sid) {
  if (!sid) return;
  opsTargetSid = sid;
  document.getElementById('opsTargetBadge').textContent = sid;
  document.getElementById('opsSessionSelect').value = sid;
  await opsLoadSwitchesIntoForm();
  if (activeTab === 'lab') {
    opsLoadFlags();
  }
}

function opsUseManualSession() {
  const v = document.getElementById('opsSessionManual').value.trim();
  if (!v) return toast('请先填写 session_id', true);
  opsTargetSid = v;
  document.getElementById('opsTargetBadge').textContent = v;
  opsLoadSwitchesIntoForm();
}

function opsUseSelectedMember() {
  if (!selectedSid) return toast('请先在群聊页点选一个成员', true);
  opsTargetSid = selectedSid;
  document.getElementById('opsTargetBadge').textContent = selectedSid;
  opsLoadSwitchesIntoForm();
}

function opsRequireTarget() {
  if (!opsTargetSid) {
    toast('请先在调试实验室顶部选择目标会话', true);
    throw new Error('no target session');
  }
  return opsTargetSid;
}

async function initLabTab() {
  await opsRefreshSessionPicker();
  if (!opsTargetSid && selectedSid) opsPickSession(selectedSid);
  else if (opsTargetSid) opsLoadSwitchesIntoForm();
  opsLoadTestCases();
  opsFillScriptPreset();
  opsLoadAsyncAudit();
}

async function initOpsTab() {
  opsLoadQueue();
  opsLoadGroupParams();
  opsLoadBackups();
  opsLoadAudit();
}

// ---- #1 #2 #3 #15 ----
async function opsSelectiveReset() {
  const sid = opsRequireTarget();
  const scopes = Array.from(document.querySelectorAll('.resetScope:checked')).map(x => x.value);
  if (!scopes.length) return toast('至少勾选一个范围', true);
  if (!confirm(`确认对 ${sid} 执行选择性重置？\n范围: ${scopes.join(', ')}`)) return;
  const res = await opsApi(`/sessions/${encodeURIComponent(sid)}/selective-reset`, 'POST', {
    scopes, backup_first: document.getElementById('resetBackupFirst').checked
  });
  opsShow('opsSessionResult', {ok: true, scopes: res.scopes, backup_path: res.backup_path});
  toast('选择性重置已完成');
}

async function opsLoadSwitchesIntoForm() {
  if (!opsTargetSid) return;
  const data = await opsApi(`/switches/${encodeURIComponent(opsTargetSid)}`);
  const sw = data.switches || {};
  document.getElementById('opsSwitchChecks').innerHTML = READ_SWITCH_LABELS.map(([k, label]) =>
    `<label title="${k}"><input type="checkbox" class="swBox" data-key="${k}" ${sw[k] ? 'checked' : ''}/> ${label}</label>`
  ).join('');
  const io = data.injection_overrides || {};
  document.getElementById('ovForceCanon').value = (io.force_canon_ids || []).join(',');
  document.getElementById('ovExcludeCanon').value = (io.exclude_canon_ids || []).join(',');
  document.getElementById('ovForceLore').value = (io.force_lore_ids || []).join(',');
  document.getElementById('ovExcludeLore').value = (io.exclude_lore_ids || []).join(',');
  document.getElementById('ovExcludeMem').value = (io.exclude_memory_ids || []).join(',');
  document.getElementById('ovTemp').value = io.temperature_override != null ? io.temperature_override : '';
  try {
    const flags = await opsApi(`/sessions/${encodeURIComponent(opsTargetSid)}/flags`);
    if (!document.getElementById('opsAnchorInput').value) {
      document.getElementById('opsAnchorInput').value = flags.next_turn_anchor || '';
    }
  } catch (e) {}
}

async function opsSaveSwitches() {
  const sid = opsRequireTarget();
  const switches = {};
  document.querySelectorAll('.swBox').forEach(b => { switches[b.dataset.key] = b.checked; });
  await opsApi(`/switches/${encodeURIComponent(sid)}`, 'POST', {switches});
  toast('会话读写开关已保存（立即对下一轮生效）');
  opsLoadSwitchesIntoForm();
}

async function opsApplyPreset(preset) {
  const sid = opsRequireTarget();
  const res = await opsApi(`/sessions/${encodeURIComponent(sid)}/presets/${preset}`, 'POST', {force: document.getElementById('presetForce').checked});
  opsShow('opsSessionResult', {preset: res.preset, capped_by_guest_policy: res.capped_by_guest_policy, affection: res.state.affection, relationship_stage: res.state.relationship_stage});
  toast(res.capped_by_guest_policy ? '已应用，但被群友上限封顶（未勾强制）' : '状态预设已应用');
}

async function opsSaveAnchor() {
  const sid = opsRequireTarget();
  const rawTurn = document.getElementById('opsAnchorForTurn').value.trim();
  const body = {next_turn_anchor: document.getElementById('opsAnchorInput').value};
  if (rawTurn) body.next_turn_anchor_for_turn = parseInt(rawTurn, 10);
  const st = await opsApi(`/sessions/${encodeURIComponent(sid)}/anchor-flags`, 'POST', body);
  toast(`锚点已保存 (next_turn_anchor_for_turn=${st.next_turn_anchor_for_turn})`);
}

async function opsSetFlag(del) {
  const sid = opsRequireTarget();
  const k = document.getElementById('opsFlagKey').value.trim();
  if (!k) return toast('请填写 flag 名称', true);
  const raw = document.getElementById('opsFlagVal').value.trim();
  let v = raw;
  if (raw === 'true') v = true; else if (raw === 'false') v = false; else if (raw !== '' && !isNaN(Number(raw))) v = Number(raw);
  const st = await opsApi(`/sessions/${encodeURIComponent(sid)}/anchor-flags`, 'POST', {flag_key: k, flag_value: v, delete_flag: del});
  toast('custom_flags 已更新');
  opsShow('opsFlagsBox', st.custom_flags);
  opsLoadFlags();
}

async function opsRollbackLast() {
  const sid = opsRequireTarget();
  if (!confirm(`确认回退 ${sid} 上一轮对话与记忆写入？（群聊最多回退最后 1 轮）`)) return;
  const res = await opsApi(`/sessions/${encodeURIComponent(sid)}/rollback`, 'POST', {});
  toast(`已回退：轮次 ${res.rolled_back_from} → ${res.turn_count}`);
  opsShow('opsSessionResult', res);
}

// ---- #5 #6 #8 ----
async function opsInjectMemory() {
  const sid = opsRequireTarget();
  const kind = document.getElementById('injKind').value;
  const content = document.getElementById('injContent').value.trim();
  const payload = {
    kind, content, summary: content, title: content.slice(0, 30) || '测试里程碑',
    category: document.getElementById('injCat').value,
    event_date: document.getElementById('injDate').value.trim() || null,
    speaker_id: document.getElementById('injSpeaker').value.trim() || 'default',
    scope: document.getElementById('injScope').value,
    importance: parseFloat(document.getElementById('injImp').value || '0.8'),
    pinned: document.getElementById('injPinned').checked,
  };
  if (kind === 'profile') { payload.key = document.getElementById('injKey').value.trim(); payload.value = content; }
  if (!payload.value && kind === 'profile') return toast('画像 value 不能为空', true);
  if (document.getElementById('injTtl').value.trim()) payload.ttl_days = parseInt(document.getElementById('injTtl').value.trim(), 10);
  if (kind === 'episodic' && !content) return toast('情景记忆内容不能为空', true);
  if (kind === 'profile' && !payload.key) return toast('画像 key 不能为空', true);
  await opsApi(`/sessions/${encodeURIComponent(sid)}/inject-memory`, 'POST', {data: payload});
  toast('测试记忆已注入');
  opsLoadFlags();
}

async function opsCopyMemories() {
  const sid = opsRequireTarget();
  const tgt = document.getElementById('copyTargetSid').value.trim();
  if (!tgt) return toast('请填写目标 session_id', true);
  const spk = document.getElementById('copyTargetSpeaker').value.trim() || null;
  if (!confirm(`将 ${sid} 的画像/里程碑/情景记忆复制到 ${tgt}？（不自动跨说话人合并，目标 speaker=${spk || '保留原 speaker'}）`)) return;
  const res = await opsApi(`/sessions/${encodeURIComponent(sid)}/copy-memories`, 'POST', {
    target_session_id: tgt, mode: 'merge', target_speaker_id: spk
  });
  opsShow('opsSessionResult', res);
  toast('记忆复制完成');
}

async function opsExportBundle() {
  const sid = opsRequireTarget();
  const data = await opsApi(`/sessions/${encodeURIComponent(sid)}/export`);
  const blob = new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `session_bundle_${sid}_${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
  toast('已导出会话 JSON');
}

function opsImportBundleFile(input) {
  const sid = opsRequireTarget();
  const file = input.files && input.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = async () => {
    try {
      const bundle = JSON.parse(String(reader.result));
      const res = await opsApi(`/sessions/${encodeURIComponent(sid)}/import`, 'POST', {
        bundle, mode: document.getElementById('importMode').value
      });
      opsShow('opsSessionResult', res);
      toast('JSON 导入完成');
    } catch (e) { toast('导入失败: ' + e.message, true); }
  };
  reader.readAsText(file, 'utf-8');
  input.value = '';
}

async function opsLoadFlags() {
  if (!opsTargetSid) return;
  const data = await opsApi(`/sessions/${encodeURIComponent(opsTargetSid)}/flags`);
  const flagsStr = Object.entries(data.custom_flags || {}).map(([k, v]) => `<span class="badge info">${esc(k)}=${esc(JSON.stringify(v))}</span>`).join(' ') || '<span style="color:var(--muted)">(空)</span>';
  const gateRows = (data.gates || []).slice(0, 80).map(g =>
    `<tr><td>${esc(g.kind)}</td><td>${esc(g.title)}</td><td>${esc((g.required_flags||[]).join(', '))}</td><td>${g.unlocked ? '<span class="badge ok">已解锁</span>' : `<span class="badge warn">缺 ${esc((g.missing_flags||[]).join(',')) || '阶段'}</span>`}</td></tr>`
  ).join('');
  document.getElementById('opsFlagsBox').innerHTML = `<div style="margin-bottom:6px;">${flagsStr}</div>` +
    (gateRows ? `<table class="ops-table"><thead><tr><th>来源</th><th>条目</th><th>需要 flags</th><th>状态</th></tr></thead><tbody>${gateRows}</tbody></table>` : '<div style="color:var(--muted);">没有带 required_flags 的条目</div>');
}

// ---- #7 canon & overrides ----
function opsCsv(val) { return val ? val.split(',').map(s => s.trim()).filter(Boolean) : []; }

async function opsSaveOverrides() {
  const sid = opsRequireTarget();
  const t = document.getElementById('ovTemp').value.trim();
  await opsApi(`/switches/${encodeURIComponent(sid)}`, 'POST', {
    injection_overrides: {
      force_canon_ids: opsCsv(document.getElementById('ovForceCanon').value),
      exclude_canon_ids: opsCsv(document.getElementById('ovExcludeCanon').value),
      force_lore_ids: opsCsv(document.getElementById('ovForceLore').value),
      exclude_lore_ids: opsCsv(document.getElementById('ovExcludeLore').value),
      exclude_memory_ids: opsCsv(document.getElementById('ovExcludeMem').value),
      temperature_override: t ? parseFloat(t) : null,
    }
  });
  toast('强制注入/屏蔽已应用到目标会话后续轮次');
}

async function opsClearOverrides() {
  const sid = opsRequireTarget();
  ['ovForceCanon','ovExcludeCanon','ovForceLore','ovExcludeLore','ovExcludeMem','ovTemp'].forEach(id => document.getElementById(id).value = '');
  await opsApi(`/switches/${encodeURIComponent(sid)}`, 'POST', {
    injection_overrides: {
      force_canon_ids: [], exclude_canon_ids: [], force_lore_ids: [], exclude_lore_ids: [], exclude_memory_ids: [], temperature_override: null
    }
  });
  toast('已清空强制/屏蔽配置');
}

async function opsLoadCanon() {
  const qs = new URLSearchParams();
  if (opsTargetSid) qs.set('session_id', opsTargetSid);
  qs.set('producer_only', document.getElementById('canonProdOnly').checked ? 'true' : 'false');
  qs.set('query', document.getElementById('canonQuery').value);
  const data = await opsApi('/canon?' + qs.toString());
  const rows = (data.items || []).map(c =>
    `<tr><td><b>${esc(c.title)}</b><div style="color:var(--muted);font-size:10px;">${esc(c.id)}</div></td>` +
    `<td>${c.is_producer_episode ? '<span class="badge gold">制作人</span>' : ''}${c.gate_pass ? '<span class="badge ok">门控通过</span>' : `<span class="badge warn">未过门控${c.missing_flags && c.missing_flags.length ? ':' + esc(c.missing_flags.join(',')) : ''}</span>`}</td>` +
    `<td><button class="sm" onclick="opsQuickForceCanon('${esc(c.id)}')">强制注入</button></td></tr>`
  ).join('');
  document.getElementById('canonBrowserBox').innerHTML = `<div style="margin-bottom:4px;color:var(--muted);">共返回 ${data.returned} / ${data.total_pack} 条</div><table class="ops-table"><thead><tr><th>剧情</th><th>门禁</th><th></th></tr></thead><tbody>${rows}</tbody></table>`;
}

function opsQuickForceCanon(cid) {
  const cur = document.getElementById('ovForceCanon').value;
  const list = opsCsv(cur);
  if (!list.includes(cid)) list.push(cid);
  document.getElementById('ovForceCanon').value = list.join(', ');
  toast('已加入强制注入列表，点「应用强制/屏蔽」保存');
}

// ---- #9 dry-run & test cases ----
function renderDryResultHtml(res) {
  if (!res.ok) return `<div class="badge warn">${esc(res.note || 'dry-run 未返回 trace')}</div>`;
  const st = res.retrieval_status || {};
  const stBadges = ['canon','episodic','lorebook','world'].map(k => {
    const d = st[k] || {};
    return `<span class="badge ${d.searched ? 'ok' : 'warn'}">${k}:${d.searched ? '已检索' : '未检索'}${d.reason ? '(' + esc(d.reason) + ')' : ''}</span>`;
  }).join(' ');
  const candRows = (res.canon_top_candidates || []).slice(0, 8).map(c =>
    `<tr><td>${esc(c.title || c.episode_id)}<div style="color:var(--muted);font-size:10px;">${esc(c.episode_id)}</div></td><td>${Number(c.raw_cosine||0).toFixed(4)}</td><td>${c.injected_final ? '<span class="badge ok">已注入</span>' : (c.in_top_k ? '<span class="badge info">topK内</span>' : '<span class="badge">未入</span>')}</td><td style="font-size:10px;">${esc(c.reason||'')}</td></tr>`
  ).join('');
  return `<div class="row" style="flex-wrap:wrap;margin-bottom:6px;"><span class="badge ok">LLM tokens=${res.llm_tokens_used}</span><span class="badge">${res.elapsed_ms}ms</span>${stBadges}</div>` +
    `<div style="margin-bottom:4px;">剧情命中: ${esc((res.canon_hit_ids||[]).join(', ')||'无')} · 实际注入剧情: ${esc((res.injected_canon_ids||[]).join(', ')||'无')}</div>` +
    `<div style="margin-bottom:4px;">世界书命中: ${esc((res.lorebook_hits||[]).join(', ')||'无')} · 情景记忆注入数: ${(res.injected_context_counts||{}).episodic || 0}</div>` +
    (candRows ? `<table class="ops-table"><thead><tr><th>剧情候选 Top</th><th>余弦</th><th>注入</th><th>原因</th></tr></thead><tbody>${candRows}</tbody></table>` : '') +
    `<details style="margin-top:6px;"><summary>Ephemeral tail 预览（组装片段）</summary><pre class="ops-pre">${esc(res.ephemeral_tail_preview || '')}</pre></details>`;
}

async function opsDryRun() {
  const q = document.getElementById('dryQuery').value.trim();
  if (!q) return toast('请输入测试问题', true);
  const res = await opsApi('/dry-run', 'POST', {
    session_id: opsTargetSid || null,
    query: q,
    use_sandbox_state: document.getElementById('drySandboxInit').checked,
  });
  document.getElementById('dryResultBox').innerHTML = renderDryResultHtml(res);
}

async function opsLoadTestCases() {
  const data = await opsApi('/test-cases');
  const items = data.items || [];
  document.getElementById('tcListBox').innerHTML = items.length ? items.map(c =>
    `<div class="item" style="padding:6px;margin-bottom:4px;"><div class="row" style="justify-content:space-between;"><b>${esc(c.name)}</b><div class="row">` +
    `<button class="sm" onclick="opsRunSingleTestCase('${esc(c.id)}')">跑</button><button class="danger sm" onclick="opsDelTestCase('${esc(c.id)}')">删</button></div></div>` +
    `<div style="color:var(--muted);font-size:10px;">${esc(c.query)} · 期望剧情 ${esc((c.expect_canon_ids||[]).join(',')||'-')}</div></div>`
  ).join('') : '<div style="color:var(--muted);">暂无保存的试金石用例</div>';
}

async function opsSaveTestCase() {
  const q = document.getElementById('tcQuery').value.trim();
  if (!q) return toast('请填写测试问题', true);
  await opsApi('/test-cases', 'POST', {data: {
    name: document.getElementById('tcName').value.trim() || q.slice(0, 12),
    session_id: document.getElementById('tcSid').value.trim() || opsTargetSid || '',
    query: q,
    expect_canon_ids: opsCsv(document.getElementById('tcExpectCanon').value),
    forbid_canon_ids: opsCsv(document.getElementById('tcForbidCanon').value),
    expect_lore_ids: opsCsv(document.getElementById('tcExpectLore').value),
  }});
  toast('试金石已保存');
  opsLoadTestCases();
}

async function opsDelTestCase(id) {
  await opsApi('/test-cases/' + encodeURIComponent(id), 'DELETE');
  opsLoadTestCases();
}

async function opsRunSingleTestCase(id) {
  const res = await opsApi('/test-cases/run', 'POST', {case_ids: [id]});
  renderTcRunResults(res);
}

async function opsRunTestCases() {
  const res = await opsApi('/test-cases/run', 'POST', {case_ids: []});
  renderTcRunResults(res);
}

function renderTcRunResults(res) {
  const rows = (res.results || []).map(r =>
    `<tr><td>${r.passed ? '<span class="badge ok">PASS</span>' : '<span class="badge danger">FAIL</span>'} ${esc(r.name)}</td><td>${esc((r.failures||[]).join('; ') || '全部断言通过')}</td><td style="font-size:10px;">剧情:${esc((r.injected_canon_ids||[]).join(',')||'-')}<br/>世界书:${esc((r.lorebook_hits||[]).join(',')||'-')}</td></tr>`
  ).join('');
  document.getElementById('tcListBox').innerHTML = `<div style="margin-bottom:6px;"><b>预演结果：${res.passed}/${res.total} 通过 · 消耗 LLM tokens=${res.llm_tokens_used}</b></div><table class="ops-table"><thead><tr><th>用例</th><th>断言</th><th>实际注入</th></tr></thead><tbody>${rows}</tbody></table>`;
}

// ---- #11 #12 #16 sandbox ----
let sbLastText = '';
function opsRenderSandboxTurns(turns) {
  const box = document.getElementById('sandboxTranscript');
  turns.forEach(t => {
    const u = document.createElement('div');
    u.className = 'sandbox-bubble user';
    u.innerHTML = `<div style="font-size:10px;color:var(--muted);">${esc(t.sender_name || t.actor_openid || 'user')} ${t.is_owner ? '<span class="badge gold">制作人</span>' : ''}</div><div>${esc(t.inputText || '')}</div>`;
    const b = document.createElement('div');
    b.className = 'sandbox-bubble ' + (t.error ? 'err' : 'bot');
    const meta = t.error ? esc(t.error) : `turn#${t.turn_index || '-'} · ${esc(t.speaker_role_label || '')} · 注入:${esc(JSON.stringify(t.injected_context_counts || {}))}`;
    b.innerHTML = `<div style="font-size:10px;color:var(--muted);margin-bottom:4px;">角色回复 · ${meta}</div><div style="white-space:pre-wrap;">${esc(t.reply || (t.error ? '' : '(无文本输出，已走门控/降级路径)'))}</div>`;
    box.appendChild(u);
    box.appendChild(b);
  });
  box.scrollTop = box.scrollHeight;
}

async function opsSetFault(mode) {
  await opsApi('/sandbox/fault', 'POST', {mode});
  const badge = document.getElementById('faultBadge');
  badge.textContent = mode ? '故障注入中: ' + mode : '故障关闭';
  badge.className = mode ? 'badge danger' : 'badge ok';
}

async function opsSandboxSend(repeatLast) {
  const text = repeatLast ? sbLastText : document.getElementById('sbInput').value.trim();
  if (!text) return toast('请输入沙盒消息', true);
  sbLastText = text;
  const osv = document.getElementById('sbOwnerSel').value;
  const isOwner = osv === 'true' ? true : (osv === 'false' ? false : null);
  const res = await opsApi('/sandbox/chat', 'POST', {
    session_id: opsTargetSid || 'console_sandbox',
    text,
    speaker_openid: document.getElementById('sbSpeakerOpenid').value.trim() || null,
    speaker_name: document.getElementById('sbSpeakerName').value.trim(),
    is_owner: isOwner,
    temperature: parseFloat(document.getElementById('sbTemp').value || '0.7'),
    sync_from_real: document.getElementById('sbSyncReal').checked,
  });
  res.inputText = text;
  opsRenderSandboxTurns([res]);
  if (!repeatLast) document.getElementById('sbInput').value = '';
}

async function opsSandboxRollback() {
  const sbSid = 'sb_' + (opsTargetSid || 'console_sandbox');
  await opsApi('/sandbox/rollback', 'POST', {sandbox_session_id: sbSid});
  toast('沙盒已回退上一轮');
}

async function opsSandboxReset() {
  await opsApi('/sandbox/reset', 'POST');
  document.getElementById('sandboxTranscript').innerHTML = '<div style="color:var(--muted);font-size:11px;">沙盒已清空（全新内存库）。</div>';
  toast('沙盒已重置');
}

function opsFillScriptPreset() {
  const el = document.getElementById('scriptJson');
  if (el && !el.value.trim()) {
    el.value = JSON.stringify([
      {actor_openid: 'guest_A_001', sender_name: '群友阿明', is_owner: false, content: '琴音，我周末要去大阪看演唱会哦，帮我保密。'},
      {actor_openid: 'owner_B_001', sender_name: '制作人', is_owner: true, content: '琴音，你还记不记得我们一起去游乐园约会的事？'},
      {actor_openid: 'guest_A_001', sender_name: '群友阿明', is_owner: false, content: '琴音，我上次跟你说的周末要去看谁的演唱会？你还记得吗？'},
    ], null, 2);
  }
}

async function opsRunScript() {
  let steps = [];
  try { steps = JSON.parse(document.getElementById('scriptJson').value || '[]'); }
  catch (e) { return toast('剧本 JSON 格式错误: ' + e.message, true); }
  const box = document.getElementById('scriptResultBox');
  box.innerHTML = '<div style="color:var(--muted);">剧本执行中（含后台记忆队列排空）…</div>';
  const res = await opsApi('/sandbox/script', 'POST', {
    script_id: (opsTargetSid || 'lab') + '_' + Date.now().toString(36).slice(-4),
    steps, reset_first: document.getElementById('scriptResetFirst').checked
  });
  const html = (res.steps || []).map(s =>
    `<div class="item" style="margin-bottom:6px;"><div class="meta"><b>#${s.step_index} ${esc(s.sender_name)}</b>${s.is_owner ? '<span class="badge gold">制作人</span>' : '<span class="badge">群友</span>'}</div>` +
    `<div class="txt">入：${esc((steps[s.step_index-1] || {}).content || '')}</div><div class="txt" style="color:#34d399;">出：${esc(s.reply || s.error || '(空)')}</div></div>`
  ).join('');
  box.innerHTML = `<div style="font-size:11px;color:var(--muted);margin-bottom:6px;">${esc(res.note)}</div>` + html;
}

// ---- #10 #14 trace / state gate ----
function renderTraceDetailHtml(d) {
  const t = d.trace || {};
  const s = d.summary || {};
  const cc = d.cache_compare || {};
  const status = (t.rag_retrieval || {}).retrieval_status || s.retrieval_status || {};
  const conv = status.conversation || {};
  const web = status.research;
  const u = status.understanding;
  const webLabels = {off_topic:'偏离主题',incomplete:'缺少关键结果',stale:'资料过期',official_source:'有官方来源',sourced:'附有来源',unverified:'无可核实来源',conflict:'与原作冲突',inconclusive:'说法不一',empty:'未返回资料',none:'无摘要'};
  const participation = {silent:'保持沉默',react:'轻量接话',engage:'直接参与'};
  const intent = {correction:'重新核对', invitation:'未来邀请', followup:'追问', ordinary:'普通对话'};
  const certainty = {none:'无图片判断', unresolved:'线索不足', tentative:'仅有候选', disputed:'存在冲突或纠正'};
  const issues = [...(conv.conflicts||[]), ...((t.post_gate||{}).evidence_violations||[])];
  const hashBadge = cc.has_previous_turn
    ? (cc.system_prefix_identical ? '<span class="badge ok">静态前缀 Hash 与上轮一致</span>' : '<span class="badge warn">静态前缀 Hash 变化（检查人设/系统提示改动）</span>')
    : '<span class="badge">首轮/无前序 trace</span>';
  return `<div class="row" style="flex-wrap:wrap;">
    ${t.speaker_policy && t.speaker_policy.is_owner ? '<span class="badge gold">★ 制作人身份</span>' : '<span class="badge">非制作人/默认</span>'}
    <span class="badge info">${esc(s.execution_path)}</span><span class="badge">turn #${t.turn_index}</span>
    <span class="badge ${t.aborted ? 'danger' : 'ok'}">${t.aborted ? '已中止' : '完成'}</span>${hashBadge}
  </div>
  <div>session: <code>${esc(t.session_id)}</code> · trace_id: <code>${esc(t.trace_id)}</code></div>
  <div>注入计数: ${esc(JSON.stringify(s.injected_context_counts || {}))} · Cache 命中: ${(s.cache_metrics && s.cache_metrics.prompt_cache_hit_tokens) || 0} / ${(s.cache_metrics && s.cache_metrics.prompt_tokens) || 0}</div>
  ${u ? `<section class="card" style="padding:12px;margin:8px 0">
    <div><b>V6.0 · 对话理解</b>　${esc(u.status)} · ${esc(u.elapsed_ms)} ms · ${esc(u.intent)} · ${esc(u.confidence || '本地判断')}</div>
    <div>话题　${esc(u.domain || '开放话题')} · ${conv.topic_inherited?'已接续':'独立'} · 当前 ${esc(u.threads||0)} 个已识别话题</div>
    <div>检索改写　${esc(u.query || u.topic || '沿用原问')}</div>
    <div>证据　${esc((u.evidence||{}).source || '常规检索')} · ${esc(({covered:'已覆盖',missing:'依据不足',unknown:'未判定'})[(u.evidence||{}).coverage]||'—')}${(u.evidence||{}).conflict?' · 旧答与资料冲突':''}</div>
    <details><summary>相关消息、模型用量和判断依据</summary><pre class="ops-pre">${esc(JSON.stringify(u,null,2))}</pre></details>
  </section>` : ''}
  ${web ? `<div>群聊 · ${esc(participation[(t.group_willingness||{}).participation] || '常规')} · 保留 ${esc(web.group_messages_kept)} 条 · 联网 ${esc(web.reason)} · ${(web.rounds||[]).length} 轮 · ${esc(webLabels[web.quality] || web.quality)}</div>
  <div>联网证据 · ${web.delivered?'已送达模型':(t.trimmed_items||[]).includes('research:budget')?'预算不足，已移除':'未注入'} · 查询词 ${esc(web.query||'无')}</div>
  <details><summary>查询记录、来源和裁剪</summary><pre class="ops-pre">${esc(JSON.stringify({research:web,queries:t.search_query_sent,sources:t.search_sources,trimmed:t.trimmed_items},null,2))}</pre></details>` : ''}
  <div>图片诊断 · 本轮 ${(t.image_ids||[]).length} 张 · 引用旧图 ${((t.group_context||{}).recent_images||[]).length} 张 · 图片研究 ${t.image_research_used?'有线索':'无'} · ${esc((t.evidence_sources||[]).join(' / '))}</div>
  ${conv.intent ? `<div>对话理解 · ${esc(intent[conv.intent] || conv.intent)} · 指代 ${esc(conv.ambiguous?'有歧义':(conv.focus||[]).join(' / ')||'无')} · ${esc(certainty[conv.identity]||'')} · 候选 ${esc((conv.candidates||[]).join(' / ')||'无')}</div>
  <div>世界设定 · ${esc((status.world||{}).reason||'无')} · 剧情 · ${esc((status.canon||{}).reason||'无')} · 冲突与拦截 · ${esc(issues.join(' / ')||'无')}</div>
  <details><summary>证据来源和判断</summary><pre class="ops-pre">${esc(JSON.stringify(conv,null,2))}</pre></details>` : ''}
  <details><summary>外观候选与旧图描述</summary><pre class="ops-pre">${esc([
    ...(t.user_input||'').split('\n').filter(x=>x.includes('视觉说明')||x.includes('图片检索线索')),
    ...((t.group_context||{}).recent_images||[]).map(im=>im.caption)
  ].join('\n')||'无')}</pre></details>
  <details open><summary>Ephemeral Tail（本轮动态尾注，含 author_note / RAG / Canon）</summary><pre class="ops-pre">${esc(t.ephemeral_tail || '')}</pre></details>
  <details><summary>相邻轮 State Diff</summary><pre class="ops-pre">${esc(JSON.stringify(d.state_diff_from_prev_trace || {}, null, 2))}</pre></details>
  <details><summary>State Gate / Post Gate / Retrieval Status</summary><pre class="ops-pre">${esc(JSON.stringify({state_gate: t.state_gate, post_gate: t.post_gate, retrieval_status: s.retrieval_status, canon_top_candidates: (t.rag_retrieval||{}).canon_top_candidates}, null, 2))}</pre></details>
  <details><summary>最终回复 final_output</summary><pre class="ops-pre">${esc(t.final_output || '')}</pre></details>
  <details><summary>完整 TurnTrace JSON</summary><pre class="ops-pre">${esc(JSON.stringify(t, null, 2))}</pre></details>`;
}

async function openTraceModal(sessionId, traceId, turnIndex) {
  const mask = document.getElementById('traceModalMask');
  mask.classList.remove('hidden');
  const body = document.getElementById('traceModalBody');
  body.innerHTML = '<div style="color:var(--muted);">加载中…</div>';
  try {
    const qs = new URLSearchParams();
    if (traceId) qs.set('trace_id', traceId);
    if (sessionId) qs.set('session_id', sessionId);
    if (turnIndex) qs.set('turn_index', String(turnIndex));
    const d = await opsApi('/trace?' + qs.toString());
    body.innerHTML = renderTraceDetailHtml(d);
  } catch (e) {
    body.innerHTML = `<div class="badge danger">加载失败: ${esc(e.message)}</div>`;
  }
}

function closeTraceModal() {
  document.getElementById('traceModalMask').classList.add('hidden');
}

async function opsLookupTrace() {
  const tid = document.getElementById('traceLookupId').value.trim();
  const qs = new URLSearchParams();
  if (tid) qs.set('trace_id', tid); else if (opsTargetSid) qs.set('session_id', opsTargetSid);
  else return toast('请填 trace_id 或选择目标会话', true);
  const d = await opsApi('/trace?' + qs.toString());
  document.getElementById('traceInspectorBox').innerHTML = renderTraceDetailHtml(d);
}

async function opsInspectLatestTrace() {
  const sid = opsRequireTarget();
  const d = await opsApi('/trace?session_id=' + encodeURIComponent(sid));
  document.getElementById('traceInspectorBox').innerHTML = renderTraceDetailHtml(d);
}

async function opsStateGateTrial() {
  const sid = opsRequireTarget();
  const delta = parseFloat(document.getElementById('sgDelta').value || '0');
  const d = await opsApi(`/sessions/${encodeURIComponent(sid)}/state-gate-trial`, 'POST', {proposed_delta: delta});
  const o = d.outcome || {};
  document.getElementById('sgTrialBox').innerHTML =
    `<div>当前 Lv.${d.current_affection} (${esc(d.current_stage)}) → 试算后 Lv.${o.affection_after} (${esc(o.stage_after || '-')}) · 实际生效 delta=${o.applied_affection_delta}（提议 ${o.proposed_affection_delta}）</div>` +
    `<div style="color:var(--muted);margin-top:4px;">截断原因: ${esc(o.clamped_reason || '无')} · 免小时帽: ${o.exempt_hourly_cap ? '是' : '否'} · ${esc(d.note)}</div>`;
}

// ---- #13 async audit ----
async function opsLoadAsyncAudit() {
  const onlyTarget = document.getElementById('auditOnlyTarget').checked && opsTargetSid;
  const qs = onlyTarget ? ('?session_id=' + encodeURIComponent(opsTargetSid)) : '';
  const data = await opsApi('/async-audit' + qs);
  const rows = (data.items || []).map(it => {
    const s = it.summary || {};
    let desc = '';
    if (it.event === 'async_post_done') {
      if (s.skipped_low_info) desc = '跳过分析：低信息闲聊（skipped_low_info）';
      else if (s.skipped_untrusted) desc = '跳过分析：不可信说话人（skipped_untrusted）';
      else desc = `画像更新 ${s.profile_updates} · 新增记忆 ${s.new_memories} · 去重/丢弃 ${s.deduped_memories}` +
        (s.affection_delta != null ? ` · 好感 ${s.affection_delta > 0 ? '+' : ''}${s.affection_delta} → ${s.affection_after}` : '') +
        (s.clamped_reason ? ` (${s.clamped_reason})` : '');
      if (s.new_memory_previews && s.new_memory_previews.length) desc += '<div style="color:#34d399;font-size:10px;">' + s.new_memory_previews.map(esc).join('；') + '</div>';
    } else if (it.event === 'async_failed') {
      desc = `<span class="badge danger">异步失败</span> ${esc(s.error_type || '')} (turn #${s.turn_index})`;
    } else {
      desc = `Block Eviction 完成：窗口起点 ${s.active_window_start_turn || '-'}`;
    }
    return `<div class="item" style="padding:6px;margin-bottom:4px;"><div class="meta"><span class="badge ${it.event === 'async_failed' ? 'danger' : 'info'}">${esc(it.event)}</span><span style="font-size:10px;">${esc(it.ts.slice(11, 19))} · ${esc(shortId(it.session_id))}</span></div><div style="font-size:11px;margin-top:3px;">${desc}</div></div>`;
  }).join('');
  document.getElementById('asyncAuditBox').innerHTML = rows || '<div style="color:var(--muted);">暂无后台分析事件（真实对话几轮后此处自动记录）</div>';
}

// ---- KB pin / disable (#4) ----
async function opsMemoryPin(kind, itemId, pinned) {
  if (!selectedSid) return;
  await opsApi(`/sessions/${encodeURIComponent(selectedSid)}/memory-control`, 'POST', {kind, item_id: itemId, pinned});
  toast(pinned ? '已置顶' : '已取消置顶');
  await loadMemberDetail(selectedSid);
}
async function opsMemoryEnable(memoryId, enabled) {
  if (!selectedSid) return;
  await opsApi(`/sessions/${encodeURIComponent(selectedSid)}/memory-control`, 'POST', {kind: 'episodic', item_id: memoryId, enabled});
  toast(enabled ? '已恢复参与召回' : '已停用该记忆（保留数据，可随时恢复）');
  await loadMemberDetail(selectedSid);
}

// ---- #17 queue ----
async function opsLoadQueue() {
  const data = await opsApi('/queue');
  const qs = data.queues || [];
  const html = qs.length ? qs.map(q => {
    const items = (q.items || []).map(it =>
      `<div style="padding:3px 0;">· msg ${esc(it.msg_id)}: ${esc(it.text_preview)} ${it.cancel_pending ? '<span class="badge warn">待丢弃</span>' : `<button class="danger sm" onclick="opsCancelMsg('${esc(it.msg_id)}')">取消排队</button>`}</div>`
    ).join('');
    return `<div class="item" style="margin-bottom:6px;"><div class="meta"><b>${esc(shortId(q.session_id))}</b><div class="row">${q.in_flight ? `<span class="badge warn">处理中</span> <button class="danger sm" onclick="opsAbortSession('${esc(q.session_id)}')">中止本轮</button>` : '<span class="badge ok">空闲</span>'}<span class="badge">队列 ${q.qsize}</span></div></div>${items}</div>`;
  }).join('') : '<div style="color:var(--muted);">当前没有排队或活跃的会话队列</div>';
  document.getElementById('queueBox').innerHTML = html;
}
async function opsCancelMsg(msgId) {
  await opsApi('/queue/cancel', 'POST', {msg_ids: [msgId]});
  toast('已标记取消该排队消息');
  opsLoadQueue();
}
async function opsAbortSession(sid) {
  await opsApi('/queue/abort', 'POST', {session_id: sid});
  toast('已发送流式中止信号');
  opsLoadQueue();
}

// ---- #18 recovery ----
async function opsSoftRecovery() {
  const r = await opsApi('/recovery/soft', 'POST');
  opsShow('recoveryResultBox', r);
  toast('软恢复完成');
}
async function opsHotReload() {
  try {
    const r = await opsApi('/recovery/hot', 'POST');
    opsShow('recoveryResultBox', r);
    toast('配置与 Prompt 热重载成功');
  } catch (e) {
    opsShow('recoveryResultBox', {error: e.message});
  }
}
async function opsGracefulRestart() {
  const plan = await opsApi('/recovery/restart', 'POST', {confirm: false});
  if (!confirm(`确认优雅重启 QQ Bot 进程 (PID=${plan.pid})？\n命令: ${plan.command.join(' ')}\n控制台将短暂断开后自动恢复。`)) return;
  await opsApi('/recovery/restart', 'POST', {confirm: true});
  opsShow('recoveryResultBox', {restarting: true, note: '旧进程正在排空并退出，守护进程将在数秒后拉起新实例。请 15~25 秒后刷新页面。'});
  toast('优雅重启已触发，稍后请手动刷新浏览器');
}

// ---- #19 group params ----
async function opsLoadGroupParams() {
  const data = await opsApi('/group-params');
  const gc = data.group_chat || {};
  document.getElementById('gcMode').value = gc.mode || 'normal';
  document.getElementById('gcReplyTh').value = gc.reply_threshold;
  document.getElementById('gcActiveTh').value = gc.active_reply_threshold;
  document.getElementById('gcMaxRecent').value = gc.max_recent_group_messages;
  document.getElementById('gcContWin').value = gc.continuation_window_seconds;
  document.getElementById('gcContBonus').value = gc.continuation_bonus;
  document.getElementById('gcNativeHist').checked = !!gc.native_history_enabled;
  document.getElementById('gcEnabled').checked = !!gc.enabled;
  document.getElementById('groupParamsJson').textContent = JSON.stringify({persisted_overrides: data.persisted_overrides}, null, 2);
  const rt = data.runtime_settings || {};
  document.getElementById('rtSettingsBox').innerHTML = Object.entries(rt).map(([k, v]) => {
    if (typeof v === 'boolean') return `<label><input type="checkbox" data-rt="${k}" ${v ? 'checked' : ''}/> ${k}</label>`;
    return `<label>${k}=<input type="number" step="0.05" min="0" max="1" value="${v}" data-rt-num="${k}" style="width:64px;"/></label>`;
  }).join('') + '<button class="sm" onclick="opsSaveRtSettings()">保存 Bridge 开关</button>';
}
async function opsSaveGroupParams() {
  await opsApi('/group-params', 'POST', {data: {
    mode: document.getElementById('gcMode').value,
    reply_threshold: parseFloat(document.getElementById('gcReplyTh').value),
    active_reply_threshold: parseFloat(document.getElementById('gcActiveTh').value),
    max_recent_group_messages: parseInt(document.getElementById('gcMaxRecent').value, 10),
    continuation_window_seconds: parseInt(document.getElementById('gcContWin').value, 10),
    continuation_bonus: parseFloat(document.getElementById('gcContBonus').value),
    native_history_enabled: document.getElementById('gcNativeHist').checked,
    enabled: document.getElementById('gcEnabled').checked,
  }});
  toast('群聊实时参数已生效并落盘保留');
  opsLoadGroupParams();
}
async function opsClearGroupOverrides() {
  await opsApi('/group-params/clear', 'POST');
  toast('已恢复 pipeline.config.yaml 中的群参数');
  opsLoadGroupParams();
}
async function opsSaveRtSettings() {
  const payload = {};
  document.querySelectorAll('[data-rt]').forEach(b => payload[b.dataset.rt] = b.checked);
  document.querySelectorAll('[data-rt-num]').forEach(i => payload[i.dataset.rtNum] = parseFloat(i.value));
  const r = await fetch('/api/qq/settings', {method: 'PATCH', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
  if (r.ok) toast('Bridge 运行时开关已保存'); else toast('保存失败', true);
}

// ---- #20 backups & audit ----
async function opsLoadBackups() {
  const data = await opsApi('/backups');
  const items = data.items || [];
  document.getElementById('backupsBox').innerHTML = items.length ? '<table class="ops-table"><thead><tr><th>文件</th><th>大小</th><th>时间</th></tr></thead><tbody>' +
    items.map(b => `<tr><td style="word-break:break-all;">${esc(b.name)}</td><td>${(b.size_bytes/1024/1024).toFixed(2)} MB</td><td>${esc(b.mtime)}</td></tr>`).join('') + '</tbody></table>'
    : '<div style="color:var(--muted);">暂无备份文件（内存 DB 不支持文件备份）</div>';
}
async function opsCreateBackup() {
  try {
    const r = await opsApi('/backups', 'POST', {label: document.getElementById('backupLabel').value || 'manual'});
    toast('备份已创建: ' + r.name);
    opsLoadBackups();
  } catch (e) {}
}
async function opsLoadAudit() {
  const data = await opsApi('/audit?limit=200');
  const tbody = document.querySelector('#auditTable tbody');
  tbody.innerHTML = (data.items || []).map(a =>
    `<tr><td style="white-space:nowrap;">${esc((a.ts||'').slice(5,19).replace('T',' '))}</td><td><span class="badge info">${esc(a.action)}</span></td><td style="word-break:break-all;">${esc(shortId(a.target))}</td><td style="max-width:520px;word-break:break-word;font-size:10px;">${esc(JSON.stringify(a.after ?? a.before ?? {})).slice(0, 360)}</td></tr>`
  ).join('');
}

// ---- Whole-group memory management tab ----
let gmCurrentGid = '';
let gmOverviewCache = null;

async function initGroupMemTab() {
  await gmLoadGroups(false);
}

async function gmLoadGroups(reselect) {
  try { await loadGroups(); } catch (e) {}
  const sel = document.getElementById('gmGroupSelect');
  const groups = groupsData.groups || [];
  sel.innerHTML = '<option value="">-- 选择群聊 --</option>' + groups.map(g => {
    const gname = g.group_alias ? `${g.group_alias} (${g.group_openid})` : `群 ${g.group_openid}`;
    return `<option value="${esc(g.group_openid)}">${esc(gname)} · ${g.member_count}人</option>`;
  }).join('');
  if (!gmCurrentGid && groups.length) gmCurrentGid = groups[0].group_openid;
  if (reselect || gmCurrentGid) {
    sel.value = gmCurrentGid;
    if (sel.value !== gmCurrentGid) sel.value = '';
  }
  if (gmCurrentGid && sel.value === gmCurrentGid) {
    await gmLoadOverview();
  }
}

function gmOnGroupChange(gid) {
  gmCurrentGid = gid || '';
  if (gmCurrentGid) gmLoadOverview();
}

function gmUseManualGroup() {
  const v = document.getElementById('gmGroupManual').value.trim();
  if (!v) return toast('请填写完整 group_openid', true);
  gmCurrentGid = v;
  const sel = document.getElementById('gmGroupSelect');
  if (!Array.from(sel.options).some(o => o.value === v)) {
    const opt = document.createElement('option');
    opt.value = v; opt.textContent = '群 ' + v;
    sel.appendChild(opt);
  }
  sel.value = v;
  gmLoadOverview();
}

async function gmLoadOverview() {
  const box = document.getElementById('gmItemsBox');
  if (!gmCurrentGid) { box.innerHTML = '<div style="color:var(--muted);">请先选择群聊。</div>'; return; }
  document.getElementById('gmGroupBadge').textContent = gmCurrentGid;
  const qs = new URLSearchParams({
    group_openid: gmCurrentGid,
    query: document.getElementById('gmFilterQuery').value || '',
    speaker_openid: document.getElementById('gmFilterSpeaker').value || '',
    kind: document.getElementById('gmFilterKind').value || 'all',
  });
  const data = await opsApi('/group-memory?' + qs.toString());
  gmOverviewCache = data;
  document.getElementById('gmScopeNote').textContent =
    `当前会话模式：group_session_scope=${data.group_session_scope}。${data.note}`;

  // Member checkbox list (preserve prior unchecked choices on refresh if already rendered)
  const prevChecked = {};
  document.querySelectorAll('.gmMemBox').forEach(b => { prevChecked[b.value] = b.checked; });
  const hasPrev = Object.keys(prevChecked).length > 0;
  document.getElementById('gmMembersBox').innerHTML = data.members.length ? data.members.map(m => {
    const checked = hasPrev ? !!prevChecked[m.session_id] : !m.is_owner;
    const c = m.counts || {};
    const name = (m.member_alias ? esc(m.member_alias) + ' ' : '') + (m.sender_name ? '(' + esc(m.sender_name) + ')' : '');
    return `<div style="padding:5px 0;border-bottom:1px dashed var(--border);">
      <label style="display:flex;align-items:flex-start;gap:6px;cursor:pointer;">
        <input type="checkbox" class="gmMemBox" value="${esc(m.session_id)}" ${checked ? 'checked' : ''} style="margin-top:2px;"/>
        <div style="flex:1;">
          <div><b>${name || esc(m.label)}</b> ${m.is_owner ? '<span class="badge gold">制作人</span>' : ''} <span class="badge pink">Lv.${Number(m.affection||0).toFixed(1)} ${esc(m.relationship_stage)}</span> <span class="badge">画像${c.profile}/里${c.milestones}/情${c.episodic}</span></div>
          <div style="font-size:10px;color:var(--muted);word-break:break-all;">openid: ${esc(m.actor_openid || '(群共享)')} · session: ${esc(m.session_id)}</div>
        </div>
      </label>
    </div>`;
  }).join('') : '<div style="color:var(--muted);">该群暂无成员会话记录（成员发过言后自动出现）。</div>';

  // Speaker filter options (keep selection)
  const curSpk = document.getElementById('gmFilterSpeaker').value;
  document.getElementById('gmFilterSpeaker').innerHTML = '<option value="">全部成员</option>' +
    data.members.map(m => `<option value="${esc(m.actor_openid)}" ${m.actor_openid===curSpk?'selected':''}>${esc(m.label)} (${esc(m.actor_openid)})</option>`).join('');

  document.getElementById('gmOverviewSummary').textContent =
    `群共 ${data.member_count} 个成员会话，本次检索匹配 ${data.total_matched} 条成员私有记忆；下方按钮直接对归属成员会话生效。`;

  const kindLabel = {profile: '画像', milestone: '里程碑', episodic: '情景记忆'};
  const rows = (data.items || []).map(it => {
    const statusBadge = it.kind === 'episodic'
      ? (it.status === 'active' ? '<span class="badge ok">召回中</span>' : `<span class="badge warn">${esc(it.status)}</span>`)
      : (it.pinned ? '<span class="badge gold">置顶</span>' : '<span class="badge">普通</span>');
    const sid = it.session_id.replace(/'/g, '');
    const iid = it.item_id.replace(/'/g, '');
    let actions = '';
    if (it.kind === 'episodic') {
      actions = `<button class="sm" onclick="gmToggleItem('episodic','${sid}','${iid}',null,${it.status==='active'?'false':'true'},'${it.scope}')">${it.status==='active'?'停用召回':'恢复召回'}</button>`;
    } else {
      actions = `<button class="sm" onclick="gmToggleItem('${it.kind}','${sid}','${iid}',${it.pinned?'false':'true'},null)">${it.pinned?'取消置顶':'置顶'}</button>`;
    }
    actions += `<button class="danger sm" onclick="gmDeleteItem('${it.kind}','${sid}','${iid}')">删除</button>`;
    return `<tr><td><b>${esc(it.member_label)}</b><div style="font-size:10px;color:var(--muted);word-break:break-all;">openid: ${esc(it.actor_openid)}</div></td>` +
      `<td><span class="badge info">${kindLabel[it.kind]||it.kind}</span> ${statusBadge}</td>` +
      `<td><b>${esc(it.title)}</b><div style="margin-top:2px;">${esc(it.content)}</div><div style="font-size:10px;color:var(--muted);">speaker_id=${esc(it.speaker_id||'-')} · scope=${esc(it.scope||'-')}</div></td>` +
      `<td style="white-space:nowrap;"><div class="row">${actions}</div></td></tr>`;
  }).join('');
  document.getElementById('gmItemsBox').innerHTML = rows
    ? `<table class="ops-table"><thead><tr><th>归属成员</th><th>类型/状态</th><th>内容</th><th>操作</th></tr></thead><tbody>${rows}</tbody></table>`
    : '<div style="color:var(--muted);">没有匹配的记忆条目</div>';

  document.getElementById('gmGlobalCount').textContent = String((data.global_shared || []).length);
  document.getElementById('gmGlobalBox').innerHTML = (data.global_shared || []).length
    ? data.global_shared.map(g => `<div class="item" style="margin-bottom:4px;"><div class="row" style="justify-content:space-between;"><b>${esc(g.content)}</b><div class="row"><button class="sm" onclick="gmToggleItem('episodic','${(g.session_id||'').replace(/'/g,'')}','${g.item_id}',null,${g.status==='active'?'false':'true'},'character_global')">${g.status==='active'?'停用':'恢复'}</button><button class="danger sm" onclick="gmDeleteGlobal('${g.item_id}')">删除</button></div></div></div>`).join('')
    : '<div style="color:var(--muted);">无角色全局共享记忆</div>';
}

function gmSelectedSessionIds() {
  return Array.from(document.querySelectorAll('.gmMemBox:checked')).map(b => b.value);
}
function gmSelectAll(v) { document.querySelectorAll('.gmMemBox').forEach(b => { b.checked = v; }); }
function gmSelectNonOwner() {
  const members = (gmOverviewCache && gmOverviewCache.members) || [];
  const nonOwner = new Set(members.filter(m => !m.is_owner).map(m => m.session_id));
  document.querySelectorAll('.gmMemBox').forEach(b => { b.checked = nonOwner.has(b.value); });
}

async function gmBatchReset() {
  if (!gmCurrentGid) return toast('请先选择群聊', true);
  const scopes = Array.from(document.querySelectorAll('.gmResetScope:checked')).map(x => x.value);
  if (!scopes.length) return toast('至少勾选一个清理范围', true);
  const sids = gmSelectedSessionIds();
  if (!sids.length) return toast('至少勾选一个成员会话', true);
  if (!confirm(`确认对该群勾选的 ${sids.length} 个成员会话批量清理？\n范围: ${scopes.join(', ')}\n（默认跳过制作人，如需包含请确认下方勾选或手动执行）`)) return;
  // If user explicitly selected an owner session AND confirmed, ask once more specifically for owner.
  const members = (gmOverviewCache && gmOverviewCache.members) || [];
  const ownerSelected = members.filter(m => m.is_owner && sids.includes(m.session_id)).map(m => m.session_id);
  let allowOwner = false;
  if (ownerSelected.length) allowOwner = confirm(`你勾选了 ${ownerSelected.length} 个制作人专属会话，确定连制作人的记忆也一起清理吗？`);
  const res = await opsApi('/group-memory/batch-reset', 'POST', {
    group_openid: gmCurrentGid, scopes, session_ids: sids,
    include_owner: allowOwner, backup_first: document.getElementById('gmBackupFirst').checked,
  });
  opsShow('gmActionResult', res);
  toast(`群批量清理完成：${res.ok_count}/${res.total} 个会话`);
  gmLoadOverview();
}

async function gmBroadcast() {
  if (!gmCurrentGid) return toast('请先选择群聊', true);
  const content = document.getElementById('gmBcContent').value.trim();
  if (!content) return toast('请填写共同回忆内容', true);
  const mode = document.getElementById('gmBcMode').value;
  const sids = gmSelectedSessionIds();
  if (!sids.length) return toast('请在左侧勾选至少一个成员', true);
  if (mode === 'character_global' && !confirm('character_global 对【该角色所有会话】（含私聊、其他群）可见，确定写入？')) return;
  const res = await opsApi('/group-memory/broadcast', 'POST', {
    group_openid: gmCurrentGid, content,
    category: document.getElementById('gmBcCat').value,
    importance: parseFloat(document.getElementById('gmBcImp').value || '0.85'),
    event_date: document.getElementById('gmBcDate').value.trim() || null,
    session_ids: sids, scope_mode: mode,
    include_owner: document.getElementById('gmBcIncludeOwner').checked,
  });
  opsShow('gmActionResult', res);
  toast('共同回忆写入完成（' + res.written_count + ' 条记录）');
  gmLoadOverview();
}

async function gmToggleItem(kind, sid, itemId, pinned, enabled, scope) {
  const body = {kind, item_id: itemId, scope: scope || 'session'};
  if (pinned !== null) body.pinned = pinned;
  if (enabled !== null) body.enabled = enabled;
  await opsApi(`/sessions/${encodeURIComponent(sid)}/memory-control`, 'POST', body);
  toast('已更新该条记忆');
  gmLoadOverview();
}

async function gmDeleteGlobal(itemId) {
  if (!confirm('确认删除这条角色全局共享记忆？（该角色所有会话都不再召回）')) return;
  await opsApi('/group-memory/delete-global', 'POST', {data: {memory_id: itemId}});
  toast('已删除全局共享记忆');
  gmLoadOverview();
}

async function gmDeleteItem(kind, sid, itemId) {
  if (!confirm(`确认永久删除这条记忆？\n归属会话: ${sid}\nID: ${itemId}`)) return;
  const sub = kind === 'profile' ? 'profile' : (kind === 'milestone' ? 'milestones' : 'episodic');
  const r = await fetch(`/api/qq/sessions/${encodeURIComponent(sid)}/memories/${sub}/${encodeURIComponent(itemId)}`, {method: 'DELETE'});
  if (!r.ok) return toast('删除失败', true);
  toast('已删除该记忆');
  gmLoadOverview();
}
"""
