"""HTML/CSS/JS fragments for the console debug & ops toolkit."""

DEBUG_NAV_BUTTONS = """    <button class="tab-btn" id="tab-btn-gmem" onclick="switchTab('gmem')">群聊记忆</button>
    <button class="tab-btn" id="tab-btn-lab" onclick="switchTab('lab')">调试实验室</button>
    <button class="tab-btn" id="tab-btn-ops" onclick="switchTab('ops')">运行维护</button>
"""

DEBUG_CSS = r"""
  .ops-hub [data-ops-section][hidden], #traceModalMask:not([open]) { display:none !important; }
"""

DEBUG_TABS_HTML = r"""
  <!-- TAB 4: DEBUG LAB -->
  <div id="tab-lab" class="ops-hub hidden">
    <section class="card ops-target">
      <div class="card-body">
        <div class="row">
          <label for="opsSessionSelect">目标会话</label>
          <select id="opsSessionSelect" class="ops-select" onchange="opsPickSession(this.value)"></select>
          <button class="sm" onclick="opsUseSelectedMember()">使用当前成员</button>
          <button class="sm" onclick="opsRefreshSessionPicker()">刷新列表</button>
        </div>
        <div class="row ops-context">
          <span id="opsTargetBadge" class="badge info">未选择会话</span>
          <label><input type="checkbox" id="opsFullIdToggle" checked onchange="opsRenderSessionOptions()"/> 显示完整 openid</label>
          <button class="sm" onclick="opsCopyTargetId('openid')">复制 openid</button>
          <button class="sm" onclick="opsCopyTargetId('session')">复制会话 ID</button>
          <input id="opsSessionManual" class="ops-input" placeholder="手动输入 session_id" aria-label="手动输入会话 ID"/>
          <button class="sm" onclick="opsUseManualSession()">使用手填</button>
        </div>
      </div>
    </section>
    <div class="ops-sections" role="group" aria-label="实验室工具">
      <button type="button" aria-pressed="true" aria-controls="lab-sandbox" onclick="opsSelectView(this)">隔离沙盒</button>
      <button type="button" aria-pressed="false" aria-controls="lab-preview" onclick="opsSelectView(this)">检索预演</button>
      <button type="button" aria-pressed="false" aria-controls="lab-trace" onclick="opsSelectView(this)">轮次诊断</button>
      <button type="button" aria-pressed="false" aria-controls="lab-session" onclick="opsSelectView(this)">真实会话</button>
    </div>
    <div class="ops-grid" id="lab-sandbox" data-ops-section>
      <p class="ops-notice"><b>沙盒对话与剧本</b> 使用独立内存，不发 QQ，不写正式数据库。正常生成会调用模型，可能消耗额度。</p>
      <!-- #11 #12 #16 sandbox -->
      <section class="card">
        <div class="card-head"><span>单人对话</span><span class="badge pink">内存沙盒 · 不发 QQ</span></div>
        <div class="card-body ops-stack">
          <div class="row" style="flex-wrap:wrap;">
            <span class="ops-subtitle">模拟故障</span>
            <select id="sandboxFaultSel" aria-label="选择沙盒模拟故障" class="ops-select" style="width:auto;" onchange="opsSetFault(this.value)">
              <option value="">关闭故障（正常调用 LLM）</option>
              <option value="llm_timeout">LLM 超时 TimeoutError</option>
              <option value="llm_500">LLM 500 RuntimeError</option>
              <option value="llm_400_risk">LLM 400 风控 ContentModerationError</option>
              <option value="embed_fail">Embedding 服务故障</option>
            </select>
            <span id="faultBadge" class="badge ok">故障关闭</span>
          </div>
          <div class="row" style="flex-wrap:wrap;">
            <label class="ops-annotation">身份：
              <select id="sbOwnerSel" class="ops-select" style="width:auto;">
                <option value="auto">按下方 openid 匹配 Owner 锁</option>
                <option value="true">强制以制作人身份</option>
                <option value="false">强制以普通群友身份</option>
              </select>
            </label>
            <input id="sbSpeakerOpenid" aria-label="沙盒说话人 openid" class="ops-input" placeholder="说话人 openid（可留空）"/>
            <input id="sbSpeakerName" aria-label="沙盒说话人昵称" class="ops-input" style="width:110px;" placeholder="昵称（可选）"/>
          </div>
          <div class="row" style="flex-wrap:wrap;">
            <label class="ops-annotation">temperature <input id="sbTemp" type="number" step="0.1" min="0" max="2" value="0.7" style="width:60px;"/></label>
            <label class="ops-hint"><input type="checkbox" id="sbSyncReal"/> 每次发送前从真实目标会话同步好感/flags 到沙盒</label>
          </div>
          <div id="sandboxTranscript" role="log" aria-label="沙盒对话记录" style="max-height:340px;overflow:auto;border:1px solid var(--border);border-radius:8px;padding:8px;"><div style="color:var(--muted);font-size:13px;">发送第一条消息后，沙盒对话会显示在这里。</div></div>
          <div class="row">
            <textarea id="sbInput" aria-label="沙盒消息" class="ops-ta" rows="2" placeholder="输入沙盒消息…"></textarea>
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
        <div class="card-head"><span>多人群聊剧本</span><span class="badge pink">独立沙盒</span></div>
        <div class="card-body ops-stack">
          <div class="ops-hint">按顺序模拟多名群友发言，检查角色能否分清各自的记忆与身份。可编辑下方 JSON 剧本。</div>
          <div class="row">
            <button class="sm" onclick="opsFillScriptPreset()">填入制作人与群友示例</button>
          </div>
          <textarea id="scriptJson" aria-label="群聊剧本 JSON" class="ops-ta" style="min-height:170px;"></textarea>
          <div class="row" style="justify-content:space-between;">
            <label class="ops-annotation"><input type="checkbox" id="scriptResetFirst" checked/> 运行前重置剧本沙盒</label>
            <button class="primary sm" onclick="opsRunScript()">顺序执行剧本</button>
          </div>
          <div id="scriptResultBox" style="max-height:340px;overflow:auto;font-size:12px;"></div>
        </div>
      </section>
    </div>
    <div class="ops-grid" id="lab-preview" data-ops-section hidden>
      <p class="ops-notice">预演只检索，不调用生成模型。预演不会写入会话记忆，保存的用例可以重复运行。</p>
      <!-- #9 dry-run & touchstone -->
      <section class="card">
        <div class="card-head"><span>检索预演</span><span class="badge ok">不调用生成模型</span></div>
        <div class="card-body ops-stack">
          <div class="row">
            <input id="dryQuery" aria-label="预演检索问题" class="ops-input" placeholder="输入测试问题，回车查看检索结果" onkeydown="if(event.key==='Enter')opsDryRun()"/>
            <button class="primary sm" onclick="opsDryRun()">只检索不生成</button>
          </div>
          <label class="ops-hint"><input type="checkbox" id="drySandboxInit"/> 无目标会话时用角色初始状态做独立预演（不依赖线上会话）</label>
          <div id="dryResultBox" class="ops-annotation">结果会显示剧情/记忆/世界书命中、候选池 Top 余弦与各库检索原因。</div>
          <div class="ops-sub">
            <b class="ops-subtitle">批量回归用例</b>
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
              <button class="primary sm" onclick="opsRunTestCases()">运行全部用例</button>
            </div>
            <div id="tcListBox" style="margin-top:8px;max-height:240px;overflow:auto;font-size:13px;">加载中…</div>
          </div>
        </div>
      </section>
      <section class="card">
        <div class="card-head"><span>原作剧情与知识门禁</span><span class="badge ok">只读</span></div>
        <div class="card-body ops-stack">
          <div class="ops-sub">
            <div class="row" style="justify-content:space-between;">
              <b class="ops-subtitle">原作剧情</b>
              <div class="row">
                <label class="ops-annotation"><input type="checkbox" id="canonProdOnly"/> 只看制作人相关</label>
                <input id="canonQuery" aria-label="搜索剧情" class="ops-input" placeholder="标题/关键词" onkeydown="if(event.key==='Enter')opsLoadCanon()"/>
                <button class="sm" onclick="opsLoadCanon()">查询</button>
              </div>
            </div>
            <div id="canonBrowserBox" style="margin-top:6px;max-height:300px;overflow:auto;font-size:13px;">点「查询」加载（若选了目标会话会结合该会话 flags/阶段判定门禁）。</div>
          </div>
          <div class="ops-sub">
            <b class="ops-subtitle">知识解锁条件</b>
            <div class="row" style="justify-content:space-between;margin-top:4px;"><span class="ops-hint">列出 Lorebook/剧情所需 required_flags 与当前解锁状态</span><button class="sm" onclick="opsLoadFlags()">加载门禁</button></div>
            <div id="opsFlagsBox" style="margin-top:6px;max-height:260px;overflow:auto;font-size:13px;">点「加载门禁」查看。</div>
          </div>
        </div>
      </section>
    </div>
    <div class="ops-grid" id="lab-trace" data-ops-section hidden>
      <p class="ops-notice">按轮次核对模型收到的内容，再从后台分析记录确认记忆和好感的变化。门控试算不会写入数据库。</p>
      <!-- #10 trace inspector + #14 state gate -->
      <section class="card">
        <div class="card-head"><span>对话追踪与缓存核对</span><span class="badge info">完整 TurnTrace</span></div>
        <div class="card-body ops-stack">
          <div class="row">
            <input id="traceLookupId" aria-label="查找轮次 ID" class="ops-input" placeholder="trace_id（留空查目标会话最新一轮）"/>
            <button class="sm" onclick="opsLookupTrace()">检查</button>
            <button class="sm" onclick="opsInspectLatestTrace()">查目标会话最新</button>
          </div>
          <div id="traceInspectorBox" class="ops-hint">可对比相邻轮 system_prompt_hash、查看 state_diff、检索状态、门控与完整 ephemeral_tail。</div>
          <div class="ops-sub">
            <b class="ops-subtitle">状态门控试算</b>
            <div class="row" style="margin-top:6px;">
              <span class="ops-subtitle">假设好感变化 delta = </span>
              <input id="sgDelta" aria-label="试算好感变化值" type="number" step="0.5" value="2" style="width:80px;"/>
              <button class="sm" onclick="opsStateGateTrial()">试算</button>
            </div>
            <div id="sgTrialBox" style="margin-top:6px;font-size:13px;"></div>
          </div>
        </div>
      </section>

      <!-- #13 async post-turn audit -->
      <section class="card">
        <div class="card-head"><span>后台分析与写入记录</span><span class="badge ok">后台事件</span></div>
        <div class="card-body ops-stack">
          <div class="row" style="justify-content:space-between;">
            <label class="ops-annotation"><input type="checkbox" id="auditOnlyTarget"/> 只看当前目标会话</label>
            <button class="sm" onclick="opsLoadAsyncAudit()">刷新后台审计</button>
          </div>
          <div id="asyncAuditBox" style="max-height:420px;overflow:auto;font-size:13px;"></div>
        </div>
      </section>
    </div>
    <div class="ops-grid" id="lab-session" data-ops-section hidden>
      <p class="ops-notice caution"><b>真实会话</b> 请核对顶部目标。下方修改会在正式对话中生效，写入前请确认可见范围。</p>
      <section class="card">
        <div class="card-head"><span>状态与读写权限</span><span class="badge warn">真实会话 · 有审计</span></div>
        <div class="card-body ops-stack">
          <div class="ops-sub">
            <b class="ops-subtitle">读写开关 · 关闭读取会保留已有数据</b>
            <div id="opsSwitchChecks" class="ops-checks" style="margin-top:6px;"></div>
            <div class="row" style="justify-content:space-between;margin-top:8px;">
              <span class="ops-hint">锁关系开关只收紧不放宽，群友封顶始终有效</span>
              <button class="primary sm" onclick="opsSaveSwitches()">保存开关</button>
            </div>
          </div>
          <div class="ops-sub">
            <b class="ops-subtitle">关系阶段预设</b>
            <div class="row" style="flex-wrap:wrap;margin-top:6px;">
              <button class="sm" onclick="opsApplyPreset('stranger')">陌生人初遇 Lv0</button>
              <button class="sm" onclick="opsApplyPreset('acquaintance')">普通朋友 Lv10</button>
              <button class="sm" onclick="opsApplyPreset('friend')">朋友 Lv15</button>
              <button class="sm" onclick="opsApplyPreset('close')">挚友 close Lv20</button>
              <button class="gold sm" onclick="opsApplyPreset('intimate')">唯一制作人·亲密 Lv30</button>
            </div>
            <label style="font-size:13px;color:var(--muted);display:block;margin-top:6px;"><input type="checkbox" id="presetForce"/> 强制越过非 Owner 封顶（默认遵守群友 close/Lv20 上限）</label>
          </div>
          <div class="ops-sub">
            <b class="ops-subtitle">下轮锚点、标记与回退</b>
            <div class="form-grid" style="margin-top:6px;">
              <label class="ops-label">next_turn_anchor<textarea id="opsAnchorInput" class="ops-ta" rows="2" placeholder="留空则不修改；填文字可设下轮锚点"></textarea></label>
              <label class="ops-label">anchor_for_turn（留空=自动下一轮）<input id="opsAnchorForTurn" class="ops-input" placeholder="如 26"/></label>
            </div>
            <div class="row" style="margin-top:6px;">
              <button class="sm" onclick="opsSaveAnchor()">保存锚点</button>
              <button class="sm" onclick="opsRollbackLast()">回退上一轮（群聊限最后1轮）</button>
            </div>
            <div class="row" style="margin-top:6px;">
              <input id="opsFlagKey" aria-label="标记名称" class="ops-input" style="width:130px;" placeholder="flag 名称"/>
              <input id="opsFlagVal" aria-label="标记值" class="ops-input" style="width:110px;" placeholder="值 (true/数字/文本)"/>
              <button class="sm" onclick="opsSetFlag(false)">设 Flag</button>
              <button class="danger sm" onclick="opsSetFlag(true)">删 Flag</button>
            </div>
          </div>
          <details class="ops-fold ops-risk"><summary>选择性重置会话</summary>
            <div class="ops-checks" style="margin:8px 0;">
              <label><input type="checkbox" class="resetScope" value="history" checked/>历史对话与轮次</label>
              <label><input type="checkbox" class="resetScope" value="relationship"/>好感度与关系阶段</label>
              <label><input type="checkbox" class="resetScope" value="profile"/>用户画像槽位</label>
              <label><input type="checkbox" class="resetScope" value="episodic"/>情景记忆</label>
              <label><input type="checkbox" class="resetScope" value="milestones"/>羁绊里程碑</label>
              <label><input type="checkbox" class="resetScope" value="flags"/>自定义 flags</label>
            </div>
            <div class="row" style="justify-content:space-between;">
              <label class="ops-hint"><input type="checkbox" id="resetBackupFirst" checked/>重置前先做在线备份（仅文件库）</label>
              <button class="danger sm" onclick="opsSelectiveReset()">执行选择性重置</button>
            </div>
          </details>
          <div id="opsSessionResult" class="ops-hint"></div>
        </div>
      </section>
      <section class="card">
        <div class="card-head"><span>记忆与检索设置</span><span class="badge warn">真实会话 · 修改生效</span></div>
        <div class="card-body ops-stack">
          <div class="ops-sub">
            <b class="ops-subtitle">写入测试记忆</b>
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
              <label class="ops-hint">重要性 <input id="injImp" type="number" step="0.1" min="0" max="1" value="0.8" style="width:64px;"/> · 置顶 <input type="checkbox" id="injPinned"/></label>
              <button class="primary sm" onclick="opsInjectMemory()">注入到目标会话</button>
            </div>
          </div>
          <div class="ops-sub">
            <b class="ops-subtitle">会话间复制与 JSON 迁移</b>
            <div class="row" style="flex-wrap:wrap;margin-top:6px;">
              <input id="copyTargetSid" aria-label="复制到会话 ID" class="ops-input" style="width:220px;" placeholder="目标 session_id"/>
              <input id="copyTargetSpeaker" aria-label="复制到说话人 ID" class="ops-input" style="width:160px;" placeholder="目标 speaker_id (留空保留)"/>
              <button class="sm" onclick="opsCopyMemories()">复制记忆到目标</button>
            </div>
            <div class="row" style="flex-wrap:wrap;margin-top:6px;">
              <button class="sm" onclick="opsExportBundle()">导出目标会话 JSON</button>
              <label class="sm" style="border:1px solid var(--border);padding:4px 8px;border-radius:6px;cursor:pointer;">导入 JSON 到目标<input type="file" id="importBundleFile" accept=".json" style="display:none;" onchange="opsImportBundleFile(this)"/></label>
              <select id="importMode" aria-label="导入方式" class="ops-select" style="width:auto;"><option value="merge">merge 合并</option><option value="replace">replace 覆盖所选层</option></select>
            </div>
          </div>
          <div class="ops-sub">
            <b class="ops-subtitle">强制注入与屏蔽 · 下一轮起生效</b>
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
        </div>
      </section>
    </div>
  </div>

  <!-- TAB 5: OPS & MAINTENANCE -->
  <div id="tab-ops" class="ops-hub hidden">
    <div class="ops-sections" role="group" aria-label="运行维护工具">
      <button type="button" aria-pressed="true" aria-controls="ops-monitor" onclick="opsSelectView(this)">队列与审计</button>
      <button type="button" aria-pressed="false" aria-controls="ops-config" onclick="opsSelectView(this)">群聊参数</button>
      <button type="button" aria-pressed="false" aria-controls="ops-recovery" onclick="opsSelectView(this)">备份与恢复</button>
      <button type="button" aria-pressed="false" aria-controls="ops-llm" onclick="opsSelectView(this);llmLoadConfig()">模型与 API</button>
    </div>
    <div class="ops-grid ops-monitor" id="ops-monitor" data-ops-section>
      <section class="card">
        <div class="card-head"><span>会话队列</span><button class="sm" onclick="opsLoadQueue()">刷新队列</button></div>
        <div class="card-body ops-stack">
          <div class="ops-hint">取消排队会跳过指定消息。中止本轮会立即停止该会话的流式回复。</div>
          <div id="queueBox" class="ops-annotation">加载中…</div>
        </div>
      </section>
      <section class="card">
        <div class="card-head"><span>操作审计</span><button class="sm" onclick="opsLoadAudit()">刷新审计</button></div>
        <div class="card-body scroll" role="region" aria-label="操作记录" tabindex="0" style="max-height:340px;">
          <table class="ops-table" id="auditTable"><thead><tr><th>时间</th><th>动作</th><th>目标</th><th>变更摘要（已脱敏）</th></tr></thead><tbody></tbody></table>
        </div>
      </section>
    </div>
    <div class="ops-grid" id="ops-config" data-ops-section hidden>
      <section class="card">
        <div class="card-head"><span>群聊响应参数</span><span class="badge ok">保存后立即生效</span></div>
        <div class="card-body ops-stack">
          <div class="form-grid">
            <label class="ops-label">接话模式<select id="gcMode" class="ops-select"><option value="quiet">安静</option><option value="normal">常规</option><option value="active">活跃</option></select></label>
            <label class="ops-label">回复阈值<input id="gcReplyTh" class="ops-input"/></label>
            <label class="ops-label">主动回复阈值<input id="gcActiveTh" class="ops-input"/></label>
            <label class="ops-label">最近群消息条数<input id="gcMaxRecent" class="ops-input"/></label>
            <label class="ops-label">连续接话窗口（秒）<input id="gcContWin" class="ops-input"/></label>
            <label class="ops-label">连续接话加分<input id="gcContBonus" class="ops-input"/></label>
          </div>
          <div class="ops-checks">
            <label><input type="checkbox" id="gcNativeHist"/> 启用原生交替对话历史</label>
            <label><input type="checkbox" id="gcEnabled"/> 启用群聊模式</label>
          </div>
          <div class="row" style="justify-content:space-between;flex-wrap:wrap;">
            <button class="primary sm" onclick="opsSaveGroupParams()">应用并保存群参数</button>
            <button class="sm" onclick="opsClearGroupOverrides()">恢复配置文件默认值</button>
          </div>
        </div>
      </section>
      <section class="card">
        <div class="card-head"><span>回复与主动接话</span></div>
        <div class="card-body ops-stack">
          <p class="ops-hint">在实时监控页调整回复开关、接话概率和每群频率限制。</p>
          <div><button class="sm" type="button" onclick="switchTab('live'); byId('btnRandomReply').focus(); byId('participationTools').scrollIntoView({block:'center'})">前往接话设置<span data-icon="arrow"></span></button></div>
          <details class="ops-fold"><summary>查看本地覆盖的群聊参数</summary>
          <pre id="groupParamsJson" class="ops-pre" style="max-height:200px;"></pre>
          </details>
        </div>
      </section>
    </div>
    <div class="ops-grid" id="ops-recovery" data-ops-section hidden>
      <p class="ops-notice caution">备份会保存一份在线数据库快照。恢复操作影响当前运行中的服务，请先确认任务队列和备份状态。</p>
      <section class="card">
        <div class="card-head"><span>数据库备份</span><button class="sm" onclick="opsLoadBackups()">刷新备份列表</button></div>
        <div class="card-body ops-stack">
          <div class="row">
            <input id="backupLabel" aria-label="备份标签" class="ops-input" value="console_manual" placeholder="备份标签（英文/数字）"/>
            <button class="primary sm" onclick="opsCreateBackup()">创建在线备份</button>
          </div>
          <div class="ops-hint">数据库快照保存在 data/backups/。如需迁移单个会话，请在调试实验室的“真实会话”中导入或导出 JSON。</div>
          <div id="backupsBox" style="max-height:240px;overflow:auto;font-size:13px;">加载中…</div>
        </div>
      </section>
      <section class="card">
        <div class="card-head"><span>服务恢复</span><span class="badge warn">影响运行中服务</span></div>
        <div class="card-body ops-stack">
          <div class="row" style="justify-content:space-between;">
            <div><b class="ops-subtitle">清理队列与缓存</b><div class="ops-hint">清空排队消息和世界书、世界事实的向量缓存，进程继续运行。</div></div>
            <button class="sm" onclick="opsSoftRecovery()">软恢复</button>
          </div>
          <div class="row" style="justify-content:space-between;">
            <div><b class="ops-subtitle">重载配置与提示词</b><div class="ops-hint">校验配置、角色卡和提示词后加载，保留本地群聊设置。</div></div>
            <button class="primary sm" onclick="opsHotReload()">热重载</button>
          </div>
          <div class="row" style="justify-content:space-between;">
            <div><b class="ops-subtitle">重启 QQ 进程</b><div class="ops-hint">等待旧进程结束后自动启动新进程。控制台会短暂断开。</div></div>
            <button class="danger sm" onclick="opsGracefulRestart()">优雅重启</button>
          </div>
          <div id="recoveryResultBox" class="ops-hint" aria-live="polite">尚未执行恢复操作。</div>
        </div>
      </section>
    </div>
    <!--__LLM_SETTINGS_HTML__-->
  </div>

  <!-- TAB 6: WHOLE GROUP MEMORY MANAGEMENT -->
  <div id="tab-gmem" class="ops-hub hidden">
    <section class="card ops-target">
      <div class="card-body">
        <div class="row">
          <label for="gmGroupSelect">目标群聊</label>
          <select id="gmGroupSelect" class="ops-select" onchange="gmOnGroupChange(this.value)"></select>
          <button class="sm" onclick="gmLoadGroups(true)">刷新列表</button>
          <input id="gmGroupManual" class="ops-input" placeholder="手动输入完整 group_openid" aria-label="手动输入群 ID"/>
          <button class="sm" onclick="gmUseManualGroup()">使用手填</button>
        </div>
        <div class="row ops-context"><span id="gmGroupBadge" class="badge info">未选择群</span><span id="gmScopeNote"></span></div>
      </div>
    </section>
    <div class="ops-sections" role="group" aria-label="群聊记忆工具">
      <button type="button" aria-pressed="true" aria-controls="gmem-search" onclick="opsSelectView(this)">查找记忆</button>
      <button type="button" aria-pressed="false" aria-controls="gmem-manage" onclick="opsSelectView(this)">共同回忆与清理</button>
    </div>
    <div class="ops-overview" id="gmem-search" data-ops-section>
      <section class="card">
        <div class="card-head">
          <span>成员记忆</span>
          <div class="row" style="flex-wrap:wrap;">
            <select id="gmFilterKind" aria-label="筛选记忆类型" class="ops-select" onchange="gmLoadOverview()">
              <option value="all">全部类型</option><option value="episodic">情景记忆</option><option value="profile">画像槽位</option><option value="milestone">里程碑</option>
            </select>
            <select id="gmFilterSpeaker" aria-label="筛选成员" class="ops-select" onchange="gmLoadOverview()"><option value="">全部成员</option></select>
            <input id="gmFilterQuery" aria-label="搜索记忆" class="ops-input" placeholder="内容或关键词" onkeydown="if(event.key==='Enter')gmLoadOverview()"/>
            <button class="primary sm" onclick="gmLoadOverview()">查询</button>
            <button class="sm" onclick="gmLoadOverview()">刷新</button>
          </div>
        </div>
        <div class="card-body ops-stack">
          <div id="gmOverviewSummary" class="ops-hint"></div>
          <div id="gmItemsBox" tabindex="0" role="region" aria-label="记忆检索结果" style="max-height:520px;overflow:auto;font-size:13px;">请选择群聊查看全群记忆。</div>
          <details>
            <summary>角色全局共享记忆 · 影响该角色全部会话 <span id="gmGlobalCount" class="badge warn">0</span></summary>
            <div id="gmGlobalBox" style="margin-top:6px;font-size:13px;"></div>
          </details>
        </div>
      </section>
    </div>
    <div class="ops-grid" id="gmem-manage" data-ops-section hidden>
      <p class="ops-notice caution">先勾选成员，再选择要写入或清理的内容。选择角色全局共享时，其他群聊和私聊也能看见这条记忆。</p>
      <section class="card">
        <div class="card-head"><span>选择成员会话</span><span class="badge gold">默认保护制作人</span></div>
        <div class="card-body ops-stack">
          <div class="row" style="flex-wrap:wrap;">
            <button class="sm" onclick="gmSelectAll(true)">全选</button>
            <button class="sm" onclick="gmSelectAll(false)">全不选</button>
            <button class="sm" onclick="gmSelectNonOwner()">仅选非制作人</button>
            <span class="badge info" id="gmSelectionCount" aria-live="polite">已选 0 / 0</span>
          </div>
          <div id="gmMembersBox" onchange="gmShowCount()" style="max-height:260px;overflow:auto;border:1px solid var(--border);border-radius:8px;padding:8px;font-size:13px;">请选择群聊。</div>
          <details class="ops-fold ops-risk"><summary>批量清理所选成员的记忆</summary>
            <div class="ops-checks" style="margin:8px 0;">
              <label><input type="checkbox" class="gmResetScope" value="episodic" checked/>情景记忆</label>
              <label><input type="checkbox" class="gmResetScope" value="profile"/>画像槽位</label>
              <label><input type="checkbox" class="gmResetScope" value="milestones"/>里程碑</label>
              <label><input type="checkbox" class="gmResetScope" value="flags"/>custom_flags</label>
              <label><input type="checkbox" class="gmResetScope" value="relationship"/>好感与阶段</label>
              <label><input type="checkbox" class="gmResetScope" value="history"/>历史对话轮次</label>
            </div>
            <div class="row" style="justify-content:space-between;flex-wrap:wrap;">
              <label class="ops-hint"><input type="checkbox" id="gmBackupFirst" checked/>操作前在线备份整库</label>
              <button class="danger sm" onclick="gmBatchReset()">对勾选成员批量清理</button>
            </div>
          </details>
        </div>
      </section>

      <section class="card">
        <div class="card-head"><span>写入共同回忆</span><span class="badge info">两种可见范围</span></div>
        <div class="card-body ops-stack">
          <div class="ops-hint">仅填写适合让所选成员共同记住的内容。按成员写入时，每个选中的会话分别保存一份。</div>
          <textarea id="gmBcContent" aria-label="共同回忆内容" class="ops-ta" rows="3" placeholder="例如，大家约定每周五晚上一起参加群聊活动。"></textarea>
          <div class="form-grid">
            <label class="ops-label">类别 category<select id="gmBcCat" class="ops-select"><option value="shared_event">shared_event 共同事件</option><option value="emotional_milestone">emotional_milestone 羁绊节点</option><option value="preference">preference 喜好</option></select></label>
            <label class="ops-label">日期 event_date（可选）<input id="gmBcDate" class="ops-input" placeholder="YYYY-MM-DD"/></label>
            <label class="ops-label">重要度 importance<input id="gmBcImp" class="ops-input" value="0.85"/></label>
            <label class="ops-label">写入方式<select id="gmBcMode" onchange="gmShowScope(this.value)" class="ops-select"><option value="member_copy">按成员分别写入（推荐）</option><option value="character_global">角色全局共享（含其他群和私聊）</option></select></label>
          </div>
          <div id="gmScopeAlert" class="ops-notice caution" hidden>此操作将对该角色的所有群聊和私聊生效，超出所选成员范围。</div>
          <div class="row" style="justify-content:space-between;flex-wrap:wrap;">
            <label class="ops-hint"><input type="checkbox" id="gmBcIncludeOwner" checked/> 也包含制作人</label>
            <button class="primary sm" id="gmWriteAction" onclick="gmBroadcast()">写入所选成员</button>
          </div>
        </div>
      </section>
      <div id="gmActionResult" aria-live="polite" class="ops-batch-result">完成批量操作后，结果会显示在这里。</div>
    </div>
  </div>
"""

DEBUG_MODAL_HTML = r"""
<dialog id="traceModalMask" class="ops-modal-mask hidden" onclose="if(!this.open)this.classList.add('hidden')" aria-labelledby="opsTraceTitle" onclick="if(event.target===this)closeTraceModal()">
  <div class="ops-modal">
    <div class="card-head"><b id="opsTraceTitle">轮次详情 · TurnTrace</b><button class="sm" autofocus onclick="closeTraceModal()">关闭</button></div>
    <div class="ops-modal-body" id="traceModalBody">加载中…</div>
  </div>
</dialog>
"""

DEBUG_JS = r"""
// ---------------- Debug toolkit shared helpers ----------------
function opsSelectView(button) {
  const bar = button.parentElement;
  for (const btn of bar.querySelectorAll('button[aria-controls]')) {
    const chosen = btn === button;
    btn.setAttribute('aria-pressed', String(chosen));
    document.getElementById(btn.getAttribute('aria-controls')).hidden = !chosen;
  }
}
function gmShowCount() {
  const selected = document.querySelectorAll('.gmMemBox:checked').length;
  document.getElementById('gmSelectionCount').textContent = '已选 ' + selected + ' / ' + document.querySelectorAll('.gmMemBox').length;
}
function gmShowScope(mode) {
  const global = mode === 'character_global';
  document.getElementById('gmScopeAlert').hidden = !global;
  document.getElementById('gmWriteAction').textContent = global ? '写入角色全局记忆' : '写入所选成员';
}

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
  if (!sid) { document.getElementById('opsSessionSelect').value = opsTargetSid; return; }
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
  document.getElementById('opsSessionSelect').value = v;
  document.getElementById('opsTargetBadge').textContent = v;
  opsLoadSwitchesIntoForm();
}

function opsUseSelectedMember() {
  if (!selectedSid) return toast('请先在群聊页点选一个成员', true);
  opsTargetSid = selectedSid;
  document.getElementById('opsSessionSelect').value = selectedSid;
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
    `<tr><td><b>${esc(c.title)}</b><div style="color:var(--muted);font-size:12px;">${esc(c.id)}</div></td>` +
    `<td>${c.is_producer_episode ? '<span class="badge gold">制作人</span>' : ''}${c.gate_pass ? '<span class="badge ok">门控通过</span>' : `<span class="badge warn">未过门控${c.missing_flags && c.missing_flags.length ? ':' + esc(c.missing_flags.join(',')) : ''}</span>`}</td>` +
    `<td><button class="sm" data-id="${esc(c.id)}" onclick="opsQuickForceCanon(this.dataset.id)">强制注入</button></td></tr>`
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
    `<tr><td>${esc(c.title || c.episode_id)}<div style="color:var(--muted);font-size:12px;">${esc(c.episode_id)}</div></td><td>${Number(c.raw_cosine||0).toFixed(4)}</td><td>${c.injected_final ? '<span class="badge ok">已注入</span>' : (c.in_top_k ? '<span class="badge info">topK内</span>' : '<span class="badge">未入</span>')}</td><td style="font-size:12px;">${esc(c.reason||'')}</td></tr>`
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
    `<button class="sm" data-id="${esc(c.id)}" onclick="opsRunSingleTestCase(this.dataset.id)">跑</button><button class="danger sm" data-id="${esc(c.id)}" onclick="opsDelTestCase(this.dataset.id)">删</button></div></div>` +
    `<div style="color:var(--muted);font-size:12px;">${esc(c.query)} · 期望剧情 ${esc((c.expect_canon_ids||[]).join(',')||'-')}</div></div>`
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
    `<tr><td>${r.passed ? '<span class="badge ok">PASS</span>' : '<span class="badge danger">FAIL</span>'} ${esc(r.name)}</td><td>${esc((r.failures||[]).join('; ') || '全部断言通过')}</td><td style="font-size:12px;">剧情:${esc((r.injected_canon_ids||[]).join(',')||'-')}<br/>世界书:${esc((r.lorebook_hits||[]).join(',')||'-')}</td></tr>`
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
    u.innerHTML = `<div style="font-size:12px;color:var(--muted);">${esc(t.sender_name || t.actor_openid || 'user')} ${t.is_owner ? '<span class="badge gold">制作人</span>' : ''}</div><div>${esc(t.inputText || '')}</div>`;
    const b = document.createElement('div');
    b.className = 'sandbox-bubble ' + (t.error ? 'err' : 'bot');
    const meta = t.error ? esc(t.error) : `turn#${t.turn_index || '-'} · ${esc(t.speaker_role_label || '')} · 注入:${esc(JSON.stringify(t.injected_context_counts || {}))}`;
    b.innerHTML = `<div style="font-size:12px;color:var(--muted);margin-bottom:4px;">角色回复 · ${meta}</div><div style="white-space:pre-wrap;">${esc(t.reply || (t.error ? '' : '(无文本输出，已走门控/降级路径)'))}</div>`;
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
  document.getElementById('sandboxTranscript').innerHTML = '<div style="color:var(--muted);font-size:13px;">沙盒已清空（全新内存库）。</div>';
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
  box.innerHTML = `<div style="font-size:13px;color:var(--muted);margin-bottom:6px;">${esc(res.note)}</div>` + html;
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
  const pg = t.post_gate || {};
  const verdict = {pass:'通过',observe:'仅记录',repair:'局部修正',replace:'整段替换',hard:'硬拦截'}[pg.decision];
  const issues = [...(conv.conflicts||[]), ...(pg.evidence_violations||[])];
  const hashBadge = cc.has_previous_turn
    ? (cc.system_prefix_identical ? '<span class="badge ok">静态前缀 Hash 与上轮一致</span>' : '<span class="badge warn">静态前缀 Hash 变化（检查人设/系统提示改动）</span>')
    : '<span class="badge">首轮/无前序 trace</span>';
  return `<div class="row" style="flex-wrap:wrap;">
    ${t.speaker_policy && t.speaker_policy.is_owner ? '<span class="badge gold">★ 制作人身份</span>' : '<span class="badge">非制作人/默认</span>'}
    <span class="badge info">${esc(s.execution_path)}</span><span class="badge">turn #${t.turn_index}</span>
    <span class="badge ${t.aborted ? 'danger' : 'ok'}">${t.aborted ? '已中止' : '完成'}</span>${hashBadge}
  </div>
  <div class="ops-ids">会话 <code>${esc(t.session_id)}</code>　轮次 ID <code>${esc(t.trace_id)}</code></div>
  <div class="ops-hint">注入计数　${esc(JSON.stringify(s.injected_context_counts || {}))} · 缓存命中 ${(s.cache_metrics && s.cache_metrics.prompt_cache_hit_tokens) || 0} / ${(s.cache_metrics && s.cache_metrics.prompt_tokens) || 0}</div>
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
  ${verdict ? `<div>回复检查 · ${esc(verdict)} · ${Number(pg.review_ms||0).toFixed(2)} ms · 命中 ${esc((pg.evidence_violations||[]).join(' / ')||'无')} · 仅记录 ${esc((pg.observations||[]).join(' / ')||'无')}</div>` : ''}
  <div>图片诊断 · 本轮 ${(t.image_ids||[]).length} 张 · 引用旧图 ${((t.group_context||{}).recent_images||[]).length} 张 · 图片研究 ${t.image_research_used?'有线索':'无'} · ${esc((t.evidence_sources||[]).join(' / '))}</div>
  ${conv.intent ? `<div>对话理解 · ${esc(intent[conv.intent] || conv.intent)} · 指代 ${esc(conv.ambiguous?'有歧义':(conv.focus||[]).join(' / ')||'无')} · ${esc(certainty[conv.identity]||'')} · 候选 ${esc((conv.candidates||[]).join(' / ')||'无')}</div>
  <div>世界设定 · ${esc((status.world||{}).reason||'无')} · 剧情 · ${esc((status.canon||{}).reason||'无')} · 冲突与拦截 · ${esc(issues.join(' / ')||'无')}</div>
  <details><summary>证据来源和判断</summary><pre class="ops-pre">${esc(JSON.stringify(conv,null,2))}</pre></details>` : ''}
  <details><summary>外观候选与旧图描述</summary><pre class="ops-pre">${esc([
    ...(t.user_input||'').split('\n').filter(x=>x.includes('视觉说明')||x.includes('图片检索线索')),
    ...((t.group_context||{}).recent_images||[]).map(im=>im.caption)
  ].join('\n')||'无')}</pre></details>
  <details><summary>本轮动态尾注 · Ephemeral Tail（含 author_note / RAG / Canon）</summary><pre class="ops-pre">${esc(t.ephemeral_tail || '')}</pre></details>
  <details><summary>相邻轮状态变化 · State Diff</summary><pre class="ops-pre">${esc(JSON.stringify(d.state_diff_from_prev_trace || {}, null, 2))}</pre></details>
  <details><summary>状态门控、输出门控与检索状态</summary><pre class="ops-pre">${esc(JSON.stringify({state_gate: t.state_gate, post_gate: t.post_gate, retrieval_status: s.retrieval_status, canon_top_candidates: (t.rag_retrieval||{}).canon_top_candidates}, null, 2))}</pre></details>
  <details open><summary>最终回复 · final_output</summary><pre class="ops-pre">${esc(t.final_output || '')}</pre></details>
  <details><summary>完整 TurnTrace JSON</summary><pre class="ops-pre">${esc(JSON.stringify(t, null, 2))}</pre></details>`;
}

let opsTraceRequest = 0;
async function openTraceModal(sessionId, traceId, turnIndex) {
  const token = ++opsTraceRequest;
  const mask = document.getElementById('traceModalMask');
  mask.classList.remove('hidden');
  if (!mask.open) mask.showModal();
  const body = document.getElementById('traceModalBody');
  body.scrollTop = 0;
  body.innerHTML = '<div style="color:var(--muted);">正在加载轮次记录…</div>';
  try {
    const qs = new URLSearchParams();
    if (traceId) qs.set('trace_id', traceId);
    if (sessionId) qs.set('session_id', sessionId);
    if (turnIndex) qs.set('turn_index', String(turnIndex));
    const d = await opsApi('/trace?' + qs.toString());
    if (token === opsTraceRequest && mask.open) body.innerHTML = renderTraceDetailHtml(d);
  } catch (e) {
    if (token === opsTraceRequest && mask.open) body.innerHTML = `<div class="badge danger">加载失败: ${esc(e.message)}</div>`;
  }
}

function closeTraceModal() {
  const mask = document.getElementById('traceModalMask');
  mask.close();
  mask.classList.add('hidden');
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
      if (s.new_memory_previews && s.new_memory_previews.length) desc += '<div style="color:#34d399;font-size:12px;">' + s.new_memory_previews.map(esc).join('；') + '</div>';
    } else if (it.event === 'async_failed') {
      desc = `<span class="badge danger">异步失败</span> ${esc(s.error_type || '')} (turn #${s.turn_index})`;
    } else {
      desc = `Block Eviction 完成：窗口起点 ${s.active_window_start_turn || '-'}`;
    }
    return `<div class="item" style="padding:6px;margin-bottom:4px;"><div class="meta"><span class="badge ${it.event === 'async_failed' ? 'danger' : 'info'}">${esc(it.event)}</span><span style="font-size:12px;">${esc(it.ts.slice(11, 19))} · ${esc(shortId(it.session_id))}</span></div><div style="font-size:13px;margin-top:3px;">${desc}</div></div>`;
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
      `<div style="padding:3px 0;">· msg ${esc(it.msg_id)}: ${esc(it.text_preview)} ${it.cancel_pending ? '<span class="badge warn">待丢弃</span>' : `<button class="danger sm" data-message="${esc(it.msg_id)}" onclick="opsCancelMsg(this.dataset.message)">取消排队</button>`}</div>`
    ).join('');
    return `<div class="item" style="margin-bottom:6px;"><div class="meta"><b>${esc(shortId(q.session_id))}</b><div class="row">${q.in_flight ? `<span class="badge warn">处理中</span> <button class="danger sm" data-session="${esc(q.session_id)}" onclick="opsAbortSession(this.dataset.session)">中止本轮</button>` : '<span class="badge ok">空闲</span>'}<span class="badge">队列 ${q.qsize}</span></div></div>${items}</div>`;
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
    await opsLoadGroupParams();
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
async function opsLoadGroupParams(saved) {
  const data = saved || await opsApi('/group-params');
  const gc = data.group_chat || {};
  document.getElementById('gcMode').value = gc.mode || 'normal';
  document.getElementById('gcReplyTh').value = gc.reply_threshold;
  document.getElementById('gcActiveTh').value = gc.active_reply_threshold;
  document.getElementById('gcMaxRecent').value = gc.max_recent_group_messages;
  document.getElementById('gcContWin').value = gc.continuation_window_seconds;
  document.getElementById('gcContBonus').value = gc.continuation_bonus;
  document.getElementById('gcNativeHist').checked = !!gc.native_history_enabled;
  document.getElementById('gcEnabled').checked = !!gc.enabled;
  document.getElementById('groupParamsJson').textContent = JSON.stringify({
    group_chat:data.persisted_overrides, understanding:data.understanding_overrides,
  }, null, 2);
  if (byId('applyReply').disabled) renderReplySettings(data);
  else {
    quietGroup = gc.mode === 'quiet';
    renderReplyNote();
  }
}
async function opsSaveGroupParams() {
  const saved = await opsApi('/group-params', 'POST', {data: {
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
  opsLoadGroupParams(saved);
}
async function opsClearGroupOverrides() {
  const saved = await opsApi('/group-params/clear', 'POST');
  resetReplyForm();
  opsLoadGroupParams(saved);
  toast('已恢复 pipeline.config.yaml 中的群参数');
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
    `<tr><td style="white-space:nowrap;">${esc((a.ts||'').slice(5,19).replace('T',' '))}</td><td><span class="badge info">${esc(a.action)}</span></td><td style="word-break:break-all;">${esc(shortId(a.target))}</td><td style="max-width:520px;word-break:break-word;font-size:12px;">${esc(JSON.stringify(a.after ?? a.before ?? {})).slice(0, 360)}</td></tr>`
  ).join('') || '<tr><td colspan="4" class="ops-hint">暂无操作记录</td></tr>';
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
  sel.innerHTML = '<option value="">请选择群聊</option>' + groups.map(g => {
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
          <div style="font-size:12px;color:var(--muted);word-break:break-all;">openid: ${esc(m.actor_openid || '(群共享)')} · session: ${esc(m.session_id)}</div>
        </div>
      </label>
    </div>`;
  }).join('') : '<div style="color:var(--muted);">该群暂无成员会话记录（成员发过言后自动出现）。</div>';

  gmShowCount();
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
    let actions = '';
    if (it.kind === 'episodic') {
      actions = `<button class="sm" data-session="${esc(it.session_id)}" data-item="${esc(it.item_id)}" data-scope="${esc(it.scope)}" onclick="gmToggleItem('episodic',this.dataset.session,this.dataset.item,null,${it.status==='active'?'false':'true'},this.dataset.scope)">${it.status==='active'?'停用召回':'恢复召回'}</button>`;
    } else {
      actions = `<button class="sm" data-kind="${esc(it.kind)}" data-session="${esc(it.session_id)}" data-item="${esc(it.item_id)}" onclick="gmToggleItem(this.dataset.kind,this.dataset.session,this.dataset.item,${it.pinned?'false':'true'},null)">${it.pinned?'取消置顶':'置顶'}</button>`;
    }
    actions += `<button class="danger sm" data-kind="${esc(it.kind)}" data-session="${esc(it.session_id)}" data-item="${esc(it.item_id)}" onclick="gmDeleteItem(this.dataset.kind,this.dataset.session,this.dataset.item)">删除</button>`;
    return `<tr><td><b>${esc(it.member_label)}</b><div style="font-size:12px;color:var(--muted);word-break:break-all;">openid: ${esc(it.actor_openid)}</div></td>` +
      `<td><span class="badge info">${esc(kindLabel[it.kind]||it.kind)}</span> ${statusBadge}</td>` +
      `<td><b>${esc(it.title)}</b><div style="margin-top:2px;">${esc(it.content)}</div><div style="font-size:12px;color:var(--muted);">speaker_id=${esc(it.speaker_id||'-')} · scope=${esc(it.scope||'-')}</div></td>` +
      `<td style="white-space:nowrap;"><div class="row">${actions}</div></td></tr>`;
  }).join('');
  document.getElementById('gmItemsBox').innerHTML = rows
    ? `<table class="ops-table"><thead><tr><th>归属成员</th><th>类型/状态</th><th>内容</th><th>操作</th></tr></thead><tbody>${rows}</tbody></table>`
    : '<div style="color:var(--muted);">没有匹配的记忆条目</div>';

  document.getElementById('gmGlobalCount').textContent = String((data.global_shared || []).length);
  document.getElementById('gmGlobalBox').innerHTML = (data.global_shared || []).length
    ? data.global_shared.map(g => `<div class="item" style="margin-bottom:4px;"><div class="row" style="justify-content:space-between;"><b>${esc(g.content)}</b><div class="row"><button class="sm" data-session="${esc(g.session_id)}" data-item="${esc(g.item_id)}" onclick="gmToggleItem('episodic',this.dataset.session,this.dataset.item,null,${g.status==='active'?'false':'true'},'character_global')">${g.status==='active'?'停用':'恢复'}</button><button class="danger sm" data-item="${esc(g.item_id)}" onclick="gmDeleteGlobal(this.dataset.item)">删除</button></div></div></div>`).join('')
    : '<div style="color:var(--muted);">无角色全局共享记忆</div>';
}

function gmSelectedSessionIds() {
  return Array.from(document.querySelectorAll('.gmMemBox:checked')).map(b => b.value);
}
function gmSelectAll(v) { document.querySelectorAll('.gmMemBox').forEach(b => { b.checked = v; }); gmShowCount(); }
function gmSelectNonOwner() {
  const members = (gmOverviewCache && gmOverviewCache.members) || [];
  const nonOwner = new Set(members.filter(m => !m.is_owner).map(m => m.session_id));
  document.querySelectorAll('.gmMemBox').forEach(b => { b.checked = nonOwner.has(b.value); });
  gmShowCount();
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
  if (!sids.length) return toast('请勾选至少一个成员', true);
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
