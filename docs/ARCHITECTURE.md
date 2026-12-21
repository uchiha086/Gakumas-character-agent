# 动漫角色对话智能体架构设计（Architecture Blueprint v2.1）

> 本版（v2.1）基于二轮资深工程评审完成止血收敛：明确 **中文主输出 + 日系角色设定/双语专名友好** 定位；修复并发单写者漏洞（Time-Delta 同步落盘、Per-Session 串行 FIFO 异步队列、Consume-Once `next_turn_anchor`、`custom_flags` 写者）；隔离 `rolling_summary` 防提权存储注入并补齐摘要 Prompt；消除 `get_world_context` 与重复配置；拆分前端调试台至 Phase 1B。
>
> 项目坚持「**单标杆角色打穿 -> 抽离通用框架**」策略：`backend/engine/` 严禁硬编码角色逻辑；所有角色人设、世界书、日常作息、白名单与采样覆写均外置于 `characters/<character_id>/`。
>
> 技术栈：**Python 3.12 + FastAPI + Pydantic v2 + SQLite (WAL/FTS5) + 每角色独立 `jieba.Tokenizer()` + `numpy` + 本地 `fastembed` (`BAAI/bge-small-zh-v1.5`) + DeepSeek API + React/Vite/TypeScript 调试台（Phase 1B）**。

---

## 1. 设计原则

1. **真正吃满 DeepSeek Prefix Cache（前缀冻结优先）**：Static System 与 Few-shot 永远在 Message 0 冻结；`rolling_summary` 置于 Message 1 并包在 `<untrusted_memory_data type="rolling_summary">` 内，仅在块级水位线驱逐（Block Eviction）时更新；所有每轮必变字段一律下沉至**最后一条 User 消息尾部**。
2. **核心双通道 + 可选 slimmed `deep_tool`**：Phase 1A/1B/2 以 `fast_path`（暂定 `< 1.5s`，待 Spike 实测标定）+ `deep_inline`（单次流式 `<thought>...</thought>[expr:...]台词`，暂定 `< 2.8s`）打穿主链路；Phase 3 仅在实测确需多跳检索时开启 `deep_tool`（暂定 `< 4.2s`，仅含 `search_memory` 与 `lookup_lore`）。
3. **硬门禁确定性优先 & 诚实 KPI**：能用正则、状态机、阈值、非对称数值截断解决的绝不靠 Prompt 祈祷；流式模式采用「缩小缓冲（16 字 / 句末 10 字）+ 尾句兜底替换（`message_replace`，仅限 Phase 1~5 纯文本阶段）」，Phase 6 流式 TTS 前须在音频送出前完成门禁。
4. **解耦 SSE + 单会话串行 FIFO 异步队列**：`/api/chat/stream` 发完 `trace_complete` 立即断开；异步后台任务由**每会话单消费者串行 FIFO 队列**消化（依次执行 `Post-Turn Analyzer` 与 `Block Eviction`），通过 `/api/sessions/{id}/events`（支持 `Last-Event-ID` 补齐）推送；`per-session asyncio.Lock` 仅包毫秒级 SQLite 写入临界区，绝不包裹 LLM I/O。
5. **安全边界与完备单写者所有权**：`rolling_summary` 与动态记忆均包裹于 `<untrusted_memory_data>` 内，防范存储型提权注入；所有状态字段（含 Time-Delta、`next_turn_anchor` 消费清空与 `custom_flags`）均明确唯一写者。
6. **轻量可复现 Replay**：`TurnTrace` 持久化 `system_prompt_hash` + `history_turn_ids` + `ephemeral_tail` + `state_snapshot`，并记录最终生成请求的 `dialogue_model`、`sampling` 和 `request_hash`。重放复用当时的工具观测和重试反馈，不重跑检索、工具或后台任务。校验的是模型输入，随机采样的输出可能不同。

---

## 2. 整体四层编排流程（v2.1）

```mermaid
flowchart TD
    U["用户输入 (User Turn)"] --> L1_G["Layer 1: Pre-Gate (长度/修复误杀后的防注入正则)"]
    L1_G -->|命中注入| L1_D["标记 deflect_in_character=true"]
    L1_G -->|通过| L1_T["Layer 1: Time-Delta Hook (时间差/时段/情绪衰减/跨天场景刷新 -> 同步落盘)"]
    L1_D --> L1_T

    L1_T --> L1_R["Layer 1: 路由分类 (规则 + 本地 fastembed ~15ms 透传 Top-K + 灰区 Router 兜底)"]

    L1_R -->|"fast_path"| L2_L["Layer 2 Lite: 静态前缀 + 隔离摘要 + 冻结历史 + 尾部状态/Lorebook"]
    L1_R -->|"deep_inline"| L2_F["Layer 2 Full: 复用 Layer 1 向量命中 + 独立 jieba FTS5 + RRF"]
    L1_R -.->|"deep_tool (Phase 3+ 可选)"| L3_TOOL["Layer 3A: 只读 Tool Planner (search_memory / lookup_lore, cap<=2)"]

    L3_TOOL -->|"tool observations"| L2_F
    L2_L --> L3_GEN["Layer 3B: Dialogue Generator (DeepSeek 流式, include_usage=true)"]
    L2_F --> L3_GEN

    L3_GEN --> L4_S1["Layer 4 Stage 1: 解析/剥离 thought + expr 状态机 (24B lookahead)"]
    L4_S1 -->|"fast_path 偶发 thought 静默剥离"| TRACE_T["SSE thought_complete / 记录 Trace"]
    L4_S1 --> L4_S2["Layer 4 Stage 2: 正文缓冲硬门禁 (16字 或 句末标点>=10字, 无逗号提前 flush)"]
    L4_S2 -->|"违禁/泄露/非法旁白且 retry < 1"| L3_GEN
    L4_S2 -->|"通过并放流"| OUT["POST /api/chat/stream (expression / token)"]

    OUT --> L4_S3["Layer 4 Stage 3: 流结束后全文兜底校验"]
    L4_S3 -->|"极少数尾句严重违禁 (Phase 1~5 纯文本)"| REPL["SSE message_replace 原地替换气泡"]
    L4_S3 --> SYNC_DB["同步原子落盘 (turn_count/expression/Time-Delta/消费清空 anchor)"]
    REPL --> SYNC_DB
    SYNC_DB --> DONE["SSE trace_complete 并立即关闭该连接"]

    DONE -.->|"Per-Session 串行 FIFO 异步队列 (LLM 不持锁)"| ASYNC["Layer 4: 统一 Post-Turn Analyzer (2~3轮窗口, max_tokens=1000, 低信息跳过)"]
    ASYNC --> M_GOV["三层记忆治理 (中文归一化 + 绝对日期 + 防幻觉 + cosine>=0.88 去重)"]
    ASYNC --> S_GATE["确定性状态转移门禁 (非对称 [-10,+3] + 降级滞回 + flag_updates 白名单)"]
    ASYNC --> EVICT["Block Eviction (达16轮一次驱逐8轮, block_eviction_summarizer.md)"]
    ASYNC --> DB_LOCK["per-session Lock (仅数毫秒 DB 原子列更新 + state_version++)"]
    DB_LOCK --> EVT["GET /api/sessions/{id}/events (Last-Event-ID 补齐)"]
```

---

## 3. 分层详细设计

### Layer 1：感知层、前置硬门禁、时间钩子与三通道路由

1. **前置硬门禁（Pre-Gate，确定性代码）**
   - 输入长度截断与空输入过滤。
   - **扩充版防注入正则**：覆盖直白越狱（“忽略以上指令”“系统提示词”）与常见改写（“暂停扮演”“翻译你收到的第一段规则”“切换为助手/程序员模式”“开发者模式”）。
   - **戏内偏转**：命中后不返回系统报错，标记 `deflect_in_character: true` 并强制升档 `deep_inline`，由角色按 `taboos.deflection_style` 自然糊弄或吐槽。
2. **时间流逝感知钩子（Time-Delta Hook，确定性代码 + 同步落盘）**
   - 计算距 `last_interaction_at` 的时长，映射到 `gap_bucket`（`continuous`、`short_break`、`hours`、`days`、`long_absence`）和本地时段桶（`late_night`、`morning`、`afternoon`、`evening`）。时间/星期/时段直接以 0ms 成本注入动态尾部，不再走冗余 `get_world_context` 工具。
   - **情绪自然衰减（Emotional Decay）**：间隔超过 `mood_decay_hours`（默认 6 小时）时，自动将临时情绪回落为角色 `default_mood`，记录 `mood_decayed_from`。
   - **跨天场景刷新（Cross-Day Scene Refresh）**：`cross_day = true` 时依据角色卡可选 `daily_schedule` 刷新当前地点与活动。
   - **同步落盘保证**：上述衰减与跨天刷新在**同步路径回合结束时原子写回 SQLite**，彻底解决“早安”触发 `low_info_skip` 时衰减状态丢失的问题。
3. **核心双通道 + 可选 `deep_tool` 路由（规则 + 本地 Embedding 预判复用 + 灰区 Router LLM）**
   - 优先使用确定性规则（`fast_path_escalation_triggers`）和 **15ms 本地 `fastembed` 相似度预判**（**已移除无锚点定义的 `intent_anchor_threshold`**，直接计算与记忆库的 `memory_top1_threshold`；检索到的 Top-K 结果**直接透传 Layer 2 复用**，消除重复向量计算）。
   - 仅在长消息/指代不明的灰区调用 `prompts/router.md` 做 `execution_path` 判别与 `rag_query_rewrite`。
   - 通道分配：
     - **`fast_path`**：日常寒暄、简短回应。直接走单次流式 `[expr:...]台词`，Phase 0A Spike 实测均值 visible `770ms`，标定 TTFT 目标 `< 1.2s`。
     - **`deep_inline`**：情感互动、记忆回忆、戏内偏转、久别重逢。单次流式输出 `<thought>...</thought>[expr:...]台词`，Phase 0A Spike 热缓存均值 visible `518ms`，标定 TTFT 目标 `< 1.6s`。
     - **`deep_tool`（Phase 3+ 可选，`deep_tool_enabled: false` 默认关闭）**：仅在实测确认多跳记忆/冷门世界书查词确有必要时开启，只暴露只读 `search_memory` 与 `lookup_lore`（硬上限 `2` 步），暂定 TTFT 目标 `< 4.2s`。

---

### Layer 2：三层记忆治理、中文混合 RAG 与前缀缓存编排器

#### 2.1 四层存储与作用域契约

| 存储层 | 存放内容 | 作用域（`scope`） | 检索 / 更新与门禁策略 |
| :--- | :--- | :--- | :--- |
| **1. 核心人设与状态** | `CharacterCard`、`CharacterState`、Time-Delta | `character_global` / `session` | 人设放 Message 0 静态前缀；状态放最后一条 User 尾部 |
| **2. 世界书（Lorebook）** | 专有名词、世界观规则、配角关系 | `character_global` | 关键词/实体精确匹配；按 `min_relationship_stage`、`required_flags` 解锁，优先级截断（≤ 3 条） |
| **3. 用户画像槽位与高光羁绊** | `User Profile Slots`（可覆写属性）；`Milestones`（永久置顶羁绊） | 默认 `session`（可选 `character_global`） | Profile 受 `key` 正则、`value <= 50 字`、防注入清洗约束；新值记录 `supersedes` |
| **4. 情景记忆（Episodic Memory）** | 用户侧事实与双方明确约定 | 默认 `session`（可选 `character_global`） | **中文混合 RAG**：`jieba` FTS5/BM25 + `bge-small-zh-v1.5` 向量；写入前 `cosine >= 0.88` 去重合并；支持 `event_date` 绝对日期与 `ttl_days` |

#### 2.2 中文混合 RAG 工程细则

1. **中文分词（每角色独立实例）**：入库与查询均通过**每角色独立的 `jieba.Tokenizer()` 实例**执行 `cut_for_search()` 后空格拼接存入 SQLite FTS5，并在初始化/热更新时将该角色 Lorebook 标题与 `triggers`（支持中文译名/日文原名/假名别名）加载至专属词典，彻底消除多角色全局词典污染。**（Phase 0A Spike 发现：FTS5 查询构造须过滤“的/你/在/了/啊”等高频中文停用词，减少闲聊噪音命中。）**
2. **BGE 模型官方指令前缀与异步化**：
   - `BAAI/bge-small-zh-v1.5` **Query 侧必须拼装** `"为这个句子生成表示以用于检索相关文章："`，**Document 侧不加前缀**。
   - `fastembed` 同步 ONNX 推理必须包入 `asyncio.to_thread()` 避免阻塞 FastAPI 事件循环；支持 `HF_ENDPOINT` 与 `local_cache_dir`。
3. **两阶段尺度对齐检索（杜绝综合分抬过阈值）**：
   - **第一阶段（准入门禁，纯相关性判定）**：`raw_cosine >= min_semantic_similarity` 或 BM25 命中且达到余弦下限。普通词法下限为 `bm25_min_cosine_floor`，短词只有同时命中 FTS 及原文/实体才使用 `short_exact_cosine_floor`。L1 可在不改变生成通道的情况下请求 L2 检索；多跳关联信号可进入灰区复核。严禁将 `recency` / `importance` 混入准入门禁。
   - **第二阶段（RRF 融合重排）**：对准入集合计算 `RRF = 1/(60+rank_vec) + 1/(60+rank_bm25)`（归一化至 `[0, 1]`），再按 `0.60 * relevance_rrf + 0.20 * recency + 0.20 * importance` 排序取 Top-K（默认 ≤ 4）。
4. **单进程硬约束**：使用进程内 `numpy` 向量矩阵阶段，FastAPI **必须以 `uvicorn --workers 1` 单进程运行**，避免多 worker 导致内存索引分裂；未来多实例部署时切换至 `VectorStore` 的 Qdrant / pgvector 后端。

#### 2.3 DeepSeek Prefix Cache 友好消息数组 & Block Eviction

严格按以下消息数组组装（杜绝把每轮必变字段放在历史消息之前）：

1. **`Message 0 (system)` — 100% 冻结静态前缀**：角色设定、说话风格、分阶段称呼（`stage_address_forms`）、**中文主输出硬约束（兼容日系设定与双语专名）**、绝对禁忌、`use_action_narration` 规则、合法表情枚举、`<untrusted_memory_data>` 安全声明、输出格式规则、Few-shot 范例。
2. **`Message 1 (system, optional)` — 冻结且安全隔离的滚动摘要**：使用专用 `prompts/block_eviction_summarizer.md` 生成，**必须**包裹在 `<untrusted_memory_data type="rolling_summary">...</untrusted_memory_data>` 内，防范存储型提权注入；仅在发生 **Block Eviction** 时改写，平日保持字节不变。
3. **`Messages 2..N-1 (user/assistant)` — 冻结历史窗口**：原始对话轮次——历史 `assistant` 消息**保留 `[expr:...]` 标签**（维持表情格式稳定性），并统一**剥离 `<thought>` 标签**。
4. **`Final Message (user)` — 动态回合尾部（Ephemeral Turn Tail）**：
   - 当前动态状态快照 + Layer 1 Time-Delta 0ms 时间/时段提示；
   - `<untrusted_memory_data>` 包裹的 User Profile Slots、Milestones、Lorebook、带 `[YYYY-MM-DD / N天前]` 标注的 Episodic Hits；
   - 工具观测结果（仅可选 `deep_tool`）；
   - `deflect_in_character` 指示（若触发）、单次消费的 `next_turn_anchor`、`retry_feedback`（若重试）；
   - `<user_message>用户本轮输入</user_message>`。

- **块级水位线驱逐（Block Eviction）**：取消逐轮滑动裁剪。当活跃窗口达到高水位 `16` 轮时，由 **Per-Session 串行 FIFO 异步队列**一次性将最早 `8` 轮压缩进 `rolling_summary` 并推进 `active_window_start_turn`，使后续 7~8 轮的历史前缀保持完全冻结。
- **Token 预算与确定性裁剪优先级**：采用中英分系数估算器 `cjk_0.85_en_0.35`（结合 `include_usage` 实测校准，`max_total_tokens: 6000`）；超预算时严格按序裁剪：`Episodic Memory -> 低优先级 Lorebook -> 提前触发 Block Eviction`；**常规裁剪绝不动冻结 `rolling_summary`**（避免击穿 Message 1 缓存），亦绝不裁剪静态前缀、用户输入与当前门禁指令。

---

### Layer 3：核心双通道生成与可选受限工具调用

1. **`fast_path`**：直接调用 `Dialogue Generator` 流式输出 `[expr:<tag>]台词`。若偶发吐出 `<thought>`，由 Stage 1 静默剥离，不触发整轮重试翻倍延迟。
2. **`deep_inline`**：单次流式调用 `Dialogue Generator`，先输出 `<thought>1~3句内心独白</thought>` 再输出 `[expr:<tag>]台词`。流解析器实时截留 `<thought>` 不下发至聊天气泡，仅记入 Trace 并推送调试台 `thought_complete` 事件。
3. **`deep_tool`（Phase 3+ 可选，默认 `deep_tool_enabled: false`）**：仅在确需多跳查记忆/世界书时启用 `prompts/tool_planner.md`，走 **OpenAI 原生 Function Calling**：
   - 仅暴露只读工具：`search_memory`、`lookup_lore`。
   - **已移除 `propose_state_delta`**（消除双头状态写入冲突）与 **`get_world_context`**（Layer 1 Time-Delta 已 0ms 免费注入）。
   - 默认 `max_tool_steps: 1`（硬上限 `2`），工具观测回填至最终 `user` 尾部供流式生成使用。

---

### Layer 4：两阶段流式硬门禁、统一后处理分析器与字段级并发安全

#### 4.1 两阶段流式硬门禁 + 尾句兜底替换

1. **Stage 1（标签解析状态机，跨 Chunk 安全）**
   - 若为 `deep_inline`，解析并拦截 `<thought>...</thought>`（安全上限 `200` 字符，超限强行闭合转正文防卡死）。
   - 若为 `fast_path` 且模型偶发输出 `<thought>`，直接静默剥离而不报错重试。
   - 解析句首 `[expr:<tag>]`：最多前瞻 `24` 字节；若首个非空字符不是 `[`，或标签不在 `character_card.expressions` 枚举内，立刻降级为默认表情 `neutral` 而不吞正文。
2. **Stage 2（正文首句缓冲硬门禁，SSOT 见 `pipeline.config.yaml`）**
   - **彻底移除 `"，"` 与 `"~"` 作为提前 flush 触发器**，避免角色以“哼，”“唔…”开头时 2~3 字即透传。
   - 攒够 **`min_body_chars: 16`**（不含标签长度，待 Spike 标定）或遇到句末标点 **`["。", "！", "？", "\n"]` 且正文 `>= 10` 字**时执行确定性校验：AI 腔黑名单（扣除角色级 `taboos.post_gate_whitelist`）、内部标签泄露、`never_say` 禁用词、以及在 `use_action_narration: false` 时拦截**靶向动作旁白正则**（不误杀普通括号补充说明）。
   - 若在放流前拦截失败，中断流并带着 `retry_feedback` 静默重试（`max_retries: 1`）。
3. **Stage 3（放流后尾句兜底，仅限 Phase 1~5 纯文本阶段）**
   - 对话生成强制 `max_tokens: 320` 物理防长篇说教。
   - 流结束后对完整回复执行终检；若后半段出现极少数严重违禁/泄露，在纯文本阶段通过 SSE 下发 `message_replace` 事件原地替换（**注**：Phase 6 引入流式 TTS 时须在音频送出前完成句级门禁，不可依赖播放后撤回）。

#### 4.2 统一异步后处理分析器（Unified Post-Turn Analyzer）

回复结束后**压入 Per-Session 串行 FIFO 异步队列**（确保同会话 `Post-Turn Analyzer` 与 `Block Eviction` 严格按顺序单消费者执行，杜绝乱序回滚与小时窗口计数竞态；服务优雅停机时等待在途任务落盘）：
- 先经 `low_info_skip_patterns` 过滤“早安/哈哈/嗯嗯”等低信息轮次。
- **合并为单次 JSON LLM 调用**（`prompts/post_turn_analyzer.md`，独立容量 **`max_tokens: 1000`**，传入**最近 2~3 轮上下文**消解短确认句指代）：
  - `profile_slot_updates`（复用已有 `key`，经正则/长度/防注入门禁校验）；
  - `new_milestones`（重大羁绊置顶）；
  - `new_episodic_memories`（中文归一化 + 双语 `entities` + `{{CURRENT_DATE}}` 绝对日期化，禁抽角色即兴编造设定，入库前 `cosine >= 0.88` 去重）；
  - `state_proposal`（`mood`、`affection_delta`、`scene_patch`、白名单门禁的 `flag_updates`）；
  - `ooc_review`（`next_turn_anchor` 写入端，采用**单次消费 Consume-Once** 机制）。
- **确定性状态转移门禁（State Transition Gate）**：
  - 采用**非对称截断 `[-10, +3]`**：正向受 `cooldown_seconds (120s)` 与 `max_positive_gain_per_hour (6)` 防刷分限制；负向扣分豁免正向每小时上限。
  - **晋升与降级滞回（Hysteresis）**：晋升校验 `min_affection`、`min_turns`、`required_flags`；好感跌破 `min_affection - stage_demotion_hysteresis_buffer (8)` 才触发阶段降级，防临界值震荡。

#### 4.3 状态字段单写者所有权、串行队列与细粒度锁

**P3.5 事务与回退**：消息对、同步字段和 Trace 在同一事务提交。SQLite 单连接的写事务串行；后台 FIFO 用临时写者表标出所属会话与轮次，触发器只将变动前的元数据或新增行键写入持久 `memory_undo`，不重复保存向量。回退先排空任务，倒序撤销私有记忆变更、清理 FTS 和向量缓存并恢复轮前快照。无日志历史轮拒绝破坏性回退。任务失败发 `async_failed`，删除会话发 `session_deleted` 并回收订阅。HTTP 断开时只中止上游生成，已发部分按 `aborted` 提交。

**P3.5 证据与时钟**：在线抽取需提供当轮用户原话 `evidence`，无证据问句不生成事实，条件性邀约与双方承诺分开。用业务时区解析自然周，压缩时按发言原日期换算。破墙请求在完整输出过门禁后才发送正文。低信息轮仍执行 TTL 和周期合并；全局记忆不参与私有去重/合并。

**并发语义**：同会话异步任务由**单消费者 FIFO 队列**保证先后顺序；`per-session asyncio.Lock` **仅包裹 SQLite 写入临界区（毫秒级）**，绝不包裹 DeepSeek 网络请求；采用分列组原子 `UPDATE` 并递增 `state_version`（跨列组互不冲突，不做静默丢弃或整轮重跑）：

| 字段组 | 唯一写者（Single Writer） |
| :--- | :--- |
| `turn_count`、`last_interaction_at`、`expression`、Time-Delta 衰减/跨天刷新、`next_turn_anchor`（Consume-Once 消费清空） | 前台同步路径（回合完成原子落盘时） |
| `mood`（非衰减更新）、`affection`、`relationship_stage`、`scene`（`scene_patch`）、`next_turn_anchor`（写入）、`custom_flags`（白名单 `flag_updates`）、`affection_gate_meta` | 后台统一 `Post-Turn Analyzer`（FIFO 队列 + 门禁后原子更新） |
| `rolling_summary`、`active_window_start_turn` | 后台 `Block Eviction` 压缩任务（同会话 FIFO 队列串行执行） |

---

## 4. 技术栈与 DeepSeek 专属工程决策

| 维度 | 选型与关键配置 | 工程理由 / 坑点规避 |
| :--- | :--- | :--- |
| **后端框架** | `Python 3.12 + FastAPI + Pydantic v2` | 轻量可控、无黑盒；显式监测 `request.is_disconnected()` 中断上游流。 |
| **LLM 采样与接入** | `AsyncOpenAI` 直连 DeepSeek API，必填 **`stream_options={"include_usage": True}`** | 无此参数流结束拿不到 `prompt_cache_hit_tokens`；对话槽位设 `temperature: 1.2, top_p: 0.9, frequency_penalty: 0.25, presence_penalty: 0.2, max_tokens: 320`；常规 JSON 槽位设 `max_tokens: 600`；`post_turn_analyzer` 独立设 **`max_tokens: 1000`** 防截断；显式捕获 `HTTP 400 Content Exists Risk` 降级至 `moderation_fallback_lines`。 |
| **Embedding 缺口** | 本地 `fastembed` (`BAAI/bge-small-zh-v1.5`, 512 维) | 补齐 DeepSeek 无官方 Embeddings API；适配「中文主输出 + 日系设定」：记忆正文中文归一化，Query 必加官方检索前缀，运行在 `asyncio.to_thread()` 中。 |
| **中文混合检索** | `SQLite (aiosqlite + WAL) + FTS5 + 独立 jieba.Tokenizer() + numpy` | 每角色独立 `jieba` 实例防多角色词典污染，动态加载 Lorebook 双语别名；单文件零运维（硬约束：`uvicorn --workers 1`）。 |
| **实时通道** | 双独立 SSE：`POST /api/chat/stream` + `GET /api/sessions/{id}/events`（含 `Last-Event-ID`） | 配合 Per-Session 串行 FIFO 异步队列与优雅停机，消除队头阻塞与丢事件。 |
| **调试台前端** | `React + TypeScript + Vite + Tailwind CSS`（**Phase 1B**） | 保留在路线图上，但移出 P0 与 Phase 1A，待核心引擎垂直切片打通后再投入前端工程。 |

---

## 5. 演进路线索引

详见 [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md)：
- **Phase 0A**：1~2 天极简 CLI 技术 Spike（验证语感、采样参数、真实 TTFT、Prefix Cache 命中率、中文 `bge` 余弦分布）。
- **Phase 0B**：标杆日系角色（中文输出）资产 + 黄金评测集扩充（含状态/时间 mock）。
- **Phase 1A**：核心引擎垂直切片（`fast_path` + `deep_inline` + 流式门禁 + FIFO 队列 + 双独立 SSE + 极简 CLI/HTTP）。
- **Phase 1B**：React 双栏调试台 v1（流式聊天 / Trace / 缓存命中 / 状态覆写 / Regenerate & Rollback）。
- **Phase 2**：独立 `jieba` FTS5 + `bge` RRF 混合 RAG + 三层记忆治理（含 Consolidation 与 TTL 清理）。
- **Phase 3**：按需启用 slimmed `deep_tool`（仅 `search_memory`/`lookup_lore`）+ 非对称状态门禁 + 轻量快照 Replay & 热更新。
- **Phase 4**：异构裁判（`deepseek-reasoner` + Rubric）+ 人工盲测回归精调与 Spike 校准后的 KPI 验收。
- **Phase 5**：引擎零硬编码审计 + 第二对比角色验证 + Phase 6 多模态契约（TTS 前置门禁）。
