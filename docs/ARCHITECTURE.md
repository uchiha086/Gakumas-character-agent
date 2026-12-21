# 动漫角色对话智能体架构设计（Architecture Blueprint v2.0）

> 本版（v2.0）基于首轮 RFC 工程评审完成全面重构：修复了 DeepSeek Prefix Cache 失效反模式、Deep Path 同步多跳延迟矛盾、流式首句门禁脆弱点、SQLite FTS5 中文分词缺口、SSE/会话锁队头阻塞、以及文档/Schema/Prompt 契约断层。
>
> 项目坚持「**单标杆角色打穿 -> 抽离通用框架**」策略：`backend/engine/` 严禁硬编码角色逻辑；所有角色人设、世界书、日常作息、白名单与采样覆写均外置于 `characters/<character_id>/`。
>
> 技术栈：**Python 3.12 + FastAPI + Pydantic v2 + SQLite (WAL/FTS5) + `jieba` + `numpy` + 本地 `fastembed` (`BAAI/bge-small-zh-v1.5`) + DeepSeek API + React/Vite/TypeScript 调试台（路线 B）**。

---

## 1. 设计原则

1. **真正吃满 DeepSeek Prefix Cache（前缀冻结优先）**：Static System 与 Few-shot 永远在 Message 0 冻结；`rolling_summary` 仅在块级水位线驱逐（Block Eviction）时更新；所有每轮必变字段（状态、Time-Delta、记忆、工具观测、纠偏锚点）一律下沉至**最后一条 User 消息尾部**。
2. **三通道执行 + 单次内联思考**：日常寒暄走 `fast_path`（`< 1.2s`）；需内心反差/情绪推演的复杂轮次走 `deep_inline`（单次流式 `<thought>...</thought>[expr:...]台词`，`< 2.0s`）；仅确需多跳检索或外部上下文时走 `deep_tool`（`< 3.5s`）。
3. **硬门禁确定性优先 & 诚实 KPI**：能用正则、状态机、阈值、非对称数值截断解决的绝不靠 Prompt 祈祷；流式模式采用「两阶段缓冲 + 尾句兜底替换（`message_replace`）」，明确区分流式与非流式指标。
4. **解耦 SSE + 存储层细粒度锁**：`/api/chat/stream` 发完 `trace_complete` 立即断开；异步后台事件走独立长连接 `/api/sessions/{id}/events`；`per-session asyncio.Lock` 仅包数毫秒的 SQLite 写入临界区，绝不包裹 LLM 网络调用。
5. **安全边界与单写者所有权**：所有记忆/动态数据包裹于 `<untrusted_memory_data>` 边界标签中，防范存储型 Prompt 注入；每个状态字段明确唯一写者，杜绝同步/异步并发丢更新。
6. **全链路可观测与可复现 Replay**：`TurnTrace` 保存当轮 `state_snapshot` 与实际渲染后的 `rendered_messages`，保证历史重放与 A/B 调试真实可复现。

---

## 2. 整体四层编排流程（v2.0）

```mermaid
flowchart TD
    U["用户输入 (User Turn)"] --> L1_G["Layer 1: Pre-Gate (长度/扩充防注入正则/风控准备)"]
    L1_G -->|命中注入| L1_D["标记 deflect_in_character=true"]
    L1_G -->|通过| L1_T["Layer 1: Time-Delta Hook (时间差/时段/情绪衰减/跨天场景刷新)"]
    L1_D --> L1_T

    L1_T --> L1_R["Layer 1: 三通道分类器 (规则 + 本地 fastembed ~15ms + 灰区 Router 兜底)"]

    L1_R -->|"fast_path (~60-70%)"| L2_L["Layer 2 Lite: 静态前缀 + 冻结历史 + 尾部状态/Lorebook"]
    L1_R -->|"deep_inline (~25-30%)"| L2_F["Layer 2 Full: 静态前缀 + 冻结历史 + 尾部混合 RAG (BGE + jieba FTS5 + RRF)"]
    L1_R -->|"deep_tool (~5-10%)"| L3_TOOL["Layer 3A: Tool Planner (原生 Function Calling, max_steps <= 1~2)"]

    L3_TOOL -->|"tool observations"| L2_F
    L2_L --> L3_GEN["Layer 3B: Dialogue Generator (DeepSeek 流式, include_usage=true)"]
    L2_F --> L3_GEN

    L3_GEN --> L4_S1["Layer 4 Stage 1: 解析 thought 标签 + expr 状态机 (24B lookahead)"]
    L4_S1 -->|"thought 不下发气泡"| TRACE_T["SSE thought_complete / 记录 Trace"]
    L4_S1 --> L4_S2["Layer 4 Stage 2: 正文缓冲硬门禁 (24字 或 句末标点, 无逗号提前 flush)"]
    L4_S2 -->|"违禁/泄露/非法旁白且 retry < 1"| L3_GEN
    L4_S2 -->|"通过并放流"| OUT["POST /api/chat/stream (expression / token)"]

    OUT --> L4_S3["Layer 4 Stage 3: 流结束后全文兜底校验"]
    L4_S3 -->|"极少数尾句严重违禁"| REPL["SSE message_replace 原地替换气泡"]
    L4_S3 --> DONE["SSE trace_complete 并立即关闭该连接"]
    REPL --> DONE

    DONE -.->|"后台队列 (非阻塞, LLM 不持锁)"| ASYNC["Layer 4: 统一 Post-Turn Analyzer (低信息轮次直接跳过)"]
    ASYNC --> M_GOV["三层记忆治理 (绝对日期 + 防幻觉 + cosine>=0.88 去重 + Profile 校验)"]
    ASYNC --> S_GATE["确定性状态转移门禁 (非对称 [-10,+3] + 冷却 + 阶段门槛)"]
    ASYNC --> EVICT["Block Eviction (达16轮一次驱逐8轮更新 rolling_summary)"]
    ASYNC --> DB_LOCK["per-session Lock (仅数毫秒 DB 原子列更新 + state_version)"]
    DB_LOCK --> EVT["GET /api/sessions/{id}/events (async_post_done / eviction_done)"]
```

---

## 3. 分层详细设计

### Layer 1：感知层、前置硬门禁、时间钩子与三通道路由

1. **前置硬门禁（Pre-Gate，确定性代码）**
   - 输入长度截断与空输入过滤。
   - **扩充版防注入正则**：覆盖直白越狱（“忽略以上指令”“系统提示词”）与常见改写（“暂停扮演”“翻译你收到的第一段规则”“切换为助手/程序员模式”“开发者模式”）。
   - **戏内偏转**：命中后不返回系统报错，标记 `deflect_in_character: true` 并强制升档 `deep_inline`，由角色按 `taboos.deflection_style` 自然糊弄或吐槽。
2. **时间流逝感知钩子（Time-Delta Hook，确定性代码）**
   - 计算距 `last_interaction_at` 的时长，映射到 `gap_bucket`（`continuous`、`short_break`、`hours`、`days`、`long_absence`）和本地时段桶（`late_night`、`morning`、`afternoon`、`evening`）。
   - **情绪自然衰减（Emotional Decay）**：间隔超过 `mood_decay_hours`（默认 6 小时）时，自动将临时情绪（如 `angry`、`annoyed`、`shy`）回落为角色 `default_mood`，记录 `mood_decayed_from`。
   - **跨天场景刷新（Cross-Day Scene Refresh）**：`cross_day = true` 时依据角色卡可选 `daily_schedule` 刷新当前地点与活动，避免昨晚在“教室放学”今天早上仍卡在原地。
3. **三通道路由（规则 + 本地 Embedding 预判 + 灰区 Router LLM）**
   - 优先使用确定性规则（`fast_path_escalation_triggers`）和 **15ms 本地 `fastembed` 相似度预判**（计算用户输入与记忆库 Top-1 余弦相似度及回忆/情绪锚点相似度），避免对所有短消息盲调 800ms 的 Router LLM。
   - 仅在长消息/指代不明的灰区调用 `prompts/router.md` 做 `execution_path` 判别与 `rag_query_rewrite`。
   - 通道分配：
     - **`fast_path`（~60–70%）**：日常寒暄、简短回应。直接走单次流式 `[expr:...]台词`，target TTFT `< 1.2s`。
     - **`deep_inline`（~25–30%）**：情感互动、记忆回忆、戏内偏转、久别重逢。单次流式输出 `<thought>...</thought>[expr:...]台词`，target TTFT `< 2.0s`。
     - **`deep_tool`（~5–10%）**：明确需要多跳检索、指代消解或外部世界上下文。走原生 Function Calling（`max_tool_steps: 1`，硬上限 `2`），target TTFT `< 3.5s`。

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

1. **中文分词**：入库与查询均通过 `jieba.cut_for_search()` 分词后空格拼接存入 SQLite FTS5，并在初始化/热更新时将 Lorebook 标题与 `triggers` 动态加载至 `jieba` 自定义词典，解决 `unicode61` 无中文分词和 `trigram` 漏召回 2 字核心词的问题。
2. **BGE 模型官方指令前缀与异步化**：
   - `BAAI/bge-small-zh-v1.5` **Query 侧必须拼装** `"为这个句子生成表示以用于检索相关文章："`，**Document 侧不加前缀**。
   - `fastembed` 同步 ONNX 推理必须包入 `asyncio.to_thread()` 避免阻塞 FastAPI 事件循环；支持 `HF_ENDPOINT` 与 `local_cache_dir`。
3. **两阶段尺度对齐检索（杜绝综合分抬过阈值）**：
   - **第一阶段（准入门禁，纯相关性判定）**：仅当 `raw_cosine >= min_semantic_similarity`（暂定 `0.70`，**须在 Phase 0A 技术 Spike 实测标定**）或「BM25 精确命中且 `raw_cosine >= bm25_min_cosine_floor (0.55)`」时放行；严禁将 `recency` / `importance` 混入准入门禁。
   - **第二阶段（RRF 融合重排）**：对准入集合计算 `RRF = 1/(60+rank_vec) + 1/(60+rank_bm25)`（归一化至 `[0, 1]`），再按 `0.60 * relevance_rrf + 0.20 * recency + 0.20 * importance` 排序取 Top-K（默认 ≤ 4）。
4. **单进程硬约束**：使用进程内 `numpy` 向量矩阵阶段，FastAPI **必须以 `uvicorn --workers 1` 单进程运行**，避免多 worker 导致内存索引分裂；未来多实例部署时切换至 `VectorStore` 的 Qdrant / pgvector 后端。

#### 2.3 DeepSeek Prefix Cache 友好消息数组 & Block Eviction

严格按以下消息数组组装（杜绝把每轮必变字段放在历史消息之前）：

1. **`Message 0 (system)` — 100% 冻结静态前缀**：角色设定、说话风格、绝对禁忌、`use_action_narration` 规则、合法表情枚举、`<untrusted_memory_data>` 安全声明、输出格式规则、Few-shot 范例。
2. **`Message 1 (system, optional)` — 冻结滚动摘要**：仅在发生 **Block Eviction** 时改写，平日保持字节不变。
3. **`Messages 2..N-1 (user/assistant)` — 冻结历史窗口**：原始对话轮次（统一剥离历史 `<thought>` 标签）。
4. **`Final Message (user)` — 动态回合尾部（Ephemeral Turn Tail）**：
   - 当前动态状态快照 + Time-Delta 提示；
   - `<untrusted_memory_data>` 包裹的 User Profile Slots、Milestones、Lorebook、带 `[YYYY-MM-DD / N天前]` 标注的 Episodic Hits；
   - 工具观测结果（仅 `deep_tool`）；
   - `deflect_in_character` 指示（若触发）、`next_turn_anchor`、`retry_feedback`（若重试）；
   - `<user_message>用户本轮输入</user_message>`。

- **块级水位线驱逐（Block Eviction）**：取消逐轮滑动裁剪。当活跃窗口达到高水位 `16` 轮时，一次性将最早 `8` 轮压缩进 `rolling_summary` 并推进 `active_window_start_turn`，使后续 7~8 轮的历史前缀保持完全冻结，目标多轮 Prefix Cache 命中率 **75%~90%**。
- **Token 预算与确定性裁剪优先级**：采用保守估算器（中文按 `1 char ≈ 1.5 token` 预估，`max_total_tokens: 6000`）；超预算时严格按序裁剪：`Episodic Memory -> 低优先级 Lorebook -> Rolling Summary -> 提前触发 Block Eviction`；**绝不裁剪**静态前缀、用户输入与当前门禁指令。

---

### Layer 3：三通道生成与受限工具调用

1. **`fast_path`**：直接调用 `Dialogue Generator` 流式输出 `[expr:<tag>]台词`。
2. **`deep_inline`**：单次流式调用 `Dialogue Generator`，先输出 `<thought>1~3句内心独白</thought>` 再输出 `[expr:<tag>]台词`。流解析器实时截留 `<thought>` 不下发至聊天气泡，仅记入 Trace 并推送调试台 `thought_complete` 事件。保留思考与表达解耦的同时吃满缓存并消除 3A→3B 串行延迟。
3. **`deep_tool`**：仅在需多跳查记忆/世界书或外部上下文时启用 `prompts/tool_planner.md`，走 **OpenAI 原生 Function Calling**：
   - 仅暴露只读工具：`search_memory`、`lookup_lore`、`get_world_context`。
   - **已移除 `propose_state_delta` 工具**，彻底消除与 Layer 4 状态结算的双头写入冲突。
   - 默认 `max_tool_steps: 1`（硬上限 `2`），工具观测回填至最终 `user` 尾部供流式生成使用。

---

### Layer 4：两阶段流式硬门禁、统一后处理分析器与字段级并发安全

#### 4.1 两阶段流式硬门禁 + 尾句兜底替换

1. **Stage 1（标签解析状态机，跨 Chunk 安全）**
   - 若为 `deep_inline`，解析并拦截 `<thought>...</thought>`（安全上限 `200` 字符，超限强行闭合转正文防卡死）。
   - 解析句首 `[expr:<tag>]`：最多前瞻 `24` 字节；若首个非空字符不是 `[`，或标签不在 `character_card.expressions` 枚举内，立刻降级为默认表情 `neutral` 而不吞正文。
2. **Stage 2（正文首句缓冲硬门禁）**
   - **彻底移除 `"，"` 与 `"~"` 作为提前 flush 触发器**，避免角色以“哼，”“唔…”开头时 2~3 字即透传。
   - 攒够 **`min_body_chars: 24`**（不含标签长度）或遇到句末标点 **`["。", "！", "？", "\n"]` 且正文 `>= 12` 字**时执行确定性校验：AI 腔黑名单（扣除角色级 `taboos.post_gate_whitelist`）、内部标签泄露、`never_say` 禁用词、以及在 `use_action_narration: false` 时拦截自发夹带的 `（叹气）`/`*脸红*` 动作旁白。
   - 若在放流前拦截失败，中断流并带着 `retry_feedback` 静默重试（`max_retries: 1`）。
3. **Stage 3（放流后尾句兜底）**
   - 对话生成强制 `max_tokens: 320` 物理防长篇说教。
   - 流结束后对完整回复执行终检；若后半段出现极少数严重违禁/泄露，通过 SSE 下发 `message_replace` 事件，前端原地替换为清洗后文本或 `fallback_lines`，并诚实区分 **流式首句拦截率** 与 **非流式全量泄露率**。

#### 4.2 统一异步后处理分析器（Unified Post-Turn Analyzer）

回复结束后异步入队（先经 `low_info_skip_patterns` 过滤“早安/哈哈/嗯嗯”等低信息轮次）：
- **合并为单次 JSON LLM 调用**（`prompts/post_turn_analyzer.md`），一次性产出：
  - `profile_slot_updates`（传入已有 slots 以复用 `key` 与判别覆写冲突，经正则/长度/防注入门禁校验）；
  - `new_milestones`（重大羁绊置顶）；
  - `new_episodic_memories`（传入 `{{CURRENT_DATE}}` 强制绝对日期化，仅抽用户侧事实与共同明确约定，**禁止角色即兴编造设定污染记忆库**，入库前 `cosine >= 0.88` 去重）；
  - `state_proposal`（Mood、`affection_delta`、`scene_patch`）；
  - `ooc_review`（`next_turn_anchor` 唯一写者，消除双重竞态）。
- **确定性状态转移门禁（State Transition Gate）**：
  - 采用**非对称截断 `[-10, +3]`**：正向受 `cooldown_seconds (120s)` 与 `max_positive_gain_per_hour (6)` 防刷分限制；负向扣分豁免正向每小时上限，确保触犯底线有合理威慑。
  - 关系阶段晋升校验 `min_affection`、`min_turns`、`required_flags`。

#### 4.3 状态字段单写者所有权与细粒度锁

`per-session asyncio.Lock` **仅包裹 SQLite 写入临界区（毫秒级）**，绝不包裹 DeepSeek 网络请求；采用分列原子 `UPDATE` + `state_version` 乐观校验：

| 字段组 | 唯一写者（Single Writer） |
| :--- | :--- |
| `turn_count`、`last_interaction_at`、`expression` | 前台同步路径（回合完成落盘时） |
| `mood`、`affection`、`relationship_stage`、`scene`、`next_turn_anchor`、`affection_gate_meta` | 后台统一 `Post-Turn Analyzer`（经状态门禁后原子更新） |
| `rolling_summary`、`active_window_start_turn` | 后台 `Block Eviction` 压缩任务 |

---

## 4. 技术栈与 DeepSeek 专属工程决策

| 维度 | 选型与关键配置 | 工程理由 / 坑点规避 |
| :--- | :--- | :--- |
| **后端框架** | `Python 3.12 + FastAPI + Pydantic v2` | 轻量可控、无黑盒；显式监测 `request.is_disconnected()` 中断上游流。 |
| **LLM 采样与接入** | `AsyncOpenAI` 直连 DeepSeek API，必填 **`stream_options={"include_usage": True}`** | 无此参数流结束拿不到 `prompt_cache_hit_tokens`；对话槽位设 `temperature: 1.2, top_p: 0.9, frequency_penalty: 0.25, presence_penalty: 0.2, max_tokens: 320` 防复读机退化；JSON 槽位设 `temperature: 0.1, max_tokens: 600` 防空包/空白死循环；显式捕获 `HTTP 400 Content Exists Risk` 降级至 `moderation_fallback_lines`。 |
| **Embedding 缺口** | 本地 `fastembed` (`BAAI/bge-small-zh-v1.5`, 512 维) | 补齐 DeepSeek 无官方 Embeddings API；Query 必加官方检索前缀，运行在 `asyncio.to_thread()` 中，支持 `HF_ENDPOINT` / 本地缓存目录。 |
| **中文混合检索** | `SQLite (aiosqlite + WAL) + FTS5 + jieba + numpy` | `jieba` 解决 FTS5 中文分词盲区并动态加载 Lorebook 词典；单文件零运维（硬约束：`uvicorn --workers 1`）。 |
| **实时通道** | 双独立 SSE：`POST /api/chat/stream` + `GET /api/sessions/{id}/events` | 彻底消除异步后处理挂起对话流导致的队头阻塞。 |
| **调试台前端** | `React + TypeScript + Vite + Tailwind CSS` | 严格放在 **Phase 0A 技术 Spike 验证完成之后**开发，避免过早基础设施化。 |

---

## 5. 演进路线索引

详见 [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md)：
- **Phase 0A**：1~2 天极简 CLI 技术 Spike（先验证语感、采样参数、真实缓存命中率、中文 `bge` 相似度分布）。
- **Phase 0B**：标杆角色资产 + **48~60 条**分维度黄金评测集 + 前后端脚手架。
- **Phase 1**：`fast_path` & `deep_inline` 垂直切片 + 两阶段流式门禁 + 双独立 SSE + 调试台 v1。
- **Phase 2**：`jieba` FTS5 + `bge` RRF 混合 RAG + 三层记忆治理（绝对日期、防注入、去重）。
- **Phase 3**：`deep_tool` 原生 Function Calling + 非对称状态门禁 + 快照 Replay & 热更新。
- **Phase 4**：异构裁判（`deepseek-reasoner` + Rubric）+ 人工盲测回归精调与 honest KPI 验收。
- **Phase 5**：引擎零硬编码审计 + 第二对比角色验证 + Phase 6 多模态接口规范。
