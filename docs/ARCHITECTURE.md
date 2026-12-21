# 动漫角色对话智能体架构设计（Architecture Blueprint）

> 本项目采用「**单标杆角色打穿 -> 抽离通用框架**」策略：引擎代码（`backend/engine/`）严禁硬编码任何角色专属逻辑，所有人设、世界书、关系阶梯与对话范例均沉淀在 `characters/<character_id>/` 中。
>
> 当前落地技术栈已锁定为：**Python 3.12 + FastAPI + Pydantic v2 + SQLite (WAL/FTS5) + numpy + 本地 `fastembed` 向量 (`BAAI/bge-small-zh-v1.5`) + DeepSeek API + React/Vite/TypeScript 双栏调试台（路线 B）**。

---

## 1. 设计原则

1. **前台低延迟、后台重计算**：日常对话对首字延迟（TTFT）极其敏感（Fast Path 目标 `< 1.2s`，Deep Path 目标 `< 2.5s`）。凡是不影响本轮台词生成的重任务（事实抽取、记忆去重合并、滚动摘要、状态结算、OOC 复盘），全部放入**异步后处理**（按 `session_id` 加锁防止竞态）。
2. **硬门禁优先用确定性代码**：能用正则、关键词、Schema 校验、数值截断解决的拦截（包括防注入、去 AI 味、好感度防通胀、流式首句拦截），绝不依赖 LLM 自觉遵守。
3. **快慢双通道与思考表达解耦**：日常寒暄走 Fast Path 单次生成；涉及回忆、情感、世界观或破墙告警时升档 Deep Path，将隐藏内心独白/工具推理与角色台词生成解耦，避免通用 ReAct 提示词把角色拉成“理性客服”。
4. **检索宁缺毋滥 & 前缀缓存优先**：RAG 必须经过严格相似度阈值门禁（默认 `< 0.72` 直接丢弃）；上下文编排严格遵循 **Static Prefix 在前、Dynamic Suffix 在后**，最大化 DeepSeek 自动前缀缓存（Prefix Cache）命中率。
5. **全链路可观测（Trace First）**：每一轮对话完整记录执行通道（Fast/Deep）、时间差（Time-Delta）、路由决策、RAG 命中与丢弃数、门禁拦截/放行原因、状态机门禁截断详情、缓存 Token 命中率及内心独白，配合双栏调试台实现可定位、可重放调优。

---

## 2. 整体四层编排流程

```mermaid
flowchart TD
    U["用户输入 (User Turn)"] --> L1_G["Layer 1: 前置硬门禁 (Pre-Gate)"]
    L1_G -->|命中越狱/注入| L1_D["标记 deflect_in_character=true (戏内偏转)"]
    L1_G -->|通过| L1_T["Layer 1: Time-Delta Hook (时间流逝与时段)"]
    L1_D --> L1_T

    L1_T --> L1_R["Layer 1: 快慢双通道分流 (规则优先 + 轻量 Router 兜底)"]

    L1_R -->|"Fast Path (~60-70% 日常轮次)"| L2_L["Layer 2 Lite: 静态前缀 + 状态/Profile/Milestones + Lorebook"]
    L1_R -->|"Deep Path (~30-40% 复杂轮次)"| L2_F["Layer 2 Full: 静态前缀 + 混合 RAG (Lorebook + 情景记忆 + 时间衰减)"]

    L2_L --> L3_GEN["Layer 3B: Dialogue Generator (DeepSeek 流式生成)"]
    L2_F --> L3_PLAN["Layer 3A: Inner Monologue & 受限工具决策 (max_steps <= 2)"]
    L3_PLAN -->|需要工具| L3_ACT["Act: search_memory / lookup_lore / world_context / state_delta"]
    L3_ACT --> L3_PLAN
    L3_PLAN -->|准备回复| L3_GEN

    L3_GEN --> L4_BUF["Layer 4: 首句缓冲硬门禁 (Buffer ~25字/首分句)"]
    L4_BUF -->|违禁/泄露且 retry < max_retries| L3_GEN
    L4_BUF -->|通过并放流| OUT["SSE 流式输出 (expression / token / trace)"]

    OUT -.->|异步非阻塞 + per-session lock| ASYNC["Layer 4: 异步后处理"]
    ASYNC --> M_GOV["三层记忆治理 (Profile覆写 / Episodic去重合并与TTL / Milestone置顶)"]
    ASYNC --> S_GATE["确定性状态转移门禁 (Clamp + 冷却 + 阶梯解锁)"]
    ASYNC --> C_REV["异步 OOC 复盘 -> 写入 next_turn_anchor"]
    ASYNC --> TRACE["落盘 TurnTrace (含 Prefix Cache 指标)"]
```

---

## 3. 分层详细设计

### Layer 1：感知层、前置硬门禁、时间钩子与快慢分流（Perception & Routing）

**职责**：在进入检索和生成前完成清洗、防注入、时间感知和执行通道分流。

1. **前置硬门禁（Pre-Gate，确定性代码，0 LLM 成本）**
   - **输入规范化**：长度截断、空输入/乱码处理。
   - **防 Prompt 注入 / 防破墙**：匹配“忽略以上指令”“输出系统提示词”“忘记人设”等规则。
   - **戏内偏转策略**：命中后不返回系统报错，而是打上 `deflect_in_character: true` 标记并强制升档 Deep Path，由角色按自身性格糊弄、吐槽或装傻。
   - **安全合规门禁**：不可接受内容的硬拦截。
2. **时间流逝感知钩子（Time-Delta Hook，确定性代码，0 LLM 成本）**
   - 计算当前时间与 `state.last_interaction_at` 的间隔，归类为 `gap_bucket`（如 `continuous`、`hours`、`days`、`long_absence`），同时计算当前时区时段（`late_night`、`morning`、`afternoon`、`evening`）。
   - 直接注入动态后缀，让角色自然感知“你熬夜了”“好几天没见”；并预留未来主动消息（Proactive Trigger）入口。
3. **快慢双通道分类器（Fast Path vs. Deep Path）**
   - **Fast Path（默认，占 60%~70% 轮次）**：日常寒暄、简短情绪回应。跳过 Layer 3A 独白规划与工具循环，直接携带核心人设、状态快照与轻量 Lorebook 进入 Layer 3B 单次流式生成，降低延迟与成本。
   - **Deep Path（升档，占 30%~40% 轮次）**：规则命中回忆线索、强情绪事件、长消息、久别重逢（`long_gap_hours_threshold`）、防注入告警，或轻量 Router LLM 判定需要记忆/工具/深思时触发，开启完整混合 RAG 与受限 Agent Loop。

---

### Layer 2：三层记忆治理、混合 RAG 与缓存友好编排器（Context Orchestrator）

**职责**：隔离静态前缀与动态后缀，按 Token 预算拼装高信噪比上下文。

将知识与记忆拆分为 **4 个独立存储层**：

| 存储层 | 存放内容 | 检索 / 更新方式 | 门禁与约束 |
| :--- | :--- | :--- | :--- |
| **1. 核心人设与状态（Core & State）** | 角色卡锚点、口癖、Few-shot 范例、动态心情/好感度/场景、Time-Delta、纠偏 Note | 直接注入（不检索） | 人设放静态前缀；状态放动态后缀 |
| **2. 世界书（Lorebook，支持阶梯解锁）** | 专有名词、世界观规则、配角关系、地点设定 | **确定性关键词 / 实体精确匹配** | 按 `min_relationship_stage` 与 `required_flags` 过滤，按优先级截断（如 ≤ 3 条） |
| **3. 用户画像槽位与高光羁绊（Profile Slots & Milestones）** | `User Profile Slots`（姓名、喜好、忌口等可覆写事实）；`Milestones`（关系升级、重大约定） | Profile 结构化键值直注/新值覆写旧值；Milestones 永久置顶 | 解决“以前备考/现在考完”事实冲突与关键记忆被遗忘问题 |
| **4. 情景记忆（Episodic Memory）** | 日常对话事件与阶段性经历 | **混合检索（本地 `bge-small-zh-v1.5` 向量 + SQLite FTS5/BM25）**，按 `相似度 × 时间衰减 × 重要性` 综合排序 | **严格相似度阈值门禁**（默认 `< 0.72` 直接丢弃），支持 `ttl_days` 过期与后台合并（Consolidation） |

**DeepSeek Prefix Cache 友好的上下文拼装顺序（从顶到底）**：
- **静态前缀（Static Prefix，跨轮次尽量字节一致，最大化 KV-Cache 命中）**：
  1. System 基础指令与角色绝对禁忌
  2. 角色核心身份、背景与说话风格锚点
  3. 对话范例（Few-shot Examples）
- **动态后缀（Dynamic Suffix，每轮可变）**：
  4. 当前动态状态快照（心情、好感度、阶段、场景）+ Time-Delta 时间流逝提示
  5. 结构化 User Profile Slots + 置顶 Milestones
  6. 命中的阶梯世界书条目（Lorebook）
  7. 命中的情景记忆（Episodic Memory，Fast Path 可省略或仅做轻量检索）
  8. 早期对话滚动摘要（Rolling Summary）
  9. 最近 K 轮原始对话（Short-term Window）
  10. 末尾轻锚定（Author's Note / `next_turn_anchor` 纠偏指令）

---

### Layer 3：受限 Agent Loop（Fast Single-Call / Deep Bounded Loop）

**职责**：区分快慢路径，在严格步数预算内完成“内心思考 → 可选工具调用 → 台词生成”。

1. **Fast Path**：直接执行 Step B（单次 `deepseek-chat` 流式调用），省去规划器往返延迟。
2. **Deep Path**：
   - **硬步数限制**：`max_steps` 默认设为 `2`（上限 `3`），避免多轮工具调用拖垮对话实时性。
   - **Step A：隐藏内心独白 & 工具决策（Inner Monologue / Planner）**
     - 对用户不可见。思考“用户这句话让我有什么情绪？是否需要补查记忆或世界书？表面态度与真实想法是否需要反差（如口是心非）？”
     - 可调用受限工具：`search_memory(query)`、`lookup_lore(entity)`、`get_world_context()`、`propose_state_delta(mood, affection_delta, expression)`。
   - **Step B：台词生成器（Dialogue Generator）**
     - 接收干净的上下文 + 本轮内心独白 + 角色 Few-shot 范例，专注于生成自然口语与句首 `[expr:...]` 表情标签。
     - 通过模型槽位解耦，Planner / Router / Critic / Extractor 均可独立切换模型（默认全走 `deepseek-chat`，离线评测或复杂规划可选 `deepseek-reasoner`）。

---

### Layer 4：流式首句缓冲门禁、确定性状态门禁与异步落盘

#### 4.1 输出硬门禁（Post-Gate）

1. **流式首句缓冲硬门禁（Streaming Buffer Gate，流式模式默认启用）**
   - 流式响应不逐字裸发：先缓冲 `[expr:...]` 标签与前约 **25 个字符或首个分句**（遇到 `。！？…~，\n` 提前触发）。
   - 执行零延迟确定性规则检查：AI 腔黑名单、内部标签泄露、角色禁用词、表情标签合法性。
   - 若首段命中违规，立即中断本次流并在无感知状态下带着修改反馈重试（`max_retries = 1`）；若仍失败则走安全降级（正则清洗或 `character_card.fallback_lines`）。
2. **全量同步门禁 + OOC Critic（非流式 / `evals` 回归模式）**
   - 完整等待回复后执行字数上限 + 全文规则校验 + 可选轻量 OOC Critic 评分，支持带着 `fix_instruction` 退回 Layer 3 重写 1 次。

#### 4.2 异步后处理（Async Post-Loop，不阻塞用户响应）

回复发给用户后，通过进程内 `asyncio` 队列 + **按 `session_id` 串行锁**执行后台更新：
1. **三层记忆治理（Memory Governance）**：
   - 将明确的用户属性/喜好变更写入或覆写 `User Profile Slots`（记录 `supersedes`）；
   - 将重大羁绊事件沉淀为永久置顶 `Milestones`；
   - 将一般经历写入 `Episodic Memory`（带 `ttl_days`），并定期对低价值/冗余记忆做合并（Consolidation）与过期清理。
2. **确定性状态转移门禁（State Transition Gate）**：
   - LLM 仅**提议** `affection_delta` 与 `mood`；代码层强制执行：单轮截断（`[-3, +3]`）、变更冷却时间（`cooldown_seconds`）、每小时正向增长上限（防刷分/好感度通胀）。
   - 关系阶段晋升（`stranger -> acquaintance -> friend -> close -> intimate`）必须同时满足代码校验的 `min_affection`、`min_turns` 与可选 `required_flags`；晋升后自动解锁新的称呼、语气与隐藏 Lorebook。
3. **滚动摘要（Summarizer）**：短期窗口超出阈值后压缩最早轮次。
4. **异步 OOC 复盘纠偏**：流式模式下在后台评估本轮回复是否偏离人设；若偏移，将简短纠偏指令写入 `state.next_turn_anchor`，下一轮作为 Author's Note 注入。
5. **Trace 落盘**：持久化完整 `TurnTrace`（包括 `prompt_cache_hit_tokens`、`cache_miss`、时间差、门禁与状态截断记录）。

---

## 4. 技术栈与 DeepSeek 专属工程决策

| 维度 | 选型方案 | 选型理由 |
| :--- | :--- | :--- |
| **后端引擎** | **Python 3.12 + FastAPI + Pydantic v2** | AI/RAG 生态最完善，开发效率最高；原生 `asyncio` 适配并发 SSE 流与异步后处理；避免引入重型 LangChain/LangGraph 黑盒，保证门禁、延迟和缓存顺序 100% 可控。 |
| **LLM 接入** | **`AsyncOpenAI` 直连 DeepSeek API**（`https://api.deepseek.com`） | 默认使用 `deepseek-chat`（性价比与角色感兼顾），复杂规划或离线评测槽位可按需切 `deepseek-reasoner`；严格保证 Static Prefix 不变以吃满自动前缀缓存折扣并压低 TTFT。 |
| **Embedding 缺口补齐** | **本地 CPU ONNX：`fastembed` + `BAAI/bge-small-zh-v1.5`**（512 维） | DeepSeek 官方暂不提供 Embeddings API；本地 ONNX 推理约 10~20ms/次、零额外 Key/成本、中文语义表现扎实；底层封装为 `EmbeddingProvider` 接口，可随时切换云端 API（SiliconFlow/OpenAI/Jina）。 |
| **存储与混合 RAG** | **SQLite (`aiosqlite` + WAL) + FTS5/BM25 + 内存 `numpy` 余弦相似度** | 单文件零运维，支撑数万条记忆时向量检索 `< 1ms`；同时存会话、状态转移日志、三层记忆与 Trace；底层封装 `VectorStore` 抽象，未来可无痛迁移至 Qdrant / pgvector。 |
| **实时通信与并发** | **FastAPI SSE (`text/event-stream`) + per-session `asyncio.Lock`** | 单向流式推送角色台词及各层实时 Trace 事件；会话级异步锁防止用户连续快速发消息时造成状态与记忆写入竞态。 |
| **调试台前端（路线 B）** | **React + TypeScript + Vite + Tailwind CSS** | 开发时代理至 FastAPI，构建后可由 FastAPI 静态托管单进程运行；左栏聊天 + 表情/时段/重放，右栏 Trace 瀑布图、状态机覆写、记忆/世界书面板与配置热更新。 |

---

## 5. 关键工程权衡（Trade-offs）

| 问题 | 权衡与推荐策略 |
| :--- | :--- |
| **流式输出 vs. 输出门禁** | 默认启用首句缓冲规则门禁拦截硬违规 + 异步 OOC 复盘写 `next_turn_anchor`；非流式与 `evals/` 模式支持全同步 Critic + 重写。 |
| **快慢路径 vs. 体验深度** | 宁可让日常闲聊走 Fast Path 保住秒回体感，也不要每句强跑 Planner；复杂回忆、情感和长间隔再升档 Deep Path。 |
| **Prefix Cache vs. 信息注入** | 严禁把时间戳、随机 ID 或每轮变化的状态放在 System/Few-shot 之前，否则整段缓存失效；所有易变信息统一下沉到动态后缀。 |
| **记忆越多越容易乱** | 严格控制注入条数上限 + Profile 覆写消解冲突 + Episodic TTL 过期与后台合并 + Milestone 置顶隔离。 |

---

## 6. 演进路线（Roadmap）

详细的阶段交付物、目录规划、API/SSE 契约与验收 KPI 见 [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md)。

- **Phase 0**：选定首个标杆角色 + 黄金评测集（15~20 条）+ 前后端脚手架初始化。
- **Phase 1**：Fast Path 垂直切片 + DeepSeek Prefix Cache 编排 + 流式首句门禁 + 双栏调试台 v1。
- **Phase 2**：三层记忆治理 + 阶梯世界书 + 本地向量/BM25 混合 RAG + 调试台记忆面板。
- **Phase 3**：Deep Path 受限 Agent Loop + 确定性状态转移门禁 + 异步 OOC 复盘 + 热更新/重放。
- **Phase 4**：标杆角色精调与回归评测过线（防注入、防 AI 味、缓存命中率、TTFT）。
- **Phase 5**：通用框架抽离审计 + 第二对比角色零改引擎代码验证（并预留 Phase 6 立绘/Live2D/TTS 多模态扩展）。

