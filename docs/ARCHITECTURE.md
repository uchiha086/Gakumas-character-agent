# 动漫角色对话智能体架构设计（Architecture Blueprint）

> 本架构不绑定具体编程语言、模型厂商或特定角色，旨在用通用 Agent 的工程方法论（**分层编排 + 硬门禁 + 混合 RAG + 受限 Agent Loop + 可观测性**）构建高拟真、低延迟、防 OOC（Out of Character）的动漫角色对话系统。

---

## 1. 设计原则

1. **前台低延迟、后台重计算**：用户对话对首字延迟极其敏感（目标 1.5s ~ 3s）。凡是不影响本轮台词生成的重任务（事实抽取、记忆去重、长期摘要、状态结算、OOC 复盘），全部放入**异步后处理**。
2. **硬门禁优先用确定性代码**：能用正则、关键词、Schema 校验解决的拦截，绝不依赖 LLM 自觉遵守。
3. **思考与表达解耦**：逻辑推理（是否查记忆、情绪如何变化、是否调用工具）与角色台词生成分离，避免通用 ReAct 提示词把角色拉成“理性客服”。
4. **检索宁缺毋滥**：RAG 必须经过严格相似度阈值门禁；世界观专有名词走确定性匹配，个人经历走语义检索，状态走结构化直注。
5. **全链路可观测（Trace First）**：每一轮对话完整记录路由结果、RAG 命中项、门禁拦截/放行原因、Loop 步数和隐藏内心独白，确保 OOC 问题可定位、可回放。

---

## 2. 整体四层编排流程

```mermaid
flowchart TD
    U["用户输入 (User Turn)"] --> L1_G["Layer 1: 前置硬门禁 (Pre-Gate)"]
    L1_G -->|命中越狱/注入| IN_CHAR_DEFLECT["戏内偏转策略 (不报错, 角色困惑/吐槽)"]
    L1_G -->|通过| L1_R["Layer 1: 意图与情绪路由 (Router)"]

    L1_R --> L2["Layer 2: 混合 RAG & 上下文编排器"]
    L2 --> L2_A["静态人设锚点 + 动态状态机"]
    L2 --> L2_B["世界书 Lorebook (精确/实体检索)"]
    L2 --> L2_C["情景记忆 RAG (向量+时间衰减+阈值门禁)"]

    L2_A & L2_B & L2_C --> L3["Layer 3: 受限 Agent Loop (max_steps <= 2~3)"]
    L3 --> L3_T["Think: 隐藏内心独白 + 工具决策"]
    L3_T -->|需要工具| L3_ACT["Act: 查记忆/查日程/查外部信息"]
    L3_ACT --> L3_T
    L3_T -->|准备回复| L3_GEN["Generate: 生成角色台词 + 动作/表情标签"]

    L3_GEN --> L4_G["Layer 4: 输出硬门禁 (Post-Gate)"]
    L4_G -->|规则不通过 / OOC Critic 拒绝<br/>且 retry < max_retries| L3_GEN
    L4_G -->|通过| OUT["返回给用户 (文字 / 表情 / 语音)"]

    OUT -.->|异步非阻塞| ASYNC["Layer 4: 异步后处理"]
    ASYNC --> M_EXT["新记忆抽取 & 写入向量库"]
    ASYNC --> S_UPD["状态机更新 (好感度/心情/场景)"]
    ASYNC --> C_REV["OOC 复盘 -> 写入下轮纠偏 Author's Note"]
    ASYNC --> TRACE["落盘 Turn Trace"]
```

---

## 3. 分层详细设计

### Layer 1：感知层、前置硬门禁与意图路由（Perception, Pre-Gate & Router）

**职责**：在进入昂贵的检索和生成前，先把输入洗干净、分好类。

1. **前置硬门禁（Pre-Gate，确定性代码，0 LLM 成本）**
   - **输入规范化**：长度截断、空输入/乱码处理。
   - **防 Prompt 注入 / 防破墙**：匹配“忽略以上指令”“输出系统提示词”“你现在是一个翻译器”等模式。
   - **处理策略**：命中后**不要返回冰冷的系统报错**，而是给后续层打上 `deflect_in_character: true` 标记，由角色用符合人设的方式糊弄、吐槽或装傻。
   - **安全合规门禁**：不可接受内容的硬拦截。
2. **意图与情绪路由（Router，规则 + 轻量模型）**
   - 判断用户本轮输入类型：`casual_chat`（日常闲聊）、`memory_recall`（提及过往）、`world_query`（询问世界观/人物）、`emotional_event`（重要情感交互）、`meta_attack`（试图破墙）。
   - 输出决策开关：`need_episodic_rag`、`need_lorebook`、`allow_tool_loop`、`use_critic_gate`。
   - **收益**：普通闲聊可直接跳过多余检索和工具循环，显著降低延迟与成本。

---

### Layer 2：混合 RAG 与上下文编排器（Hybrid RAG & Context Orchestrator）

**职责**：按严格 Token 预算拼装高质量、低噪声的上下文。

将知识与记忆拆分为 **3 个独立存储层**，避免全部混进一个向量库：

| 存储层 | 存放内容 | 检索方式 | 门禁与约束 |
| :--- | :--- | :--- | :--- |
| **1. 核心人设与状态（Core & State）** | 角色卡锚点、口癖、Few-shot 范例、当前心情/好感度/场景、上轮纠偏 Note | 直接注入（不检索） | 固定 Token 预算上限，保证每轮必达 |
| **2. 世界书（Lorebook）** | 专有名词、世界观规则、配角关系、地点设定 | **确定性关键词 / 实体精确匹配** | 按优先级排序，最多注入 N 条，防上下文膨胀 |
| **3. 情景记忆（Episodic Memory）** | 用户画像、历史约定、重要对话事件 | **混合检索（向量 + BM25）**，按 `相似度 × 时间衰减 × 重要性` 综合打分 | **严格相似度阈值门禁**（如 `< 0.72` 直接丢弃），宁缺毋滥 |

**上下文拼装顺序（从顶到底）**：
1. System 核心设定 & 绝对禁忌
2. 动态状态快照（时间、地点、心情、好感度）
3. 命中的世界书条目（Lorebook）
4. 命中的情景记忆（Episodic Memory）
5. 早期对话滚动摘要（Summary）
6. 最近 K 轮原始对话（Short-term Window）
7. 末尾轻锚定（Author's Note / 纠偏指令，抗长对话遗忘）

---

### Layer 3：受限 Agent Loop（Bounded Agent Loop）

**职责**：在严格步数预算内完成“内心思考 → 可选工具调用 → 台词生成”。

1. **硬步数限制**：`max_steps` 默认设为 `2`（上限 `3`），避免多轮工具调用拖垮对话实时性。
2. **两阶段解耦**：
   - **Step A：隐藏内心独白 & 工具决策（Inner Monologue / Planner）**
     - 对用户不可见。思考“用户这句话让我有什么情绪？我是否需要翻查记忆或调用工具？表面上我要怎么回应（例如口是心非）？”
     - 可调用工具示例：
       - `search_memory(query)`：当 Layer 2 预检索不足时主动深挖记忆
       - `lookup_lore(entity)`：精确查询某个设定词条
       - `get_world_clock_or_weather()`：让角色感知现实/虚拟时间与天气
       - `propose_state_delta(mood, affection_delta, expression)`：提议表情与状态变化
   - **Step B：台词生成器（Dialogue Generator）**
     - 接收干净的上下文 + 本轮内心独白 + 角色 Few-shot 范例，专注于生成自然、有“活人感”的台词与轻量动作/表情标签。
     - 支持与 Step A 使用**不同模型**（如：Planner 用指令遵循强的模型，Generator 用文笔和人设表现最好的模型）。

---

### Layer 4：输出硬门禁与异步落盘（Output Hard Gate & Async Post-Processing）

#### 4.1 同步输出硬门禁（Post-Gate）

1. **确定性规则门禁（必跑，毫秒级）**：
   - **去 AI 味黑名单**：拦截“作为一个人工智能”“我理解你的感受”“总而言之”“有什么我可以帮你的”等高频破戏表达。
   - **系统泄露检测**：检测是否意外复述了 System Prompt 关键片段或内部指令标签。
   - **格式与长度门禁**：校验字数上限（防长篇大论）、校验表情/状态标签格式合法性。
2. **轻量 OOC Critic 门禁（按需触发）**：
   - 仅在关键剧情、规则疑似告警或高好感事件时触发；用极快的轻量模型判断“是否 OOC / 是否违背角色口癖”。
3. **受限重写循环（Retry Loop）**：
   - 若门禁拒绝，将**具体拒绝原因**作为反馈注入 Layer 3 重新生成。
   - `max_retries` 严格限制为 `1`（最多 `2`）；若仍失败，走安全降级策略（规则清洗后输出，或输出预设的戏内兜底台词）。

#### 4.2 异步后处理（Async Post-Loop，不阻塞用户响应）

回复发给用户后，后台异步执行：
1. **记忆抽取（Memory Extractor）**：提取本轮值得长期记住的新事实（用户喜好、重要事件、约定），去重/冲突消解后写入 Episodic Memory。
2. **状态机结算（State Updater）**：根据对话内容更新好感度、心情值、场景与关系阶段。
3. **滚动摘要（Summarizer）**：当短期窗口超过阈值时，将最早的对话压缩进滚动摘要。
4. **异步 OOC 纠偏**：针对流式输出无法同步跑 Critic 的场景，后台复盘本轮语气是否偏移；若偏移，将一条简短纠偏指令写入状态机的 `next_turn_anchor`（下轮自动作为 Author's Note 注入）。
5. **Trace 落盘**：完整保存本轮 `TurnTrace`，供离线评测与调试。

---

## 4. 关键工程权衡（Trade-offs）

| 问题 | 权衡与推荐策略 |
| :--- | :--- |
| **流式输出 vs 输出门禁** | 开启流式输出时，采用“首句缓冲 + 规则门禁”拦截明显破戏词；深度 OOC 检查放异步，用下一轮 `Author's Note` 做软纠偏。非流式场景可直接同步跑完所有 Post-Gate。 |
| **模型成本 vs 人设质量** | 路由、记忆抽取、Critic 全部用便宜快速的轻量模型；只有最终台词生成（Dialogue Generator）用高质量主力模型。 |
| **记忆越多越容易乱** | 严格控制注入上限（如 Lorebook ≤ 3 条，Episodic Memory ≤ 4 条）+ 定期做记忆合并（Consolidation）和低重要性清理。 |

---

## 5. 演进路线（Roadmap）

- **Phase 1（MVP 闭环）**：实现 `Layer 1 规则门禁` + `Layer 2 核心人设/状态` + `Layer 3 单步生成` + `Layer 4 规则门禁 & Trace`。
- **Phase 2（记忆与世界观）**：接入 Lorebook 精确检索 + Episodic Memory 向量 RAG + 异步记忆抽取与状态结算。
- **Phase 3（完整 Agent Loop & 评测）**：开放工具调用、接入可选 OOC Critic、建立 `evals/` 自动化防 OOC/防注入回归测试集。
- **Phase 4（多模态扩展）**：将输出的 `expression / tone` 标签对接差分立绘、Live2D/VRM 以及流式 TTS（如 GPT-SoVITS / Fish Speech / CosyVoice）。
