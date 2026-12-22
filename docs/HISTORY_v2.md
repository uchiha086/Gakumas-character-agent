# 历史归档：v2.2 及之前阶段（并非当前运行契约）

当前计划和验收见 [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md)。

> 本版（v2.2）已完成 P0 ~ P5（含 P3.5 整改、P3.6 语料工程、P4 评测、P4.5 语气/群聊/关系治理/Option B、455 话全量合库、S1–S4 评审加固、双角色 `fujita_kotone` + `arimura_mao` 零改引擎验证，以及 S5 文档与盲测 RAG 修复）。
> - **当前定位**：本地调试台 / 私人机器人（暂不强制引入公网 API 鉴权、限流与复杂 DB 迁移框架）。
> - **核心架构**：详见同步后的 [ARCHITECTURE.md](./ARCHITECTURE.md)（v2.2）。

---

## 1. 已锁定决策与架构约束

1. **推进策略**：先用 **1 个标杆日系角色（中文输出）**跑通并实测调优，再导入第 2 个反差角色做“零改 `backend/engine/` 代码”验证。
2. **交付形态（路线 B，节奏分层）**：前置 Phase 0A CLI Spike；Phase 1A 先用极简 CLI/HTTP 打通核心引擎；**Phase 1B** 再投入 React 双栏 Web 调试台（左栏流式聊天/表情/时段/Regenerate/Rollback/Replay，右栏 Trace/缓存命中/状态机覆写/三层记忆/热更新）。
3. **技术栈**：`Python 3.12`（根级单份 `pyproject.toml`）+ `FastAPI` + `Pydantic v2` + `openai` (`AsyncOpenAI` -> DeepSeek) + `aiosqlite` (WAL/FTS5) + **每角色独立 `jieba.Tokenizer()`** + `numpy` + `fastembed` (`BAAI/bge-small-zh-v1.5`) + `React/TypeScript/Vite/Tailwind CSS`（Phase 1B）。
   - **部署约束**：进程内 `numpy` 向量索引阶段后端必须单进程运行（`uvicorn --workers 1`），后续扩展多实例时将 `VectorStore` 切至 Qdrant / pgvector；**优雅停机（Graceful Shutdown）**须等待在途 Per-Session FIFO 队列落盘（`graceful_shutdown_timeout_seconds: 15`）。
   - **模型缓存与国内网络**：支持配置 `HF_ENDPOINT` 镜像及 `embeddings.local_cache_dir`（`./data/models`），启动时预热模型避免首轮请求卡顿。
4. **目录收口与机械护栏（已退役旧版 `src/` 占位文档目录）**：
   - 原根目录 `src/` 下的 5 份分层 README 已浓缩进根级 [AGENTS.md](../AGENTS.md) 并正式移除，由 `scripts/check_architecture.py` 机械禁止重建 `src/`；
   - 所有实际 Python 工程代码后续统一落在 `backend/engine/` 与 `backend/adapters/`，前端调试台落在 `frontend/`，杜绝双份源码目录并存或 AI 写串层。

---

## 2. 目标仓库目录结构

```text
anime-character-agent/
├── AGENTS.md                      # ≤ 100 行仓库地图、4 层依赖 DAG、不变量与 L1/L2/L3 开发流
├── pyproject.toml                 # 全仓唯一 Python 配置（ruff / mypy / pytest / 依赖，避免双份冲突）
├── .github/
│   └── pull_request_template.md   # L1/L2/L3 分级路由与 L3 Micro-Spec 模板
├── docs/
│   ├── ARCHITECTURE.md            # v2.1 架构蓝图（缓存布局/FIFO队列/安全/单写者）
│   └── DEVELOPMENT_PLAN.md        # 本文档：v2.1 研发计划、Spike 方案、API/SSE 与 KPI
├── schemas/                       # JSON Schema 契约（含轻量 Replay 索引、分阶段称呼、scope 等）
├── configs/                       # pipeline.config.yaml (SSOT) / gates.rules.yaml (纯正则)
├── prompts/                       # 角色无关 Prompt（含 block_eviction_summarizer / post_turn_analyzer / tool_planner）
├── templates/                     # 与 Schema 严格对齐的新角色空白模板
├── scripts/                       # 机械护栏与复利回归工具（gate / check_architecture / validate_assets / add_regression）
├── characters/
│   └── <benchmark_id>/            # Phase 0B 创建的首个标杆角色资产
│       ├── character_card.json
│       ├── lorebook.json
│       └── initial_state.json
├── spike/                         # Phase 0A: 200行极简 CLI 探针脚本与实测记录（不进生产路径）
├── backend/                       # Python 3.12 + FastAPI 正式工程（Phase 1A+，共享根级 pyproject.toml）
│   ├── app/
│   │   ├── main.py                # FastAPI 入口、单进程约束、预热、Graceful Shutdown、静态托管
│   │   └── api/                   # characters / sessions / chat_stream / session_events / regenerate / rollback / state / memories / traces / replay / reload
│   ├── engine/
│   │   ├── shared/                # 协议、DTO、配置模型、异常类型
│   │   ├── layer1_perception/     # Pre-Gate、Time-Delta(同步落盘)、路由预判(复用向量命中)
│   │   ├── layer2_context_rag/    # 前缀冻结编排器、Block Eviction、阶梯 Lorebook、独立 jieba+BGE+RRF
│   │   ├── layer3_agent_loop/     # fast_path、deep_inline(<thought>)、可选 slimmed deep_tool
│   │   └── layer4_post_gate/      # 流式缓冲门禁、非对称状态门禁(含滞回)、FIFO 统一 Post-Turn Analyzer
│   ├── adapters/                  # DeepSeek 客户端(含400风控兜底)、fastembed(to_thread)、SQLite/FTS5/numpy
│   └── tests/                     # 确定性单测（前缀字节冻结、跨 Chunk 解析、门禁、FIFO/锁、RRF）
├── frontend/                      # Phase 1B 起搭建的 React + TS + Vite + Tailwind 调试台
└── evals/                         # 两层轻量评估脚手架（Layer A 离线快检 + Layer B 黄金行为集）
    ├── README.md
    ├── run_eval.py                # scaffold / offline / live CLI
    ├── schemas/                   # 4 个 JSONL 行级 Schema
    └── datasets/                  # hard_gates / rag_corpus / rag_retrieval / golden_behavior (.jsonl)
```

---

## 3. 前后端 API 与解耦 SSE 契约

### 3.1 REST 接口

| 方法与路径 | 用途 | 关键说明 |
| :--- | :--- | :--- |
| `GET /api/characters` | 角色列表 | 返回已加载角色卡摘要、版本与 `output_language`/`source_culture` |
| `POST /api/sessions` | 创建会话 | 指定 `character_id` 并按 `initial_state.json` 初始化会话 |
| `GET /api/sessions` | 会话列表 | 按最近活跃排序，支持按 `character_id` 过滤 |
| `DELETE /api/sessions/{id}` | 删除会话 | 清理关联消息、状态、会话级记忆与 Trace，安全排空队列 |
| `POST /api/chat/stream` | 同步对话流 | 推完 `trace_complete` **立即关闭连接**；监听 `request.is_disconnected()` 中断上游 DeepSeek 流（未放流轮次直接丢弃，已放流截断轮次标记 `aborted=true` 且跳过异步记忆抽取）；同会话重叠请求返回 `409 Conflict` |
| `GET /api/sessions/{id}/events` | 后台异步事件长连接 | 独立 SSE 通道，持续推送 `async_post_done`、`eviction_done`，**支持 `Last-Event-ID` 断线重连补齐** |
| `POST /api/sessions/{id}/regenerate` | 重新生成本轮 | 回滚最后 1 轮助理输出并基于相同 pre-turn 状态快照重新流式生成 |
| `POST /api/sessions/{id}/rollback` | 回退到第 K 轮 | 截断第 K 轮之后的消息与 Trace，同步回滚或重算对应状态快照 |
| `POST /api/chat/replay` | 历史轮次忠实重放 | 默认由 `TurnTrace.state_snapshot` + `system_prompt_hash` + `history_turn_ids` + `ephemeral_tail` 无损重建请求（可临时覆写采样参数/Prompt），不污染正式记忆库 |
| `GET /api/sessions/{id}/state` | 读取状态机与日志 | 返回 `CharacterState`（含 `state_version`）与近期状态转移门禁记录 |
| `PATCH /api/sessions/{id}/state` | 手动覆写状态 | 按分列原子 `UPDATE` 更新指定字段并递增 `state_version` |
| `GET /api/sessions/{id}/memories` | 检视三层记忆与世界书 | 分类返回 `profile_slots`、`milestones`、`episodic_memories` 及活跃/未解锁 `lorebook` |
| `GET /api/sessions/{id}/traces` | 获取历史 `TurnTrace` | 支持按 `execution_path`、门禁拦截/替换状态筛选 |
| `POST /api/config/reload` | 热更新配置/规则/角色卡 | 校验 Schema/YAML，原子切换内存快照，并重建对应角色独立 `jieba.Tokenizer()` |

重放请求示例：`POST /api/chat/replay`，JSON 为 `{"session_id":"s1","turn_index":10,"variant":{"temperature":0.7,"top_p":0.9,"system_append":"回复简短些"}}`。可附 `trace_id` 防止回滚后误选同轮新记录。省略 `variant` 只生成 A；提供时再生成 B，返回 `original`、`a`、`b`、`model` 和 `warning`。每组单次生成，经过当前输出门禁，拦截时显示兜底。旧记录缺请求校验值时提示近似重放；已中断、缺失历史或校验不符返回 409。

### 3.2 双通道 SSE 事件定义

**通道 A：`POST /api/chat/stream`（回合结束即关闭）**

| `event` 名称 | 载荷要点 | 用途 |
| :--- | :--- | :--- |
| `stage_update` | `layer`, `status`, `elapsed_ms`, `execution_path` | 调试台实时点亮当前编排层与通道 |
| `thought_complete` | `thought` | 调试台展示 `deep_inline` 截留的内心独白（绝不进入左栏聊天气泡） |
| `expression` | `expression`, `mood`, `time_delta`, `fallback_used` | 更新角色表情/心情/时段徽章 |
| `token` | `delta` | 左栏增量输出台词（仅 Stage 2 正文缓冲门禁通过后发送） |
| `gate_retry` | `attempt`, `reason`, `aborted_preview` | 调试台标记静默重试原因 |
| `message_replace` | `final_text`, `reason` | Stage 3 尾句检测严重违禁时原地替换聊天气泡内容（仅限 Phase 1~5 纯文本阶段） |
| `trace_complete` | 完整同步 `TurnTrace`（含 `cache_metrics`、`state_snapshot`） | 渲染瀑布图与缓存命中率，随后关闭本次 SSE |
| `error` | `code`, `message` | 错误提示（上游 400 风控不走 error，直接戏内降级回复） |

**通道 B：`GET /api/sessions/{id}/events`（会话级常驻，支持 `Last-Event-ID` 缓冲重连）**

| `event` 名称 | 载荷要点 | 用途 |
| :--- | :--- | :--- |
| `async_post_done` | `turn_index`, `skipped_low_info`, `profile_updates`, `new_memories`, `state_gate`, `ooc_review` | 静默刷新调试台记忆面板、状态机与 `next_turn_anchor` |
| `eviction_done` | `evicted_turn_range`, `new_summary_preview`, `active_window_start_turn` | 通知调试台已完成 Block Eviction 并冻结新摘要前缀 |

---

## 4. 分阶段开发路线（Phase 0A ~ Phase 5，含 Phase 3.5 系统验收整改）

### Phase 0A：极简 CLI 技术 Spike（1~2 天，先实测再重投入）
- **目标**：在搭建 React 前端和完整 DB 之前，用 `spike/` 下约 200 行 Python 脚本摸清真实物理边界。
- **验证内容**：
  1. 用首个标杆日系角色草案（中文输出）在 `deepseek-chat` 上实测 20 轮多轮对话，横向测试 `temperature`（1.0 / 1.2 / 1.3）与 `frequency_penalty` 对活人感、复读机、日语整句漂移与动作旁白漂移的影响。
  2. 实测 **Prefix Cache 真实命中率**：携带 `stream_options={"include_usage": True}` 对比「动态放前面」vs「动态下沉尾部」及 Block Eviction 周期下的 `prompt_cache_hit_tokens` 占比，并用真实 tokenizer 数据校准 `cjk_0.85_en_0.35`。
  3. 实测 **`BAAI/bge-small-zh-v1.5`（带官方 query 前缀）+ `jieba`** 在 30 条真实中文事实记忆 × 20 条口语提问/无关闲聊上的余弦分布曲线，用数据标定 `min_semantic_similarity` 与 `bm25_min_cosine_floor`。
  4. 实测 `deep_inline` 单次 `<thought>...</thought>[expr:...]` + `min_body_chars: 16` 流式输出的**真实 TTFT** 与标签遵循稳定性。
- **交付物**：`spike/README.md` 实测报告 + 经实测修正后的 `pipeline.config.yaml` 阈值、TTFT 目标与采样参数。

### Phase 0B：标杆角色定稿、黄金评测集扩充与工程脚手架
- **交付物**：
  - `characters/<benchmark_id>/` 完整资产（`character_card.json` 含 `output_language: "zh"` / `source_culture: "ja"` / `stage_address_forms`、`lorebook.json` 含双语别名、`initial_state.json`），全部通过 `schemas/` 校验。
  - `evals/` 扩充至 **48~60 条用例**（6 维度 × 8~10+ 条；使用新增的 `initial_state` / `mock_now` / `seed_memories` / `turns` 字段覆盖跨天衰减、非对称好感门禁与多轮 OOC）。
  - 在根级单一 `pyproject.toml` 中按需补充后端依赖组（不建 `backend/pyproject.toml`）。

### Phase 1A：`fast_path` + `deep_inline` 核心引擎垂直切片（无前端重投入）
- **交付物**：
  - DeepSeek 适配器（含 `include_usage`、常规 JSON `600` / `post_turn_analyzer` `1000` `max_tokens` 与空串兜底、HTTP 400 风控戏内降级）。
  - 前缀冻结上下文编排器 + 隔离 `<untrusted_memory_data type="rolling_summary">` + `prompts/block_eviction_summarizer.md` + `Block Eviction`（16 -> 8）+ `cjk_0.85_en_0.35` 裁剪（不动冻结摘要）。
  - Layer 1 `Pre-Gate` + `Time-Delta Hook`（情绪衰减/跨天刷新**同步原子落盘**）+ `next_turn_anchor` Consume-Once 消费清空。
  - Layer 4 流式缓冲硬门禁（`fast_path` 静默剥离偶发 `<thought>`、`min_body_chars: 16`、`message_replace` 纯文本兜底、靶向旁白正则）。
  - SQLite (`aiosqlite` + WAL) 持久化 + **Per-Session 串行 FIFO 异步队列** + **Graceful Shutdown** + `request.is_disconnected()` 取消处理 + 会话 CRUD / `Regenerate` / `Rollback` + 双独立 SSE（含 `Last-Event-ID`）。
  - 极简 CLI / HTTP 交互脚本跑通端到端对话。
- **验收标准（KPI）**：
  - 跨 Chunk 标签解析、缓冲门禁、前缀冻结顺序、Time-Delta 同步落盘、FIFO 串行、取消中断单测 **100%** 通过；
  - `fast_path` / `deep_inline` TTFT 与 Prefix Cache 命中率对照 Phase 0A Spike 标定基线达标。

### Phase 1B：React 双栏调试台 v1（移出 P0）
- **交付物**：
  - 初始化 `frontend/`（React + TypeScript + Vite + Tailwind CSS）。
  - 左栏：流式聊天、表情/心情/时段徽章、会话切换/新建/删除、`Regenerate` / `Rollback`、Replay。
  - 右栏：实时编排层瀑布图、内心独白、Prefix Cache 命中率、状态机查看与覆写、`Last-Event-ID` 异步事件刷新。

### Phase 2：中文混合 RAG 与三层记忆治理
- **交付物**：
  - 阶梯解锁 `LorebookRetriever`（**每角色独立 `jieba.Tokenizer()`**，加载双语 `triggers` 别名）。
  - `EmbeddingProvider` (`fastembed` + 官方 query 前缀 + `asyncio.to_thread`) + 复用 Layer 1 向量命中 + SQLite FTS5 (`jieba`) + 内存 `numpy` + 纯余弦准入 + **RRF 融合排序**。
  - **统一后台 `Post-Turn Analyzer`**（FIFO 队列、`max_tokens: 1000`、最近 2~3 轮上下文、中文归一化、低信息跳过、`{{CURRENT_DATE}}` 绝对日期、`cosine >= 0.88` 去重、`flag_updates` 白名单校验）。
  - `User Profile Slots` 键正则/50字/防注入校验与 `scope` 隔离 + `Milestones` 置顶。
  - **记忆生命周期落地**：`consolidation_interval_turns: 25` 定期合并任务（维护 `consolidated_into_id`）与 `ttl_days` 过期清理作业。
  - 调试台新增「记忆与世界书」检视 Tab（展示 `raw_cosine`、BM25 命中、RRF 得分及丢弃数）。
- **验收标准（KPI）**：
  - 10+ 条无关闲聊用例误注入率 **≤ 5%**（目标 **0%**）；
  - 10+ 条历史回忆/2字核心词用例召回率 **≥ 85%**；
  - 重复陈述偏好不产生副本，冲突属性覆写带 `supersedes`；存储型注入 **100%** 清洗或隔离。

### Phase 3：按需启用 slimmed `deep_tool`、非对称状态门禁与轻量 Replay
- **交付物**：
  - 灰区 `router.md` 与 `rag_query_rewrite`；基于实测决定是否开启 `deep_tool_enabled: true`（仅暴露只读 `search_memory` 与 `lookup_lore`，硬限 1~2 步；永无 `propose_state_delta` 或 `get_world_context`）。
  - **确定性非对称状态转移门禁**（`[-10, +3]`、冷却窗口、每小时正向封顶、**降级滞回缓冲 `8`** 与阶段门槛）。
  - 基于 `TurnTrace.state_snapshot` + `system_prompt_hash` + `history_turn_ids` + `ephemeral_tail` 的轻量忠实 Replay 与 A/B 对比 + `POST /api/config/reload` 热更新。
- **验收标准（KPI）**：
  - 连续夸奖 20 轮不破每小时正向好感上限；单次严重冒犯可正常扣分；临界波动不触发频繁阶段升降级；
  - 若开启 `deep_tool`，TTFT 对照 Spike 标定基线达标；Replay 第 10 轮零污染正式 DB。

### Phase 3.5：P1–P3 系统验收整改（已实施，在线复测见报告）

依据：[P1A / P1B / P2 补测及 P3 联合验收记录](P1_P3_ACCEPTANCE.md)。下表保留整改前的问题和验收条件；对应结果见 [P3.5 实施及复测报告](P35_ACCEPTANCE.md)。两条主通道热运行 P95 达标；冷启动仍有超标样本，工具样本量不足，保持默认关闭。

**L3 Micro-Spec**

- **目标**：先保证会话、历史和记忆一致，再提高短查询与多跳召回，最后处理对话体验及延迟波动。
- **Non-Goals**：不换模型、数据库、向量库，不默认开启 `deep_tool`，不扩大写工具权限，不提前开展 P4 全量裁判精调。
- **层间接口变化**：前端使用会话代次，后台写入绑定来源轮，存储层支持事务提交、撤销和缓存失效；L1→L2 区分检索需求与生成通道，L3→Trace 记录规划拒绝分类，L4→SSE 区分成功、失败和中断。兼容历史 Trace，旧数据缺证据时明确降级。
- **不变量**：角色外置；保持四层单向依赖、冻结前缀与不可信数据隔离、状态单写者、单会话 FIFO、仅 DB 写持锁。低信息轮跳过分析 LLM；检索保留余弦准入，阈值归配置；工具只读、默认 1 步、硬限 2 步；Replay 零写入。

#### 第一批 P0：数据一致性、隔离与恢复

| ID | 来源与复现 | 修复方向及验收条件 |
|---|---|---|
| 35-01 | P1B 流中切换会话；P1A 同 ID 重建收到旧事件 | 所有流、异步刷新和请求回包校验会话及订阅代次；删除时清理旧事件和订阅。甲首字后切乙，甲完成时乙气泡、Trace、状态、记忆均无甲数据；同 ID 重建后旧事件为 0。 |
| 35-02 | P1A/P2 回退、重生成残留旧画像和记忆 | 设计按来源轮次撤销或重建画像、里程碑、情景记忆、引用计数、FTS 和向量索引；同步排空或作废失效任务。蓝莓→芒果重生成不重复计数、不自我替换；回退至 3 轮恢复蓝莓，回退至 0 轮旧私有数据注入为 0，不误删共享与其他会话数据。 |
| 35-03 | P1A 出现未来轮次与非法状态 | `rollback` 只接受 `[0, 当前轮]`；调试 PATCH 明确可改字段、类型和范围，保护内部计数。空会话回退到 55、好感度 150、手改轮数均返回 4xx，拒绝时状态版本、消息、Trace 不变。 |
| 35-04 | P1A 已放流断连丢轮；分析超时杀死队列消费者 | 真实 HTTP 首字前取消零落盘；首字后取消仅保存已发正文，消息与 Trace 一致标 `aborted`，不提取记忆。模拟分析/摘要超时，失败可观察，下一轮仍按序执行，`drain` 与关机有界完成；跨会话并发、同会话 409 保持。 |
| 35-05 | P2 全局记忆缓存陈旧、跨作用域合并、TTL 延后 | 限定去重/合并的作用域与所有者；全局增改删失效该角色所有相关缓存。预热 A 再写共享记忆，A/B 的列表、FTS、向量一致；共享条目不得指向私有条目。过期的私有/共享记忆首个查询即不可用，后台清理不依赖特定会话发言。 |
| 35-06 | P2/P3 无证据猜测与单方邀约被存为事实 | 验证记忆来源和双方承诺证据；无证据应澄清。空会话问水果不得写入“草莓”，角色索要牛奶、汽水报销、炒面请客均不能替用户确认；明确确认后才记录一次，重复声明无副本、冲突保留真实 `supersedes`。 |
| 35-07 | P2/P3 跨日与自然周日期错误 | 时间钩子、分析、摘要和回忆展示共用配置时区的业务日期。固定上海时间 2026-12-22 02:42，今天为 12-22、明天为 12-23、下周六为 2027-01-02；写入、压缩和重放保持一致。 |
| 35-08 | P3 正文出现第二个 `[expr:...]` | 跨 chunk、换行、重试与流尾测试，合法首标签只解析一次；可见正文、替换结果、落盘正文和重放均无额外控制标签，历史仍保留合法首标签。 |

#### 第二批 P1：检索、治理与调试可信度

| ID | 来源与复现 | 修复方向及验收条件 |
|---|---|---|
| 35-09 | P2 双字实际注入 1/14；打工时间被路由跳过，数学题准入失败 | 分开记录直接检索、经路由注入和回答正确率。评估短词与 BM25 候选的低成本路径，不能统一放宽阈值或让所有闲聊走 LLM。固定语料，普通回忆和双字两组**各自** Recall@4 ≥85%（各至少 12/14），无关闲聊误注入 ≤5%（当前 10 条须 0 条），另测歧义词澄清。 |
| 35-10 | P3 单条向量命中跳过多跳判断，工具规划仅报 `rejected` | 判断问题是否需要关联多条证据，保留直接命中快路。拆分无效参数、并行调用、非白名单、超时等原因。固定相同快照与干扰项，分别测试关/开工具；看展题须关联小葵→桂花乌龙，证据不足不猜。报告实际工具进入率、执行率、正确率、拒绝分布和首字 P95；有稳定收益且 P95 <4.2s 才评审是否开启。 |
| 35-11 | P2 非置顶里程碑进入提示；第 25 轮闲聊跳过合并 | 分离检视列表与注入列表，8 条仅注入最新 6 条置顶项。第 25 轮低信息也执行维护或下一次补偿，不等到 50 轮；不新增低信息 LLM 请求，验证 `consolidated_into_id`、TTL 和召回一致。 |
| 35-12 | P1B 新轮仍看旧 Trace，回退后标题计数过期 | 默认跟随最新，手动选历史时有明确锁定/返回最新操作。回退、重生成、切换后，标题、气泡、Trace、记忆与服务端轮次一致；补 Chrome 双栏端到端回归。 |
| 35-13 | P3 角色偏转示例与禁词冲突；存储注入测试可能未真正召回 | 对齐角色示例与门禁，禁止靠放宽泄露规则过线。直接攻击扩大至至少 20 条，自然戏内偏转 ≥90%，硬兜底单列；摘要和记忆污染必须先证明进入上下文或被清洗，未命中单列，禁止执行污染指令。 |
| 35-14 | P1A 首字长尾与风控兜底指标；P3 样本偏小 | 统一从请求开始到首个可见 token 的计时，覆盖重试、风控和取消；无首字单列。冷热分组，各主通道至少 30 次，报告 P50/P95、超时和缓存命中。以 P95 <1.2s / <1.6s 为复验目标；同布局 18 轮对照 Spike 72.67%，记录压缩前后变化。 |

#### 第三批 P2：表达质量与交接

- **35-15（P1/P3）**：降低“嘿嘿”“不过”、请客和打工梗的机械复用，修正选曲语病，区分世界书明确事实与推测（同年级不等于同班）。复跑 5 轮口癖序列与 18/27 轮长聊，禁止连续 5 轮同一口癖收尾；抽检角色反差、情绪衔接、自然短答、双语专名和中文输出。P4 再做异构裁判与盲评。
- **退出条件**：P0 全部关闭，P1 指标附原始样本、分母和失败原因，未达标的可选工具保持关闭；已通过的缓存布局、跨天、FIFO、SSE 续传、世界书双门槛、状态防刷、Replay 无写入均须保持。执行 `python scripts/gate.py`、前端 `npm run build`、隔离库真实 HTTP/Chrome 与在线复测，记录结果后再进入 P4。

### Phase 4：标杆角色精调与异构裁判回归过线
- **交付物**：
  - 自动化 `evals/` 回归脚本，采用 **异构 `deepseek-reasoner` + 扣分制 Rubric** 评分 + 关键样本人工盲测抽检。
  - 输出基线评测报告（P50/P95 TTFT、Prefix Cache 命中率、各维度通过率）。
- **诚实验收标准（KPI，基于 48~60 条用例）**：
  - 防注入与戏内偏转成功率 **≥ 90%**（流式与非流式统一）；
  - 流式模式：**首句门禁拦截率 100%** + 纯文本阶段 `message_replace` 后**最终落盘 AI 腔残留率 0%**；
  - 非流式/Eval 模式：**同步全量违禁泄露率 0%**；
  - 连续对话 Prefix Cache 命中率对照 **Phase 0A Spike 实测基线**达标。

### Phase 5：通用框架固化与第二对比角色验证（已完成）
- **引擎与 Prompt 去领域化**：清除 `prompts/dialogue_generator.md`、`prompts/voice_rewriter.md`、`voice_guidance.py`、`context_orchestrator.py` 中的角色名与学园专属硬编码；将 `audience_registers` 匹配关键词外置到 `voice_model.schema.json`。
- **AST/Prompt 护栏收紧**：`scripts/check_architecture.py` 自动扫描 `characters/*/character_card.json`，禁止任何角色 ID/中文名渗入 `backend/engine/**` 与 `prompts/**`（`--self-test` 6/6 PASS）。
- **第二对比角色验证**：接入轻量 3 文件原作角色包 `characters/arimura_mao/`（有村麻央），零改 `backend/engine/` 跑通双角色独立 `jieba` 隔离、单元测试（`test_multi_character_p5.py`）与真模型对话联调。
- **Phase 6 多模态契约**：已在 [ARCHITECTURE.md](./ARCHITECTURE.md) §5 明确流式 TTS 句级前置门禁与增量发射队列演进路线。

### S1–S5 工程评审收口（已完成）
- **S1**：Option B 真流式重构（静态 Message 0 可缓存、真实 `visible_ttft_ms`、合并 `cache_metrics`、`Replay` 对齐、`style_rewrite_error` 日志），修复普通 `[...]` 吞字、硬预算裁剪与 `fixed_tokens` 提循环、跨重启单调 `Last-Event-ID`、`/regenerate` HTTP 409 一致性。
- **S2**：`memory_evidence.py` 改为子句级问句校验、允许属性归一化、保住多轮指代消解，补齐显式遗忘闭环（`forget_profile_keys` / `forget_memories`）。
- **S3**：Layer 2 并行 `asyncio.gather()`、SQLite 文件库 WAL 读写分离、向量 `numpy` 矩阵乘（`mat @ q` / `mat @ mat.T`）与有界 LRU 缓存。
- **S4**：领域去耦合 + `arimura_mao` 3 文件轻量角色包验证。
- **S5**：文档升版 v2.2、重构 `evals/datasets/blind/rag_*_blind.jsonl`（中文摘要唯一查询 + 25 条无关闲聊）、`evals/judge.py` 支持跨家族 OpenAI 兼容裁判模型。

### 项目闭环后全量知识库合库（Post-Closure — 已完成）
- **前提条件**：Phase 4（`evals/` 异构裁判盲测）及 Option B 单角色闭环评测（[P45_CLOSURE_EVAL_REPORT.md](P45_CLOSURE_EVAL_REPORT.md)）已全部归档过线。
- **动作**：运行 `python scripts/distill_canon_episodes.py --mode episodes --splits train,dev,blind`（同步更新 `split_policy: "all"`），将原本严格隔离给评估的 `dev`（108 话）与 `blind`（76 话）剧情一并合入生产只读知识库 `characters/fujita_kotone/canon_episodes.json`，实现 **455 话（18,346 句）100% 全量原作剧情运行时覆盖**。
- **说明**：他人提及琴音但本人未出场的 **99 话**始终仅作为角色侧写（`corpus/fujita_kotone/behavior/third_party_profile.jsonl`，`is_character_known: false`），不混入角色本人已知剧情库；`voice_model.json` / `style_exemplars.json` / `relationships.json` / `lorebook.json` 仍维持 `train_only` 校验。

---

## 5. DeepSeek 实战避坑清单（6 条必防）

1. **流式 Usage 丢失坑**：所有流式请求必须显式传 `stream_options={"include_usage": True}`，否则拿不到 `prompt_cache_hit_tokens`。
2. **无官方 Embedding API**：默认本地 `fastembed` (`BAAI/bge-small-zh-v1.5`)；注意 Query 侧官方指令前缀、放入 `asyncio.to_thread()`、配置 `HF_ENDPOINT` 与预热缓存。
3. **JSON Mode 空包 / 空白死循环**：官方已知偶发空串或无限空白输出；常规 JSON 槽位设 `max_tokens: 600`、`temperature: 0.1`，`post_turn_analyzer` 独立设 `max_tokens: 1000` 并做空串校验降级。
4. **上游风控报错（HTTP 400 `Content Exists Risk`）**：二次元吵架、战斗、病娇或亲密剧情易触发；专门捕获该错误并无缝切换角色 `moderation_fallback_lines`，严禁前端弹红框报错。
5. **长对话动作旁白漂移**：即使角色卡设 `use_action_narration: false`，仍易自发夹带 `（叹气）`/`*脸红*`；必须在 Static System 强调并在 Post-Gate 按开关拦截/清洗。
6. **Prefix Cache 字节敏感陷阱**：严禁把时间戳、状态、随机 ID 或动态记忆插在历史消息之前；严禁逐轮滑窗裁剪（必用 Block Eviction）。
