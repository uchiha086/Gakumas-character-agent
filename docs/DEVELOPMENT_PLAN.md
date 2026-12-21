# 整体开发计划（Development Plan）

本文档记录项目已拍板的产品策略、技术栈、目标目录结构、前后端实时契约、分阶段研发里程碑（Phase 0 ~ Phase 5）与 DeepSeek 工程避坑清单。

---

## 1. 项目策略与已锁定决策

1. **推进策略：单标杆角色打穿 -> 抽离通用框架**
   - 先围绕 **1 个标杆角色**（角色名与具体设定待 Phase 0 确定）跑通全链路并调优至理想效果。
   - **硬约束**：`backend/engine/` 内严禁出现任何角色名、专属口癖或剧情分支；所有角色数据均通过 `characters/<character_id>/` 外置配置加载。
   - 待标杆角色达标后，用第 2 个风格反差较大的角色做“零改引擎代码”验证，完成通用框架固化。
2. **交付形态：路线 B（核心引擎 + 双栏 Web 调试台）**
   - **左栏（对话与沉浸区）**：流式角色对话、表情/心情/Time-Delta 状态徽章、单轮重放（Replay）按钮。
   - **右栏（调试与可观测区）**：实时 Turn Trace 瀑布流（耗时、路由、缓存命中、门禁日志、隐藏内心独白）、状态机面板（支持手动覆写好感度/心情/场景）、三层记忆与世界书检视面板、Prompt/配置热更新（Hot-Reload）。
3. **技术栈选型（性能与实现效率最优 + DeepSeek 接入）**
   - **后端**：Python 3.12 + FastAPI + Pydantic v2 + `openai`（`AsyncOpenAI` 指向 `https://api.deepseek.com`，默认 `deepseek-chat`，离线评测或重推理槽位可选 `deepseek-reasoner`）。自研轻量编排层，不引入 LangChain/LangGraph 等重框架。
   - **Embedding 缺口补齐**：DeepSeek 无官方 Embeddings API，默认使用本地 CPU ONNX `fastembed`（`BAAI/bge-small-zh-v1.5`，512 维，单次 ~10~20ms，零额外 Key），通过 `EmbeddingProvider` 接口保持可插拔（后续可切 SiliconFlow / OpenAI / Jina）。
   - **零运维存储与混合 RAG**：单文件 SQLite（`aiosqlite` + WAL 模式）存储会话、消息、状态机、状态转移日志、三层记忆与 Trace；使用 SQLite FTS5/BM25（中文分词）+ 进程内 `numpy` 余弦相似度（5 万条记忆内 `< 1ms`），通过 `VectorStore` 抽象预留未来切换 Qdrant / pgvector。
   - **实时传输与并发安全**：FastAPI SSE（`text/event-stream`）同时推送台词流与 Trace 事件；进程内 `asyncio` 异步队列配合 `per-session asyncio.Lock` 防止并发消息导致状态机与记忆写入竞态。
   - **前端**：React + TypeScript + Vite + Tailwind CSS（开发期代理到 FastAPI，打包后可由 FastAPI 直接托管单进程部署）。
4. **已纳入计划的 5 项架构升级**
   - **快慢双通道（Fast Path vs. Deep Path）**：规则优先分流，60%~70% 日常轮次直出生成，复杂轮次才升档完整 RAG + 独白 + 工具循环。
   - **三层记忆治理**：`User Profile Slots`（结构化覆写）+ `Episodic Events`（向量/BM25 混合检索、阈值门禁、衰减、TTL 与合并）+ `Milestones`（永久置顶羁绊），配合阶梯解锁 `Lorebook`。
   - **确定性状态转移门禁**：代码层截断好感度 delta、冷却窗口、每小时上限与阶段晋升门槛（`min_affection` / `min_turns` / `required_flags`）。
   - **时间流逝感知（Time-Delta Hook）**：计算距离上次对话的时间差桶与当前时段桶，注入动态上下文并预留主动消息钩子。
   - **流式首句缓冲硬门禁**：首句/`~25` 字内缓冲正则校验，违规立即中断并静默重试（`max_retries = 1`）；深度 OOC 复盘异步写入 `next_turn_anchor`。

---

## 2. 目标仓库目录结构

```text
anime-character-agent/
├── docs/
│   ├── ARCHITECTURE.md            # 核心架构蓝图
│   └── DEVELOPMENT_PLAN.md        # 本文档：开发计划与验收 KPI
├── schemas/                       # 语言无关的 JSON Schema 契约
├── configs/                       # 全局管线与硬门禁配置模板
├── prompts/                       # 角色无关的 Prompt 模板
├── templates/                     # 新角色/世界观/状态空白模板
├── characters/                    # 角色资产目录（引擎严禁硬编码角色逻辑）
│   └── <benchmark_id>/            # Phase 0 确定的首个标杆角色
│       ├── character_card.json
│       ├── lorebook.json
│       ├── initial_state.json
│       └── stage_rules.json       # 可选：覆盖该角色的阶梯晋升/解锁规则
├── backend/                       # Python 3.12 + FastAPI 引擎（Phase 0 创建）
│   ├── pyproject.toml
│   ├── app/
│   │   ├── main.py                # FastAPI 入口、静态托管与生命周期
│   │   ├── api/                   # REST + SSE 路由
│   │   └── sse.py                 # SSE 事件封装
│   ├── engine/                    # 四层纯引擎核心（角色无关）
│   │   ├── layer1_perception/     # Pre-Gate、Time-Delta Hook、Fast/Deep Router
│   │   ├── layer2_context_rag/    # 前缀缓存编排器、Lorebook、三层记忆混合 RAG
│   │   ├── layer3_agent_loop/     # Fast 单次生成、Deep 独白+受限工具 Loop
│   │   └── layer4_post_gate/      # 首句缓冲门禁、状态转移门禁、异步后处理队列
│   ├── adapters/                  # DeepSeek 客户端、fastembed、SQLite/FTS5/numpy、Trace
│   └── tests/                     # 单元测试（门禁、状态机、RAG 阈值、前缀缓存顺序）
├── frontend/                      # React + TS + Vite + Tailwind 调试台（Phase 0 创建）
│   ├── package.json
│   └── src/
│       ├── components/chat/       # 左栏流式聊天、表情/时段徽章、Replay
│       └── components/workbench/  # 右栏 Trace 瀑布图、状态覆写、记忆面板、热更新
└── evals/                         # 自动化防 OOC / 防注入 / RAG / 延迟回归套件
```

---

## 3. 前后端 API 与 SSE 事件契约

### 3.1 REST 接口

| 方法与路径 | 用途 | 关键说明 |
| :--- | :--- | :--- |
| `POST /api/chat/stream` | 发起对话并返回 SSE 流 | 入参：`session_id`, `character_id`, `message`；触发四层编排与异步后处理 |
| `POST /api/chat/replay` | 对指定历史轮次重放生成 | 支持带入临时 Prompt/配置覆盖，便于 A/B 对比调试，默认不污染正式会话记忆 |
| `GET /api/sessions/{id}/state` | 读取当前角色状态机 | 返回 `CharacterState` 与最近状态转移门禁日志 |
| `PATCH /api/sessions/{id}/state` | 调试台手动覆写状态 | 支持调整 `affection`、`mood`、`relationship_stage`、`scene`、`next_turn_anchor` |
| `GET /api/sessions/{id}/memories` | 检视三层记忆与命中规则 | 分类返回 `profile_slots`、`milestones`、`episodic_memories` 及活跃 `lorebook` |
| `GET /api/sessions/{id}/traces` | 获取会话历史 `TurnTrace` | 支持分页与按 `execution_path` / 门禁拦截状态筛选 |
| `POST /api/config/reload` | 热更新配置/规则/Prompt/角色卡 | 校验 Schema 与 YAML 语法后原子切换内存快照，无需重启服务 |

### 3.2 SSE 事件类型（`text/event-stream`）

| `event` 名称 | 数据载荷要点 | 前端展示用途 |
| :--- | :--- | :--- |
| `stage_update` | `layer`, `status`, `elapsed_ms`, `execution_path` | 右栏实时点亮当前编排层与通道 |
| `expression` | `expression`, `mood`, `time_delta` | 左栏更新角色表情/心情/时段徽章 |
| `token` | `delta` | 左栏增量渲染角色台词（仅首句门禁通过后发送） |
| `gate_retry` | `attempt`, `reason`, `aborted_preview` | 右栏标记触发了首句门禁中断与静默重试 |
| `trace_complete` | 完整同步 `TurnTrace`（含 `cache_metrics`） | 右栏渲染瀑布图、RAG 命中项与 Token 缓存命中率 |
| `async_post_done` | `new_memories`, `profile_updates`, `state_gate`, `ooc_review` | 静默刷新右栏记忆面板、状态机与下轮 `next_turn_anchor` |
| `error` | `code`, `message` | 友好提示错误而不破坏当前会话上下文 |

---

## 4. 分阶段开发路线（Phase 0 ~ Phase 5）

### Phase 0：标杆角色定义、评测基线与脚手架
- **目标**：先定靶子再开写，避免盲目调参。
- **交付物**：
  - 在 `characters/<benchmark_id>/` 创建首个标杆角色的 `character_card.json`、`lorebook.json`、`initial_state.json`。
  - 在 `evals/` 建立 15~20 条黄金评测用例（覆盖：防注入破墙、AI 腔诱导、世界书触发、历史回忆召回与无关闲聊零误注入、时间流逝感知、好感度防刷分/阶梯解锁）。
  - 初始化 `backend/pyproject.toml`（FastAPI, Pydantic v2, `openai`, `aiosqlite`, `fastembed`, `numpy`, PyYAML, pytest）与 `frontend/package.json`（React, TS, Vite, Tailwind）。
- **验收标准**：角色资产通过 `schemas/*.schema.json` 校验；前后端空服务可正常启动。

### Phase 1：Fast Path 垂直切片 + 双栏调试台 v1
- **目标**：最快跑通端到端真实 DeepSeek 流式对话与 Trace 可视化闭环。
- **交付物**：
  - `AsyncOpenAI` DeepSeek 适配器（记录 `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`）。
  - **Prefix-Cache 友好编排器**（Static Prefix 与 Dynamic Suffix 严格分段）。
  - Layer 1 `PreGate`（确定性防注入 -> `deflect_in_character`）与 `Time-Delta Hook`。
  - Layer 4 **流式首句缓冲硬门禁**（缓冲 `[expr:...]` + 首 ~25 字/首分句，违规中断重试 `max_retries=1`）。
  - SQLite (`aiosqlite` + WAL) 会话、消息、状态与 Trace 持久化。
  - FastAPI `POST /api/chat/stream` + 调试台 v1（左栏聊天 + 右栏基础 Trace 与状态查看/覆写）。
- **验收标准（KPI）**：
  - 确定性 Pre-Gate / 首句缓冲门禁单元测试通过率 **100%**；
  - Fast Path 端到端流式 **TTFT < 1.5s**（网络正常条件下）；
  - 多轮连续对话可观测到 DeepSeek `prompt_cache_hit_tokens > 0`。

### Phase 2：三层记忆治理与混合 RAG
- **目标**：解决“长期失忆”“乱回忆”“事实冲突”三大痛点。
- **交付物**：
  - 阶梯解锁 `LorebookRetriever`（支持 `min_relationship_stage` 与 `required_flags`）。
  - `EmbeddingProvider` 抽象 + 本地 `fastembed` (`BAAI/bge-small-zh-v1.5`) 实现。
  - SQLite FTS5/BM25（中文分词）+ 内存 `numpy` 余弦相似度混合检索引擎，集成 `0.72` 相似度硬阈值、时间衰减与重要性加权。
  - `User Profile Slots`（覆写/冲突记录）、`Milestones`（永久置顶）与 `Episodic Memory`（`ttl_days` + 合并占位）存储与异步抽取器（带 `per-session asyncio.Lock`）。
  - 早期对话滚动摘要（Summarizer）。
  - 调试台新增「记忆与世界书」检视 Tab（可查看每条记忆打分与被阈值丢弃数量）。
- **验收标准（KPI）**：
  - 日常闲聊评测集中无关情景记忆误注入率 **0%**；
  - 历史回忆评测集召回准确率 **≥ 85%**；
  - 新用户画像偏好可正确覆盖旧槽位且不产生双倍矛盾注入。

### Phase 3：Deep Path 受限 Agent Loop、状态门禁与热更新重放
- **目标**：补全“活人感”“防通胀成长感”与高效调优闭环。
- **交付物**：
  - 规则优先的 Fast/Deep Path 分类器 + Router LLM 兜底。
  - Layer 3A `Inner Monologue` 隐藏内心独白 + 受限 `ToolRegistry`（`search_memory`、`lookup_lore`、`get_world_context`、`propose_state_delta`，硬限 `max_steps <= 2`）。
  - **确定性状态转移门禁**：单轮 delta 截断（`[-3, +3]`）、冷却时间、每小时正向增长上限、`stage_thresholds` 阶段晋升校验与转移日志。
  - 异步 OOC Critic 复盘 -> 自动写入 `state.next_turn_anchor`。
  - 调试台完整能力：`POST /api/config/reload` 一键热更新 Prompt/规则/角色卡 + `POST /api/chat/replay` 单轮重放与 A/B 对比。
- **验收标准（KPI）**：
  - 模拟连续夸奖 20 轮不突破每小时好感度上限，且阶段晋升严格受门槛控制；
  - 热更新配置/Prompt 无需重启后端，重放不污染正式记忆库。

### Phase 4：标杆角色精调与回归评测过线
- **目标**：用数据驱动打磨首个标杆角色的“灵魂”与延迟/成本。
- **交付物**：
  - 自动化 `evals/` 运行脚本（支持非流式全同步 Critic 模式与延迟压测报告）。
  - 针对 Trace 迭代角色卡 Few-shot、口癖锚点、门禁黑名单与 RAG 阈值。
  - 优化 Static Prefix 稳定性，提升多轮缓存命中率。
- **验收标准（KPI）**：
  - Pre-Gate 防注入戏内偏转成功率 **≥ 95%**；
  - AI 腔黑名单泄露率 **0%**；
  - Deep Path **TTFT < 2.5s**，多轮对话 DeepSeek Prefix Cache 命中率 **> 60%**；
  - 黄金评测集全部通过并留存基线报告。

### Phase 5：通用框架固化与第二角色验证
- **目标**：证明引擎真正通用、无角色耦合。
- **交付物**：
  - 引擎代码静态审计（排查并清除任何隐含的标杆角色假设）。
  - 新增角色快速初始化模板/脚本说明。
  - 导入第 2 个风格反差较大的角色（仅新增 `characters/<char_2>/` 配置文件），**零修改 `backend/engine/` 代码**跑通聊天与基础评测。
  - 梳理 Phase 6 多模态扩展接入规范（`expression` 标签对接差分立绘 / Live2D / VRM 与流式 TTS）。
- **验收标准**：第 2 角色无需改动任何引擎源码即可通过基础防注入、口癖与状态机测试。

---

## 5. DeepSeek 工程避坑清单

1. **无官方 Embedding API**：切勿假设 DeepSeek 接口支持 `/embeddings`；默认走本地 `fastembed` (`BAAI/bge-small-zh-v1.5`)，并在首次启动时预下载模型或提示缓存路径，避免首轮对话卡顿。
2. **前缀缓存失效陷阱**：DeepSeek 的自动 Prefix Caching 对前缀字节完全敏感。**严禁**将 `当前时间`、`turn_count`、`好感度`、`随机 trace_id` 塞入 System Prompt 开头或 Few-shot 之前；所有动态字段统一放在 `Dynamic Suffix`。
3. **JSON 输出可靠性**：Router、Inner Monologue、Critic 和 Memory Extractor 必须开启 `response_format={"type": "json_object"}`，Prompt 中显式包含 `json` 字样与示例，并用 Pydantic v2 严格校验 + 解析失败降级兜底（绝不能让后台 JSON 解析错误弄崩主对话）。
4. **超时、重试与限流**：前台对话设置合理首包超时（如 `10s~15s`）与退避重试；后台异步任务独立捕获异常并记录到 Trace/日志，绝不阻塞或中断用户交互。
5. **角色感与推理模型取舍**：`deepseek-reasoner` 思考链较长且首字延迟高，不适合日常闲聊前台生成；前台主力推荐 `deepseek-chat`，`reasoner` 仅保留给离线 OOC 深度评测或极复杂剧情规划。
