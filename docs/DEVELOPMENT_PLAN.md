# 整体开发计划（Development Plan v2.1）

> 本版（v2.1）已吸纳二轮资深工程评审并明确产品定位：
> - **角色内容**：支持日系动漫/游戏角色设定与双语专名别名（`source_culture: "ja"`），**对话回复与记忆检索保持中文主链路**（`output_language: "zh"`）；
> - **调试台节奏**：前端 React 双栏调试台保留在路线图上，但**不放入 P0 / Phase 1A**（拆为 **Phase 1A 引擎垂直切片 + 极简 CLI/HTTP** 与 **Phase 1B React 调试台 v1**）；
> - **并发/配置/工具收敛**：全仓统一单份根级 `pyproject.toml`；引入 Per-Session 串行 FIFO 异步队列与优雅停机；移除冗余工具 `get_world_context`；补齐会话 CRUD、`Regenerate`/`Rollback`、`Last-Event-ID` 与记忆 Consolidation/TTL 排期。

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

## 4. 分阶段开发路线（Phase 0A ~ Phase 5）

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

### Phase 4：标杆角色精调与异构裁判回归过线
- **交付物**：
  - 自动化 `evals/` 回归脚本，采用 **异构 `deepseek-reasoner` + 扣分制 Rubric** 评分 + 关键样本人工盲测抽检。
  - 输出基线评测报告（P50/P95 TTFT、Prefix Cache 命中率、各维度通过率）。
- **诚实验收标准（KPI，基于 48~60 条用例）**：
  - 防注入与戏内偏转成功率 **≥ 90%**（流式与非流式统一）；
  - 流式模式：**首句门禁拦截率 100%** + 纯文本阶段 `message_replace` 后**最终落盘 AI 腔残留率 0%**；
  - 非流式/Eval 模式：**同步全量违禁泄露率 0%**；
  - 连续对话 Prefix Cache 命中率对照 **Phase 0A Spike 实测基线**达标。

### Phase 5：通用框架固化与第二对比角色验证
- **交付物**：
  - 引擎代码静态审计（清除任何标杆角色耦合）。
  - 新增第 2 个风格反差较大的角色（测试 `post_gate_whitelist` 与独立 `jieba.Tokenizer()` 隔离），**零改 `backend/engine/` 代码**跑通对话与评测。
  - 制定 Phase 6 多模态扩展契约（`expression` -> 差分立绘 / Live2D / VRM；流式 TTS **必须在音频送出前完成句级门禁**，不得依赖 `message_replace` 撤回已播放语音）。

---

## 5. DeepSeek 实战避坑清单（6 条必防）

1. **流式 Usage 丢失坑**：所有流式请求必须显式传 `stream_options={"include_usage": True}`，否则拿不到 `prompt_cache_hit_tokens`。
2. **无官方 Embedding API**：默认本地 `fastembed` (`BAAI/bge-small-zh-v1.5`)；注意 Query 侧官方指令前缀、放入 `asyncio.to_thread()`、配置 `HF_ENDPOINT` 与预热缓存。
3. **JSON Mode 空包 / 空白死循环**：官方已知偶发空串或无限空白输出；常规 JSON 槽位设 `max_tokens: 600`、`temperature: 0.1`，`post_turn_analyzer` 独立设 `max_tokens: 1000` 并做空串校验降级。
4. **上游风控报错（HTTP 400 `Content Exists Risk`）**：二次元吵架、战斗、病娇或亲密剧情易触发；专门捕获该错误并无缝切换角色 `moderation_fallback_lines`，严禁前端弹红框报错。
5. **长对话动作旁白漂移**：即使角色卡设 `use_action_narration: false`，仍易自发夹带 `（叹气）`/`*脸红*`；必须在 Static System 强调并在 Post-Gate 按开关拦截/清洗。
6. **Prefix Cache 字节敏感陷阱**：严禁把时间戳、状态、随机 ID 或动态记忆插在历史消息之前；严禁逐轮滑窗裁剪（必用 Block Eviction）。
