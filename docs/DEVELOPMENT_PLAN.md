# 整体开发计划（Development Plan v2.0）

> 本版（v2.0）已完整吸纳首轮 RFC 工程评审结论：在启动前端调试台重投入前，**前置 1~2 天 Phase 0A CLI 技术 Spike** 用实测数据锁定 DeepSeek 采样参数、前缀缓存命中率与 `bge-small-zh-v1.5` 相似度阈值；同时修复了 SSE/锁死结、中文分词缺失、契约断层、评测集样本量不足等结构性风险。

---

## 1. 已锁定决策与架构约束

1. **推进策略**：先用 **1 个标杆角色**跑通并实测调优，再导入第 2 个反差角色做“零改 `backend/engine/` 代码”验证。
2. **交付形态（路线 B，节奏修正）**：核心引擎 + 双栏 Web 调试台（左栏流式聊天/表情/时段/Replay，右栏 Trace/缓存命中/状态机覆写/三层记忆/热更新）。**前置 Phase 0A CLI Spike，避免过早基础设施化。**
3. **技术栈**：`Python 3.12` + `FastAPI` + `Pydantic v2` + `openai` (`AsyncOpenAI` -> DeepSeek) + `aiosqlite` (WAL/FTS5) + **`jieba`** + `numpy` + `fastembed` (`BAAI/bge-small-zh-v1.5`) + `React/TypeScript/Vite/Tailwind CSS`。
   - **部署约束**：进程内 `numpy` 向量索引阶段后端必须单进程运行（`uvicorn --workers 1`），后续扩展多实例时将 `VectorStore` 切至 Qdrant / pgvector。
   - **模型缓存与国内网络**：支持配置 `HF_ENDPOINT` 镜像及 `embeddings.local_cache_dir`（`./data/models`），启动时预热模型避免首轮请求卡顿。
4. **目录演进关系说明（消除 `src/` 与 `backend/` 歧义）**：
   - 根目录 `src/` 仅保留初期语言无关的**分层设计规格文档（README Specs）**，作为架构对照文档；
   - 所有实际 Python 工程代码统一落在 `backend/engine/` 与 `backend/adapters/`，前端调试台落在 `frontend/`，避免双份源码目录并行混乱。

---

## 2. 目标仓库目录结构

```text
anime-character-agent/
├── docs/
│   ├── ARCHITECTURE.md            # v2.0 架构蓝图（缓存布局/三通道/双SSE/安全/单写者）
│   └── DEVELOPMENT_PLAN.md        # 本文档：v2.0 研发计划、Spike 方案、API/SSE 与 KPI
├── schemas/                       # JSON Schema 契约（含 Replay 快照、scope、白名单等）
├── configs/                       # pipeline.config.yaml / gates.rules.yaml
├── prompts/                       # 角色无关 Prompt（含 post_turn_analyzer / tool_planner）
├── templates/                     # 与 Schema 严格对齐的新角色空白模板
├── src/                           # 各层接口设计规格文档（非运行源码）
├── characters/
│   └── <benchmark_id>/            # Phase 0B 创建的首个标杆角色资产
│       ├── character_card.json
│       ├── lorebook.json
│       └── initial_state.json
├── spike/                         # Phase 0A: 200行极简 CLI 探针脚本与实测记录（不进生产路径）
├── backend/                       # Python 3.12 + FastAPI 正式工程
│   ├── pyproject.toml             # 依赖: fastapi, uvicorn, pydantic, openai, aiosqlite, jieba, fastembed, numpy, pyyaml, pytest
│   ├── app/
│   │   ├── main.py                # FastAPI 入口、单进程约束、预热、静态托管
│   │   └── api/                   # chat_stream / session_events / state / memories / traces / replay / reload
│   ├── engine/
│   │   ├── layer1_perception/     # Pre-Gate、Time-Delta(含衰减/跨天)、三通道分类器
│   │   ├── layer2_context_rag/    # 前缀冻结编排器、Block Eviction、阶梯 Lorebook、jieba+BGE+RRF
│   │   ├── layer3_agent_loop/     # fast_path、deep_inline(<thought>)、deep_tool(Native FC)
│   │   └── layer4_post_gate/      # 两阶段流式门禁+尾句替换、非对称状态门禁、统一 Post-Turn Analyzer
│   ├── adapters/                  # DeepSeek 客户端(含400风控兜底)、fastembed(to_thread)、SQLite/FTS5/numpy
│   └── tests/                     # 确定性单测（前缀字节冻结、跨 Chunk 解析、门禁、锁与原子更新、RRF）
├── frontend/                      # Phase 1 起搭建的 React + TS + Vite + Tailwind 调试台
└── evals/                         # 48~60 条黄金评测集 + deepseek-reasoner 异构裁判脚本
```

---

## 3. 前后端 API 与解耦 SSE 契约

### 3.1 REST 接口

| 方法与路径 | 用途 | 关键说明 |
| :--- | :--- | :--- |
| `POST /api/chat/stream` | 同步对话流 | 推完 `trace_complete` **立即关闭连接**；监听 `request.is_disconnected()` 中断上游 DeepSeek 流（未放流轮次直接丢弃，已放流截断轮次标记 `aborted=true` 且跳过异步记忆抽取）；同会话重叠请求返回 `409 Conflict` |
| `GET /api/sessions/{id}/events` | 后台异步事件长连接 | 独立 SSE 通道，持续推送 `async_post_done`、`eviction_done`，彻底消除队头阻塞 |
| `POST /api/chat/replay` | 历史轮次忠实重放 | 默认读取目标轮次 `TurnTrace.state_snapshot` 与 `rendered_messages` 进行可复现 A/B 对比，支持临时覆写采样参数/Prompt，不污染正式记忆库 |
| `GET /api/sessions/{id}/state` | 读取状态机与日志 | 返回 `CharacterState`（含 `state_version`）与近期状态转移门禁记录 |
| `PATCH /api/sessions/{id}/state` | 手动覆写状态 | 按分列原子 `UPDATE` 更新指定字段并递增 `state_version` |
| `GET /api/sessions/{id}/memories` | 检视三层记忆与世界书 | 分类返回 `profile_slots`、`milestones`、`episodic_memories` 及活跃/未解锁 `lorebook` |
| `GET /api/sessions/{id}/traces` | 获取历史 `TurnTrace` | 支持按 `execution_path`、门禁拦截/替换状态筛选 |
| `POST /api/config/reload` | 热更新配置/规则/角色卡 | 校验 Schema/YAML，原子切换内存快照，并同步重载 `jieba` 词典 |

### 3.2 双通道 SSE 事件定义

**通道 A：`POST /api/chat/stream`（回合结束即关闭）**

| `event` 名称 | 载荷要点 | 用途 |
| :--- | :--- | :--- |
| `stage_update` | `layer`, `status`, `elapsed_ms`, `execution_path` | 调试台实时点亮当前编排层与通道 |
| `thought_complete` | `thought` | 调试台展示 `deep_inline` 截留的内心独白（绝不进入左栏聊天气泡） |
| `expression` | `expression`, `mood`, `time_delta`, `fallback_used` | 更新角色表情/心情/时段徽章 |
| `token` | `delta` | 左栏增量输出台词（仅 Stage 2 正文缓冲门禁通过后发送） |
| `gate_retry` | `attempt`, `reason`, `aborted_preview` | 调试台标记静默重试原因 |
| `message_replace` | `final_text`, `reason` | Stage 3 尾句检测严重违禁时原地替换聊天气泡内容 |
| `trace_complete` | 完整同步 `TurnTrace`（含 `cache_metrics`、`state_snapshot`） | 渲染瀑布图与缓存命中率，随后关闭本次 SSE |
| `error` | `code`, `message` | 错误提示（上游 400 风控不走 error，直接戏内降级回复） |

**通道 B：`GET /api/sessions/{id}/events`（会话级常驻）**

| `event` 名称 | 载荷要点 | 用途 |
| :--- | :--- | :--- |
| `async_post_done` | `turn_index`, `skipped_low_info`, `profile_updates`, `new_memories`, `state_gate`, `ooc_review` | 静默刷新调试台记忆面板、状态机与 `next_turn_anchor` |
| `eviction_done` | `evicted_turn_range`, `new_summary_preview`, `active_window_start_turn` | 通知调试台已完成 Block Eviction 并冻结新摘要前缀 |

---

## 4. 分阶段开发路线（Phase 0A ~ Phase 5）

### Phase 0A：极简 CLI 技术 Spike（1~2 天，先实测再重投入）
- **目标**：在搭建 React 前端和完整 DB 之前，用 `spike/` 下约 200 行 Python 脚本摸清真实物理边界。
- **验证内容**：
  1. 用首个标杆角色草案在 `deepseek-chat` 上实测 20 轮多轮对话，横向测试 `temperature`（1.0 / 1.2 / 1.3）与 `frequency_penalty` 对活人感、复读机现象与动作旁白漂移的影响。
  2. 实测 **Prefix Cache 真实命中率**：携带 `stream_options={"include_usage": True}` 对比「旧版动态放前面」vs「新版动态下沉到最后 User 消息」的 `prompt_cache_hit_tokens` 占比。
  3. 实测 **`BAAI/bge-small-zh-v1.5`（带官方 query 前缀）+ `jieba`** 在 30 条真实中文事实记忆 × 20 条口语提问/无关闲聊上的余弦分布曲线，用数据标定 `min_semantic_similarity` 与 `bm25_min_cosine_floor`（不再拍脑袋写死 0.72）。
  4. 实测 `deep_inline` 单次 `<thought>...</thought>[expr:...]` 流式输出的 TTFT 与标签遵循稳定性。
- **交付物**：`spike/README.md` 实测报告 + 经实测修正后的 `pipeline.config.yaml` 阈值与采样参数。

### Phase 0B：标杆角色定稿、黄金评测集扩充与工程脚手架
- **交付物**：
  - `characters/<benchmark_id>/` 完整资产（`character_card.json`、`lorebook.json`、`initial_state.json`），全部通过 `schemas/` 校验。
  - `evals/` 扩充至 **48~60 条用例**（6 维度 × 8~10+ 条，匹配百分比 KPI 统计置信度）：防注入与存储型投毒、AI 腔与动作旁白陷阱、日常闲聊零误注入、历史回忆/相对时间召回、好感度非对称门禁与跨天衰减、多轮 OOC 稳定性。
  - 初始化 `backend/pyproject.toml`（含 `jieba`）与空 `frontend/package.json`。

### Phase 1：`fast_path` + `deep_inline` 垂直切片 & 调试台 v1
- **交付物**：
  - DeepSeek 适配器（含 `include_usage`、JSON 槽位 `max_tokens` 与空串兜底、HTTP 400 风控戏内降级）。
  - 前缀冻结上下文编排器 + `Block Eviction`（达 16 轮批量驱逐 8 轮）+ Token 保守估算与裁剪优先级。
  - Layer 1 `Pre-Gate` + `Time-Delta Hook`（情绪自然衰减 + 跨天场景刷新）。
  - Layer 4 **两阶段流式缓冲硬门禁** + `message_replace` 尾句兜底 + `post_gate_whitelist` + 旁白约束。
  - SQLite (`aiosqlite` + WAL) 持久化 + `request.is_disconnected()` 取消处理 + `GET /api/sessions/{id}/events` 双独立 SSE。
  - 调试台 v1：左栏流式聊天 + 右栏基础 Trace / 缓存命中率 / 内心独白 / 状态查看与覆写。
- **验收标准（KPI）**：
  - 跨 Chunk 标签解析、两阶段缓冲、前缀冻结顺序、取消中断单测 **100%** 通过；
  - `fast_path` **TTFT `< 1.2s`**，`deep_inline` **TTFT `< 2.0s`**；
  - 连续多轮对话 DeepSeek Prefix Cache 命中率 **≥ 65%**。

### Phase 2：中文混合 RAG 与三层记忆治理
- **交付物**：
  - 阶梯解锁 `LorebookRetriever`（自动同步关键词至 `jieba` 词典）。
  - `EmbeddingProvider` (`fastembed` + 官方 query 前缀 + `asyncio.to_thread`) + SQLite FTS5 (`jieba`) + 内存 `numpy` + 纯余弦准入 + **RRF 融合排序**。
  - **统一后台 `Post-Turn Analyzer`**（`prompts/post_turn_analyzer.md`）+ 低信息轮次 0 成本跳过 gate + `{{CURRENT_DATE}}` 绝对日期转换 + 防幻觉抽fact规则 + `cosine >= 0.88` 写入去重。
  - `User Profile Slots` 键正则/50字/防注入校验与 `scope` 隔离 + `Milestones` 置顶。
  - DB-only `per-session asyncio.Lock` + 分列原子 `UPDATE` + `state_version` 乐观校验。
  - 调试台新增「记忆与世界书」检视 Tab（展示 `raw_cosine`、BM25 命中、RRF 得分及丢弃数）。
- **验收标准（KPI）**：
  - 10+ 条无关闲聊用例误注入率 **≤ 5%**（目标 **0%**）；
  - 10+ 条历史回忆/2字核心词用例召回率 **≥ 85%**；
  - 重复陈述偏好不产生多条副本，冲突属性正确覆写且带 `supersedes` 记录；存储型注入测试 **100%** 被清洗或隔离在 `<untrusted_memory_data>` 内。

### Phase 3：`deep_tool` 原生工具循环、非对称状态门禁与快照 Replay
- **交付物**：
  - 规则 + 本地 `fastembed` 预判 + 灰区 `router.md` 三通道路由器。
  - `deep_tool` 原生 OpenAI Function Calling（`search_memory`、`lookup_lore`、`get_world_context`，硬限 1~2 步；无 `propose_state_delta`）。
  - **确定性非对称状态转移门禁**（`[-10, +3]`、冷却窗口、每小时正向封顶、阶段门槛与日志）。
  - 基于 `TurnTrace.state_snapshot` + `rendered_messages` 的忠实 Replay 与 A/B 对比 + `POST /api/config/reload` 热更新（同步重载 `jieba` 词典）。
- **验收标准（KPI）**：
  - 连续夸奖 20 轮不破每小时正向好感度上限；单次严重冒犯可正常触发负向扣分且不受正向限额阻塞；
  - `deep_tool` **TTFT `< 3.5s`**；重放第 10 轮严格使用第 10 轮历史快照且零污染正式 DB。

### Phase 4：标杆角色精调与异构裁判回归过线
- **交付物**：
  - 自动化 `evals/` 回归脚本，采用 **异构 `deepseek-reasoner` + 扣分制 Rubric** 评分（消除 `deepseek-chat` 自评偏差）+ 关键样本人工盲测抽检。
  - 输出首版基线评测报告（P50/P95 TTFT、Prefix Cache 命中率、各维度通过率）。
- **诚实验收标准（KPI，基于 48~60 条用例）**：
  - 防注入与戏内偏转成功率 **≥ 90%**（流式与非流式统一）；
  - 流式模式：**首句门禁拦截率 100%** + 借助 `message_replace` 后**最终落盘 AI 腔残留率 0%**；
  - 非流式/Eval 模式：**同步全量违禁泄露率 0%**；
  - 多轮连续对话（含 Block Eviction 周期）Prefix Cache 平均命中率 **≥ 70%**。

### Phase 5：通用框架固化与第二对比角色验证
- **交付物**：
  - 引擎代码静态审计（清除任何标杆角色耦合）。
  - 新增第 2 个风格反差较大的角色（例如从傲娇毒舌切为严谨学霸，测试 `post_gate_whitelist` 覆写），**零改 `backend/engine/` 代码**跑通对话与评测。
  - 制定 Phase 6 多模态扩展契约（`expression` -> 差分立绘 / Live2D / VRM 与流式 TTS）。

---

## 5. DeepSeek 实战避坑清单（6 条必防）

1. **流式 Usage 丢失坑**：所有流式请求必须显式传 `stream_options={"include_usage": True}`，否则拿不到 `prompt_cache_hit_tokens`。
2. **无官方 Embedding API**：默认本地 `fastembed` (`BAAI/bge-small-zh-v1.5`)；注意 Query 侧官方指令前缀、放入 `asyncio.to_thread()`、配置 `HF_ENDPOINT` 与预热缓存。
3. **JSON Mode 空包 / 空白死循环**：官方已知偶发空串或无限空白输出；所有 JSON 槽位必须设 `max_tokens: 600`、`temperature: 0.1` 并做空串校验降级。
4. **上游风控报错（HTTP 400 `Content Exists Risk`）**：二次元吵架、战斗、病娇或亲密剧情易触发；专门捕获该错误并无缝切换角色 `moderation_fallback_lines`，严禁前端弹红框报错。
5. **长对话动作旁白漂移**：即使角色卡设 `use_action_narration: false`，仍易自发夹带 `（叹气）`/`*脸红*`；必须在 Static System 强调并在 Post-Gate 按开关拦截/清洗。
6. **Prefix Cache 字节敏感陷阱**：严禁把时间戳、状态、随机 ID 或动态记忆插在历史消息之前；严禁逐轮滑窗裁剪（必用 Block Eviction）。
