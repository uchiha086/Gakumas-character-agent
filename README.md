# Anime Character Agent Framework (v2.0)

采用「**单标杆角色打穿 -> 抽离通用框架**」策略的动漫角色对话智能体项目（v2.0 已吸纳首轮 RFC 评审全部关键改进）。

- **核心亮点（v2.0）**：
  - **真正吃满 DeepSeek Prefix Cache**：Static System -> 冻结历史（Block Eviction）-> 动态回合尾部；
  - **三通道低延迟编排**：`fast_path`（`< 1.2s`）/ `deep_inline`（单次流式 `<thought>`，`< 2.0s`）/ `deep_tool`（原生 Function Calling，`< 3.5s`）；
  - **中文混合 RAG 闭环**：本地 `BAAI/bge-small-zh-v1.5`（Query 官方前缀 + `asyncio.to_thread`）+ `jieba` 分词 SQLite FTS5/BM25 + 纯余弦准入 + RRF 融合；
  - **两阶段流式硬门禁 + 解耦双 SSE**：独立 `[expr:...]` 状态机、禁用逗号提前 flush、`message_replace` 尾句兜底、`/api/chat/stream` 与 `/api/sessions/{id}/events` 分离、DB 级细粒度锁与单写者所有权；
  - **统一后台分析器 & 安全加固**：单次 `post_turn_analyzer` 合并记忆/状态/OOC、`<untrusted_memory_data>` 防存储型注入、非对称 `[-10, +3]` 状态门禁、绝对日期化与写入去重、HTTP 400 风控戏内降级。
- **技术栈**：Python 3.12 + FastAPI + Pydantic v2 + SQLite (`aiosqlite`/WAL/FTS5) + `jieba` + `numpy` + 本地 `fastembed` + **DeepSeek API** + React / TypeScript / Vite / Tailwind CSS（**前置 Phase 0A CLI 技术 Spike**）。

## 核心文档

- 架构蓝图（v2.0）：[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)
- 开发计划、API/SSE 契约与 KPI（v2.0）：[docs/DEVELOPMENT_PLAN.md](./docs/DEVELOPMENT_PLAN.md)
- 评测与标定说明（v2.0）：[evals/README.md](./evals/README.md)

## 当前目录结构

```text
anime-character-agent/
├── README.md                          # 项目总览 (v2.0)
├── docs/
│   ├── ARCHITECTURE.md                # v2.0 核心架构设计（缓存布局/三通道/双SSE/安全/单写者）
│   └── DEVELOPMENT_PLAN.md            # v2.0 分阶段计划（Phase 0A Spike -> Phase 5）
├── schemas/                           # JSON Schema 契约（含快照 Replay/scope/白名单）
│   ├── character_card.schema.json     # 角色卡（含 default_mood/白名单/风控兜底/作息/采样覆写）
│   ├── character_state.schema.json    # 状态机（含 state_version/水位线/Time-Delta/防刷分元数据）
│   ├── memory_item.schema.json        # 三层记忆（scope/绝对日期/防幻觉/去重）与阶梯世界书
│   └── turn_trace.schema.json         # Trace（三通道/state_snapshot/rendered_messages/缓存指标）
├── configs/                           # 管线与硬门禁配置 (v2.0)
│   ├── pipeline.config.yaml           # 采样参数/include_usage/jieba/BGE/Block Eviction/RRF/双SSE
│   └── gates.rules.yaml               # 扩充防注入/低信息跳过/Profile清洗/旁白拦截/两阶段缓冲
├── prompts/                           # 角色无关的模块化 Prompt 模板 (v2.0)
│   ├── dialogue_generator.md          # Layer 3B：Section A 冻结静态前缀 + Section B 动态尾部
│   ├── tool_planner.md                # Layer 3A：deep_tool 原生只读 Function Calling
│   ├── router.md                      # Layer 1：仅灰区触发的 3 通道与指代改写路由
│   ├── post_turn_analyzer.md          # Layer 4：统一异步分析（记忆/状态/OOC 唯一写者）
│   └── critic_gate.md                 # 离线异构裁判（deepseek-reasoner + Rubric）/ 非流式 Critic
├── templates/                         # 与 v2.0 Schema 对齐的新角色空白模板
│   ├── character_card.template.json
│   ├── lorebook.template.json
│   └── initial_state.template.json
├── src/                               # 语言无关分层设计规格文档（正式代码将落地于 backend/ 与 frontend/）
│   ├── layer1_perception/
│   ├── layer2_context_rag/
│   ├── layer3_agent_loop/
│   ├── layer4_post_gate/
│   └── shared/
└── evals/                             # 48~60 条黄金评测集说明与标定协议
```

## 下一步执行入口

详见 [docs/DEVELOPMENT_PLAN.md](./docs/DEVELOPMENT_PLAN.md)：
1. **Phase 0A（1~2 天 Spike）**：用极简 CLI 脚本实测标杆角色在 `deepseek-chat` 上的语感、采样参数、Prefix Cache 真实命中率与 `bge-small-zh-v1.5` 相似度分布曲线。
2. **Phase 0B**：定稿 `characters/<benchmark_id>/` 与 48~60 条黄金评测集，初始化 `backend/`（含 `jieba`）与 `frontend/`。
3. **Phase 1 ~ Phase 5**：依次交付 `fast_path`/`deep_inline` 垂直切片与调试台 v1、中文混合 RAG 与三层记忆、`deep_tool` 与快照 Replay、异构裁判回归过线、第二角色零改引擎验证。
