# Anime Character Agent Framework

采用「**单标杆角色打穿 -> 抽离通用框架**」策略的动漫角色对话智能体项目。
核心架构为「**四层编排 + 快慢双通道 + 硬门禁 + 三层记忆治理与混合 RAG + 受限 Agent Loop + 异步后处理**」，配套 **路线 B（核心引擎 + 双栏 Web 调试台）**。

- **技术栈（已锁定）**：Python 3.12 + FastAPI + Pydantic v2 + SQLite (WAL/FTS5) + `numpy` + 本地 `fastembed` (`BAAI/bge-small-zh-v1.5`) + **DeepSeek API** + React / TypeScript / Vite / Tailwind CSS。
- **架构约束**：`backend/engine/` 严禁硬编码角色逻辑；所有角色人设、世界书与阶梯规则均外置于 `characters/<character_id>/`。

## 核心文档

- 架构蓝图与技术选型：[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)
- 整体开发计划、API/SSE 契约与验收 KPI：[docs/DEVELOPMENT_PLAN.md](./docs/DEVELOPMENT_PLAN.md)

## 当前目录结构

```text
anime-character-agent/
├── README.md                          # 项目总览
├── docs/
│   ├── ARCHITECTURE.md                # 核心架构设计文档（分层编排、硬门禁、RAG、DeepSeek 工程决策）
│   └── DEVELOPMENT_PLAN.md            # 分阶段开发计划（Phase 0 ~ Phase 5、目录规划、API/SSE 契约、KPI）
├── schemas/                           # 数据契约（JSON Schema）
│   ├── character_card.schema.json     # 角色卡契约（人设、口癖、范例、禁忌）
│   ├── character_state.schema.json    # 动态状态机契约（心情、好感度、Time-Delta、防刷分元数据）
│   ├── memory_item.schema.json        # 三层记忆（Profile/Milestone/Episodic）与阶梯世界书契约
│   └── turn_trace.schema.json         # 单轮 Trace 契约（快慢通道、缓存命中、状态门禁、首句门禁）
├── configs/                           # 管线与硬门禁配置
│   ├── pipeline.config.yaml           # DeepSeek、本地向量、SQLite、快慢分流、记忆治理、状态门禁配置
│   └── gates.rules.yaml               # 确定性规则（防注入、去 AI 味、升档触发词、流式首句缓冲）
├── prompts/                           # 角色无关的模块化 Prompt 模板
│   ├── router.md                      # Layer 1：意图与情绪路由
│   ├── inner_monologue.md             # Layer 3：隐藏内心独白与工具调用决策
│   ├── dialogue_generator.md          # Layer 3：最终角色台词生成
│   ├── critic_gate.md                 # Layer 4：可选 OOC 质量评审门禁
│   └── memory_extractor.md            # Layer 4：异步记忆抽取与状态结算
├── templates/                         # 新增角色/世界观的空白模板
│   ├── character_card.template.json
│   ├── lorebook.template.json
│   └── initial_state.template.json
├── src/                               # 初始分层接口契约占位（后续落地至 backend/ 与 frontend/）
│   ├── layer1_perception/             # 感知、前置硬门禁、Time-Delta、快慢路由
│   ├── layer2_context_rag/            # 缓存友好编排器、三层记忆与混合 RAG
│   ├── layer3_agent_loop/             # Fast 单次生成 / Deep 受限 Agent Loop
│   ├── layer4_post_gate/              # 首句缓冲门禁、状态转移门禁与异步落盘
│   └── shared/                        # LLM / Embedding / Vector / State / Trace 适配层
└── evals/                             # OOC、门禁、RAG 与延迟评测集占位
```

## 下一步执行入口

详见 [docs/DEVELOPMENT_PLAN.md](./docs/DEVELOPMENT_PLAN.md)：
1. **Phase 0**：选定首个标杆角色并填充 `characters/<benchmark_id>/`，建立 15~20 条黄金评测集，初始化 `backend/` 与 `frontend/` 脚手架。
2. **Phase 1**：跑通 Fast Path 垂直切片（DeepSeek Prefix Cache + 流式首句缓冲门禁）与双栏调试台 v1。
3. **Phase 2 ~ Phase 5**：依次补齐三层记忆与混合 RAG、Deep Path 受限 Agent Loop 与状态门禁、标杆角色精调过线、第二角色零改引擎验证。

