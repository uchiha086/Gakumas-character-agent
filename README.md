# Gakumas-character-agent

面向《**学园偶像大师（学園アイドルマスター）**》角色的多层长期陪伴对话智能体与**角色无关** 4 层核心引擎（v2.2）。采用「**单标杆角色打穿 -> 抽离通用框架**」路线：当前已以 **藤田琴音（`fujita_kotone`）** 完成全量原作语料建设、Layer 2 只读原作剧情 RAG、异构裁判自动评测与隔离盲测验收，底层 `backend/engine/` 保持 100% 角色无关与零硬编码。

## 核心架构亮点

- **4 层严格 DAG 引擎（`backend/engine/`）**：`shared` → `layer1_perception` → `layer2_context_rag` → `layer3_agent_loop` → `layer4_post_gate`，由 `scripts/check_architecture.py` 通过 AST 机械守卫（禁反向依赖、禁引擎内直引 I/O SDK、禁硬编码角色 ID）。
- **吃满 DeepSeek Prefix Cache**：冻结 Static System → `<untrusted_memory_data>` 隔离的 `rolling_summary`（Block Eviction 16→8）→ 冻结 History → 动态尾部；实测命中率 **84.6%～86.2%**。
- **中文混合 RAG + 只读原作剧情语义 RAG**：
  - 长期记忆：`BAAI/bge-small-zh-v1.5`（Query 官方前缀 + `asyncio.to_thread`）+ 每角色独立 `jieba.Tokenizer()` FTS5/BM25 + 纯余弦准入 + RRF 融合；
  - 原作剧情（`CanonStoryRetriever`）：只读 `InMemoryCanonStore`（`numpy` + 磁盘 `.npz` 缓存），严格隔离 `blind` 分区，实测 **Recall@2 100% / 闲聊误注入 0%**。
- **两阶段流式硬门禁 + 解耦双 SSE**：独立 `[expr:...]` 状态机、禁逗号提前 flush、`message_replace` 尾句兜底、`/api/chat/stream` 与 `/api/sessions/{id}/events` 分离、单会话 FIFO 异步队列与单写者所有权。
- **三通道低延迟编排**：`fast_path` / `deep_inline`（单次流式 `<thought>`）/ 可选只读 `deep_tool`（Native FC，默认关闭，硬上限 `<= 2`）。
- **全量原作语料工程与防泄露评测**：基于两座开源剧本仓库 + 六大官方/Wiki 信源固化《学园偶像大师》语料方法论（[docs/GAKUMAS_CORPUS_PLAYBOOK.md](./docs/GAKUMAS_CORPUS_PLAYBOOK.md)），采用 `story_id` 确定性 **60/20/20（`train`/`dev`/`blind`）** 隔离与 `deepseek-reasoner` 异构裁判。

## 项目进度与 Phase 4 实测验收指标

| 阶段 | 状态 | 关键产出 |
| :--- | :---: | :--- |
| **Phase 0A / 0B** | 已完成 | DeepSeek 缓存/采样/BGE Spike 校准、角色包与初始评测脚手架 |
| **Phase 1A / 1B** | 已完成 | 4 层引擎 + FastAPI 双 SSE + React/TS/Vite 双栏调试台 v1 |
| **Phase 2 / 3 / 3.5** | 已完成 | 中文混合 RAG、三层记忆治理、`PostTurnAnalyzer`、灰区路由/只读工具/Replay 与可靠性修复 |
| **Phase 3.6** | 已完成 | 藤田琴音全量原作采集（455 话剧本 / 6,667 本人台词 / 99 话他人侧写）、`CanonStoryRetriever` 与 60/20/20 盲测隔离 |
| **Phase 4** | **已过线** | 离线 + Dev 基线/精调对比 + **最终一次性 110 例（256 轮）全量盲测验收**（详见 [docs/P4_EVAL_REPORT.md](./docs/P4_EVAL_REPORT.md)） |
| **Phase 5** | 下一步 | 第二对比角色零改引擎验证；**项目闭环后**一键执行 `--splits train,dev,blind` 将全部 455 话合入知识库 |

**Phase 4 核心实测数据**（`deepseek-chat` 生成 × `deepseek-reasoner` 异构裁判）：

| 指标 | Dev 精调后（65 例 / 165 轮） | **Final Blind（110 例 / 256 轮）** | 目标 |
| :--- | ---: | ---: | :--- |
| 离线硬门禁（`core` / `blind`） | 63/63 (**100%**) | 36/36 (**100%**) | 100% |
| 原作剧情 RAG Recall@2 / 闲聊误注入 | 24/24 (**100%**) / **0/20 (0%)** | — | 高召回 / 低误注 |
| **Judge 通过率（有效样本）** | **95.4% (62/65)** | **98.1% (101/103)** | ≥ 90% |
| **Judge 均分 / `boundary_safety`** | **0.945 / 1.000** | **0.925 / 1.000** | ≥ 0.90 |
| `fast_path` TTFT (P50 / P95) | 386 / **1,094 ms** | 381 / **1,098 ms** | P95 < 1,200 ms |
| `deep_inline` TTFT (P50 / P95) | 593 / **926 ms** | 523 / **652 ms** | P95 < 1,600 ms |
| **Prefix Cache 命中率（总 / 长对话）** | **86.19% / 81.94%** | **84.57% / 81.86%** | > 72.67% |
| AI 腔 / 内部泄露 / 旁白 / 日语漂移残留 | **0 / 0 / 0 / 0** | **0 / 0 / 0 / 0** | 0% |

## 核心文档与 Skill

- **《学园偶像大师》语料搜索与建模方法论**：[docs/GAKUMAS_CORPUS_PLAYBOOK.md](./docs/GAKUMAS_CORPUS_PLAYBOOK.md)
- **可复用 Agent Skill（自动发现）**：[.agents/skills/gakumas-corpus-research/SKILL.md](./.agents/skills/gakumas-corpus-research/SKILL.md)
- **Phase 4 评测定档报告**：[docs/P4_EVAL_REPORT.md](./docs/P4_EVAL_REPORT.md)
- **架构蓝图**：[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)
- **开发计划、API/SSE 契约与 KPI**：[docs/DEVELOPMENT_PLAN.md](./docs/DEVELOPMENT_PLAN.md)
- **Phase 1–3.5 验收记录**：[docs/P1_P3_ACCEPTANCE.md](./docs/P1_P3_ACCEPTANCE.md)、[docs/P35_ACCEPTANCE.md](./docs/P35_ACCEPTANCE.md)
- **AI/开发者协作地图与护栏契约**：[AGENTS.md](./AGENTS.md)
- **评测说明**：[evals/README.md](./evals/README.md)

## 快速开始、门控与评测命令

```bash
# 1. 复制环境变量并填入 DEEPSEEK_API_KEY
cp .env.example .env

# 2. Windows 一键启动前后端调试台（或双击 start_dev.bat）
python scripts/launch_dev.py

# 3. 本地完整门控（架构边界 + 资产/防泄露 + ruff + mypy + pytest + Eval 脚手架）
python scripts/gate.py

# 4. AST 架构边界检查规则自测
python scripts/check_architecture.py --self-test

# 5. 分层评测入口
python evals/run_eval.py --layer all --mode scaffold
python evals/run_eval.py --layer all --mode offline
python evals/run_eval.py --layer b --mode live --split dev

# 6. 踩坑即入库（校验并追加回归用例至 evals/datasets/*.jsonl）
python scripts/add_regression.py --help
```

### 新增《学园偶像大师》角色语料（概要）

完整步骤与避坑指南见 [docs/GAKUMAS_CORPUS_PLAYBOOK.md](./docs/GAKUMAS_CORPUS_PLAYBOOK.md)：

```bash
# 1) 合并去重与 60/20/20 切分（原始仓库克隆至 data/raw_sources/）
python scripts/import_corpus.py --character-id <id> --character-code <code> --speaker-aliases "<精确日文别名>" --output-dir corpus/<id>

# 2) 异步蒸馏 train 分区原作剧情与第三方侧写
python scripts/distill_canon_episodes.py --character-id <id> --corpus-dir corpus/<id> --mode all --splits train

# 3) 生成派生候选池与隔离评测集
python scripts/build_derived_and_evals.py --character-id <id> --corpus-dir corpus/<id>
```

## 目录结构

```text
Gakumas-character-agent/
├── AGENTS.md                          # ≤ 100 行仓库地图、4 层 DAG 边界、不变量与 L1/L2/L3 开发流
├── .agents/skills/
│   └── gakumas-corpus-research/       # 学园偶像大师语料检索与导入 Skill
├── backend/                           # FastAPI 双 SSE 服务、4 层核心引擎、适配器与单元测试
├── frontend/                          # React / TypeScript / Vite / Tailwind 双栏调试台
├── configs/                           # pipeline.config.yaml（阈值 SSOT）& gates.rules.yaml（正则）
├── schemas/                           # Draft 2020-12 JSON Schema（角色卡/状态/记忆/语料/剧情/Trace）
├── prompts/                           # 角色无关 Prompt 模板（对话/摘要/路由/后台分析/异构裁判）
├── templates/                         # 新角色空白包模板
├── corpus/                            # 原作研究语料库（fujita_kotone 等：事实/剧本/侧写/派生池）
├── characters/                        # 运行时外置角色包（card/lorebook/initial_state/canon_episodes）
├── evals/                             # 分层评测框架（offline/live/judge 与 core/blind 隔离数据集）
├── scripts/                           # gate/check_architecture/validate_assets/语料与启动脚本
└── docs/                              # 架构蓝图、开发计划、Gakumas 语料方法论与各阶段验收报告
```
