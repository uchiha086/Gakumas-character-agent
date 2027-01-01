# Gakumas-character-agent

**v3.0 开放域聊天**：保留《学园偶像大师》角色的原作知识、语气、心情、好感度与长期记忆。默认称你，不预设角色正在何处、正在做什么。支持按需联网核实、群聊分人记忆与增量气泡。详见 [架构](docs/ARCHITECTURE.md)、[V3 验收](docs/V3_EVAL_REPORT.md)。

**开发进度**　[琴音 v4.3 四模型实测](docs/V43_DIALOGUE.md) · [琴音 v4.2 四版私聊盲测](docs/V42_PRIVATE_DIALOGUE.md) · [琴音 v4.1 日系私聊开发与盲测](docs/V41_PRIVATE_VOICE.md) · [琴音 v4.0 私聊 20 组新话题盲测](docs/V4_PRIVATE_TRANSFER.md) · [前轮私聊实测与修复](docs/V4_PRIVATE_EXPERIENCE.md) · [v4.0 本地开发交付与复跑](docs/V4_IMPLEMENTATION.md) · [开发计划](docs/V4_DEVELOPMENT_PLAN.md) · [验收手册](docs/V4_ACCEPTANCE.md)。当前版本支持私聊候选回放、会话代次、QQ 分段确认和失败恢复。正式 QQ 试用与发布仍需独立证据。

## 核心架构亮点

- **4 层严格 DAG 引擎（`backend/engine/`）**：`shared` → `layer1_perception` → `layer2_context_rag` → `layer3_agent_loop` → `layer4_post_gate`，由 `scripts/check_architecture.py` 通过 AST 机械守卫（禁反向依赖、禁引擎内直引 I/O SDK、禁硬编码角色 ID）。
- **DeepSeek 前缀缓存**采用冻结的系统提示、隔离的滚动摘要、历史和动态尾部。私聊现在采用 [48→24 分块摘要](docs/QQ_CONTEXT_UPGRADE_20261228.md)。历史命中率 **84.6%～86.2%** 来自旧窗口，新配置尚待实测。
- **中文混合 RAG + 只读原作剧情语义 RAG**：
  - 长期记忆：`BAAI/bge-small-zh-v1.5`（Query 官方前缀 + `asyncio.to_thread`）+ 每角色独立 `jieba.Tokenizer()` FTS5/BM25 + 纯余弦准入 + RRF 融合；
  - 原作剧情（`CanonStoryRetriever`）：只读 `InMemoryCanonStore`（`numpy` + 磁盘 `.npz` 缓存）；历史盲测闭环后，生产库已包含 455 话，不能再将同源题当作未见盲测。
- **两阶段流式硬门禁 + 解耦双 SSE**：独立 `[expr:...]` 状态机、禁逗号提前 flush、`message_replace` 尾句兜底、`/api/chat/stream` 与 `/api/sessions/{id}/events` 分离、单会话 FIFO 异步队列与单写者所有权。
- **三通道低延迟编排**：`fast_path` / `deep_inline`（单次流式 `<thought>`）/ 可选只读 `deep_tool`（Native FC，默认关闭，硬上限 `<= 2`）。
- **全量原作语料工程与防泄露评测**：基于两座开源剧本仓库 + 六大官方/Wiki 信源固化《学园偶像大师》语料方法论（[docs/GAKUMAS_CORPUS_PLAYBOOK.md](./docs/GAKUMAS_CORPUS_PLAYBOOK.md)），采用 `story_id` 确定性 **60/20/20（`train`/`dev`/`blind`）** 隔离与 `deepseek-reasoner` 异构裁判。

## 历史进度与 Phase 4 实测验收指标

以下数据沿用阶段报告。合库后的旧 blind 集仅供回归，当前独立评测见 [评测说明](evals/README.md)。

| 阶段 | 状态 | 关键产出 |
| :--- | :---: | :--- |
| **Phase 0A / 0B** | 已完成 | DeepSeek 缓存/采样/BGE Spike 校准、角色包与初始评测脚手架 |
| **Phase 1A / 1B** | 已完成 | 4 层引擎 + FastAPI 双 SSE + React/TS/Vite 双栏调试台 v1 |
| **Phase 2 / 3 / 3.5** | 已完成 | 中文混合 RAG、三层记忆治理、`PostTurnAnalyzer`、灰区路由/只读工具/Replay 与可靠性修复 |
| **Phase 3.6** | 已完成 | 藤田琴音全量原作采集（455 话剧本 / 6,667 本人台词 / 99 话他人侧写）、`CanonStoryRetriever` 与 60/20/20 盲测隔离 |
| **Phase 4** | **已过线** | 离线 + Dev 基线/精调对比 + **最终一次性 110 例（256 轮）全量盲测验收**（详见 [docs/P4_EVAL_REPORT.md](./docs/P4_EVAL_REPORT.md)） |
| **Phase 5** | 已完成 | 第二角色有村麻央、455 话全量合库 |
| **V3** | 见实测 | 开放域聊天、实时资料、气泡增量、发言人记忆及数据库迁移 |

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

[文档导航与版本对照](docs/README.md)

- **《学园偶像大师》语料搜索与建模方法论**：[docs/GAKUMAS_CORPUS_PLAYBOOK.md](./docs/GAKUMAS_CORPUS_PLAYBOOK.md)
- **可复用 Agent Skill（自动发现）**：[.agents/skills/gakumas-corpus-research/SKILL.md](./.agents/skills/gakumas-corpus-research/SKILL.md)
- **Phase 4 评测定档报告**：[docs/P4_EVAL_REPORT.md](./docs/P4_EVAL_REPORT.md)
- **架构蓝图**：[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)
- [现行开发计划](./docs/V4_DEVELOPMENT_PLAN.md) · [放行条件与评测预算](./docs/V4_ACCEPTANCE.md) · [v3 阶段记录](./docs/DEVELOPMENT_PLAN.md)
- **Phase 1–3.5 验收记录**：[docs/P1_P3_ACCEPTANCE.md](./docs/P1_P3_ACCEPTANCE.md)、[docs/P35_ACCEPTANCE.md](./docs/P35_ACCEPTANCE.md)
- **AI/开发者协作地图与护栏契约**：[AGENTS.md](./AGENTS.md)
- **评测说明**：[evals/README.md](./evals/README.md)

## 快速开始、门控与评测命令

以下命令从仓库根目录执行。只支持 Python 3.12（本机 3.12.4），另需 Node.js 和 npm。建议先激活干净的 3.12 虚拟环境。首次安装使用锁文件，已有依赖时 npm ci 会重建 frontend/node_modules。

```powershell
python --version
python -m pip install -e ".[backend,dev,qq]"
npm --prefix frontend ci
python scripts/check_architecture.py --self-test
python scripts/gate.py
python evals/run_voice_bench.py --mode scaffold
python -m evals.run_holdout
```

安装约束采用本地已验证的 OpenAI SDK 与 HTTPX 组合。Windows x64 固定 ONNX Runtime 1.20.1，本机在 1.32.0 导入原生模块时异常退出。其他平台需要单独验证。

完整门控需要前端依赖及本地 BGE。首次获取模型可能需要网络，离线环境请预置与配置匹配的 FastEmbed 缓存到 `data/models/`。评测使用本地临时库，无需复制聊天记录或密钥。视觉匹配另需参考索引与模型，详见 [QQ 指南](docs/QQ_BOT_GUIDE.md)。门控不含付费在线评测。

### 启动真实聊天

首次使用可选择 [OpenCode Only](docs/OPENCODE_ONLY.md)，或在本地 `.env` 中填写 `DEEPSEEK_API_KEY`。QQ 后台在「运行维护 → 模型与 API」切换模式。不要覆盖已有配置。生成和外部服务可能产生费用。

[v4.5 多源联网与验收](docs/V45_FUSION_SEARCH.md) 支持独立切换免费、官方、融合和深度研究。默认跟随原有设置。选择付费搜索后，OpenCode Only 仍然用 OpenCode 跑模型，检索和网页读取会另外使用官方 DeepSeek 工具。

[v4.8 联网回答的事实检查](docs/V48_WEB_RELIABILITY.md) 提供五档开关，分开显示查询、读页、证据送达、回复核验与投递结果。

[v4.6 群聊表情与真实记录回放](docs/V46_GROUP_STICKERS.md) 支持先图后文、文字后配图和独立回应。可以在[表情工坊](docs/QQ_STICKERS.md)查看命中、跳过和发送失败的原因。

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# 填好密钥后启动前后端
python scripts/launch_dev.py
# 仅启动后端时改用下行
python -m uvicorn backend.app.main:create_app --factory --workers 1
```

调试台仅供本地开发。需要记录回归用例时运行 `python scripts/add_regression.py --help`。评测口径与在线成本确认见 [评测说明](evals/README.md)。

### 新增《学园偶像大师》角色语料（概要）

完整步骤与避坑指南见 [docs/GAKUMAS_CORPUS_PLAYBOOK.md](./docs/GAKUMAS_CORPUS_PLAYBOOK.md)：

```bash
# 1) 合并去重与 60/20/20 切分（原始仓库克隆至 data/raw_sources/）
python scripts/import_corpus.py --character-id <id> --character-code <code> --speaker-aliases "<精确日文别名>" --output-dir corpus/<id>

# 2) 异步蒸馏 train 分区原作剧情与第三方侧写
python scripts/distill_canon_episodes.py --character-id <id> --corpus-dir corpus/<id> --mode all --splits train

# 3) 仅预览派生候选和行为数据，题库需单独选择并授权，见 docs/GAKUMAS_CORPUS_PLAYBOOK.md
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
