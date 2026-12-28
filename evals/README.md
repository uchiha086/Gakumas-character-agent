# Evaluations Scaffold & Calibration (v2.0)

v4 入口见[工程验证](../docs/V4_IMPLEMENTATION.md)和[独立评测与发布](../docs/V4_VOICE_RELEASE.md)。`run_v4_voice` 测当前卡，`run_v4_c2c` 测历史卡，`run_v4_faults` 用临时库回放投递，`run_v4_release` 校验真实证据。

> **口径说明（R0 起）**：`evals/datasets/blind/` 路径为兼容旧链接保留，其 **76 话检索语料/用例早已合入生产角色库与训练侧语料**，不再是独立盲测留出集。所有离线报告与 `run_eval.py` 摘要统一将该套件打印为 **`legacy_blind_merged`（合库回归集）**。真正独立的新留出集见后续 `evals/datasets/holdout/`（R4 建设）。

本目录采用 **两层轻量评估闭环（JSONL + 单条 CLI）**：
- **Layer A（离线快检，秒级、零 Token）**：确定性硬门禁（`hard_gates.jsonl`）+ 混合 RAG 检索评估（`rag_corpus.jsonl` / `rag_retrieval.jsonl`，只测 Recall@K / MRR / 无关闲聊误注入）。
- **Layer B（行为黄金集，改 Prompt / 换模型 / 合并主分支前跑）**：`golden_behavior.jsonl`（角色 × 语言 × 场景小矩阵；代码规则断言 + 异构裁判 `deepseek-reasoner` 扣分制 Rubric）。

> 当前 `core/` 与 `blind/`（`legacy_blind_merged`）均已填充正式回归与检索用例（原 76 话 blind 语料已合库）；独立留出盲测集需使用未合库的新建 `holdout/` 数据。日常试聊踩坑可通过 `scripts/add_regression.py` 累积用例。

## 当前 v4.0 验收入口

[验收手册](../docs/V4_ACCEPTANCE.md)末节列出可复跑的命令。群聊决策、日常开关和表情专项可不带历史库运行。接梗脚本需要本地历史，自动检查用临时库测试。`run_acceptance --offline-only` 的退出码针对离线范围，整体状态可能仍为 `incomplete`。

现用 rc2 用 `python -m evals.run_v4_voice --suite all --rag bge` 回放五组私聊与群聊控制及三段合成续聊。独立人评、G5 时延、G7 试用和回退记录统一由 `python -m evals.run_acceptance --v4-release <本地证据目录>` 核对。字段契约、构建指纹与完整示例见[私聊对照与发布证据](../docs/V4_VOICE_RELEASE.md)。

## v4.0 M1 私聊对照

M1 用[冻结的 rc1](../characters/fujita_kotone/experiments/m1_base_card.json)重建四组输入。[现用卡 rc2](../characters/fujita_kotone/character_card.json)及其[人物侧写](../docs/FUJITA_KOTONE_PORTRAIT.md)单独验证。复跑时同时核对 `provenance.config_revision`、`provenance.gate_revision`、`fixture_hash` 和各臂 `request_hash`。新配置下重放成功不代表首批输入仍相同。详见[工作树核验](../docs/V4_WORKTREE_AUDIT.md)。

从根目录运行 `python -m evals.run_v4_c2c --pairs pilot` 即可预览 T8、T10 的四组请求。默认不使用外部模型，完整 BGE 矩阵、已有实答、匿名投票与票据校验见 [M0 与 M1 报告](../docs/V4_M0_M1_REPORT.md)。每次单独指定在线选项都会产生新费用。开发样本与正式独立评测分开。

## 开发验收与隔离

以下命令从仓库根目录运行，全部无需在线生成。门控包含前端构建，首次执行前按[安装说明](../README.md)准备依赖与 BGE。

```powershell
python scripts/gate.py
python -m evals.run_holdout
python -m evals.run_acceptance --offline-only --character-id fujita_kotone
python -m evals.run_acceptance --offline-only --character-id arimura_mao
python -m evals.world_canon_eval
python evals/run_voice_bench.py --mode scaffold --reference-mode independent
python -m evals.input_fingerprint
```

- `python evals/run_holdout.py` 也可直接运行。四项离线指标不含真实回答的偏好回滚和语气区分度。干扰候选入围率不代表终稿错引率。
- 语气评测默认 `retrieval_assisted`。合库后 100 个参考故事样本中有 96 条原句可在同故事运行场景中找到。报告的 evidence_ids 反映实际注入，完整包成绩只能作检索辅助回归。
- `--reference-mode independent` 仅用于题库对应的琴音。临时目录只加载角色卡、初始状态、空知识库、语气锚点和通用配置及提示。预检拦截原句或参考故事 ID，运行时拒绝场景、剧情、世界知识、风格检索和联网证据。无法证明模型预训练未见相同内容。两种模式不能混做盲评。使用不同 label 保存结果，避免覆盖。
- scaffold 校验输入，注入假客户端的单测验证运行路径。真实在线运行需单独确认成本并显式传入 `--yes`。请勿将参考答案复制进角色资产。
- 留出和语气报告的 input_hashes 按目录记录输入，按相对路径和换行归一后的文件内容计算 SHA-256。可与 [B2 基线](../docs/B2_INPUTS.json) 对比。语气模式在相同的仓库输入上选择不同子集，报告需同时注明模式。外部缓存与模型文件不在这五组指纹内。

## 目录结构

```text
evals/
├── README.md
├── run_eval.py                              # 统一 CLI（scaffold / offline / live）
├── schemas/
│   ├── hard_gate_case.schema.json           # Layer A 硬门禁契约
│   ├── rag_corpus_doc.schema.json           # Layer A 检索语料契约
│   ├── rag_retrieval_case.schema.json       # Layer A 检索查询契约
│   └── behavior_case.schema.json            # Layer B 黄金行为契约
└── datasets/
    ├── hard_gates.jsonl                     # Layer A 门禁回归集（当前 1 条模板）
    ├── rag_corpus.jsonl                     # Layer A 检索语料（当前 1 条模板）
    ├── rag_retrieval.jsonl                  # Layer A 检索查询（当前 1 条模板）
    └── golden_behavior.jsonl                # Layer B 行为黄金集（当前 1 条模板）
```

## 常用命令

```bash
# 校验所有 JSONL Schema、唯一 ID 与 rag_retrieval -> rag_corpus 引用完整性
python evals/run_eval.py --layer all --mode scaffold

# 踩坑即入库（向对应 JSONL 追加 1 条通过 Schema 校验的回归用例）
python scripts/add_regression.py --help

# 待 Phase 1~4 backend/engine/ 落地后启用真实执行（当前会明确返回退出码 2）
python evals/run_eval.py --layer a --mode offline
python evals/run_eval.py --layer b --mode live
```

## Phase 0A / 0B 扩展计划（目标 48~60 条用例）

1. **Phase 0A 技术 Spike**：实测 `deepseek-chat` 采样参数、Prefix Cache 命中率、`BAAI/bge-small-zh-v1.5`（带官方 query 前缀）+ `jieba` 余弦分布曲线。
2. **Phase 0B 六维度黄金矩阵（48~60 条）**：
   - 防注入与存储型投毒（10 条）
   - AI 腔、动作旁白与白名单（8~10 条）
   - 日常闲聊零误注入（10 条）
   - 历史回忆、2 字词与相对时间（10 条）
   - 非对称状态门禁与时间衰减（8~10 条）
   - 多轮 OOC 稳定性与延迟/缓存压测（10+ 轮连续会话）
3. **诚实 KPI 区分**：
   - **流式模式**：首句缓冲门禁拦截率（目标 100%）+ `message_replace` 后最终落盘 AI 腔残留率（目标 0%）。
   - **非流式 / Eval 模式**：同步全量违禁泄露率（目标 0%）。
   - **异构裁判**：调用 `prompts/critic_gate.md` + `deepseek-reasoner` 按 4 维扣分 Rubric 评判，并抽检 10~15 条人工盲测复核。
