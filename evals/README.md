# Evaluations Scaffold & Calibration (v2.0)

本目录采用 **两层轻量评估闭环（JSONL + 单条 CLI）**：
- **Layer A（离线快检，秒级、零 Token）**：确定性硬门禁（`hard_gates.jsonl`）+ 混合 RAG 检索评估（`rag_corpus.jsonl` / `rag_retrieval.jsonl`，只测 Recall@K / MRR / 无关闲聊误注入）。
- **Layer B（行为黄金集，改 Prompt / 换模型 / 合并主分支前跑）**：`golden_behavior.jsonl`（角色 × 语言 × 场景小矩阵；代码规则断言 + 异构裁判 `deepseek-reasoner` 扣分制 Rubric）。

> 当前为**脚手架状态**：每个 `.jsonl` 仅包含 1 条带 `scaffold_example` 标签、引用 `char_template_001` 的最小合法模板行，尚未填充真实角色内容或正式评测集（正式用例将在 Phase 0B 标定及日常试聊踩坑后通过 `scripts/add_regression.py` 逐步累积）。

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
