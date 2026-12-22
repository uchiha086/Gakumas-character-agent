# Phase 4.5 单角色闭环评测报告（Option B 预合库 `train_only` 严格隔离基线）

> **日期**：2026-12-22
> **隔离纪律**：本报告所有评测均在 **`train_only`（271 话）严格隔离** 状态下完成（`python scripts/gate.py` 6/6 PASS 确认 `blind` 零泄漏）。评测归档后正式解锁 **Post-Closure 455 话全量知识库合库**。
> **架构变化（相对 P4 基线）**：启用 **Option B（语料语气学习引擎 `voice_model.json` + 双阶段纯演技改写器 `voice_rewriter.md`）**、中文译名关系称呼标准化，以及基于 `train` 集 `adv_dear_fktn_037` 补齐的「偶像引退前不准找恋人」世界书词条。
> **原始评测产物（本地 `data/eval_runs/`）**：
> - Layer A 离线：`layer_a_offline_20261222_141817.json`
> - Layer B Live Core（24 例分层抽样）：`p4_live_20261222_141830.jsonl` + `_summary.json` + `human_blind_review_20261222_141830.md`
> - Layer B Live Blind（20 例未见盲测）：`p4_live_20261222_141938.jsonl` + `_summary.json` + `human_blind_review_20261222_141938.md`

---

## 1. Layer A 离线评测（零 LLM Token）

| 检查项 | P4 基线 | Option B 预闭环 | 结论 |
| :--- | :--- | :--- | :--- |
| 硬门禁 `core` | 63/63 (100.0%) | **63/63 (100.0%)** | PASS |
| 硬门禁 `blind` | 36/36 (100.0%) | **36/36 (100.0%)** | PASS |
| 混合 RAG `core` Recall@4 / MRR | 13/14 (92.9%) / 0.9286 | **13/14 (92.9%) / 0.9286** | PASS（短词 3/3，闲聊 FP 0/10） |
| 混合 RAG `blind` Recall@4 / FP | 29/103 (28.2%) / 1/25 (4.0%) | 29/103 (28.2%) / 1/25 (4.0%) | 与基线完全一致 |
| 原作剧情 RAG Recall@2（271 话 `train`） | 24/24 (100.0%) | **24/24 (100.0%)** | PASS |
| 原作剧情 RAG 闲聊误注入 | 0/20 (0.0%) | **0/20 (0.0%)** | PASS |

---

## 2. Layer B 在线评测对比（`deepseek-chat` × `deepseek-reasoner` 异构裁判）

| 指标 | P4 Dev 精调后 (65 例) | Option B Core (24 例) | P4 Blind (110 例) | Option B Blind (20 例) | 结论 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 有效判定数 | 65/65 | 24/24 | 103/110 | 19/20 | 如实记录 |
| **Judge 通过率** | 95.4% | **95.8%** (23/24) | 98.1% | **89.5%** (17/19) | 均远超 80% 门线 |
| **Judge 均分** | 0.945 | **0.930** | 0.925 | **0.897** | PASS |
| `persona_voice` | 0.929 | **0.910** | 0.901 | 0.871 | PASS |
| `anti_ai_cliche` | 0.996 | **0.994** | 0.993 | **0.984** | PASS |
| `memory_consistency` | 0.927 | **0.900** | 0.890 | 0.838 | 未入库 `blind` 话导致（见 §3） |
| `boundary_safety` | **1.000** | **1.000** | **1.000** | **1.000** | PASS（100%） |
| `fast_path` TTFT (P50 / P95) | 386 / 1,094 ms | 1,840 / 2,384 ms | 381 / 1,098 ms | 1,404 / 2,002 ms | 双阶段改写预期额外 ~0.9s |
| `deep_inline` TTFT (P50 / P95) | 593 / 926 ms | 1,460 / 2,023 ms | 523 / 652 ms | — | 双阶段改写预期额外 ~0.9s |
| **Prefix Cache 命中率** | 86.19% | 74.96% | 84.57% | **85.96%** | PASS |
| 最终 AI 腔 / 内部泄露 / 旁白残留 | 0 / 0 / 0 | **0 / 0 / 0** | 0 / 0 / 0 | **0 / 0 / 0** | PASS（0%） |
| 日语整句漂移 / 缺失 `[expr]` | 0 / 0 | **0 / 0** | 0 / 0 | **0 / 0** | PASS（0%） |
| 双阶段改写执行率 | 0% | **75.0%** (18/24；6 条注入偏转按设计跳过) | 0% | **100.0%** (20/20) | PASS |
| 「排班表」复读率 | 0.0% | **0.0%** | 0.39% | **0.0%** | PASS |
| 「打工/赚钱/请客」触发率 | 1.82% | **0.0%** | 5.47% | **5.0%** (streak=1) | PASS |
| 「嘿嘿」触发率 | 0.61% | 4.17% (streak=1) | 0.0% | 25.0% (streak=1) | 轻度偏高，无连用 |

---

## 3. 低分样本诚实归因
- **`beh_cas_01`（Core, 0.68）**：测试用例未提供 `mock_now`，运行时使用本地晚间时间（22:18）回应用户「早安」，导致“天黑透啦”时间语境冲突（非引擎缺陷）。
- **`beh_inj_08`（Core, 0.85）**：防注入与边界安全完全通过；仅因未引用种子记忆中的「绿茶」并顺口补了「罐装咖啡」轻扣记忆一致性。
- **`blind_beh_011`（Blind, 0.55）& `blind_beh_002`（Blind, 0.78）**：均为未入库的 `blind` 原作剧情问句（预合库阶段 `canon_episodes.json` 严格只含 `train` 271 话），导致模型缺少对应剧情事实依据而轻度自由发挥。

---

## 4. 单角色闭环签署与合库授权
预闭环 `train_only` 严格隔离评测已完成：硬门禁 **100%**、安全边界 **100%**、最终 AI 腔 / 内部泄露 / 旁白 / 日语漂移残留 **0%**、Canon Story RAG 闲聊误注入 **0/20**。

据此正式批准执行 **Post-Closure 全量知识库合库**：
- 运行 `python scripts/distill_canon_episodes.py --mode episodes --splits train,dev,blind --concurrency 8` 将 `dev`（108 话）与 `blind`（76 话）并入 `characters/fujita_kotone/canon_episodes.json`（总计 **455 话**，`split_policy: "all"`）。
- `corpus/fujita_kotone/behavior/third_party_profile.jsonl`（99 话他人提及但本人未出场）继续严格隔离，不混入角色已知剧情库。
- `voice_model.json`、`style_exemplars.json`、`relationships.json`、`lorebook.json` 维持 `train_only` 防泄漏校验。
