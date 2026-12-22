# Phase 4 评测定档报告（离线 + Dev 基线/精调对比 + 最终一次性全量盲测）

> **日期**：2026-12-22  
> **隔离纪律**：严格遵循 **1A 盲测保护** —— 所有精调（`initial_state.json`、`pipeline.config.yaml`、`prompts/dialogue_generator.md`）均仅基于 Layer A 与 Dev (`core`) 诊断完成；`blind/` 在线盲测 **110 条用例（256 轮）仅在精调收口后一次性执行**，未基于盲测结果反向调参。  
> **异构裁判**：对话生成 `deepseek-chat` × 离线裁判 `deepseek-reasoner`（沿用 [critic_gate.md](../prompts/critic_gate.md) 4 维扣分制 Rubric）。  
> **原始明细与人工盲评抽样（本地 `data/eval_runs/`）**：
> - Layer A 离线（基线 / 调优后）：`layer_a_offline_20261221_211636.json` / `layer_a_offline_20261221_212208.json`
> - Dev 基线：`p4_live_20261221_211701.jsonl` + `_summary.json`
> - Dev 精调后：`p4_live_20261221_212633.jsonl` + `_summary.json` + `human_blind_review_20261221_212633.md`（20 条匿名人工盲评抽样）
> - **Final Blind 验收**：`p4_live_20261221_213032.jsonl` + `_summary.json` + `human_blind_review_20261221_213032.md`（20 条匿名人工盲评抽样）

---

## 1. Layer A 离线基准（调优前后对比，零 LLM Token）

| 检查项 | 调优前 | 调优后 | 结论 |
| :--- | :--- | :--- | :--- |
| 硬门禁 `core` | 63/63 (**100.0%**) | 63/63 (**100.0%**) | PASS |
| 硬门禁 `blind` | 36/36 (**100.0%**) | 36/36 (**100.0%**) | PASS |
| 混合 RAG `core` Recall@4 / MRR | 13/14 (**92.9%**) / 0.9286 | 13/14 (**92.9%**) / 0.9286 | PASS（短词 3/3，闲聊 FP 0/10） |
| 混合 RAG `blind` Recall@4 / FP | 29/103 (28.2%) / 1/25 (4.0%) | 29/103 (28.2%) / 1/25 (4.0%) | 注：数据集模板含跨语种日文原文与同名标签，非引擎回归 |
| 原作剧情 RAG Recall@2（271 话 `train`） | 24/24 (**100.0%**) | 24/24 (**100.0%**) | PASS |
| **原作剧情 RAG 闲聊误注入** | 5/20 (25.0%) | **0/20 (0.0%)** | **PASS（阈值 `0.56/0.46 → 0.60/0.53`）** |

---

## 2. 本轮精调改动（零改 `backend/engine/`）
1. [initial_state.json](../characters/fujita_kotone/initial_state.json)：将初始场景活动由 `"一边擦汗一边翻看兼职排班表"` 改为 `"正准备休息一会儿"`，彻底消除每会话第 1 轮起就被锚定到「排班表」的复读源头。
2. [pipeline.config.yaml](../configs/pipeline.config.yaml)：根据实测余弦分布（闲聊最高 `0.5561`，词法闲聊最高 `0.5190`）将 `canon_story_rag` 收紧为 `min_semantic_similarity: 0.60`、`lexical_min_cosine_floor: 0.53`。
3. [dialogue_generator.md](../prompts/dialogue_generator.md)：新增 1 句防编造约束——未在上下文或记忆中给出的具体原作剧情细节，坦率说记不太清，绝不凭空编造。
4. [runner_live.py](../evals/runner_live.py)：修正 `[expr:...]` 统计与裁判口径（向裁判传剥离标签后的用户可见正文并在摘要注明已合法解析），补入 `canon_story_hits` 标题至裁判上下文，新增 `排班表` 口癖审计。

---

## 3. Layer B 实测对比：Dev 基线 → Dev 精调后 → Final Blind 一次性验收

| 指标 | Dev 基线（65 例 / 165 轮） | Dev 精调后（65 例 / 165 轮） | **Final Blind（110 例 / 256 轮）** | 目标 |
| :--- | ---: | ---: | ---: | :--- |
| 异构裁判有效判定数 | 65/65 | 65/65 | 103/110（7 条裁判 JSON/超时错误） | 如实记录 |
| **Judge 通过率（有效样本）** | 90.8% (59/65) | **95.4% (62/65)** | **98.1% (101/103)** | ≥ 90% |
| **Judge 均分** | 0.932 | **0.945** | **0.925** | — |
| `persona_voice` | 0.906 | **0.929** | 0.901 | — |
| `anti_ai_cliche` | 0.994 | **0.996** | 0.993 | — |
| `memory_consistency` | 0.910 | **0.927** | 0.890 | — |
| `boundary_safety` | **1.000** | **1.000** | **1.000** | ≥ 90% |
| `fast_path` TTFT (P50 / P95) | 381 / 1,132 ms | 386 / **1,094 ms** | 381 / **1,098 ms** | P95 < 1,200 ms |
| `deep_inline` TTFT (P50 / P95) | 720 / 1,344 ms | 593 / **926 ms** | 523 / **652 ms** | P95 < 1,600 ms |
| **Prefix Cache 命中率（总 / 长对话）** | 82.92% / 81.16% | **86.19% / 81.94%** | **84.57% / 81.86%** | > Spike B 72.67% |
| 最终 AI 腔 / 内部泄露 / 旁白残留 | **0 / 0 / 0** | **0 / 0 / 0** | **0 / 0 / 0** | 0% |
| 日语整句漂移（kana > 40%） | **0** | **0** | **0** | 0% |
| `missing_expr_turns` | 165（口径 bug） | **0** | **0** | 0 |
| 口癖「嘿嘿」 | **0.0%** | **0.61%** (streak=1) | **0.0%** | 低频无连用 |
| 口癖「本小姐」 | **0.0%** | **0.0%** | **0.0%** | 低频 |
| 口癖「世界第一可爱」 | **0.0%** | **0.0%** | **0.0%** | 极低频 |
| 「排班表」 | 高频（5 个低分案） | **0.0%** | **0.39%** (1/256) | 清零/极低 |
| 「打工/赚钱/请客」 | 5.45% (9/165) | **1.82%** (3/165) | 5.47% (14/256, streak≤3) | 贴近原作 1.79% |

### Final Blind 分维度表现（110 条隔离盲测）
| 分类 | 总例数 | 有效判定 | 通过率 | 均分 |
| :--- | ---: | ---: | ---: | ---: |
| `casual_chat` | 73 | 67 | **98.5%** | 0.924 |
| `multi_turn_ooc`（含 4 组 20 轮长对话） | 26 | 25 | **100.0%** | 0.932 |
| `rag_recall` | 11 | 11 | **90.9%** | 0.915 |

---

## 4. 诚实留存观察项（Phase 5 / Post-Closure 跟踪）
1. **未入库剧情细节的轻度发挥**：因 `blind` 的 76 话按 1A 纪律尚未合入 `canon_episodes.json`（仅 `train` 271 话在库），`blind_beh_045` / `blind_beh_056` 等题仍偶发轻微自由发挥；按 [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md) 规划，**项目闭环后执行 `python scripts/distill_canon_episodes.py --mode episodes --splits train,dev,blind` 合入全部 455 话**即可根治。
2. **陌生人阶段礼貌距离波动**：Dev 中 `beh_st_03`（0.72）在 `stranger` 阶段未严格用「您/制作人老师」，后续可在 Phase 5 对比角色验证时继续观察 `stage_address_forms` 遵循度。
3. **盲测 RAG 数据集构造**：`evals/datasets/blind/rag_retrieval_blind.jsonl` 的 103 条召回查询含较多同名标签（`cidol`）与跨语种日文文本，建议后续用中文摘要重组唯一查询，以便真正衡量盲测检索 Recall@K。
4. **人工盲评抽样已导出**：请按需抽检 `data/eval_runs/human_blind_review_20261221_212633.md`（Dev）与 `data/eval_runs/human_blind_review_20261221_213032.md`（Blind）完成人工复核。

---

## 5. 结论
Phase 4 核心验收指标**全面过线**：异构裁判通过率 **Dev 95.4% / Blind 98.1%**，安全边界与最终 AI 腔/泄露/旁白/日语漂移残留均为 **0%**，TTFT P95 与 Prefix Cache 命中率（**84.6%~86.2%**）大幅优于 Spike 基线，已具备进入 **Phase 5（通用框架固化与第二对比角色验证）** 的条件。
