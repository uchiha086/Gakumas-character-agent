# VOICE_ROUTE_DECISION — G1 语气路线裁决报告

- 生成时间：2026-12-23T06:44:16.305079+00:00
- 数据集：`evals/datasets/voice_ab_holdout.json`（40 题 × 8 类，独立新题）
- 人类匿名盲评（主判据）：每臂对比 B1 共 40 对，L/R 随机互换，附 15 对隐藏复评。
- 辅助 LLM 裁判：未作为通过依据（未提供跨家族裁判凭据时不引用同族裁判分）。
- **G1 裁决结果**：**LOCK_SINGLE_STAGE (A0)**

## 预写死阈值与实得指标

| 单阶段臂 | 人类胜率(胜+0.5平) | OOC 率 vs B1 OOC 率 | TTFT P50 优势(ms) | 提示 token 降幅 | 自一致率 | 是否全达标 |
|---|---:|---|---:|---:|---:|---|
| A0 | 56.2%（要求 ≥45%） | 7.5% vs 12.5% | 618.5（要求 ≥250ms） | 35.6%（要求 ≥15%） | 1.0 | True |
| A1 | 55.0%（要求 ≥45%） | 7.5% vs 2.5% | 632.5（要求 ≥250ms） | 32.7%（要求 ≥15%） | 0.6667 | False |
| A2 | 32.5%（要求 ≥45%） | 2.5% vs 5.0% | 623.0（要求 ≥250ms） | 33.8%（要求 ≥15%） | 0.6667 | False |

## 各臂原始生成指标

| 臂 | 样本数 | 可见 TTFT P50 (ms) | P95 (ms) | 平均提示 tokens | 二阶段改写占比 |
|---|---:|---:|---:|---:|---:|
| A0 | 40 | 398.0 | 562.0 | 2587.2 | 0.0 |
| A1 | 40 | 384.0 | 534.0 | 2706.6 | 0.0 |
| A2 | 40 | 393.5 | 574.0 | 2662.4 | 0.0 |
| B1 | 40 | 1016.5 | 1417.0 | 4019.6 | 1.0 |

## 原始数据与密钥路径
- 生成原始行：`C:\Users\user\Desktop\anime-character-agent\data\voice_route_ab/gen_rows.json`
- 汇总指标：`C:\Users\user\Desktop\anime-character-agent\data\voice_route_ab/gen_metrics.json`
- 盲评结果与密钥：`C:\Users\user\Desktop\anime-character-agent\data\voice_route_ab/g1_decision.json`
- 模型随机性说明：每题采样存在随机波动，胜率差异小于 ±5pp 时不视为显著差距。
