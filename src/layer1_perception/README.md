# Layer 1: Perception, Pre-Gate, Time-Delta & 3-Lane Router (Spec v2.0)

> 注：本目录保存语言无关的**设计规格契约**；正式 Python 实现统一落地于 `backend/engine/layer1_perception/`。

## 职责
- `PreGate.check(user_input, rules) -> PreGateResult`
  - 长度截断、扩充版防注入/改写模式匹配；命中返回 `deflect_in_character = true` 并强制升档 `deep_inline`。
- `TimeDeltaHook.evaluate(state, character_card, now, config) -> TimeDeltaResult`
  - 计算 `elapsed_seconds`、`gap_bucket`、`local_time_of_day`、`cross_day`。
  - 间隔超过 `mood_decay_hours` 时触发**情绪自然衰减**（回落至 `default_mood`）；跨天时结合 `daily_schedule` 触发**场景自动刷新**。
- `LaneRouter.route(user_input, recent_history, pre_gate_result, time_delta) -> RouterDecision`
  - **规则优先** -> **~15ms 本地 `fastembed` 预判**（替代盲调 Router LLM）-> **仅灰区调用 `prompts/router.md`**。
  - 输出三通道之一：`fast_path` / `deep_inline` / `deep_tool`。

## 契约关联
- 配置：`configs/gates.rules.yaml`、`configs/pipeline.config.yaml` (`routing` / `temporal_hook`)
- Prompt：`prompts/router.md`
- Trace 字段：`execution_path`、`time_delta`、`pre_gate`、`router_decision`
