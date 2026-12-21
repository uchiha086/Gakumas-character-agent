# Layer 1: Perception, Pre-Gate & Router

## 职责
- `PreGate.check(user_input, rules) -> PreGateResult`
  - 确定性规则校验：输入长度截断、Prompt 注入检测、安全合规拦截。
  - 命中注入时返回 `deflect_in_character = true`，不中断戏内体验。
- `IntentRouter.route(user_input, recent_history, pre_gate_result) -> RouterDecision`
  - 决定本轮是否需要开启 Episodic RAG、Lorebook、Tool Loop、Sync Critic。

## 输入 / 输出契约
- 配置文件：`configs/gates.rules.yaml`
- Prompt 模板：`prompts/router.md`
- Trace 字段：`turn_trace.pre_gate`、`turn_trace.router_decision`
