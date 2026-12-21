# Layer 3: Bounded Agent Loop & Tool Registry

## 职责
- `ToolRegistry`
  - 注册并安全执行只读/受限工具：`search_memory`、`lookup_lore`、`get_world_context`、`propose_state_delta`。
- `BoundedAgentLoop.run(context_bundle, router_decision, retry_feedback?) -> CandidateResponse`
  - 严格执行 `max_steps` 上限（默认 `<= 2`）。
  - **Phase A（Inner Monologue / Planner）**：生成隐藏内心独白，必要时执行受限工具调用。
  - **Phase B（Dialogue Generator）**：基于干净上下文 + 内心独白 + 角色 Few-shot 生成最终台词与 `[expr:...]` 标签。

## 输入 / 输出契约
- Prompt 模板：`prompts/inner_monologue.md`、`prompts/dialogue_generator.md`
- 配置文件：`configs/pipeline.config.yaml` (`agent_loop`)
- Trace 字段：`turn_trace.agent_loop`
