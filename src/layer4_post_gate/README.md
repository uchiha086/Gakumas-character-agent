# Layer 4: Output Hard Gate, Retry Control & Async Post-Processing

## 职责
- `PostGate.validate(candidate_output, character_card, rules, use_critic) -> PostGateResult`
  - **同步确定性门禁**：检查 AI 腔黑名单、内部标签泄露、字数上限、表情标签格式。
  - **同步 Critic 门禁（可选）**：调用轻量模型执行 OOC 检查。
  - 不通过且 `retries < max_retries` 时，返回 `fix_instruction` 触发 Layer 3 重写；超限则触发安全降级（规则清洗或 `character_card.fallback_lines`）。
- `AsyncPostProcessor.enqueue(turn_payload)`（后台非阻塞）
  - 抽取新情景记忆并去重入库。
  - 结算状态机（mood / affection / scene / rolling_summary）。
  - 异步 OOC 复盘，必要时写入 `state.next_turn_anchor`。
  - 持久化 `TurnTrace`。

## 输入 / 输出契约
- Prompt 模板：`prompts/critic_gate.md`、`prompts/memory_extractor.md`
- 配置文件：`configs/gates.rules.yaml`、`configs/pipeline.config.yaml`
- Trace 字段：`turn_trace.post_gate`
