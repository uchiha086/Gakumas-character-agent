# Layer 3: 3-Lane Generator & Native Tool Loop (Spec v2.0)

> 注：本目录保存**设计规格契约**；正式 Python 实现统一落地于 `backend/engine/layer3_agent_loop/`。

## 职责
- **`fast_path`**：单次流式 `deepseek-chat` 调用，直接生成 `[expr:<tag>]台词`（target TTFT `< 1.2s`）。
- **`deep_inline`**：合并原 3A/3B 为单次流式 `deepseek-chat` 调用，先生成 `<thought>1~3句内心独白</thought>` 再生成 `[expr:<tag>]台词`（流解析器截留 `<thought>` 仅进 Trace / `thought_complete`，target TTFT `< 2.0s`）。
- **`deep_tool`**：使用 **OpenAI 原生 Function Calling**（`prompts/tool_planner.md`，仅暴露只读工具 `search_memory`、`lookup_lore`、`get_world_context`；**已移除 `propose_state_delta`**），默认 `max_tool_steps: 1`（硬上限 `2`），观测结果注入最终 `user` 尾部后流式生成。
- 统一透传 `stream_options={"include_usage": True}` 与各槽位采样参数（支持角色卡 `sampling_overrides`）；捕获上游 `HTTP 400 Content Exists Risk` 降级至 `moderation_fallback_lines`。

## 契约关联
- Prompt：`prompts/dialogue_generator.md`、`prompts/tool_planner.md`
- 配置：`configs/pipeline.config.yaml` (`sampling` / `agent_loop` / `llm_provider`)
- Trace 字段：`agent_loop`、`cache_metrics`
