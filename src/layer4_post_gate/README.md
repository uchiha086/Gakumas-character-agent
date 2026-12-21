# Layer 4: 2-Stage Streaming Gate, State Gate & Unified Async Analyzer (Spec v2.0)

> 注：本目录保存**设计规格契约**；正式 Python 实现统一落地于 `backend/engine/layer4_post_gate/`。

## 职责
- **两阶段流式硬门禁 + 尾句兜底（`StreamingPostGate`）**：
  - **Stage 1**：跨 Chunk 安全解析可选 `<thought>...</thought>`（安全上限 200 字）及 `[expr:<tag>]`（24 字节前瞻，异常直接降级默认表情不吞正文）。
  - **Stage 2**：正文缓冲（`min_body_chars: 24` 或句末标点 `。！？\n` 且 `>= 12` 字，**禁用逗号/波浪号提前 flush**）；校验 AI 腔黑名单（扣除角色 `post_gate_whitelist`）、内部标签泄露、`never_say` 与 `use_action_narration: false` 下的非法旁白；放流前拦截支持静默重试 1 次。
  - **Stage 3**：流结束后终检，极少数尾句严重违禁通过 SSE `message_replace` 原地替换气泡。
- **统一异步后处理分析器（`PostTurnAnalyzer`）**：
  - 低信息轮次（早安/哈哈/嗯嗯）0 成本跳过。
  - 合并原 Memory Extractor + State Updater + Async OOC Review 为**单次 JSON LLM 调用**（`prompts/post_turn_analyzer.md`），传入 `{{CURRENT_DATE}}` 强制绝对日期化、防幻觉、传入已有 Profile Slots、`cosine >= 0.88` 写前去重。
  - **唯一写者**：仅该模块提出 `next_turn_anchor` 与软状态更新。
- **确定性非对称状态转移门禁（`StateTransitionGate`）**：
  - 非对称 `[-10, +3]` 限幅；正向受冷却时间与每小时封顶限制，负向豁免正向限额；阶段晋升校验 `min_affection` / `min_turns` / `required_flags`。
- **并发与通道解耦**：
  - `/api/chat/stream` 在 `trace_complete` 后立即断开；异步结果经 `/api/sessions/{id}/events` 推送。
  - `per-session asyncio.Lock` **仅包数毫秒 DB 原子列更新** + `state_version` 校验，绝不包 LLM 网络调用。

## 契约关联
- Prompt：`prompts/post_turn_analyzer.md`、`prompts/critic_gate.md`（离线异构裁判/非流式 Critic）
- 配置：`configs/gates.rules.yaml`、`configs/pipeline.config.yaml`
- Trace 字段：`streaming_buffer_gate`、`post_gate`、`state_gate`、`aborted`
