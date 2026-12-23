# Agent 架构与实现评审报告

> **项目**：Gakumas-character-agent（v3.0 开放域角色聊天）
> **评审基线**：`main @ 64b8f39`（2026-12-24，工作区无代码改动）；QQ 适配层补充见文末附录，基线 `bot @ 82f781f`
> **关联**：本报告是对 [Issue #1](https://github.com/uchiha086/Gakumas-character-agent/issues/1) 摘要评审的完整版复核，结论均以当前 HEAD 为准。
> **评审方法**：代码走查 + 配置/文档核对 + 本机执行 `python scripts/gate.py --no-rag` 与 `pytest`。本次**没有**重新调用真实 LLM 做在线评测；所有涉及评测数字的结论均来自仓库内报告与实际执行记录。
> **综合评分：7.0 / 10**（架构设计 8 / 实现可靠性 7 / Agent 自主性 4 / 评测可信度 4 / 工程质量 6 / 安全隐私 6）

---

## 1. 执行摘要

**一句话判断**：这是一个工程纪律相当出色的**确定性角色对话运行时**，不是通常意义上的自主 Agent。它的强项在四层依赖约束、单写者状态机、Prefix Cache 友好的上下文组装、流式门禁和可回放 trace；当前最大的风险不在“模型聊得好不好”，而在**两个会直接破坏群聊正确性的逻辑缺陷**、**一个 1500 行编排类带来的演进风险**，以及**已经无法复现/已被污染的证据链**。

### Top 5 结论

| # | 结论 | 严重度 | 影响 |
| :--- | :--- | :---: | :--- |
| 1 | 群聊意愿门控在读取历史之前求值，且 OneBot 桥传入空 `recent_messages`；有机发言得分上界 0.375，低于 0.55 正常阈值和 0.40 active 阈值 | **P0** | 群聊里“不 @ 就不回复”；连续回复冷却失效；continuation 机制形同虚设 |
| 2 | 群聊被判定 `reply_skipped` 时直接 `return`，用户消息没有落库、没有 trace | **P0** | 群里其他人说的话从历史里消失，模型看不到、也无法审计 |
| 3 | `orchestrator.py` 1494 行、`context_orchestrator.py` 约 925 行，单函数 `_generate` 横跨 L1–L4 | **P1** | 改动回归面大，单元测试只能测整体，难以继续加能力 |
| 4 | “盲测隔离 / 异构裁判 / 98.1% 通过率”目前不能作为可信结论：盲测已并入生产包、裁判同族、通过率分母与 SSOT 不一致、无 CI | **P1（证据链 P0）** | 基于这些数字做出的产品/模型决策不可靠 |
| 5 | 默认开启联网外发研究；API 无鉴权；无 CI/锁文件；单个核心测试用 1 秒绝对耗时断言 | **P1/P2** | 暴露到非本机即裸奔；外部评测不可复现；测试存在环境抖动 |

**更值得肯定的方面**：4 层 DAG 真正由 AST 守卫，不是口号；Prefix Cache/流式门禁/内存隔离/单写者事务这组设计是完整闭环的；`gate --no-rag` 六项检查在本机全部 PASS（pytest 113s）；存在变异测试验证门禁“真的会失败”；角色、prompt、config、评测集均外置，引擎没有硬编码角色逻辑。

### 评分拆解

| 维度 | 分数 | 依据 |
| :--- | :---: | :--- |
| 分层与依赖边界 | 8.5 | AST 守卫 + Protocol/adapter 分离 + 资产外置；少量可变状态与配置仍有绕过空间 |
| 状态一致性与并发 | 7.5 | 单会话 FIFO、单写者、乐观轮次检查、base_snapshot 合并、异步后处理所有权清楚；门控顺序 bug 暴露在核心路径 |
| 上下文/RAG/缓存 | 7.0 | Prefix Cache 布局、Block Eviction、BGE 前缀、按角色 jieba 都做对了；死信号与单条 lore 缓存是隐患 |
| 可观测性与回放 | 8.0 | Trace 记录 hash、检索真值、延迟分项、缓存指标、搜索状态；回放只读；缺少对外指标导出 |
| Agent 自主性 | 4.0 | 实际是“门控→检索→单次生成→后门禁”的流水线；`deep_tool` 默认关闭且只读 2 步，无跨轮规划/主动行动 |
| 评测证据链 | 4.0 | 盲测合库、同族裁判、分母口径、人工盲评未执行、无 CI、无锁文件 |
| 工程质量 | 6.0 | gate/ruff/mypy/pytest 齐全、变异测试好；无 CI、无依赖锁定、绝对时间断言抖动、真实 BGE 测试大量 skip |
| 安全与隐私 | 6.0 | 参数化 SQL、FTS 转义、外网 XML 解析与 URL 清洗、默认 127.0.0.1；无鉴权、联网默认开、无 PII 脱敏 |

---

## 2. 架构与实现亮点（值得保留）

### 2.1 四层依赖 DAG 与机械边界

- `backend/engine/` 按 `shared → layer1_perception → layer2_context_rag → layer3_agent_loop → layer4_post_gate` 分层；`scripts/check_architecture.py` 用 AST 禁止反向导入、禁止 engine 直接 import I/O SDK（`openai`/`aiosqlite`/`fastembed`/`fastapi`/`uvicorn`）、禁止硬编码角色 ID。本次 gate 的 Architecture Check 452ms PASS。
- 引擎通过 `backend/engine/shared/protocols.py` 的 Protocol 依赖存储、LLM、合并器、工具规划器；SQLite/FastEmbed/DeepSeek 等都在 `backend/adapters/`，资产在 `characters/<id>/`、`shared_canon/`、`prompts/`。这使得换模型/换存储/加角色的改动面是受控的。
- 角色数据与引擎解耦做得好：`characters/fujita_kotone/` 有完整卡、lorebook、关系、世界知识、语音锚点；`templates/char_template_001/` 提供最小包模板；`shared_canon/world_canon.json` 是独立共享世界包。

### 2.2 Prefix Cache 友好的 Prompt 布局

- 静态系统提示冻结为 Message 0，按 `(card.id, card.version, template_hash)` 缓存；滚动摘要放在 `<untrusted_memory_data type="rolling_summary">`；历史冻结；动态信息只进尾部。缓存失效由 `update_config` 统一 `clear()`（[context_orchestrator.py:159-173](../../backend/engine/layer2_context_rag/context_orchestrator.py#L159-L173)）。
- Block Eviction 在 16→8 触发、摘要器独占摘要与窗口，避免与同步路径抢写；配置里上下文总预算、保留 floor、裁剪顺序集中管理在 `configs/pipeline.config.yaml`，`gates.rules.yaml` 只放正则。
- 流式门禁、`[expr:...]` 状态机、禁用 `，`/`~` 提前 flush、`message_replace` 尾句兜底、双 SSE（生成与异步事件分离）都是针对真实产品问题（首 token、截断幻觉、内容安全、断线恢复）做出的细致设计。

### 2.3 状态所有权与事务边界

- 同步路径拥有：turn_count、last_interaction_at、expression、时钟、mood 衰减预览、`next_turn_anchor` 消费清空；异步 Analyzer 拥有：mood、affection、relationship stage、flags、门控元数据、锚点写回、按说话人隔离的记忆；Eviction 拥有摘要与窗口。
- `commit_turn`（[sqlite_store.py:805-840](../../backend/adapters/sqlite_store.py#L805-L840)）在会话锁内做 `turn_count == trace.turn_index - 1` 乐观检查，`base_snapshot` 只在后台未改动该字段时才覆盖，随后原子写消息、状态、trace、checkpoint。配合嵌入在事务外、事务内批量写入，避免了“持有 DB 锁做网络/模型调用”。
- SQLite `user_version=2` 迁移前在线备份到 `backups/`；undo/forget/FTS/dedup/检索都带 speaker 边界。

### 2.4 有界循环与工具安全边界

- `deep_tool` 只允许只读 `search_memory`、`lookup_lore`，硬上限 `<= 2`（[pipeline.config.yaml:367-373](../../configs/pipeline.config.yaml#L367-L373)），默认关闭；模型不能通过工具提出状态变更。这是正确的安全取舍。
- 外部 Web 研究是独立 adapter 预研究调用，不混入 `deep_tool` function tools；结果只进尾部 untrusted `observations`，不允许进入 `<trusted_canon_context>`；出站文本清洗 `<@id>`/`<faceType>`。

### 2.5 可观测性、回放与护栏自检

- `TurnTrace` 记录 system prompt hash、request_hash、检索后实际注入（post-trim truth）、walker/裁剪项、延迟拆分（pre_gate/embed/retrieval/web/upstream）、搜索模式与来源、缓存指标。`replay` 是只读路径，便于事后诊断。
- 存在 `test_eval_mutation_gates.py` 用变异输入验证 judge/阈值真的会失败；`scripts/check_architecture.py --self-test` 有 15 个护栏自测；`scripts/gate.py --no-rag` 会强制运行架构、资产、eval scaffold、ruff、mypy、pytest，缺工具直接 FAIL。
- 在本机执行的 gate 结果（2026-12-24）：

| Check | 结果 | 耗时 |
| :--- | :---: | ---: |
| Architecture Check | PASS | 452 ms |
| Asset & Invariant Validation | PASS | 3536 ms |
| Eval Scaffold Validation | PASS | 463 ms |
| Ruff Lint | PASS | 136 ms |
| Mypy Typecheck | PASS | 3245 ms |
| Pytest Unit Tests | PASS | 113452 ms |

---

## 3. 问题清单与修复方案

### P0-1（正确性）：群聊意愿门控在错误的时间、用错误的数据求值

**事实与证据**

- `orchestrator.py` 在进入 Layer 2 之前就先调用 `_willingness.evaluate`（[orchestrator.py:595-606](../../backend/engine/orchestrator.py#L595-L606)）；而 DB 里的近期群聊历史到 [orchestrator.py:625](../../backend/engine/orchestrator.py#L625) 才通过 `get_recent_messages` 加载。
- OneBot 桥把 `recent_messages` 固定传为空数组，并注释“server loads authoritative public room history from DB”（[onebot_bridge.py:247](../../scripts/onebot_bridge.py#L247)）；而 server 端门控在加载 DB 历史之前就求值，于是两个设计互相抵消。
- `reply_willingness.py` 的冷却与 continuation 逻辑只读 `group_context.recent_messages`（[reply_willingness.py:72-100](../../backend/engine/layer1_perception/reply_willingness.py#L72-L100)、[125-151](../../backend/engine/layer1_perception/reply_willingness.py#L125-L151)）。`embedding_top1_cosine` 恒为 `None`（[orchestrator.py:590-592](../../backend/engine/orchestrator.py#L590-L592)），而 lane router 已明确忽略该参数（[lane_router.py:47-50](../../backend/engine/layer1_perception/lane_router.py#L47-L50)）。
- 阈值：`reply_threshold: 0.55`、`active_reply_threshold: 0.40`（[pipeline.config.yaml:337-338](../../configs/pipeline.config.yaml#L337-L338)）。有机得分 `min(1, hit*0.5 + 0) * 0.45 + open_cue(0.15)`，**上界 = 0.375**；在空历史下 continuation 和 cooldown 都不会触发。

**影响**

- 群聊里除非点名/回复机器人，角色几乎不会自然插话（“多人群聊意愿门控”卖点在 OneBot 路径失效）。
- 连续发言冷却、continuation bonus 永远不会生效，现有测试没有覆盖“桥传空历史 + 服务端从 DB 读取”的集成路径。

**修复**

1. 在 `evaluate` 之前先查 DB 的近期公开消息与 trace，构造权威的 `GroupContext.recent_messages`（含 bot 发言时间戳、speaker、is_bot）；桥端字段保留但标记 deprecated。
2. 将门控评分函数重构成纯函数，并显式处理 `top1_cosine is None`：要么恢复单一 embedding 的余弦信号，要么把 topic 权重重新标定到不依赖该信号的可达区间，并用测试锁定阈值。
3. 为“仅 mention/direct 可触发”“organic 在阈值内可触发”“冷却压制连续发言”“continuation 加分”各加 1 条回归。

**验收**

- 构造 3 条历史（bot 刚发言 + 两个群友）+ 无 @ 消息，在 `normal` 下若 top1 高则必须返回 should_reply；空历史+无 @ 则按配置返回 skip。
- OneBot 集成测试既不传 `recent_messages`，仍能得到与 API 测试一致的门控结果。

### P0-2（数据完整性）：被跳过（reply_skipped）的群聊用户消息不落库、不产 trace

**事实与证据**

- [orchestrator.py:604-606](../../backend/engine/orchestrator.py#L595-L606) 在 `not decision.should_reply` 时只 yield `reply_skipped` 然后 return。
- 真正写消息、状态和 trace 的 `commit_turn` 在 [orchestrator.py:1396](../../backend/engine/orchestrator.py#L1396) 之后才执行。跳过的轮次既没有 `TurnMessage`，也没有 `TurnTrace`。

**影响**

- 群里暂时没被回复的普通发言从后续上下文、FTS 记忆、回放和审计中消失。
- 群聊的“原生历史”会缺失非回复轮次，导致模型幻觉谁说过什么；与 P0-1 叠加后，群聊记忆是系统性残缺的。
- 用户的“我明明说过”在刷新后看不到（虽然前端是否即时显示取决于 UI，但 DB 中确实不存在）。

**修复**

- 为跳过的轮次建立轻量写入：同步路径只写用户消息（`role=user`、`turn_index` 不递增或使用单独事件表？需与 turn 语义统一），并写一条 `action=reply_skipped` 的 trace/event；或者把门控结果作为 trace 字段，消息写入与正常轮次一致但标记 `assistant_replied=false`。
- 核心目标：**任何未被丢弃的输入都必须可追溯、可回放，且群聊后续历史可见**。设计上建议“输入先落库，回复与否后决定”，但注意不要递增 `turn_count`、不要触发 Analyzer/Eviction，除非产品确实把它视为一轮。
- 同时修正异步队列：跳过轮不应入队 PostTurnAnalyzer。

**验收**

- 集成测试：连续发送 3 条群消息，第 2 条被 skip；查询 DB 与 `/messages` 能看到 3 条用户消息和 2 条助手回复，`turn_count` 与约定一致，`/events` 有 skip 事件，trace 可查。

### P1-1：`orchestrator.py`/`context_orchestrator.py` 是“上帝类”，演进风险高

- `orchestrator.py` 1494 行；`context_orchestrator.py` 约 925 行；`backend/app/main.py` 696 行。`_generate` 一个方法的职责覆盖：Pre-Gate、时间/情绪预览、群聊门控、路由、RAG 并发、搜索、检索限制、prompt 组装、L3 循环、后门禁、持久化、enqueue（见 [orchestrator.py:508-606](../../backend/engine/orchestrator.py#L508-L606) 到 1396-1416）。
- `orchestrator.py:613` 还有 `group_context = group_context` 这类残留语句；大函数中多层 local 状态（`working_state`、`route`、`query_vector`、`vec_candidates`、`quick_lore` 等）增加了误用可能——P0-1/P0-2 正是这种“顺序即隐式契约”的产物。
- 现有 `dialogue_pipeline.py`（529 行）已经分担了一部分 L3+L4 流程，但 `orchestrator.py` 仍然像一个超级用例类。

**建议**

- 将 `_generate` 切成明确阶段对象/函数：`prepare_turn`（Pre-Gate/时间/群历史/门控）、`retrieve_context`（并发 RAG 与搜索预算）、`assemble_prompt`、`commit_turn`。每一段只接收不可变或显式的上下文对象，返回结果对象；轨迹字段随对象传递。
- 对群聊门控单独建“事件→门控”适配层，把服务端历史加载显式列为前置步骤，并用时序测试固化顺序约束。
- 保留 composition root 但拆出 `TurnInputs`/`TurnState`/`TurnOutcome` 数据契约；所有“阶段顺序”写成可在单测中断言的调用链。

**验收**

- 单文件 < 500 行；新增一个阶段不需要改 `_generate` 的 10 个局部变量；P0 两个场景的单测覆盖率 100%。

### P1-2（证据链）：评测结论与发布口径已经失效/误导

这是工程质量评审的核心结论，也是当前**最影响后续决策**的问题。

| 问题 | 证据 | 后果 |
| :--- | :--- | :--- |
| 盲测已并入生产剧情库，不能再当“未见” | `characters/fujita_kotone/canon_episodes.json` 当前 `split_policy="all"`、458 话（train 274 / dev 108 / blind 76）；而 README 仍写 60/20/20 隔离（[README.md:14,23](../../README.md#L14)），同时 [README.md:11](../../README.md#L11) 又承认生产库已含同源内容 | 用当前包重跑 `blind` 是在测模型见过的内容；P4 的 110 例盲测结论只能作为历史记录 |
| 裁判是同族，不是“异构” | `evals/eval_gates.py` 把 `deepseek-chat` 与 `deepseek-reasoner` 同归 `deepseek`，`is_same_family()` 为真；但 README 与 P4/P45 写“异构裁判”（[README.md:14,28](../../README.md#L14)、[P4_EVAL_REPORT.md:5](../P4_EVAL_REPORT.md#L5)）。只有 [HOLDOUT_BASELINE_REPORT.md:30-32](../HOLDOUT_BASELINE_REPORT.md#L30-L32) 诚实承认同族裁判只是代理指标 | 98.1% 的标题数字不能说明跨家族泛化 |
| 通过率分母排除 judge 失败，与 SSOT 口径矛盾 | P4 报“有效判定 103/110、98.1% (101/103)”（[P4_EVAL_REPORT.md:39-40](../P4_EVAL_REPORT.md#L39-L40)）；SSOT `runner_live.py` 把 judged 错误计入分母（`len(judged)`） | 按统一口径应为 101/110=91.8% 与 17/20=85.0%，标题数字高 4–5 个百分点 |
| 小样本、无置信区间、无重复次/temperature/seed 记录 | P4 blind 110 例，`rag_recall` 只有 11 例；V3 报告反而明确“不是整段无幻觉保证”（[V3_EVAL_REPORT.md](../V3_EVAL_REPORT.md#L7-L9)）；Wilson 区间只在 HOLDOUT 基线报告中使用 | 90.9% 的 sub-score 统计不确定性极大，不能驱动上线判断 |
| 最终验收项实际未执行 | [HOLDOUT_BASELINE_REPORT.md:50-52](../HOLDOUT_BASELINE_REPORT.md#L50-L52) 承认人工盲评、跨家族裁判、新 holdout 在线、300 题在线、80 轮压测未执行，结论仅“条件通过” | README 的“已过线/已完成”表（[README.md:23-25](../../README.md#L23-L25)）缺少同等限定 |
| 无 CI、无依赖锁 | `.github/` 只有 `pull_request_template.md`；仓库无 lock 文件；live eval 都是手动一次性运行，原始 `data/eval_runs/` 不入库 | “可复现”没有机制保证 |

**修复优先级（建议作为项目级 P0）**

1. **统一口径并改文档**：把当前生产包中的 blind 明确标为 `legacy_blind_merged`；所有报告/README 同步，不再称未见；“异构裁判”只有跨家族才可用，否则标注 `self_family_judge (proxy)`；通过率同时给两种口径或统一含错误分母，并附 Wilson CI。
2. **CI**：GitHub Actions 跑 `gate.py`、pytest、离线 holdout；live judge 作为定时/手动 workflow，保存 summary、seed、模型版本、judge 配置；锁定 Python 3.12 与依赖。
3. **新盲测**：结题前用未入库的新剧情/新角色构造真正未见 holdout，并完成跨家族盲评；否则将 README 的 Phase 4 改为“条件通过（历史数据）”。

### P1-3：Agent 自主性有限，要诚实定位

- 目前没有跨轮规划、工作记忆、主动目标、反思循环；`deep_tool` 默认关闭（[pipeline.config.yaml:368](../../configs/pipeline.config.yaml#L368)），工具规划器只解析 prompt 模板中的 JSON 定义（`backend/engine/layer3_agent_loop/tool_planner.py`），且输入格式脆弱。
- 这不一定是缺点：对角色聊天，确定性流水线换来更稳的人设、低 TTFT 与可测性。但名字里的 “agent” 和 README 的“三通道低延迟编排”容易让评审误以为它具备自主 Agent 能力。
- 如果要走向真 Agent，建议按增量路线：先做**可审计的单轮规划器**（在 `deep_tool` 上做稳定 JSON schema/错误恢复、预算与回退）→ 再做**跨轮目标/承诺记忆**（显式存储，不塞进 rolling summary）→ 最后在有副作用工具前加审批与幂等层。当前阶段不建议为了“像 Agent”而引入无界循环。

### P1-4：安全、隐私与默认行为

- **API 无鉴权**：`create_app` 暴露的 `/api/config/reload`（[main.py:659](../../backend/app/main.py#L659)）、`PATCH /state`（[main.py:566](../../backend/app/main.py#L566)）、删除/回滚/重建均无 token；CORS 允许 `localhost:5173` 两个源并带凭据（[main.py:352-358](../../backend/app/main.py#L352-L358)）。默认只绑 127.0.0.1，但 README/启动方式一旦用 `--host 0.0.0.0` 就会完全暴露。建议：非 loopback 强制 token（或永远要求会话 token），并对危险操作单独限流。
- **联网研究默认开启**：`web_search.enabled: true`、`auto_knowledge_lookup: true`（[pipeline.config.yaml:22-42](../../configs/pipeline.config.yaml#L22-L42)），用户问题会被发送到外部模型，服务端不提供 PII 脱敏或数据出口提示。建议默认关闭、首次使用时明确 opt-in，README 写清“会外发什么”。
- 正面：参数化 SQL、FTS 引号转义、`defusedxml`、URL 清洗、关闭重定向、默认 loopback、`.env` 未入库（已核对 git 跟踪文件与历史未检出密钥）。

### P1-5：缓存与扩展性

- **lore 向量缓存每角色互相覆盖**：`self._lore_vec_cache = {cache_key: entry_vectors}` 是单元素字典（[orchestrator.py:780](../../backend/engine/orchestrator.py#L780)）；两角色交替时每次都重算 lore 向量。改为按 `card.id` 的 LRU（建议容量 = 角色数 × 2），并在资产热重载时清空。
- **单进程约束**：`single_worker_only: true` 与内存 numpy 索引、SSE 队列、FIFO 都绑在一个事件循环里，适合单机个人使用，不支持水平扩展；README 应把“单 worker”的后果写清。
- **启动成本随角色线性增长**：`create_app` 加载所有角色词条并预热检索（`main.py:146-172`、约 320-332）；大资产（`canon_episodes.json` 约 17k 行、`world_canon.json` 约 22k 行）和 BGE 模型常驻。建议将各角色索引/预热改为按需 lazy 或分角色 worker，输出启动耗时与 RSS 基线。
- **无外部指标导出**：trace 很丰富，但没有 `/metrics` 或结构化访问日志导出；观测停在“事后看 trace”。建议至少加延迟直方图、检索命中、skip 率、async_failed、缓存命中率。

### P2：代码与工程细节

- `test_import_backend_app_main_no_side_effect_under_bad_proxy_and_under_1s` 使用 1 秒绝对阈值，在本次冷环境下曾失败一次、复跑通过。建议改测“无导入期重副作用（网络/DB/模型加载）”与相对基线，不要用绝对墙钟。
- 多个测试文件对真实 BGE/本地数据条件 `skip`（如 [test_phase2_rag_and_memory.py:249](../../backend/tests/test_phase2_rag_and_memory.py#L249)、[test_canon_story_rag.py:251](../../backend/tests/test_canon_story_rag.py#L251)）；没有 coverage 配置或门禁。
- AST 护栏可被 `importlib`/`__import__`/字符串拼接绕过（当前代码未发生，但可在 `check_architecture.py` 中禁用并加回归）。这一点由工程质量评审指出，代码中未发现实际绕过。
- 文档/历史目录较多（`docs/ARCHITECTURE_v2.md`、`docs/archive/`），建议在 README 加“当前权威文档”索引，避免旧口径继续传播。

---

## 4. 对既有 Issue #1 的复核与更正

为了避免重复误导，这里显式列出与旧摘要的差异：

- **仍然成立（HEAD 64b8f39）**：群聊门控顺序/空历史问题；`orchestrator.py` 上帝类；`_lore_vec_cache` 单条覆盖；气泡拆分破坏代码块/换行（在体验报告详述）；`web_search` 默认开启与外部输出风险；角色卡 few-shot 重复（`characters/fujita_kotone/character_card.json` 的第 4 与第 7 个示例场景都是“日常拌嘴被嫌太爱算账”，且默认只取前 6 条，浪费一个示例位）。
- **在当前 HEAD 上不成立/已被缓解**：
  - “静态系统提示缓存键遗漏配置”——`update_config` 会 `self._system_cache.clear()` 并重算 template hash（[context_orchestrator.py:159-173](../../backend/engine/layer2_context_rag/context_orchestrator.py#L159-L173)），热重载路径调用它。建议仍把 budget 配置纳入 key 作为防御式设计，但这不是现存故障。
  - “SSE 事件缓冲无上限”——`session_queue.py` 的 `_history` 使用 `deque(maxlen=self._max_events)`（[session_queue.py:108](../../backend/engine/layer4_post_gate/session_queue.py#L108)），已有界。
  - “pytest 大量 ERROR”——本次在清理临时目录权限后通过 `gate --no-rag` 全量通过（pytest 113s）；之前错误来自执行环境临时目录权限，不是项目测试失败。唯一的异常是上述 1 秒导入耗时断言的一次冷启动抖动。

---

## 5. 下一步开发与改进路线图

### 阶段 0：正确性止血（1–2 天）

1. 修复 P0-1（先加载历史，再门控）与 P0-2（跳过轮次落库/可回放）；加回归测试与 OneBot 集成测试。
2. 给群聊门控评分写定理式单测（含空历史、只有 bot、continuation、冷却四种组合）。
3. 删除 `orchestrator.py:613` 的无意义赋值与类似残留。

**验收**：两个 P0 的回归用例在修复前失败、修复后通过；`gate --no-rag` 通过；模拟群聊 30 轮，无消息丢失，@ 概率外的有机回复占比 > 0（按配置阈值预期）。

### 阶段 1：证据链与发布基线（3–7 天）

1. 建立 CI（gate + pytest + 离线 holdout），生成 lock 文件；live judge 手动 workflow 并保存运行元数据。
2. 统一评测口径：盲测更名/隔离、同族裁判标注、分母统一、Wilson CI；修订 README、P4/P45 报告与 [P45_CLOSURE_EVAL_REPORT.md](../P45_CLOSURE_EVAL_REPORT.md)。
3. 默认关闭 `web_search` 外发；加非 loopback 强制 token 与危险接口限流。
4. 修复 `_lore_vec_cache` 与角色卡重复 few-shot；把启动耗时、RSS、TTFT 固化为可重复基准。

**验收**：新克隆环境按 README 一条命令复现 CI；任一报告数字都能追溯到带日期/模型/seed 的原始运行产物；非本机监听未带 token 的请求返回 401。

### 阶段 2：架构演进（1–2 周）

1. 拆分 `orchestrator.py` / `context_orchestrator.py` 为用例阶段（prepare/retrieve/assemble/commit），补阶段级单测。
2. 输出指标：`/metrics`（或结构化日志）+ 按角色/会话/路径的延迟与门控统计。
3. 群聊从 experimental 升级前明确补齐：滚动摘要/窗口策略、回滚范围、原生历史与 skip 轮兼容；否则在 UI 明确标注实验边界。

### 阶段 3：真 Agent 能力（2–4 周，可选）

- 只在有明确产品需求时启用 `deep_tool`：先做可观测、可回退的规划器（schema 校验、超时、步数 budget、tool 错误恢复），再把“未完成的承诺/目标”做成显式状态并纳入评测。
- 在无副作用/有副作用工具边界、灾备恢复、跨会话记忆隔离做完前，不引入自主多步行动。

---

## 6. 验证记录与局限

- 运行环境：Windows，工作目录 `C:\Users\user\Desktop\anime-character-agent`，`E:\Anaconda\python.exe`（Python 3.12）。
- 已执行：`python scripts/gate.py --no-rag`（2026-12-24，六项 PASS，见上表）；pytest 在完整 gate 中通过（113s）；首次裸 pytest 因沙箱临时目录 `PermissionError` 产生 ERROR，清障后复跑通过，再次确认非代码故障。
- 未执行：真实 DeepSeek 在线评测、跨家族 judge、人工盲评、80 轮压测、群聊端到端 OneBot 实测。因此本报告对“聊天质量/人设稳定性”的判断只引用仓库内已有报告，并已指出其证据链局限。

---

## 7. 参考文件

- [README.md](../../README.md)
- [docs/ARCHITECTURE.md](../ARCHITECTURE.md)、[docs/DEVELOPMENT_PLAN.md](../DEVELOPMENT_PLAN.md)
- [docs/P4_EVAL_REPORT.md](../P4_EVAL_REPORT.md)、[docs/P45_CLOSURE_EVAL_REPORT.md](../P45_CLOSURE_EVAL_REPORT.md)、[docs/HOLDOUT_BASELINE_REPORT.md](../HOLDOUT_BASELINE_REPORT.md)
- [backend/engine/orchestrator.py](../../backend/engine/orchestrator.py)、[backend/engine/layer1_perception/reply_willingness.py](../../backend/engine/layer1_perception/reply_willingness.py)、[backend/engine/layer2_context_rag/context_orchestrator.py](../../backend/engine/layer2_context_rag/context_orchestrator.py)
- [backend/adapters/sqlite_store.py](../../backend/adapters/sqlite_store.py)、[backend/app/main.py](../../backend/app/main.py)
- [configs/pipeline.config.yaml](../../configs/pipeline.config.yaml)、[scripts/onebot_bridge.py](../../scripts/onebot_bridge.py)

*评审人：AI 助手（应开发请求生成），结论供维护者决策参考；涉及未执行的真实 LLM 评测请以新 CI run 为准。*

---

## 附录：bot 分支 QQ 适配层补充评审（`bot @ 82f781f`）

> 主报告基线 `main @ 64b8f39` 不变，7.0 分不因本附录调整。维护者补充要求：体验评审应针对真实群聊中的聊天体验，而非网页/调试体验；对应产物为 [QQ 群聊实际聊天体验评审](./2026-12-24_qq_group_chat_experience_review.md)。本附录只补充 `bot` 分支适配层对整体架构的影响，行号以 `82f781f` 为准。

### A.1 P0：群聊上下文的数据源契约不一致

`bot` 分支在适配层为每个群维护 20 条内存 deque，把所有群消息（含非 @）记入 `_group_history`；触发时把快照放入 `GroupContext.recent_messages` 传给编排器（[bridge.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py#L476-L499)）。但编排器群聊分支（[orchestrator.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/engine/orchestrator.py#L621-L653)）随后按 `session_id` 读 SQLite 并整体覆盖该字段。

问题不在“从 DB 取”本身，而在**两个数据源代表的关系不同**：默认 `per_user` 的 `session_id` 是 `qq_grp_{group}_{member}`（[session_router.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/session_router.py#L50-L58)），DB 里只有这个成员自己的 @ 轮次；群聊公共上下文（其他人非 @ 发言、其他 bot 消息）只在适配层内存 deque。结果是适配层“已注入群历史”的测试通过，但最终发给模型的内容与群聊无关。`shared_group` 也只能包含 @ 轮次，仍漏掉非 @ 消息。

**建议**：把“个人记忆/关系（per-user session）”与“群公共消息（group log）”建模为两个明确数据源；群 Prompt 从 group log 组装，不要用个人会话表替代。为最终 Prompt 增加 trace（来源、条数、是否含非 @），并补跨层集成测试，而不仅仅测适配层传参。

### A.2 P1：群消息事件不落库，重启后群体记忆消失

`_group_history` 是进程内 deque（maxlen=20），非 @ 消息、触发失败消息都不进入会话 DB；重启即失忆（[bridge.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py#L636-L663)）。主报告 P0-2 已指出“跳过消息未落库”；在 bot 分支默认 `per_user` 下，此问题更严重：其他人正常 @ 触发的内容也不在该成员的会话库中。建议与 A.1 一并引入群公共消息持久化（带 speaker、message id、保留期和清理策略），避免把“群历史”寄存在单进程内存。

### A.3 P1：适配层并发只有 per-session 队列，没有全局/每群背压

桥接层为每个 session 创建 `asyncio.Queue(maxsize=2)` 和独立 worker（[bridge.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py#L529-L554)）；后端未搜到全局 `Semaphore`，也没有每群速率/并发预算。`per_user` 默认下，群里 N 个成员同时 @ 就是 N 路并发模型调用（图片路径还可能先叠加视觉调用）。队列只保护“同一个成员内”的顺序；@ 风暴会让所有请求一起变慢并撞上被动回复 TTL。建议增加全局/每群信号量与公平调度，队列满时先保证“已接受请求不被 TTL 吃掉”，并将模型并发纳入配置与可观测指标。当前测试覆盖单会话溢出，不覆盖多会话争用。

### A.4 P1：Owner 策略与文档、默认值发生语义漂移

- 默认 `owner_openids=[]` 且 `owner_lock_enabled=True`：无 Owner 配置时所有成员都是非 Owner（`config.py:108-111`）。
- 非 Owner 的 `SpeakerPolicy` 为 `max_affection=20.0`、`max_stage="close"`、`allow_new_milestones=True`、`allow_flag_updates=False`（[bridge.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py#L325-L362)），即允许推进到 close 并新增 milestone，只是禁止 flag。
- [QQ_BOT_GUIDE.md](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/docs/QQ_BOT_GUIDE.md#L23-L27) 却写“非 Owner 无法推进好感、阶段、里程碑或 Flag”“关系阶段始终锁定”。

这是架构不变量与产品文档的漂移：应当选定唯一语义，并由 `SpeakerPolicy`、Prompt、L4 门禁和指南四方共同测试锁定；无 Owner 的默认部署若保留锁，应有启动告警/失败，而不是静默让全员降级。

### A.5 P2：群聊发送策略不是确定性的回复契约

`BotpyReplySender.send_reply`（[botpy_client.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/botpy_client.py#L171-L208)）在默认 `avoid_group_at_reply=True` 时先尝试不带 `msg_id/msg_seq` 的主动群消息；失败才回退到带 `msg_id/msg_seq` 的被动回复。这意味着：

- 成功路径没有引用、没有 @，失败路径每条气泡都被平台强制 @；
- 主动消息可能受平台额度/策略影响，默认体验取决于平台是否接受；
- 同一回复的可见形态不确定，且没有在回复文本中稳定表达“回复谁”。

建议把回复锚定做成显式策略（被动回复 + 引用/称呼，或显式主动消息并在文本中署名对象），并为失败路径增加指标，避免“发送成功/失败”只留日志。

### A.6 bot 适配层可保留的设计

- 将群聊输入中的引用、图片 caption 放入不可信语境，避免污染 `<trusted_canon_context>`（`message_content.py`、`vision_caption.py`）。
- Owner 双层策略（Prompt 角色标签 + L4 状态门禁）的方向正确；需要的是语义校准与默认值治理。
- 输出清洗、安全词表与角色化降级台词、被动回复 TTL 检查、气泡分段的 `msg_seq` 递增、发送失败不杀 worker，都是必要的工程边界。
- 27 个适配层测试覆盖了会话、指令、安全、Owner 策略、队列、发送失败、主动消息回退和运行时设置持久化；这为修复提供了回归基础。

### A.7 验证记录（补充）

- 在只读 worktree 执行 `python -m pytest backend/tests/test_qq_bot_adapter.py -q --no-header -p no:cacheprovider` → 退出码 0（27 个用例；输出主要为 deprecation warnings）。
- 未接入真实 QQ 测试群，未调用真实 LLM/视觉模型；A.1 的上下文失效为静态代码路径结论，建议新增跨层回归测试后再上线。
- 文档产物位于分支 `docs/review-2026-12-24`；未修改 `main` 运行时代码。
