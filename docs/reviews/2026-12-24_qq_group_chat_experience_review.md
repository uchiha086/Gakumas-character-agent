# QQ 群聊实际聊天体验评审报告（bot 分支）

> **评审对象**：Gakumas-character-agent `bot` 分支的 QQ 机器人适配层与群聊对话链路
> **评审基线**：`bot @ 82f781f`（只读 worktree；`main @ 64b8f39` 上的控制台/网页体验不在本报告主范围）
> **评审视角**：产品经理 + 聊天机器人用户研究员。用户不是部署者，也不在调试控制台里点击按钮；用户是在 QQ 群里 @ 机器人、和群友一起聊天的人。
> **评审方法**：逐个阅读机器人适配层、发送层、消息解析、群聊上下文与状态门控代码；执行 `pytest backend/tests/test_qq_bot_adapter.py`（27 个用例，退出码 0）；**未接入真实 QQ 测试群，也未调用真实 LLM 做在线对话**。因此延迟、排队时长等数字是“按代码与配置推导”，不是实测。
> **综合体验评分：4.1 / 10**（工程骨架扎实，但“能在一个真实群聊里自然地聊起来”这一目标尚未成立）

---

## 1. 执行摘要

**一句话判断**：这是一个“加在 QQ 群里的 1:1 角色聊天机器人”，还不是“群聊机器人”。它的隔离、安全、防刷和发送兜底都做得比多数同类项目认真，但群友实际面对的体验有四个硬伤：**模型看不到群里其他人说的话**、**连续发消息会被丢弃或只得到一句“慢点发”**、**默认几乎所有人都是普通粉丝且用户无法知道原因**、**等待模型时没有等待提示，超时还会静默消失**。

| 体验维度 | 分数 | 判断依据 |
| --- | ---: | --- |
| 群聊感知与上下文 | 2 / 10 | 传给模型的群聊上下文被 per-user 会话库覆盖，默认 `per_user` 下只能看到自己 @ 触发过的轮次 |
| 响应与排队体验 | 3 / 10 | 每会话队列深度仅 2，第 4 条触发即溢出；同人连续触发还有 3 条链路上限；无合并/防抖 |
| 等待、失败与反馈 | 3 / 10 | 无 typing/入队回执；被动回复 TTL 过期后静默丢弃；图片识别最多先等约 40 秒 |
| 回复归属与节奏 | 4 / 10 | 不引用原消息；默认“去 @”成功后用户不知道在回谁，失败回退又每条都带 @，行为不一致 |
| 角色与人设体验 | 6 / 10 | 创作 Prompt、角色卡和安全门禁完整，但未在线实测，且群聊上下文缺失直接削弱角色“在场感” |
| 控制与可发现性 | 4 / 10 | 只有 @ 才会触发；斜杠指令需要外部文档才知道；`/status` 不展示身份状态 |
| 安全与边界 | 7 / 10 | 输入/输出安全词表、不可信引用/图片隔离、Owner 双层策略、降级台词、异常兜底 |
| 多用户公平与稳定性 | 4 / 10 | per-user 会话各自起任务，没有全局模型并发上限；@ 风暴会一起变慢并撞 TTL |
| **综合（等权均分）** | **4.1 / 10** | 仅代表 `bot @ 82f781f` 的代码审阅结论；真实模型质量待在线测试 |

**优先级最高的五件事**：

1. **P0：修群聊上下文链路。** 现在是“群友在群里聊天，模型只看到这个用户自己的会话历史”，这会让“群聊”这个词在产品上失效。
2. **P1：连续消息不再丢、不再冷处理。** 队列溢出与链路截断要有预期内的合批、缓冲或角色化反馈，不能靠“慢点发”。
3. **P1：先决定“制作人身份锁”的产品语义，再让默认配置、文档和状态门禁一致。** 目前“默认锁开启 + 名单为空 = 所有人非制作人”，用户没有任何提示。
4. **P1：等待与超时必须有用户可见状态。** 至少入队回执/typing，超时不能静默结束，发送中途也不能半截消失。
5. **P1：回复归属可预测。** 多用户同时 @ 时，谁在回谁、回的是哪句话，要稳定可辨。

---

## 2. 评审范围与方法

### 2.1 这次评什么

- 群成员在 QQ 群内与机器人的真实互动：首次遇到、@ 提问、连续发消息、多人同时提问、非 @ 闲聊、发图、发送指令、遇到繁忙/超时/失败。
- 支撑这些体验的 bot 分支代码：`backend/adapters/qq_bot/`、`backend/engine/orchestrator.py` 的群聊分支、`backend/tests/test_qq_bot_adapter.py`。
- 部署说明与配置：`docs/QQ_BOT_GUIDE.md`、`configs/pipeline.config.yaml` 的 group/气泡配置。

### 2.2 这次不评什么

- 网页控制台与前端调试界面（`main` 分支已有单独评审，本报告只在与用户群聊体验相关时提及）。
- 部署安全性、QQ 平台审核合规、模型底座能力（后者只能在线评测）。
- 后台控制台的运营效率、遥测面板的完备性。

### 2.3 证据口径

本报告里的结论分三类：

- **代码事实**：直接来自源码行；附固定 commit 链接。
- **配置推导**：如队列深度、TTL、气泡延迟，来自配置默认值；不是线上统计。
- **体验判断**：基于代码事实的产品评审，如“多用户并发会打断回复归属”，属于风险判断。

---

## 3. 群聊体验还原：用户实际会经历什么

### 场景 A：第一次在群里遇到机器人

用户看到群友 @ 机器人问“今天训练累不累”，机器人回了 1–3 条短消息。用户想自己试，直接发“琴音今天心情怎么样？”——**没有反应**。因为默认 `random_reply_enabled=False`，非 @ 的群消息只进内存缓冲、不触发回复。于是用户要么去翻群公告/部署文档，要么认为机器人坏了。

用户终于 @ 机器人后，如果部署者没有配置 `QQ_OWNER_OPENIDS`，而 `owner_lock_enabled` 默认为开启，那么**所有群成员都被模型视为“普通群友/粉丝”**。用户可能被角色婉拒“你不是制作人”，或者发现关系不再推进，但 `/status` 里看不出这是因为身份门禁，而不是模型心情。

### 场景 B：群友 A 提到一件事，群友 B 让机器人评价

A 在群里说：“我周末要考驾照，好紧张。”——没有 @ 机器人，正常不回复。
B 过一会 @ 机器人：“琴音，你觉得 A 考驾照会顺利吗？”

用户期待的是机器人“听到了群里的事”。实际是：

1. 适配层把 A 的非 @ 消息写入**内存中的群历史 deque**，最多 20 条（`_observe_group`，[bridge.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py#L636-L663)）。
2. B 的消息进入编排器时，`GroupContext.recent_messages` 先带着这份群历史。
3. 但编排器在组装最终 Prompt 前，会用 `session_id` 对应的 SQLite 会话消息覆盖 `recent_messages`（[orchestrator.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/engine/orchestrator.py#L621-L653)）。
4. 默认 `group_session_scope=per_user`，会话 ID 是 `qq_grp_{group}_{member}`；这个会话里只有 B 自己 @ 触发过的轮次，**没有 A 的那条话**。

结果：机器人对“A 考驾照”完全不知情。即使把 `group_session_scope` 改成 `shared_group`，会话库也只包含所有 @ 触发的轮次和机器人回复，**不包含 A 的非 @ 闲聊**，仍然不是“群聊上下文”。

### 场景 C：同一个人连发三条，再说第四条

- 第 1 条进入会话队列并被 worker 取走；
- 第 2、3 条占满 `max_queue_depth=2`；
- 第 4 条到达时队列已满：立即发送“慢点发啦，我这边还在同时想前面好几句呢，稍等几秒再来~”，该条**不入队、不生成、不回答**（[bridge.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py#L529-L554)）。
- 如果同一个非 Owner 群友连续触发超过 3 次，还会被链路上限拦截（`count > 3`，[bridge.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py#L665-L678)）。

用户体感是：聊天像在排队取号，第 4 句直接被拒；想追问只能干等。没有“收到，我想一下”的回执，也没有把连续消息合并的意思。

### 场景 D：两位群友同时 @

A、B 同时 @ 机器人。因为会话隔离是 `per_user`，两人分别有不同的 session、队列和 worker，**没有全局并发上限**（后端未找到全局 `Semaphore`）。于是两个模型请求并发跑。真实群里会出现：

- 两条回复先后或交错出现；
- 默认“去 @”开启时，第一次尝试发送不带 `msg_id/msg_seq` 的群主动消息；成功的话消息不引用、不 @，失败才回退到被动回复，且回退后每个气泡都带 @（[botpy_client.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/botpy_client.py#L171-L208)）；
- 用户看见一条没有指代对象的“怎么了？”或“好呀”，不知道在回 A 还是 B；
- 并发一多，各自耗时变长，谁都可能撞上被动回复 TTL。

### 场景 E：发图、等待、然后超时

用户发图并 @。适配层在入队前先调用视觉模型，单图超时 15 秒、总超时 40 秒（默认配置，`config.py:92-113` 的 vision 组）。群里这段时间**没有“正在识别图片”或“让我看看”的反馈**。图片识别成功后还要再排队、再生成回复。

最终若总耗时超过被动回复 TTL（默认 270 秒），代码在生成后和每个气泡发送前检查过期：

- 生成后过期：记录 `expired` 遥测并直接返回，**用户什么也收不到**；
- 发送中途过期：`_send_bubbles_individually` 停止后续气泡，用户看到半截回复。

### 场景 F：群里发 `/reset` 或 `/switch`

斜杠指令绕过队列立即执行。`/reset`、`/switch` 无确认、无“操作影响”提示。在 `shared_group` 配置下，**任何群成员都可以重置或切换整个群的共享会话**；即便默认 `per_user`，群友也可能误以为“换个角色”只影响自己。`/help` 没有列出 Owner 身份或群聊隔离规则；`/status` 也不显示“我是 Owner 还是普通粉丝”，用户无法理解关系门禁。

---

## 4. 问题清单

> 分级：P0 阻断“群聊体验成立”；P1 内测前应修；P2 体验优化。行号均指 `bot @ 82f781f`。

### P0-1 群聊上下文链路名存实亡：模型看不到群友的非 @ 消息

**用户感知**：机器人“不接群里的梗”，不像在同一个群里，只能一对一 @ 问答。

**证据**：

- 适配层为每个群维护 `deque(maxlen=20)` 的内存历史，记录所有群消息，并在触发时快照传给 `GroupContext.recent_messages`（[bridge.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py#L476-L499)，[bridge.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py#L804-L820)）。
- 编排器群聊分支先按 `session_id` 读 DB，再把 `recent_messages` **整体替换**为 `gm_items`（[orchestrator.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/engine/orchestrator.py#L621-L653)）。
- 默认 `group_session_scope=per_user`，会话 ID 是 `qq_grp_{group}_{member}`（[session_router.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/session_router.py#L50-L58)）。这个库里只有该成员自己触发过的请求和回复。
- 因此：默认模式下 A 的发言、B 的非 @ 发言、群里其他 bot 的消息（只存在内存 deque）都不会出现在给模型的最终上下文；`shared_group` 也只能看到所有 @ 轮次，仍看不到非 @ 闲聊。

**影响**：这不是小瑕疵，而是“群聊”与“私聊”没有本质区别。它还会让“随机回复”的产品承诺失效（模型看不到随机插话前的上下文）。

**修复方向**：

1. 明确群上下文的数据源。推荐把**群公共消息**（非 @ 发言、@ 发言、机器人已发送回复，带 speaker/时间/消息 ID）持久化到独立的群公共表/日志，或至少让编排器使用适配层提供的群历史，而不是 per-user 会话消息。
2. per-user 的个人记忆、关系、好感继续按成员隔离；**群公共上下文与个人记忆分层**，不要把个人会话库当群聊记录。
3. Prompt 中每条群历史明确标注发言人；不要把群历史写进 `rolling_summary` 或 `<trusted_canon_context>`。
4. 加回归测试：A 非 @ 说事实 → B @ 询问 → 断言请求给模型的内容包含 A 的发言。现有测试 `test_qq_group_context_history_and_chain_cap` 只验证了适配层注入，没有覆盖编排器覆盖后的最终 Prompt。

### P1-2 连发消息被拒、被截断，且没有缓冲/合批

**用户感知**：“我就想问三句，它让我慢点发；第四句它直接不回了。”

**证据**：

- 每会话队列 `maxsize=2`，满后发送一句固定文案并丢弃触发（[bridge.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py#L529-L554)）。
- 同一非 Owner 发言人连续触发 `count > 3` 时被链路截断（Owner 豁免）（[bridge.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py#L665-L678)）。
- 没有 durable 队列、没有把多条消息合并成一次生成、没有“我看到了，稍等”的入队回执。

**修复方向**（优先级从高到低）：

- 同一用户短时间（500–800ms）内的连发合并成一条多行输入；至少不要让第 4 句必丢。
- 提高每会话队列深度并做背压；队列满时明确提示“这条没排上，请再发一次”还是“会晚点回”，不能混用。
- 链路截断必须有产品解释，并在群内静默上限与 Owner 豁免之间保持可理解性；做恶刷屏时可以提示，但正常粉丝连问不应被当成 ping-pong。
- 给被接受的请求一个立即可见的角色化回执（例如“等等，让我想想”），可以和“typing”配合。

### P1-3 “Owner 身份锁”默认语义与文档/实现不一致，用户无法理解

**用户感知**：没被叫制作人，关系卡在挚友；不知道是没配置身份，还是角色不愿意。

**证据**：

- 默认 `owner_openids=[]`、`owner_lock_enabled=True`（`config.py:108-111`）。名单为空时，`is_owner_openid` 对所有人返回 false，因此**开箱即用状态下全员都是“普通群友/粉丝”**。
- 非 Owner 的 `SpeakerPolicy` 设置 `max_affection=20.0`、`max_stage="close"`，但 `allow_new_milestones=True`、`allow_flag_updates=False`（[bridge.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py#L325-L362)）。
- 部署指南却写“无法推进好感、阶段、里程碑或 Flag”“始终锁定”（[QQ_BOT_GUIDE.md](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/docs/QQ_BOT_GUIDE.md#L23-L27)）。实际代码允许把非 Owner 的好感/关系推进到 close 上限，并允许新增 milestone；只有 flag 更新被禁止。
- `/help` 只列 `/characters /switch /reset /status`，不说明 Owner；`/status` 不显示当前成员身份，也不显示“被身份门禁限制了哪些能力”。

**修复方向**：

- 先做产品决定：非 Owner 是“只能是朋友/粉丝、但仍可推进到 close”，还是“完全锁死关系与里程碑”。把结论写进指南、系统 Prompt、状态门禁和 `/status`。
- 如果保留 Owner 锁，建议首次部署无 Owner 时 **启动即失败并给出配置指引**，或明确在控制台/日志告警，不要静默让所有人变非 Owner。
- `/help` 与 `/status` 增加身份摘要（Owner/非 Owner、当前阶段上限）；`/status` 不泄露其他人的 openid。
- 增加测试：无 Owner 配置时身份判定、非 Owner 是否允许新 milestone、文档关键断言与实现一致。

### P1-4 等待与超时没有用户可见状态，超时静默失败

**用户感知**：@ 之后不知道机器人有没有收到；等很久没回；偶尔只收到半句。

**证据**：

- 发送路径没有 typing 指示或入队确认；只有异常时的 `busy_reply_text` 和队满时的提示。
- 图片 caption 在入队前完成，最多约 40 秒；这段时间没有提示（vision 配置见 `config.py:92-113`）。
- 生成结束后若被动回复 TTL 已过期，直接记录 `expired` 并返回（[bridge.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py#L892-L910)）。
- 气泡发送中途过期会停止（[bridge.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py#L912-L934)）。无重试、无改发主动消息、无“稍后私聊”兜底。
- 图片识别失败时 `captions=[]` 静默继续，模型只知道“有图但没识别出来”；用户不知道机器人没看到图。

**修复方向**：

- 入队时尽快给出角色化短回执，或使用平台支持的 typing/输入状态；回执本身不阻塞主生成。
- 生成前预估剩余 TTL：不足则尽早放弃长链路（例如缩短 reasoning、跳过非必需 RAG/视觉），而不是生成完再丢。
- 发送前检查剩余时间，必要时改发“合并成一条”或明确告知失败；至少留下用户可见的忙碌/失败文案。
- 图片识别增加“正在看图”反馈和失败降级提示；说明外部视觉模型的隐私影响。

### P1-5 多用户并发与回复归属不可预测

**用户感知**：多人同时 @ 时，回复像在“谁都接一句”；看不出在回谁，也看不出在回哪句。

**证据**：

- 每个 session 一个队列/worker，session 按用户隔离，没有全局 LLM 并发限制（后端代码中无全局 semaphore）。
- 群聊默认“去 @”路径：先尝试不带 `msg_id/msg_seq` 的主动群消息；失败才回退到带 `msg_id/msg_seq` 的被动回复（[botpy_client.py](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/botpy_client.py#L178-L208)）。
  - 成功时：没有 @、没有引用，用户只能靠文本内容猜在回谁；
  - 失败时：每条气泡都自动带 @（每个气泡各自 `msg_seq`），与成功路径的视觉行为完全不同；
  - 平台主动群消息可能受到额度或策略限制，代码把它当正常主路径，增加了不确定性。
- 回复不引用原消息，也不在气泡内标注对象。
- `avoid_group_at_reply` 默认 `True`，该行为又直接影响用户对“是否被点名”的感知。

**修复方向**：

- 二选一做成稳定策略：
  - **被动回复为主**：带 `msg_id`/`msg_seq`，接受平台自动 @；需要去 @ 时，在气泡文本开头自然称呼；
  - 或**主动发送为显式选项**：只有部署者设置时才走，且文本中必须包含被回复者称呼，不能依赖平台 @ 来归属。
- 回复归属：引用用户原消息（若平台能力允许），或多气泡只在第一条 @/称呼，后续延续同一轮。
- 增加每群并发/速率预算与公平调度；per-user 隔离不等于无限并发。
- 给主动消息失败加可见遥测，避免“用户没收到但日志以为发了”的静默降级。

### P2-1 可发现性不足：用户不知道要 @，也不知道有哪些指令

- 默认随机回复关闭，非 @ 消息不触发；群里如果没有置顶说明，用户第一次尝试大概率是无反应。
- `/help`、`/status` 等指令需要先知道指令名；没有群公告/新人引导/中文别名。
- 建议：提供可直接置顶的群说明模板（@ 触发、能力边界、隐私说明、`/help`），在首次被 @ 时用一句角色化台词说明“要在群里叫我才行”；评估“称呼角色名”是否也可作为触发词。

### P2-2 控制指令缺少权限与确认

- `/reset`、`/switch` 无确认立即生效；在 `shared_group` 下任何成员都可重置/切换整个群的共享会话。
- 指令输出是纯文本调试式数据（角色、轮次、阶段、好感、心情），缺少对普通群友友好的解释。
- 建议：`shared_group` 下仅管理员可重置/切换共享会话；个人会话的重置也要二次确认或给出影响范围；`/status` 用“当前身份 + 关系 + 可用能力”的人话摘要；提供中文别名（如 `/帮助`）。

### P2-3 表达形式单一，角色沉浸感受限

- `sanitize_for_qq` 会剥离 `[expr:...]`、`<thought>`、内部标签；当前 QQ 侧没有把 `expr` 映射为表情/贴图/语音，也没有引用或卡片样式。
- 气泡最多 3 条、单条拆到 300 字；`split_qq_segments` 会按换行/句子切分，较长的 Markdown/列表/代码块不保证结构完整。
- 回复延迟由固定基础延迟 + 每字延迟构成，且最多 3 条；在 QQ 里连续短气泡可能产生“刷屏”或“打字机拖沓”的反效果，建议在线 A/B 后调。
- 这是后续增强项：角色声音、表情、贴图能显著提升“活着”的感觉，但应在 P0/P1 正确性之后做。

### P2-4 群历史只在内存里，重启即失忆

- 群历史 deque 上限 20、进程内保存，non-@ 消息和未触发轮次不落库；重启、进程崩溃、重新部署后上下文清零。
- 即使修复了 P0-1 的注入问题，无持久化仍然让“群聊记忆”不可审计、不可回放。
- 建议与 P0-1 的群公共消息表一起解决；设置保留期、脱敏策略和清理任务。

### P2-5 图片体验与隐私说明

- 图片在入队前送外部视觉模型，单图 15 秒、总 40 秒；识别失败静默继续。
- 引用与图片文本被正确放在不可信块中（这是很好的安全设计），但群成员不知道“发图会被发给一个外部视觉模型处理”。
- 建议：群说明里写明图片处理方式与不保存承诺；失败时给用户明确反馈；评估“先文字回复、后台再识图”的体验路径。

### P2-6 随机回复在修复 P0 前不宜默认开启

- 默认关闭是合理的。若开启，当前概率 10%、非 @ 也触发，且模型看不到此前的群上下文，容易形成“莫名其妙插话”。
- 建议：修好群上下文后再开放；加入每群每分钟上限、静默时段、对同一话题的冷却；随机回复被触发时也在文本中自然承接上一条群消息，而不是当作一次独立提问。

---

## 5. 做得好的地方（应保留）

- **隔离边界清楚**：`per_user` 默认会话隔离避免群友串记忆、互刷好感；这是很多群聊机器人最容易失控的地方。
- **失败有边界**：发送异常不会杀 worker；安全词表命中时走角色化降级台词；异常时尽量发送 `busy_reply_text`。
- **针对 QQ 平台做了实际适配**：去 @、被动回复 TTL 检查、`msg_seq` 递增、消息分段、引用/图片解析都考虑到了平台机制。
- **安全与信任边界的工程化**：`<trusted_canon_context>` 与用户输入、引用、图片 caption 分离；thought/expr/内部标签输出清洗；Owner 双层的“Prompt + 状态门禁”设计思路正确，只是默认语义和文档需要校准。
- **有测试意识**：适配层 27 个用例覆盖会话 ID、指令、安全、队列、列表、Owner 策略、气泡发送、发送失败恢复、主动消息回退等；我本轮在本机运行该测试文件通过（见 §7）。
- **有可观测性**：每个触发、溢出、过期、跳过、安全拦截都写 invocation 遥测，为后续体验指标和 A/B 打底。

---

## 6. 下一步开发与改进建议

### 阶段 0：先把“群聊成立”止血（3–5 天）

1. **修复 P0-1 群上下文注入**（最高优先级，1–2 天）
   - 选定群公共消息的 source of truth；不要用 per-user 会话库覆盖客户端传上来的群上下文。
   - 给最终发给模型的 group history 加可审计 trace，记录来源、条数、发言人、是否包含非 @ 消息。
   - 新增回归：A 非 @、B @、B 的最终 Prompt 含 A 的发言；再补 `shared_group` 下两种情况的用例。
2. **Owner 身份锁语义拍板（0.5 天）**
   - 明确非 Owner 是否允许好感/里程碑推进到 close；用一个测试把结论锁死。
   - 无 Owner 配置时的行为：启动告警/失败，或在首发文档中强制要求配置；`/help`、`/status` 加身份说明。
3. **等待/超时兜底（1 天）**
   - 入队回执/typing；生成前剩余 TTL 预检；过期改为用户可见的忙碌文案或明确失败；发送前合并气泡避免半截。
4. **队列溢出与连发体验（0.5–1 天）**
   - 增加队列容量/合批窗口；第 4 条不能无条件丢弃；overflow 文案与实际语义一致。

### 阶段 1：把“多人聊天”做顺（1–2 周）

- 稳定回复归属策略（去 @ vs 引用/称呼）；明确每个气泡的归属。
- 每群并发与速率预算：全局/每群 semaphore、公平队列；避免 @ 风暴拖垮全部群友并撞 TTL。
- 群公告模板与首次 @ 引导；`/help` 人话化与中文别名；`shared_group` 下指令权限与确认。
- 图片反馈链路：正在看图提示、失败提示、隐私说明；评估“先回文字、后识图”的异步路线。
- 群公共历史持久化 + 20 条以外窗口/清理策略；为上下文命中与回复归属建立测试集。

### 阶段 2：从“不别扭”到“像在群里” （2–4 周）

- 随机回复启用条件与冷却；按群/时段/话题策略；
- 表情、贴图、语音等表达形态（如平台允许），并让 `[expr:...]` 在 QQ 侧有一致映射；
- 群聊长期记忆与关系成长的可解释反馈（例如 `/status` 说明“为什么关系停在这里”）；
- 在线 A/B 与可用性实验：不同队列深度、合并窗口、去 @ 策略、气泡延迟。

### 验收指标（内测目标，非承诺）

| 指标 | 目标 |
| --- | --- |
| 被接受的 @ 消息最终得到回复的比例 | ≥ 99%（显式错误/用户取消除外） |
| 队列溢出/链路截断造成的静默无回复 | 0（每次丢弃必须对用户可见，或改为合批） |
| 第一可见反馈（回执/typing） | P95 ≤ 2 秒 |
| 群聊上下文探针（A 非 @ 说事实、B 提问复述） | 确定性测试 100% 通过；在线盲测 ≥ 90% 自然复述 |
| 回复归属盲测（20 段多人并发对话） | ≥ 90% 受试者能指出机器人在回谁/回哪条 |
| Owner 身份相关困惑 | 内测首周无“为什么它不认我是制作人”类工单；`/status` 可自查 |
| 超时/图片长等待 | 100% 有用户可见状态；静默过期为 0 |
| 群重启后的公共上下文恢复 | 设计目标内（例如最近 N 条）可恢复 |

### 建议的验收场景（可直接进回归集）

1. A 非 @ 说事实 → B @ 问机器人；断言最终 Prompt 含 A。
2. 同一用户 4 连发（1 秒内）；断言无静默丢弃、有合并/排队/明确拒绝反馈。
3. A、B 同时 @；断言两条回复归属可辨，不串用户，不互相污染关系。
4. 图片 + @ + 40 秒视觉模拟；断言有等待反馈、超时不静默、失败有降级。
5. `owner_openids=[]` + 锁开启；断言启动告警/身份提示，`/status` 能解释身份。
6. `shared_group` 下非管理员 `/reset`；断言被拒绝或需确认。
7. 群聊 20 条以上历史 + 重启；断言公共上下文在约定窗口内保留。
8. 输出安全拦截、主动消息失败回退、发送中途 TTL 到期；断言用户可见且无半截状态。

---

## 7. 验证记录与局限

- **基线**：`bot @ 82f781f`（只读 worktree）。评审文档位于 `docs/review-2026-12-24` 分支；运行时代码未修改。
- **执行**：
  - `python -m pytest backend/tests/test_qq_bot_adapter.py -q --no-header -p no:cacheprovider` → 退出码 0（27 个用例，输出主要为 deprecation warnings）。
  - 未运行真实 QQ 测试群、未调用真实 DeepSeek 视觉/对话接口、未对延迟做压测。
- **限制**：
  - 综合评分来自代码事实与配置推导，不是线上体验统计；“角色像不像”的判断需在线 A/B。
  - 企微/QQ 客户端对主动消息、@、引用的展示规则随平台版本变化；上线前须在真实 QQ 测试群复测 `avoid_group_at_reply` 两条分支。
  - 报告中涉及的 TTL、队列深度、视觉超时均为默认配置；部署者修改配置后行为会变化，验收应以实际配置为准。

---

## 8. 参考

- [Issue #2：评审汇总与讨论](https://github.com/uchiha086/Gakumas-character-agent/issues/2)
- [QQ 机器人使用指南（bot 分支）](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/docs/QQ_BOT_GUIDE.md)
- [桥接层 bridge.py（bot 分支）](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/bridge.py)
- [botpy 发送层 botpy_client.py（bot 分支）](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/botpy_client.py)
- [群聊编排路径 orchestrator.py（bot 分支）](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/engine/orchestrator.py#L590-L653)
- [会话路由 session_router.py（bot 分支）](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/adapters/qq_bot/session_router.py)
- [适配层测试 test_qq_bot_adapter.py（bot 分支）](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/backend/tests/test_qq_bot_adapter.py)
- [群聊与气泡配置 pipeline.config.yaml](https://github.com/uchiha086/Gakumas-character-agent/blob/82f781f/configs/pipeline.config.yaml#L340-L368)
