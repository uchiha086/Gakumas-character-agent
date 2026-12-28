# QQ Bot 适配与实时调试控制台指南（`bot` 分支）

本分支位于桌面 `QQbot/` 目录，在不改动 `backend/engine/` 4 层契约的前提下，新增了官方 **QQ 开放平台 WebSocket 适配层** 与 **实时开发调试观察台**。

### 群聊表情与管理员审核

打开 [QQ 控制台](http://127.0.0.1:8088/)，在「实时监控」右侧选择「表情工坊」。导航上的数字是待审核图片总数。已有的 [表情工坊书签](http://127.0.0.1:8088/stickers) 仍可直接打开控制台的工坊页签。审核和监控共用一个 QQ 服务。

在「待审核」里核对来源、角色和适用范围，选好用途后再通过。群里 @ 机器人说「发个表情」可以让角色根据前文选图，也可以指定「来张大笑的表情包」。引用追问、群内投稿、网络素材的授权确认和普通群的表态限制见 [QQ 表情配置与收录指南](QQ_STICKERS.md)。

私聊或群友点名问「发了吗」时，表情服务只核对本会话、同一发言人、当前角色与授权版本的近期回执。确认、未发出和不确定分别回答，缺少记录也不补发。引用或转发中的指令不会触发这条查询。重置或切换后旧回执立即失效，切回原角色也不会复活。

### 设置主动接话

打开「实时监控 → 主动接话」。开关即时生效。关掉主动接话后，群友仍能 @ 机器人。要暂停整个群聊的回复，关闭「群聊回复」，私聊照常可用。

开启「回复时 @ 对方」后，每条群聊文字回复默认 @ 发言人，包括分条气泡和引用表情。如果你明确让机器人和某位群友打招呼或聊天，且能唯一确认这位群友，回复就只 @ 这位群友。例如，你说「跟 @千奈 打个招呼」，机器人会 @ 千奈。仅在对话中提到千奈时，回复仍然 @ 你。关闭开关后不 @ 任何人。

私聊和纯图片不受此开关影响。原有设置 `avoid_group_at_reply=false` 对应开启。群聊 @ 使用 QQ 的 [Markdown 文本交互格式](https://bot.q.qq.com/wiki/develop/api-v2/server-inter/message/trans/text-chain.html)。

| 场景 | 包含的消息 | 对应 `understanding.probabilities` |
|---|---|---|
| 叫名字或接着聊 | 叫角色名字、引用机器人的话、接着上句聊 | `direct`、`continuation` |
| 角色相关 | 与角色有关的重要事件、提到熟悉的人物 | `personal`、`familiar` |
| 日常闲聊 | 普通闲聊、玩梗、开放式提问 | `ambient`、`meme`、`open` |

显示「分项」时，各项继续按旁边列出的概率判断。比如闲聊 20%、玩梗和开放提问各 10%，只改最短间隔会保留这三个值。在「日常闲聊」输入 15 并点击「保存接话设置」，三项才会一起改为 15%。保存前可撤销修改。

展开「每群频率限制」可修改最短间隔和每段时间的次数上限。比如间隔 45 秒、每 600 秒最多 3 次，表示同一群两次主动接话至少相隔 45 秒，最近 10 分钟最多 3 次。

概率控制普通消息进入接话判断的机会，最终还要看上下文。日常闲聊设为 0% 后，叫名字和角色相关消息仍按各自的概率判断。明确 @ 不经过抽样，优先邀约等机会可跳过抽样，仍受主动接话开关和每群限频约束。

默认使用场景概率，旧配置缺少 `ambient` 时才回退到 `passive_baseline`。关闭 `understanding.enabled` 或 `social_enabled` 时，控制台只展示旧版的单一接话概率 `random_reply_probability`。

### 群聊参与和续接

参见 [G0–G3 回放](QQ_SOCIAL_REPLAY.md)、[日常接话对照回放](QQ_EVERYDAY_REPLAY.md)与[莉莉娅场景对照和接梗回放](QQ_BANTER_REPLAY.md)。未 @ 机器人时需开启主动接话，并服从群聊模式、发送权限和队列限制。群友正在回答其他人的问题时，文字和表情都让位。

[流水线配置](../configs/pipeline.config.yaml) 的 `understanding` 下有七个群聊开关。切换后按现有流程重新加载配置。

| 开关 | 控制范围 |
|---|---|
| `group_social_enabled` | 群聊对象识别、发言判断和以下六项策略的总开关 |
| `group_image_enabled` | 默认开启，允许本轮公开分享的图片参与判断，要求同时开启 QQ 视觉和主动接话 |
| `group_motives_enabled` | 角色包里的 `motives` 决定公开邀约、多人讨论的新进展与问候可接的细节。关掉它仍可续接 |
| `group_everyday_enabled` | 默认开启，依赖角色动机。允许对公开愿望、选择、日常吐槽和反差梗优先判断是否适合简短接话 |
| `group_banter_enabled` | 依赖日常接话。允许接花销与进度感叹、改词、夸张、角色应援和找共鸣。关闭可回到上一版日常判断 |
| `group_continuation_enabled` | 真人接住已完整送达的问题或建议时，允许优先判断一次。不会定时追问 |
| `group_voice_filter_enabled` | 只选与本轮动作及关键词匹配的至多一条示范。明确续接时优先用真实对话 |

按群查看最近 45 秒最多 6 条现场消息。每群最多保留 2 个待回应点，同一人 90 秒内可隔至多 2 条插话接回原题。默认每群每 600 秒最多判断 3 个优先候选，实际主动发送另计，受「每群频率限制」约束。只需暂缓新增优先候选时可把 `social_candidate_limit` 调为 0。

日常接话仅考虑不超过 `everyday_max_chars`（默认 48）的公开短句。每群每 600 秒的 3 次优先判断中，日常接话最多占 `everyday_candidate_limit`（默认 2）次。进入判断即占用一次，模型仍可选择旁听。只关闭日常接话时将 `group_everyday_enabled` 设为 `false`。

用 `GET /api/qq/ops/group-params` 的只读字段 `participation` 核对进程加载的策略。接梗沿用日常优先判断配额。近邻问答保护 `banter_exchange_seconds` 默认为 15 秒，相关问答和其他机器人仍按 45 秒窗口让位。改词需要紧邻的真人原句。

公开图片走独立的 `image_share` 判断。无正文、附 QQ 表情标签或带配文的当前图片都可以参与，无需先抽中普通闲聊。默认每群每 600 秒最多 2 条图片消息进入优先判断（`image_candidate_limit`），同时消耗全群 3 次优先判断中的一个名额。识别失败、只有账号或文字、涉及隐私、其他人正在问答、话题已过或缺乏接话依据时保持安静。明确 @ 的图不占用这个名额。

主动接图和被 @ 时共用视觉模型、外观比对与图片检索策略。两者都结合动作、目标、配字与相关前文理解图意。识图和补查可能产生费用。同时开启 `QQ_VISION_WEB_RESEARCH` 与 `web_search.enabled` 时，需核实的公开梗图、虚构角色或周边可按需把图片和问题发送给配置的图片检索服务。普通情绪表情、真人照片、识别为私密或敏感的截图、发言人要求不查的图片不补查。检索超时保留已读出的画面，外观和检索候选只作参考。引用旧图优先复用原说明，补读旧图不额外联网。主动接话判断不会拿图中文字发起普通网页搜索。

在 `recent_decisions` 查找 `reason=image_share`，检查 `detail`、`verdict` 和 `segments`。例如 `candidate_quota` 表示优先判断额度已用完，`image_unreadable` 表示没有获得可用画面，`organic:image_share` 表示已决定接话，最终由 `status=sent` 确认送达。

控制台将已进入参与判断、最终未回复的记录标为「旁听」，显示原因和判断耗时。展开原始记录可查看 `group_decision`。比对 `model_target`、`model_participation`、`model_confidence` 和 `social_hold` 与最终的 `verdict`、`participation`，用 `understanding` 判断是否超时。没有生成调用链时不显示跳转按钮。

本地控制台的 `GET /api/qq/snapshot` 在 `extra.v60.recent_decisions` 中提供最近 256 条进程内决策。按 `event` 和 `linked` 关联事件，检查 `target`、`reason`、`motive`、`priority` 和 `detail`。再看 `selected`、`generated`、`segments`、`status`、`media` 与 `feedback`，区分选中、生成、投递及反馈。图片冷却和成功发出文字提示可能同时成立。该数组不含群聊原文、账号或平台消息编号，进程重启后清空。诊断时只导出这个数组，完整快照还有其他业务数据。

### 视觉匹配资源

可选的本地视觉匹配读取 `shared_canon/visual_profiles.json`、`data/models/clip_visual_q8.onnx` 和 `data/models/gakumas_reference.npz`。参考图片位于 `data/models/gakumas_reference/`。索引中的角色顺序必须与档案一致，命中仅作为候选提示。生成脚本 `scripts/build_visual_index.py` 会写入本地索引，带 `--download` 时还会访问外部来源。普通安装和门控不要求重建这些资产。

[补充图库清单](../shared_canon/visual_gallery.json) 列出公开的 Q 版、玩偶和换装素材及文件校验值。已有基础索引后，运行 `python -X utf8 scripts/build_visual_index.py --supplement` 生成独立的 `gakumas_supplement.npz`。缺少公开素材时可加 `--download`。用 `--check-supplement` 代替 `--supplement`，即可在相同的开发留出图上对照两个版本。运行中的 Bot 需要重新启动才能加载代码与新索引。补充索引缺失或与清单不符时仍能使用基础索引。

### 私聊图片与追问

私聊识图和文字按同一会话的入队顺序处理。后发的「宝贝，这是谁」只会引用同一人的最近一张有效图，允许连续追问。默认最多回看 4 轮，原图距今不超过 600 秒，窗口由 `conversation.history_turns` 和 `understanding.topic_ttl` 控制。中间换话题、有新引用或新图、多图、识别失败、消息撤回时会停止追溯。追问沿用视觉说明与未确认的候选，不会重读原图。排查时核对 trace 的 `conversation.image_memory.source_turn`、`image_origins`、`candidates`、`conflicts` 和 `post_gate.evidence_violations`。

回放工具把输出保存在本地忽略目录 `data/reviews/`。其中包含私聊文本，分享前需要再次检查。

1. `python -m evals.replay_c2c_images --character-id <角色ID> --start-turn <起始轮> --end-turn <结束轮>` 从只读快照取出连续的 Owner 私聊，使用内存库与固定答句检查流程。只支持每个图片轮次一张图。用 `--bge` 启用已缓存的本地向量模型。
2. 需要重新识图时，先确认外发范围与费用，再运行 `python -m evals.caption_c2c_images`，传入相同的角色与轮次、每个图轮的 `--image <轮号> <本地图片>`、`--output <新文件名.json>` 和 `--yes`。这一步会向配置的视觉模型发送图片。已有视觉结果时用 `--rescore <旧结果路径>` 替代 `--yes`，只做本地图像比对。
3. 第一步加 `--vision-results <结果路径>` 可复用视觉结果。额外指定 `--live --yes` 才会付费发送脱敏对话提示。每一轮的回答进入下一轮历史，理解计划、角色状态与摘要沿用原记录。两种回放均关闭搜图和 QQ 发送。候选数、接续轮号、最终回答应分别核验。

### 判断回复有没有被改写

在控制台点「查看调用链」，查看「回复检查」。`post_gate.decision` 区分通过、仅记录、局部修正、整段替换和硬拦截。旧记录未区分处理方式，仍可查看原来的命中项。`observations` 只记诊断，`evidence_violations` 记录引发修正的依据。`review_ms` 只计本地回复检查耗时，不含生成、流式安全门和 QQ 发送。

群里描述「找遍整个群聊」时，原话留在正文。需要代为互动时，只有可核实的本群成员才会进入推断的对象字段。重名且没有明确 @ 时不代为点名，也不摘录同名成员的发言。

`python -m evals.replay_qq_guards --label after` 可在保留本次聊天库、图片说明和上次私聊回放文件的机器上复测。它只读定位指定的群聊和私聊，在内存库里重放，关闭网络检索、模型请求和 QQ 发送。报告保存在 `data/reviews/`，只含判定和轮次信息。历史替换前的草稿没有保存，合成对照只能验证给定说法能否通过。原始私聊答复作为独立对照，不进入后续轮次。

## 1. 已锁定的设计选择
- **群聊会话隔离**：默认 `per_user`（`qq_grp_{group_openid}_{member_openid}`），防止群友串记忆或互刷好感；如需全群共享上下文，可将 `QQ_GROUP_SESSION_SCOPE` 改为 `shared_group`。
- **同会话并发策略**　每会话使用有界串行队列，默认 `QQ_SESSION_MAX_QUEUE_DEPTH=2`。私聊图文和点名群图先预留位置，再由会话工作任务识图。队满时每批合并一次提醒，逐条计入 `overflow`。私聊控制指令另有一个位置。空闲工作任务默认 60 秒后退出，下一条消息按需重建。
- **真人限频**　每群每位普通成员的明确提及默认 15 秒最多 6 次，超额时提示一次，时间窗过后自动恢复。机器人回声单独拦截。参数见 `understanding.direct_burst_limit` 和 `direct_burst_seconds`。主动参与沿用独立的候选上限、发送限额和冷却设置。
- **运行架构**：进程内直连 `TurnOrchestrator`（共享 SQLite WAL 与 FIFO 异步队列，严格单进程）。
- **被动回复与安全**：自动剥离 `@机器人`、`<thought>`、`[expr:...]` 与内部标签；长回复分段并递增 `msg_seq`；发送前检查被动回复 TTL（默认 `270s`）与独立 QQ 风控词表（命中自动降级为角色 `moderation_fallback_lines`）。

## 2. 安装与 `.env` 配置

```powershell
# 在 C:\Users\user\Desktop\QQbot 目录下执行
pip install -e ".[backend,qq,dev]"
Copy-Item .env.example .env
```

在 `.env` 中填入：
- `DEEPSEEK_API_KEY`（真实对话必填）
- `QQ_BOT_APPID` 与 `QQ_BOT_SECRET`（从 [QQ 开放平台](https://q.qq.com/) 机器人后台获取）
- 可选的 `QQ_SAFETY_WORDS_FILE` 指向纯文本文件，每行一个敏感词，支持 `re:正则表达式` 和 `#` 注释。修改后在控制台顶栏打开「服务信息」，点击「重载敏感词表」。
- 可选（推荐开启）：唯一制作人身份锁
  - `QQ_OWNER_LOCK_ENABLED=true` 默认开启。[普通成员策略](../backend/adapters/qq_bot/audience.py)允许按人会话发展友谊和新增友谊里程碑，最高 Lv20、`close`。不得获得制作人称呼、恋爱关系或更新专属标志。共享群另受下文写入限制。
  - `QQ_OWNER_OPENIDS=openid1,openid2`（支持填多个 `user_openid` / `member_openid`，也可在控制台「群聊与成员」中设为制作人，持久化于 `data/qq_aliases.json`）
  - `QQ_OWNER_ROLE_TITLE=制作人`
  - `QQ_NON_OWNER_LONG_TERM_MEMORY=true` 控制普通成员的长期记忆写入。该设置不改变好感与关系上限。

## 3. 启动命令

**琴音角色卡**　新进程读取[角色卡 rc2](../characters/fujita_kotone/character_card.json)。[人物侧写](FUJITA_KOTONE_PORTRAIT.md)记录原作依据和改编方法。只有已核验的制作人私聊会收到专属语气提示。模拟器里自称制作人不会取得这个身份。

**本机对照测试**　改写前的琴音四组私聊的[操作步骤和实测记录](V4_M0_M1_REPORT.md)使用隔离回放，打开已生成的本地 HTML 即可。正式 QQ 和控制台模拟器均不加载实验副本。

**重复启动**　再次双击 `start_qq_bot.bat` 或运行 `python -m backend.qq_bot` 时，启动器会核对本项目的本机登记、端口监听进程和运行模式。同端口、同模式的旧实例会先处理退出请求，关闭服务并释放数据库。新实例随后加载当前代码和启动参数。双击启动时，浏览器会在新控制台就绪后打开。

**切换模式与冲突处理**　需要在同一端口切换正式和模拟模式时，加 `--replace-console`。若旧实例未登记、归属不明或 40 秒内未完成退出，启动器会提示冲突并停止，不会强制结束进程。老版本可能在等待浏览器长连接断开，此时请关闭旧控制台页面，确认旧实例退出后再试。离线模拟器可单独使用 `--mock --console-port 8089`。请勿通过换端口并发启动使用同一账号或数据库的正式实例。

### 3.0 Windows 一键启动（推荐）

正式实例会在打开数据库前独占同一本机系统用户下的账号和数据库路径。即使不同端口或带 `--no-console`，任一资源冲突也会停止启动。锁在系统用户目录的 `.qqbot/writers` 下，以资源摘要命名。进程正常退出或意外终止均由系统释放，残留的空文件可以保留。请勿手动删除运行中实例的锁文件。模拟实例使用内存会话、独立的临时授权和绑定，表情工坊和控制台运行参数也写入临时目录，退出模拟实例后清理。
直接双击仓库根目录的 **`start_qq_bot.bat`**：
- 自动检测安装了依赖的 Python 环境并校验 `.env`；
- 在同一进程中启动 **P2–P4.5 全栈引擎（Hybrid / Canon / Style RAG + 独立 Jieba）** + **QQ WebSocket 网关** + **实时观察台**；
- 就绪后自动打开浏览器 `http://127.0.0.1:8088`。
- 离线体验控制台：`start_qq_bot.bat --mock`（无需 QQ 凭据和 API Key）。
- 如需启动主项目网页调试台（前后端分离聊天 UI）：双击 `start_dev.bat`。

### 3.1 离线体验与压测（命令行）
```powershell
python -m backend.qq_bot --mock --console-port 8088 --open-browser
```
仅在 `--mock` 实例的控制台中展开**交互模拟器**。正式实例拒绝模拟请求，避免模拟指令改动真实会话。可模拟群聊 `@`、私聊和斜杠指令，也可连发 4 条消息检查队列与溢出处理。模拟消息不会投递到 QQ。

`--mock` 使用内存会话库和独立临时工坊。另可运行 `python -m pytest backend/tests/test_qq_console_workshop.py`，避免改动正式候选。

### 3.2 接入真实 QQ 开放平台 WebSocket（命令行）
```powershell
python -m backend.qq_bot --console-port 8088 --open-browser
```
- 同时启动 QQ 官方 WebSocket 网关监听（`C2C_MESSAGE_CREATE` + `GROUP_AT_MESSAGE_CREATE`、`QQ_BOT_SANDBOX` 已正确传递）与实时观察台 `http://127.0.0.1:8088`。
- 如需无控制台静默运行，加 `--no-console`。

## 4. 机器人斜杠指令

普通按人会话沿用下表。共享群可聊天、查看角色和帮助，禁止重置、切换、强制修改及共享关系增长。通用 HTTP 调试入口拒绝对 `qq_grp_` 会话写入，按人会话可走 QQ 控制台。重生成只支持能安全重放的普通本地文本，身份、群上下文、引用或附件不能复核时返回 409 并保留原轮。

**历史群会话**　旧版记录在核实归属前按只读处理。新事件到达时，用保存的末轮记录核对群与成员。缺少证明（包括零轮且只有旧元数据）、群或发言人存在冲突时拒绝本次接入，包括聊天和指令，并记录 `qq_group_route_unverified`。保留原库和路由文件以便后续核对，不要靠拆分带下划线的会话 ID 或修改昵称来授权。

| 指令 | 说明 |
| :--- | :--- |
| `/help` | 查看指令说明 |
| `/characters` | 列出当前可用角色 |
| `/switch <角色ID或名称>` | 切换当前会话绑定的角色并重置该会话 |
| `/reset` | 将当前个人会话的历史、记忆与关系状态重置为角色初始值 |
| `/forget` | 删除当前个人会话的历史、画像、个人记忆、里程碑和标记，保留关系阶段及好感 |
| `/status` | 查看当前角色、处理状态、轮次、关系阶段、好感与心情 |

重置和遗忘都限定于本人当前会话。群公共事件、平台原消息、已有备份与限频、去重记录保留。撤权会使同一用户的在途凭据失效并检查已核实的所有个人会话。交给平台的消息仍有可能晚到。若提示仍在处理中，请用 `/status` 核对，不要把超时当成重置成功。

角色切换先持久化会话代次与待切绑定，再在同一 SQLite 事务里替换旧会话，最后以主库已提交角色核对绑定。恢复时请保留同一时期的会话主库、投递账本、角色绑定和权限文件。若权限或绑定文件损坏，先从备份恢复，不能靠删除文件清除冲突。

## 5. 控制台导航与监控指标

默认隐藏调用记录中的收发正文、原始提及和搜索摘要。仅在本机短时排查时设置 `QQ_DIAGNOSTIC_BODY_HOURS` 并重启，取值 0 到 24 小时，0 为关闭。到期清除进程中诊断正文并刷新已连接面板。此开关不删除业务会话、调试调用链、备份或已导出的内容。完整控制台保留会话编号等管理信息，只应在受信本机使用。

展开运行概况可以看到投递账本的待结算、处理中和暂停会话数量。暂停项需要核对主库与投递库，详见[对账与恢复](V4_IMPLEMENTATION.md)。`extra.v60.performance` 提供体验统计。按最近 200 个入站结果排除模拟样本，分别统计静默、超额、拒绝、结果未知、部分确认和完整确认。首段、末段和图片确认从接收入口开始计时，只统计有实际确认的样本。各阶段可能并行，耗时不应直接相加。分位数按最近秩计算，缺测不按零处理。费用用已回报的前台模型用量及管线参考费率折算，漏报请求和后台工作另计。今日用量表覆盖整个进程，口径与最近任务窗口不同。

使用深绿顶栏下的横向导航切换监控、审核、群聊成员、知识库、群聊记忆、调试和维护页面。默认显示浅色主题，可在顶栏切换深色。切到「表情工坊」后再加载审核列表，查看实时调用时无需同时加载表情图片。

「实时监控」展示以下指标。
- **总调用（群 / 私 / 指令）**：实时区分流量来源；
- **运行中 / 排队中 / 溢出 / 超时**：监控群聊突发拥塞与被动回复 TTL 损耗；
- **Prefix Cache 命中率 & Token 损耗**：实时统计 `prompt_cache_hit_tokens`、`cache_miss`、`completion_tokens`；
- **平均 / P95 总耗时、排队等待 `queue_wait_ms`、可见 `visible_ttft_ms`**；
- **门禁与风控**：越狱偏转、流式门禁重试、Stage 3 尾句替换、QQ 平台二次敏感词拦截及触发规则；
- **单条调用展开详情**：完整 `session_id`、`group_openid`、`actor_openid`、`msg_id`、已剥离 `<thought>` 字数、表情标签、Lorebook 命中与分段数 `msg_seq`。

## 6. QQ 开放平台后台准备清单
1. 登录 [QQ 开放平台](https://q.qq.com/) 完成个人实名认证并创建机器人，取得 `AppID` 与 `AppSecret`。
2. 在「开发设置」将事件接收方式设为 **WebSocket**。
3. 添加自己或测试群到沙箱/白名单，在手机 QQ 群设置中开启机器人权限（默认仅 `@`）。
4. 确保运行机器常驻联网且可访问 `api.bot.qq.com` 与 `api.deepseek.com`。
