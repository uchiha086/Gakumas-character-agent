# 声纹（语气像不像）与群聊体验大幅整改方向与计划（v4.0 提案）

> 状态：方向与路线提案（尚未改动引擎/生成代码）。基于网上开源项目与论文调研 + 当前仓库代码逐行核查。
> 用户实测反馈：切到 A0 默认后私聊语气仍“不像”；群聊回复也不行。

---

## 一、先讲清楚：为什么 G1 盲评 A0 赢了，实际聊起来却还是不像？

G1 盲评只回答了“四个单阶段/二段方案里谁犯错最少”，**没有回答“谁像藤田琴音”**。
A1（动态风格样例）和 A2（导演提示）在测试集上引入错配情绪口癖，B1（二段改写）又慢又 OOC，所以干净的 A0 胜出。但 A0 把声纹资产几乎全关了之后，剩下的就是 **通用助手底座 `deepseek-chat` + 书面风格形容词 + 10 条固定静态例句**。一离开测试集那 40 个轻松情绪话题（写代码、上班开会、现实烦恼），DeepSeek 的“高情商贴心助手”先验立刻回来——语气自然“戴了琴音名牌的通用网友”。

### 1.1 私聊“不像”的五个结构性根因（本地代码证据）

1. **底座先验过强，而声纹只写在规则形容词里，没进模型参数分布**
   `dialogue_generator = "deepseek-chat"`。模型骨子里是 helpful assistant；prompt 里写“像日系后辈、短促口语”只能管一时，遇到技术问题/严肃建议立刻滑回“先共情再建议再总结”的客服/助教腔。
2. **Prompt 是“禁令墙”，示例太少且静态**
   `prompts/dialogue_generator.md` Section A 与 `character_card.json.speech_style` 堆了大量否定约束（禁方言、禁大陆梗、禁刷嘿嘿、禁本小姐、禁不过嘛、禁拉回训练……）。`few_shot_examples` 只有 **10 条固定例句** 永远放在 Msg 0 最开头，既不随场景变化，也缺乏“同一意图下的坏说法 vs 好说法”对照。
   与此同时仓库里明明有 **6667 行原作台词**（`corpus/fujita_kotone/dialogue/story_lines_all.jsonl`）、259 条 `style_exemplars.json`、50 个故事来源的 `voice_model.json`——**绝大多数真实台词根本没进入模型的上下文**。
3. **旧的风格注入方式本身设计错了，所以输给 A0**
   旧的 `style_exemplar_rag` 每条只截 **60 字**（`max_exemplar_chars: 60`），格式是 `(mood_gear / situation) -> 孤立台词碎片`，按向量相似度塞 2 条；`voice_guidance` 塞的是句长统计 `p25/p50/p75 字` 和导演提示。孤立碎片没有“前一句对方说了什么→她怎么接”的触发上下文，模型只学到口癖皮毛；在情绪不匹配时强行模仿，反而更不像人。
4. **尾部元数据/系统调试腔喧宾夺主，把模型拉进“遵守规则的 AI”视角**
   `context_orchestrator.py:build_ephemeral_tail` 在每轮最后一条 user 消息末尾放 `mood=... | affection=... | stage=...`、`deflect_dir=false`、`门禁重试反馈：（无）`、`口癖频率纠偏` 等工程标签。模型最后读到的全是“系统审计字段”，回答自然变成“执行规则的任务输出”。
5. **“去场景化/默认你/防 OOC”矫枉过正，磨平了性格棱角**
   Section A 首段大量强调“不硬拗回学校/演出/训练/熟人”“不编造近况”“默认称你”。为了守住指标，模型在闲聊里变得过分拘谨、客气、正确，而她真正的辨识度（精明爱钱但心软、不服输、毒舌吐槽同伴、被直球夸一秒破功）没有被高对比度的冲突场景激活。
   另外历史里的助手旧台词未做声纹筛选，一旦模型前面回了通用腔，后面会把自己的旧话当范例自我强化漂移（self-conditioning）。

### 1.2 群聊“不行”的六个结构性根因（本地代码证据）

1. **把群聊对话塞成了“会议记录列表”，破坏了对话轮次结构**
   `orchestrator.py` 在群模式直接令 `assemble_history = []`，再把 DB 最近 20 条公共消息拼成 `- [HH:MM] 名字: 内容` 放进 `<untrusted_memory_data>`（`context_orchestrator.py` 的 `group_section`），最后外面再套 `<user_message>发言人：xx ...</user_message>`。
   对话微调模型最敏感的是 `role=user` 与 `role=assistant` 交替的对话结构；把聊天日志包成 Markdown 列表塞进尾部数据块，模型会被引导成**“总结聊天记录/旁观点评”的秘书模式**，而不是像群友一样接话。
2. **没有消息合并（防抖窗口），真人连发几条短句就被当成多条指令连续抢答**
   Bridge/引擎逐条消息独立触发一轮 LLM 与 FIFO。QQ 群真人习惯连发 2~4 条短消息说一件事，现在会出现：对方发“在吗” bot 回一句 → 发“我跟你说个事” bot 又回一句 → 正题才来。在群里显得碎、急、爱刷屏。
3. **生成期间的新消息不打断、不重算，回答发出去时话题已经过去了**
   群消息刷得快，一次生成 2~5 秒，发出来时群友早聊到下一个话题了，bot 还在认真回复三分钟前那句话（答非所问、接错梗）。
4. **“何时说 / 对谁说”机制太粗**
   - `reply_willingness.py` 只是一个即时打分阈值（`reply_threshold: 0.55`），缺少群聊氛围/对话线程的概念。
   - `onebot_bridge.py` 对群上下文传的是 `recent_messages: []`（靠服务端拉最近 20 条 `messages` 表），且只传了布尔 `mentioned_bot`。**OneBot 原生的 `reply`（引用回复）消息段没有用于精准定位“他在回 bot 的哪句话”**——群里最自然的回复方式（长按/右键回复 bot 气泡）容易漏接或找错对象。输出也没有可靠地用 OneBot `reply` 段回指触发消息，多个人同时说话时群友分不清 bot 在回谁。
5. **G2 方案 A 概念混淆：“共享房间好感”和“砍掉群摘要”**
   之前为了省工作量，把群里的 `affection` 做成所有人共享的房间数字、并一刀切禁止任何群摘要：
   - 角色自己的心情（mood）和“她对每个群友各自的亲疏好感”本应是两个维度。共用好感意味着 A 惹她不悦，B 也莫名看她冷脸。
   - 群聊只允许看最近 20 条消息，超过 20 条的群聊大背景（下午聊到哪了、刚开的玩笑）完全丢失，接梗没有上下文。
6. **私聊的“禁大陆网络梗/日系半敬语”规则原样压到了 QQ 群聊上**
   `speech_style.tone` 明令禁止大陆网络热梗、市井词，并要求日系后辈拖尾敬语感。这在私聊还原原作是对的，但放在满屏梗图和“草/乐了/绷不住”的中文 QQ 群里，角色说话会像一位来做客视察的日语翻译，完全接不住群友的梗。

---

## 二、开源项目与论文调研：哪些思路值得抄，怎么抄到我们仓库

### 2.1 对标项目速览

| 项目 / 方向 | 代表链接 | 核心可借鉴机制 | 不建议照搬的部分 |
|---|---|---|---|
| **MaiBot（麦麦，群聊“赛博网友”）** | [文章架构梳理](https://cuobiezi.net/t/show/1cgg)、[releases（表达学习/talk_frequency/normal-focus）](https://github.com/SengokuCola/MaiMBot/releases)、[MaiMBot-Classical](https://github.com/SengokuCola/MaiMBot-Classical) | 核心理念 **“最像而不是好”**，不做满分客服；`normal/focus/auto` 群聊模式；概率发言频率 + 心流重复检查；planner 行为规划（先决定说不说/干什么动作，再生成）；**群友表达方式/黑话学习**；多条拆句发送 + QQ `reply` 段；表情包互动 | 随机故意打错字（对特定日系角色容易毁人设）、重型 MongoDB + 全量插件生态（我们已有 SQLite + 四层引擎，只借算法不搬架构） |
| **SillyTavern（酒馆角色卡与群聊）** | [FAQ 长度/被动接话/Author's Note](https://sillytavern.wiki/usage/faq/)、[Guide（深度注入 Author's Note）](https://aituts.com/sillytavern-guide/)、[talkativeness 与群聊](https://m.blog.csdn.net/gitblog_01012/article/details/157367231) | **Author's Note / Character's Note 用自然语言放在对话浅深度（depth 1~4）**，而不是尾部堆工程字段；Example Messages 用成段示例对话示范语气；群聊 `talkativeness` 控制谁接话；多角色交换卡防人格串味 | 大型小说式动作旁白预设（与本作纯气泡/禁动作旁白契约冲突） |
| **ChatHaruhi（动漫角色复活，脚本记忆+模拟对话扩增）** | [智源介绍与仓库说明](https://hub.baai.ac.cn/view/29003) | 32 个动漫角色 54K 对话；**把剧本里的真实角色台词提取成角色记忆，同时用原作角色反应方式生成“现实日常模拟对话”把语料从 23K 扩到 54K** | 直接把原作剧情台词原文照搬进日常聊天（会三句不离学园） |
| **DITTO（角色扮演自对齐）与边界感知数据合成** | [DITTO 方法介绍](https://zhuanlan.zhihu.com/p/700530450)、[Boundary-Aware 角色对齐论文](https://arxiv.org/html/2409.14710v2) | 自提问生成角色专属 query + 反事实边界筛选 SFT 数据；用“非角色/越界回答”构造负样本做偏好对齐 | 盲目大批量合成无人筛选的数据（会稀释原作声纹） |
| **Character-LLM / CharacterGLM / RoleLLM / Neeko** | [角色扮演综述 arXiv:2404.18231](https://arxiv.org/html/2404.18231v1)、[FudanDISC 角色智能体索引](https://github.com/fudandisc/socialagent) | 角色专属 SFT 数据（profile, query, response）三元组；`completion_only_loss` 只训练 assistant 回复；**Neeko 动态 LoRA**（多角色共用一个基座，按角色切换独立 LoRA 适配器） | 为单一角色全参数重训一个大模型（成本高且容易灾难性遗忘通用能力） |
| **开源中文 RP 微调模型与训练框架（MS-SWIFT / LLaMA-Factory）** | [Givenn/Qwen3-4B-Roleplay-Chinese](https://huggingface.co/Givenn/Qwen3-4B-Roleplay-Chinese)、[ArityFlow-Qwen3-4B-RolePlay](https://huggingface.co/ArityFlow/ArityFlow-Qwen3-4B-Instruct-2507-RolePlay)、[Index-1.9B-Character](https://modelscope.cn/models/IndexTeam/Index-1.9B-Character/summary)、[ms-swift](https://github.com/modelscope/ms-swift) | 已有基于 Qwen3-4B + ChatHaruhi-54K + roleplay-zh 数据集的成熟中文角色扮演微调先例，MS-SWIFT 支持 QLoRA（NF4）单卡训练；Index-1.9B-Character 支持用户上传角色对话语料做 few-shot/定制角色 | 小参数 RP 通用模型直接替代全部任务（复杂代码/知识问答能力可能下降，需分流或选更大底座） |
| **CharacterEval（中文角色扮演评测）与 RoleEval / InCharacter** | [CharacterEval GitHub](https://github.com/morecry/CharacterEval)、[FudanDISC 索引](https://github.com/fudandisc/socialagent) | 多维度角色一致性/对话能力/吸引力评估（4 维 13 指标 + 奖励模型）；把“角色一致性”与“讨好用户/流畅度”拆开打分 | 直接用未校准的通用 LLM 裁判替代人类口味 |
| **Multi-Party Conversational Agents Survey（多参会话综述）与 AstrBot** | [MPCA Survey arXiv:2505.18845](https://arxiv.org/html/2505.18845v1)、[AstrBot Wiki](https://github.com/AstrBotDevs/AstrBot/wiki/zh-use-command)、[AstrBot 防抖合并插件 issue](https://github.com/AstrBotDevs/AstrBot/issues/3633) | 多参会话三大核心子任务：**Turn Detection（何时说）→ Addressee Selection（对谁说）→ Response Generation（说什么）**；AstrBot 的 `unique_session` 会话隔离、`/stop` 取消运行中任务、连续消息防抖合并插件、唤醒门控（`is_wake`） | 把多智能体编排（多个 bot 互相对话）那套复杂机制搬来——我们主要是“一个角色在真人 QQ 群里当群友” |

### 2.2 一个关键的技术判断：不要再回到 B1“二次改写”路线
G1 已经用人类盲评和延迟数据证明：**让通用模型先写一份助手腔草稿、再用另一个 prompt 把它“翻译成琴音腔”（B1）又慢又有翻译腔**。
真正能改变声纹的是两条路：
1. **参数内改变分布**：直接在“给定角色设定 + 现实用户输入 → 琴音最终回答”数据上做 **SFT + DPO**（模型一次性直接生成最终回答，不是改写别人的草稿）。
2. **上下文给对示范**：给它看“别人说一句 → 琴音怎么接”的完整成对片段（自然语言 Author's Note 提示），而不是 60 字孤立碎片或句长统计数字。

---

## 三、总体整改方向

两条主线并行推进，共用一套新的声纹/群聊评测尺子：

- **私聊主线：从“Prompt 描述风格”转向“真实台词范例上下文 + SFT/DPO 参数化声纹（LoRA 可插拔）”**
- **群聊主线：从“私聊降级拼接”转向按多参会话三要素重构——独立群事件缓冲层（合批/防抖/可取消）→ 发言意愿与指向判定（何时说/对谁说）→ 原生多轮对话历史 + 群友语域（说什么）**

架构上严格遵守现有 `AGENTS.md` 四条底线（四层 DAG、engine 不依赖具体 I/O SDK、阈值 SSOT 在 `pipeline.config.yaml`、不硬编码角色 ID）；新增表结构若必要走 `user_version=3` 迁移并在 DDL 前在线备份到 `backups/`；`holdout/` 与原作 `blind` split 绝不进入训练集、角色卡或 few-shot。

---

## 四、详细实施方案

### Workstream A：评测尺子先重做（P0，一切声纹改动的地基）

参考 CharacterEval 与 SillyTavern 范例评估经验，把“像不像”从模糊的胜率变成四类可度量指标。

1. **原作黄金对照集（测试“像不像她会说的话”）**
   - 从严格隔离的原作 `blind` split 抽取 80~120 个片段（含对手台词/前情上下文 + 琴音真实原台词），**永不写入角色卡、few-shot 或训练集**。
   - 给模型同样的前情上下文生成回答，用**跨家族裁判或声纹奖励模型**（若只有 DeepSeek 则标注代理指标）对比“生成的回答”与“原作真实回答”在反应方式与措辞风格上的一致性，并附人类抽检（1~5 分 Likert 像不像原角色）。
2. **现实日常“漂移难场景集”（测试会不会滑回客服腔）**
   - 60 题独立构造（不与 `holdout/` 或现有 `voice_ab_holdout.json` 重合）：被老板骂、让帮看 Python 报错、深夜 emo、被直球夸、被抬杠、催还钱、催上线打游戏、连续追问细节等。
   - 确定性指标（零 LLM token）：
     - **句长分布**：每条回复字数中位数、>60 字长段比例（原作中位约 21 字；目标闲聊句长中位 ≤32 字、长段率 ≤15%）；
     - **AI 客服/鸡汤模板命中率**：如“听起来你…”“我能理解你的…”“虽然…但是…”“不过嘛”“总之先…”；
     - **口癖集中熵**：前 2~3 字开场重复集中度（防止“诶诶——”每轮开头）。
   - 多轮自我漂移指标：同一话题连续聊 20 轮，比较第 1~5 轮与第 16~20 轮的小作文率与口癖漂移。
3. **历史自我腔调污染隔离**
   - 渲染进 prompt 的助手历史消息增加“轻量清洗”选项（去掉历史里已知的旧版口癖污染/动作旁白残留，仅保留干净台词；不篡改数据库原文，只改 prompt 投影），防止模型反复模仿自己早期跑偏的回答。
4. **门禁**：新的评测脚本离线确定性指标可在 `gate.py` 外作为 `evals/` 独立门禁运行；任何后续声纹 SFT/DPO 或 Prompt 改版，必须在“原作黄金对照集 + 现实日常漂移集”上双指标同时不比基线差才算有效，禁止只凭 40 题单次胜率宣布胜利。

### Workstream B：私聊声纹快速改进 V1（P2，1~2 周，零微调，先见效）

**目标**：在不训练模型的情况下，把“通用助手读规则”改造成“泡在正确场景示范里的演员”。严格避开旧 `style_exemplar_rag` 的坑。

1. **资产重建：黄金“触发→回应”片段库（替代 60 字碎片 `style_exemplars`）**
   - 从 6667 行原作台词里按完整对话回合切分（前 1~2 句对方/旁白上下文 + 琴音完整连续回应，不截断 60 字），清洗掉纯剧情设定依赖重的段落，精选 **100~150 个黄金片段**，按**社交动作标签**人工核对标注（8 类：开心分享、疲惫吐槽、被夸破功、技术/求知正经回答、拒绝与边界、抬杠拌嘴、撒娇亲密、安慰他人）。
   - 每个片段在索引里附带 `social_act` 标签与 `scene_type`（日常/冲突/亲密/严肃）；保证严肃/技术类片段绝不带恋爱或夸张玩梗语气。
2. **检索改为“先判社交动作，再按标签抽范例对”，而非裸 BGE 相似度**
   - 用本地规则 + 轻量关键词/极性判断（0ms，不调 LLM）判定当前轮 `social_act`（拿不准时宁可不注入风格范例，走纯 A0 也不乱注入）。
   - 命中时从对应标签桶抽取 **2 个完整对话对片段**（同桶内轮换去重，最近 5 轮用过的例子不再重复抽取），包装成 SillyTavern `<START>` 风格的简短示范块（`# 日常接话示范（仅参考语气节奏，内容与本聊无关）`），放在 `<trusted_style_reference>` 内，**严禁带“她说过的具体剧情事实”被当成当前事实**。
   - **技术/编程问题一律不注入情绪范例**，只给节奏上限约束，避免在技术题上冒出撒娇口癖（这是用户日常最常觉得“怪”的地方之一）。
3. **Author's Note 替代尾部审计字段**
   - 把 `build_ephemeral_tail` 里每轮必渲染的 `mood=...|affection=...` 英文字段、`deflect_dir: false`、`门禁重试反馈：（无）` 等从常驻尾部移除（这些保留在 Trace JSON 供调试，不进 prompt 文本）。
   - 改为把一句**自然语言、角色视角的 Author's Note** 注入到对话历史**倒数第 2~4 条消息之后**（depth 2~3，可配置，区别于最后一条 user 消息的永冻前缀以兼顾缓存与注意力）：
     例如：`（她现在心情放松，和对方已经是熟朋友，说话随意短促，该吐槽就吐槽，不用客套安慰。）`。
   - 防线不降级：安全/防注入规则保留在系统提示与 `<untrusted_memory_data>` 标签边界里；`deflect_in_character` 为 true 或门禁重试时，才把简短反馈放进 Author's Note。
4. **System Prompt 减肥 + “坏 vs 好”对照改写**
   - 将 `dialogue_generator.md` 与卡片 `speech_style` 里冗长重复的中文禁令压缩约 50%，只留 6~8 条核心底线（身份、称呼、时间设定边界、防注入、原作人物否定边界、禁动作旁白）。
   - 在静态角色卡里加入 **6~10 组「❌通用腔 / ✅琴音腔」同题对照**（这是比“严禁客服腔”三个字有效得多的示范）：
     - 例如用户说“今天加班好累”：❌“听起来你今天很累呢，记得早点休息，身体最重要哦～” ✅“呜哇，又加班……你们老板是把你当永动机了吗。回去赶紧躺着，别硬撑啦。”
     - 为琴音与麻央分别编写（engine 只提供模板槽位，对照写进各自角色包资产，引擎零角色硬编码）。
5. **Sampling 与口癖反馈微调**
   - 将 `presence_penalty` / `frequency_penalty` 对短句的副作用实测校准（presence penalty 偏高会促使模型刻意换生僻词）；针对声纹 LoRA 部署后重新做一次 0.7~1.0 温度网格小盲测（本地小模型对温度的敏感度与 DeepSeek 完全不同，不能直接沿用 1.2）。

**V1 验收门禁**：原作黄金对照集风格相似度 + 人类盲评对比“纯 A0 基线”（≥60 组配对盲评，胜率 ≥65% 且客服模板率下降 ≥50%）；TTFT 与 prompt tokens 增幅可控（非联网 P50 TTFT 增幅 ≤150ms）。

### Workstream C：私聊声纹参数化 V2（P3，2~4 周，SFT + DPO LoRA 微调，根治底座助手腔）

**目标**：把琴音的反应模式与语言节奏刻进模型权重，彻底摆脱 DeepSeek 通用助手先验。采用 **Neeko 式每角色独立 LoRA 适配器**，不在一个 LoRA 里混训多个角色。

#### C.1 硬件现实约束与推荐拓扑（本机 RTX 4060 Laptop，8GB 显存）

- **本机 8GB 能做的**：QLoRA（NF4 量化 + gradient checkpointing + seq len 1024~1536）微调 **4B 模型**（如 `Qwen3-4B-Instruct-2507`）。8B 模型在 8GB 显存上做 QLoRA 非常紧张，且 Windows 原生 bitsandbytes/flash-attn/vLLM 环境容易踩坑。
- **推荐实操路径（少踩环境坑、成本低）**：
  - **训练环境**：使用 **WSL2（Ubuntu）装 `ms-swift`** 本地训 4B QLoRA；或者**租 1 张 24GB 云端 GPU（4090 / A10，约 2~3 元/小时）** 用 MS-SWIFT 训 8B（甚至 14B QLoRA），通常几千条数据几个小时内即可完成，总机时成本约 **20~60 元人民币/轮实验**。
  - **推理部署**：训练完导出 LoRA 并合并权重 → 转 GGUF（Q4_K_M / Q5_K_M），在本机用 **Ollama / llama.cpp server** 提供 OpenAI 兼容接口（Windows 原生稳定、CPU+GPU 混合卸载省心）；或在云 GPU 上用 **vLLM** 起服务并热挂载不同角色 LoRA（麻央与琴音一键切 adapter）。
  - **模型分工（重要，避免小模型智力短板）**：
    - `dialogue_generator` 切到微调后的声纹模型（单次直接生成，无二段改写，4B/8B Q4 在本机或云端 TTFT 可做到很快）；
    - `post_turn_analyzer` / `json_slots`（记忆抽取、状态提案、JSON 解析）**继续保留 `deepseek-chat`**（后台异步调用，不占前台首字延迟，结构化能力可靠）；
    - 对高难度代码/复杂逻辑问题保留“可选切回 DeepSeek 生成”路由开关（默认先用声纹模型测，若盲测发现技术问答质量明显下降再启用该分流，不拍脑袋预设）。

#### C.2 训练数据工程（这是成败的 80%，严格防泄漏）

- **只用原作 `train` split 台词与自构造日常场景**，绝不使用 `blind` 原作剧情、`holdout/`、V3 测试题或 G1 `voice_ab_holdout.json` 原题；扩展现有 4-gram 检查到训练 JSONL 对 holdout/评测集的防泄漏校验。
- **三源混合数据集**（目标约 2,000~4,000 条高质量样本，宁精勿滥）：
  1. **原作真实台词重构（约 30%~40%）**：从 6667 行原作里提取 Kotone 台词，带必要前情，改写成自然的“用户对她说了一句日常话 → 她回复原作或微调原作台词”对。避免 assistant 只含剧情专名而脱离上下文。
  2. **现实日常迁移扩增（约 40%~50%，ChatHaruhi 扩增法 + DITTO 自提问法）**：
     - 构造 **1,500~2,000 个现实日常 prompt 池**（工作加班、写代码、点外卖、养猫、失眠、旅行、朋友吵架、追星、游戏抽卡、运动减肥等 20+ 领域，与评测集不重叠）。
     - 用强模型（跨家族 API 或 DeepSeek 多路采样 + 严格筛选）按琴音语料风格做**“日常场景自我提问 → 以琴音的方式思考反应 → 输出短促口语回复”**，清洗掉 `<thought>` 与解释腔，只保留回复部分；再由规则过滤（句长、禁词、口癖频率、非日系敬语模板）+ 跨家族模型/人工打分筛掉平庸样本，保留 Top 50%~60%。
     - 控制原作经典口癖在目标样本中的分布频率与原作统计一致（参考 `voice_model.json` 的统计），防止微调出“每句都喊真是的”的口癖复读机。
  3. **反客服腔对照样本 / DPO 偏好对（约 20%~30%）**：
     - 用 SFT 后的模型自己生成回答（on-policy，DITTO 自对齐核心思想），挑选“通用 DeepSeek 腔/模型自己的平庸回答”作为 **rejected**，人工或严格规则挑选“短促、有性格棱角、贴合场景”的回答作为 **chosen**，做 **500~1,200 对 DPO**（或 KTO 单偏好样本，MS-SWIFT 均支持）。
     - DPO 专门把模型从“周全正确的套话”拉向“有性格的真实反应”，且训练后依然是单次生成。

#### C.3 微调超参起点（4B QLoRA 参考）

- 方法：MS-SWIFT `lora`（NF4 量化基座），`lora_rank: 16`（声纹风格不需要高秩，rank 16~32 足够且不易过拟合背诵剧情），`lora_alpha: 32`，`target_modules: all-linear`，`learning_rate: 1e-4`（SFT）/ `5e-5`（DPO），cosine 调度，SFT 2~3 个 epoch，`per_device_train_batch_size: 1` + `gradient_accumulation_steps: 16`，`max_length: 1536`，`gradient_checkpointing: true`，**`loss_type` / 模板确保只在 assistant 回复 token 上计算 loss（completion-only）**。
- 每一轮训练固定保存 checkpoint，并在同一评测集上与基座模型、`deepseek-chat` 三方盲测对比，绝不“训练完直接宣布上线”。

### Workstream D：群聊管道与交互大改（P1 先做基础层，P4 做深度层）

对标 MaiBot 与 MPCA 综述的“何时说 → 对谁说 → 说什么”三层，替代现在“私聊循环跑在群流水账上”的模式。

#### D.1 何时说：群消息观察缓冲 + 防抖合批 + 可取消重规划（P1 核心）

1. **新增 Group Event Buffer / Turn Scheduler（引擎外的应用层协调器 + 引擎纯函数判定器）**
   - 遵守四层 DAG：把“防抖窗口、并发取消、定时触发”放在 `backend/app/`（应用组合层）或独立 bridge 侧协调模块，engine 只提供纯函数 `evaluate_group_turn(read_buffer, state, config) -> Decision`，不在 engine 内直接 `asyncio.create_task` 操作数据库或 SDK。
   - **观察缓冲窗口（默认 3 秒，可配置）**：某群来了新消息先落缓冲并刷新短定时器；窗口到点时把缓冲里最近 2~8 条消息作为**一批输入**交给意愿判定。同一 `speaker_id` 的连续短消息自然合并理解，彻底解决“连发三条被 bot 抢答三次”。
2. **生成中抢占与去重（Barge-in / Preemption）**
   - 当一批消息触发生成时，记录当前 generation `task_id` 与该批最后一条 `msg_id`。
   - 若生成尚未完成且该群又来新的高优先级消息（直接回复 bot、@bot、或同一发言人补充说明）：取消/作废旧生成任务，把新消息并入缓冲重新生成（参考 AstrBot `/stop` 取消运行中 Agent 任务）。
   - 严格执行与 R3 一致的落库契约：未过首字 flush 的作废轮直接不落库（或显式标记 `superseded_by_new_input` 不写误导性历史）；已部分 flush 的极端情况不重发完整版造成刷屏（默认只在“首字未发”窗口允许抢占，简单可靠）。配确定性单测覆盖抢占时序。
3. **分级发言意愿模型（替代单一阈值 0.55）**
   - **必回通道（规则 0ms）**：OneBot `at` 段点名 bot、QQ 原生 `reply` 段引用 bot 消息（用 `message_id` 映射识别被引用的是不是 bot 自己的消息）、明确叫角色名字/别名 → 必回，跳过概率抽样。
   - **高倾向通道（规则打分 + 冷却）**：直接接着 bot 上一轮的话茬、命中 bot 兴趣/擅长话题、与当前讨论中的 thread 强相关 → 按概率门控（受 `talk_frequency` 与最近 10 分钟发言占比约束，避免群聊刷屏）。
   - **潜水通道（默认大多数群消息）**：不回复，**不调用前台 LLM**；只把消息写进群事件日志供上下文与梗概使用。支持 `normal`（安静融入）/ `active`（活跃接梗）/ `quiet`（只在被 @ 和回复时说话）三档群配置，让用户在群里实测快速切换手感（对标 MaiBot 的 normal/focus/auto 思路）。

#### D.2 对谁说：OneBot 引用解析 + 输出 Reply 段 + 人物双层关系（P1 部分，P4 深化）

1. **结构化解析 OneBot `reply` 与 `at` 消息段**
   - 在 `scripts/onebot_bridge.py` 与 `backend/app/main.py` 请求模型中解析原始数组消息段（或 CQ 码）：提取 `at` 的 QQ 号、`reply` 的被引用 `message_id`。
   - Bridge 维护一个小的内存/磁盘映射（最近 500 条 `onebot_msg_id -> (sender_qq, speaker_name, text_excerpt)`），这样收到“引用回复 bot 某条消息”时，能明确告诉模型：`小满 引用了你刚才说的「……」问你：……`；若引用的是另一个群友 `阿杰` 的消息，也能准确知道他在回谁！
2. **回复气泡带 QQ `reply` 段**
   - 当被 @、被引用、或在多人群聊交叉对话中回复非当前末尾发言人的内容时，Bridge 发出的 `send_group_msg` 首段带上 `{"type":"reply","data":{"id": trigger_onebot_msg_id}}`。群友一眼看懂琴音在回谁，体验提升立竿见影。
3. **拆分“角色自身心情”与“对每个群友的好感/亲疏”**
   - `mood` 保持角色自己的情绪状态（不再把全房间共享一个 affection 当角色对所有人心里的感受）。
   - 新增 `speaker_relationship`（或复用带 `speaker_id` 的专属状态列/槽位，若加表走 `user_version=3` 迁移并先备份）：记录每个 `speaker_id` 的昵称、相对好感、互动次数、最近好感来源一句话（如“上次帮她选了生日礼物”）。
   - 在群 Author's Note 里只写**当前发言者这一个人**与角色的关系提示（如“小满是你比较熟的群友，平时爱开玩笑”），绝不把其他群友的私有画像塞进公开群上下文。
4. **群公共话题梗概（只汇总公开话题，不含个人私密槽位）**
   - 解除 G2 对“任何群摘要”的一刀切禁令，改为独立的**轻量 Room Brief**：每积累 40~60 条公共群消息或话题切换时，后台低优先级总结 5~8 句公共话题线（例如“下午大家在讨论周末去哪家店聚餐，后来偏到了火锅和烤肉；刚才小满在吐槽老板画饼”）。
   - 该梗概只来自公开群消息、不含任何 `speaker_id` 私有记忆条目，作为只读背景放进群上下文（用 `<untrusted_memory_data type="room_brief">` 包裹防注入），让 bot 知道“今天群里在聊什么大背景”，不再只有 20 条碎片。

#### D.3 说什么：原生多轮群聊历史 + 群友语域（P1 核心）

1. **废掉“20 条 bullet 列表塞进 `<untrusted_memory_data>`”的渲染方式**
   - 改为把公开群历史渲染成**真实的聊天消息序列**：
     - bot 自己的发言 → `role="assistant"`（内容就是琴音当时说的话，保留 `[expr:]` 内部处理但无内心标签）；
     - 其他群友的连续发言 → 合并为 `role="user"`，每行格式 `【昵称】: 发言内容`（同一批多条合并一条 user，避免连续同角色堆叠破坏 API 角色交替）。
   - 最后一条 `user` 消息只放刚触发本轮的最新群消息片段 + 明确的本轮目标（`本轮请你回应：来自【小满】的最新发言（她正在回复你说的……）`）+ **极简自然语言 Group Author's Note**（3~4 行以内）。
2. **群聊专属语域（Group Register）与私聊解耦**
   - 在角色包 `voice_model.json` / `speech_style` 增加 `group_register` 配置块（engine 不硬编码角色文案），例如琴音的群聊人设注记：`在群里你就是普通群友，说话短、直、松弛，能用自然的口头语和群里的梗，别端着日语翻译腔，别每句带波浪号，别写小作文，一次只接最想接的那一个话头。`
   - 群闲聊生成 `max_tokens` 单独降到 **120~160**（`pipeline.config.yaml` 新增 `group_chat.sampling.max_tokens` SSOT 项），闲聊单句目标 5~30 字；允许极短回复（几个字）或反应式短句，像真人而不是像写读后感。
3. **群黑话/群梗轻量学习（P4，对标 MaiBot 表达学习）**
   - 离线后台统计本群近 2 周高频出现的群专属词/梗/表情包名（简单词频 + 停用词过滤 + LLM 辅助解释“群里说的 XX 是什么意思”），沉淀为**每个群独立的 `group_glossary`（10~20 条封顶）**。
   - 只在词频高且确实出现时取 2~3 条放进群 Author's Note（“你们群里最近常用「XX」这个梗”），让 bot 听得懂群友黑话；坚决不做跨群乱串。

---

## 五、分阶段实施路线与里程碑门禁

| 阶段 | 时间估计 | 主要工作 | 里程碑验收门禁（不过关不进入下一阶段） | 成本估算 |
|---|---|---|---|---|
| **P0：声纹与群聊基线尺子重建** | 2~3 天 | 原作 `blind` 对照集（80~120 片段）+ 现实漂移集 60 题；句长/套话/口癖/多轮漂移确定性指标；跑当前 A0 与当前群聊真实基线 | 离线指标脚本可重复跑通；拿到当前 A0 与群聊基线报告（含胜率之外的“像原作”分数与套话率）；测试集与后续训练资产完成 4-gram 防泄漏联动 | 离线 0 元；跨家族裁判评测约几元人民币 |
| **P1：群聊基础管道重构** | 5~8 天 | Bridge 解析 `at`/`reply` 消息段 + 回包 `reply` 段；应用层 Group Buffer 防抖合批（~3s）+ 未 flush 抢占取消；三级意愿判定（必回/概率/潜水）+ 三档模式；群历史改原生 user/assistant 交替渲染；群专属短句采样与群语域注记；角色心情与群友好感拆分（若加列走 v3 备份迁移） | 新增 ≥20 项确定性测试（连发合并只回 1 次、引用 bot 必回且找对对象、群消息穿插不串 speaker、生成中抢占不作废已落库数据）；模拟 3 人群 100 条真实感消息回放：抢答率/答非所问率显著下降，关键回复指向准确率 ≥90%；用户在测试群实测主观认可 | 仅本地开发与测试 API 少量 token |
| **P2：私聊声纹 V1（Prompt + 黄金片段对）** | 5~8 天 | 100~150 个完整原作对话对黄金片段库；按社交动作标签检索 2 对完整片段；Author's Note depth 2~3 自然语言注入替代元数据尾巴；system prompt 减肥 50% + 各角色 6~10 组 Bad/Good 对照；历史助手台词轻量清洗 | 对比 P0 的纯 A0 基线：现实漂移集客服模板率降 ≥50%、小作文率（>60字）降 ≥50%；60 组盲评“比纯 A0 更像琴音”胜率 ≥65%；非联网 P50 TTFT 增幅 ≤150ms | 低（若用跨家族模型标片段标签约几十元） |
| **P3：私聊声纹 V2（QLoRA SFT + DPO）** | 2~4 周（可与 P1 并行） | 原作 train 台词 + 现实日常扩增 2~4K 条筛选数据集 + 500~1200 对 on-policy DPO；WSL2 MS-SWIFT 本地 4B QLoRA 或云 24GB GPU 训 8B；导出合并 GGUF / vLLM LoRA；接入本地 Ollama 或云推理端点，记忆抽取继续用 DeepSeek；建琴音/麻央独立 adapter | 严格 holdout 隔离校验；微调模型在“原作黄金对照集 + 现实漂移集”双盲对比胜过 DeepSeek A0 基线（人类盲评胜率 ≥60% 且原作对照接近度显著提升）；闲聊可见 TTFT 达标；角色间不串味 | 4B 本地训练电费忽略不计；云 24GB GPU 几轮实验约 **50~200 元**；推理本机免费或按量 API |
| **P4：群聊深度人格与联合收口** | 1~2 周 | Room Brief 公共话题梗概；speaker 级关系印象接入群 Author's Note；群黑话/高频梗词典；小范围接入微调声纹模型跑群聊；建立群聊盲测集（多方剧本对比通用 DeepSeek） | 群聊 30 个多方剧本盲测“像群友自然发言”胜率 ≥65%、无串 speaker 私事泄露（硬门禁 0 次）；`python scripts/gate.py` 7/7 绿；文档与 `ARCHITECTURE.md` 更新 | 数十元评测 token |

---

## 六、明确 Non-Goals（这次坚决不做的事）

1. **不再做 LLM 二段“翻译腔”改写（B1 路线已证伪）**；参数化声纹直接训练一次性最终回答。
2. **不再堆长 Prompt 否定清单**：规则越少越硬，示范越具体越像人；不再把 `mood=` / `p25 字数` 这类工程统计字段塞进模型注意力最高的尾部。
3. **不为了像群友而牺牲安全与私有边界**：群消息仍防注入、私有记忆按 `speaker_id` 隔离，只放开“公共群梗概”和“群语言风格语域”，绝不把 A 的私事写进公开上下文。
4. **不用原作台词污染测试集**：`blind` 原作对照集只测不训；`holdout/` 绝不进角色卡、few-shot 或微调数据，并扩展自动 4-gram 校验。
5. **不盲目换用纯 RP 小说模型**：网上常见的英文 RP merge（如 Midnight-Miqu 等）偏英文长文动作描写，不适合中文 QQ 短句气泡；选中文底座并用我们自己的琴音/麻央语料微调 LoRA。

---

## 七、参考资料与开源链接汇总

- MaiBot 项目与架构报道：https://cuobiezi.net/t/show/1cgg ；版本特性（表达学习/发言频率/多模式）：https://github.com/SengokuCola/MaiMBot/releases ；经典版说明：https://github.com/SengokuCola/MaiMBot-Classical
- 多参会话智能体综述：https://arxiv.org/html/2505.18845v1
- AstrBot Wiki（会话隔离与 /stop）：https://github.com/AstrBotDevs/AstrBot/wiki/zh-use-command ；消息防抖合并插件 issue：https://github.com/AstrBotDevs/AstrBot/issues/3633
- SillyTavern FAQ（Author's Note / 输出长度与被动接话控制）：https://sillytavern.wiki/usage/faq/ ；角色深度注入指南：https://aituts.com/sillytavern-guide/ ；talkativeness 与群聊参数：https://m.blog.csdn.net/gitblog_01012/article/details/157367231
- ChatHaruhi 介绍与数据集：https://hub.baai.ac.cn/view/29003
- 角色扮演模型综述（RoleLLM / Character-LLM / CharacterGLM / DITTO）：https://arxiv.org/html/2404.18231v1
- DITTO 自对齐方法说明：https://zhuanlan.zhihu.com/p/700530450 ；边界感知角色对齐：https://arxiv.org/html/2409.14710v2
- 角色智能体论文与开源仓库索引（Neeko / Character-LLM / CharacterEval / InCharacter）：https://github.com/fudandisc/socialagent
- CharacterEval：https://github.com/morecry/CharacterEval
- 开源中文角色扮演微调模型与 MS-SWIFT：https://huggingface.co/Givenn/Qwen3-4B-Roleplay-Chinese 、https://huggingface.co/ArityFlow/ArityFlow-Qwen3-4B-Instruct-2507-RolePlay 、https://modelscope.cn/models/IndexTeam/Index-1.9B-Character/summary 、https://github.com/modelscope/ms-swift

---

## 八、P0 + P1 + P2 代码落地记录与 L3 Micro-Spec（2026-12-23）

### L3 Micro-Spec
- **Goal**：在不重开已证伪 G1 开关（`style_exemplar_rag` / `voice_guidance`）的前提下，落地声纹与群聊基准尺子（P0）、群聊 OneBot 结构化解析/防抖/未首气泡前抢占/原生 user-assistant 历史/三级意愿与群语域（P1）、私聊完整对话对声纹锚点 + Bad/Good 对照 + `<author_note>` 尾部改造（P2）。
- **Non-Goals**：不做 P3 微调与 P4 群梗学习；不改 SQLite `user_version=2`，不新增好感列；不做 LLM 二段翻译腔改写；不开启同源裁判作为默认裁判；不自动执行任何付费在线评测（必须显式 `--yes`）。
- **Layer Interface Delta**：
  - L1 `reply_willingness.py`：`WillingnessDecision` 新增 `addressee_speaker` / `reply_message_id`；支持 `group_chat.mode`（`quiet`/`normal`/`active`）与结构化 `GroupContext.reply_to_is_bot`。
  - L2 `voice_anchor_selector.py`（新增纯本地 0 检索模块）：`classify_social_act` + `select_voice_anchors`；`AssetProviderProtocol.get_voice_anchors`（可选 `voice_anchors.json`，缺省返回空包）；`ContextOrchestrator` 新增 `build_group_native_messages` 与尾部 `<author_note>`（紧邻 `<user_message>`），静态提示新增 `{{VOICE_CONTRAST_SECTION}}`。
  - L3 `dialogue_runner.build_sampling_params(..., is_group=False)`：群短聊直接用 `group_chat.sampling`（默认 `max_tokens=160`）。
  - `scripts/onebot_bridge.py`：`parse_group_segments` 解析 `at`/`reply` 段与 CQ 码字符串，维护已知消息表，按群串行 worker 做防抖合批与首可见 chunk 前安全抢占（复用 HTTP 断连 → `disconnected` 事件，未 flush 轮 `discard_turn=True` 不落库），出站首气泡携带 QQ `reply` 段。
- **Invariants**：冻结静态系统提示跨轮字节一致（`system_prompt_hash` 不变）；`<author_note>` 只位于最终 ephemeral tail；最小包仍为 3 核心文件；`holdout/` 与 `blind` story_id 绝不进入 `voice_anchors.json`、few-shot 或 `voice_contrasts`；`scripts/gate.py` 全量通过为交付前提。

### 已落地的代码资产与配置
- **P0**：`evals/build_voice_bench.py` 生成 `evals/datasets/voice_bench/`（100 条严格 `blind` 原作对照 `canon_pairs.jsonl`、60 题日常漂移 `drift_cases.jsonl`、30 条群聊意愿/指向 `group_cases.jsonl`）；`evals/voice_metrics.py` 计算句长中位数/长回复率/客服套话率/口癖开场集中度/标签泄漏/早晚段漂移 delta 与群门准确率；`evals/run_voice_bench.py` 提供 `--mode scaffold`（含 4-gram 防泄漏、群门判分、变异自检“好样本过/坏样本必须挂”）与 `--mode live`（成本预估 + `--yes` 确认 + 可选跨家族裁判 + `--compare-reports A B` 导出盲评 CSV）；`scripts/validate_assets.py` 新增 `voice_bench` 4-gram 防泄漏校验。
- **P1**：`scripts/onebot_bridge.py` 重写（保留全部旧构造参数；类默认 `debounce_seconds=0.0` 兼容旧单测，CLI 默认 `--debounce-seconds 2.5`；`--no-preempt` / `--group-chat-mode` / `--quote-all` 可调）；引擎侧原生群历史（`group_chat.native_history_enabled: true`，严格角色交替）、发言人专属亲疏提示（去掉尾部数值 `affection=`，不查新表）、`group_register` 群语域与 `max_tokens: 160` 群专属采样。
- **P2**：`characters/fujita_kotone/voice_anchors.json`（112 对完整触发→回应，8 个社交动作桶，`train_only`），`scripts/build_voice_anchors.py` 可幂等重建并同步角色卡 `tone`/`response_length_guideline`/`group_register`（日常 few-shot 前 6 条）与琴音 8 组 / 麻央 3 组 `voice_contrasts`（麻央保持最小包，不写入 `voice_anchors.json`）；技术问题硬路由 `tech_calm` 绝不注入情绪范例；`prompts/dialogue_generator.md` 减肥与正向化，`render_fingerprint: false`，私聊 `frequency_penalty: 0.15` / `presence_penalty: 0.10`。

### 验证状态与真机 A/B 运行方式
- 离线验证：`backend/tests/test_voice_group_overhaul.py`（11 项端到端/单元回归全过）、`python evals/run_voice_bench.py --mode scaffold`（`scaffold_ok: true`）、全量 `ruff` / `mypy` / `validate_assets.py` 通过。
- **未伪造真机成绩**：真实模型的线上声纹提升幅度与盲评胜率需要用户确认 API 花费后亲自运行：
  ```bash
  python evals/run_voice_bench.py --mode live --label P2_anchors_on --voice-anchors on --yes
  python evals/run_voice_bench.py --mode live --label A0_anchors_off --voice-anchors off --yes
  python evals/run_voice_bench.py --mode live --label P2_anchors_on --voice-anchors on --judge-model <跨家族模型名> --judge-base-url <URL> --judge-api-key-env <ENV_KEY> --yes
  python evals/run_voice_bench.py --compare-reports data/voice_bench/report_P2_anchors_on.json data/voice_bench/report_A0_anchors_off.json
  ```
