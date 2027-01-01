## Change Tier
- [ ] **L1** — Micro fix / single gate rule / config tweak (1 regression case or test + gate green)
- [ ] **L2** — Standard feature / RAG tweak / adapter / small refactor (inline 10-15 line plan w/ Non-Goals + gate green)
- [x] **L3** — Skeleton change (4-layer contract / state transition / bounded loop termination — fill Micro-Spec below)

## Summary
- 

## v4.9 群聊时序与回复依据

- **Goal**　提高及时接住率，分离上下文归属、恢复和操作回执。
- **Non-Goals**　不切换线上配置，不扩大外发范围，不增加后台模型轮询。
- **Layer Interface Delta**　QQ 侧候选策略、匿名小时统计和发送确认。L1 理解通道健康、L2 话题和语气、L4 源日期与动作检查。
- **Invariants**　保留单会话顺序、用户隔离和确认投递后写入，不复用错误图片或过时草稿。

## v4.8 框架内联网证据与回复检查

- **Goal**　把请求、材料送达、问题覆盖和最终说法拆开核验，修正可定位的错误并保留角色表达。
- **Non-Goals**　不更换模型、不增加默认付费调用、不改原作、关系、群聊参与率或表情概率。
- **Layer Interface Delta**　共享层增加临时 WebAssessment。L1 限制追问对象，L2 评估来源与属性，编排器按实际送达重算，L4 做局部检查。QQ 控制台读取脱敏诊断并独立切换策略。
- **Invariants**　资料只进临时不可信区，保持冻结前缀、单次生成、普通流式回复、查询与费用上限、隔离、FIFO 与确认投递后入库。关闭和观察模式不改原有回复。

## L3 Micro-Spec (required only for L3)
- **Goal**: 引入共享原作世界知识包（实体注册表、原子事实、关系边、全局事件、连续性标签）与角色认知视图（`CharacterKnowledgeView`），在 Layer 2 增加纯引擎 `WorldCanonRetriever` 并注入 ephemeral tail，修复 Canon 词法候选池、`十王社長` 别名合并、漫画线串戏、Kotone lorebook 触发词污染及 Mao 关系/世界知识过薄问题。
- **Non-Goals**: 不改好感/心情状态机、Block Eviction 16->8 规则、bounded loop 上限/工具白名单；不开启前台 LLM router 或默认两阶段 voice rewrite；不把第三方未亲历剧情作为角色私人记忆注入。
- **Layer Schema / Interface Delta**: `shared` 新增 `WorldCanonPack`/`WorldEntity`/`WorldFact`/`EntityRelation`/`WorldCanonEvent`/`CharacterKnowledgeView`/`WorldCanonSelection`/`WorldCanonRagConfig`；`LorebookEntry.continuity`（默认 `game_main`）与 `LorebookBudgetConfig.respect_continuity`；`AssetProviderProtocol` 新增 `get_world_canon()`、`get_knowledge_view(cid)`；`CanonStoreProtocol` 新增同步 `get_canon_by_ids(cid, ids)`；`RagRetrievalMetrics.world_canon_hits`；`ContextOrchestrator.assemble/build_ephemeral_tail` 新增可选参数 `world_canon`（默认 None，向后兼容）；`shared_canon/world_canon.json` 与 `characters/<id>/knowledge_view.json` 契约。
- **Invariants** (max steps, hard gate path, cache layout, single-writer ownership): 只读共享包不触碰会话 SQLite；`WorldCanonRetriever` 为 rank 2 纯内存确定性检索，不 import I/O SDK、不硬编码角色 ID；连续性与 `allow_profile_stat`/亲历过滤在 prompt 组装前强制执行；新世界知识只进入 Final User Tail 的 `<trusted_canon_context>`（pack 数据），冻结 Msg 0/rolling_summary/history 不变；`truncation_priority` 可整项裁剪 `world_canon` 且绝不切 XML；bounded loop 上限仍为 `deep_tool_hard_cap <= 2`。

## v4.0 M0 / M1 Micro-Spec

- **Goal**　冻结改写前的 A，阻止错误验收和高风险写入。正式卡按独立侧写改写，历史回放使用 rc1。用隔离副本分别比较动态示范、经核验的制作人私聊语域及静态问答。
- **Non-Goals**　不直接启用 B/C/D、不改采样与好感、不增加工具、不触发真实 QQ。主模型只用于单独授权的 14 道合成私聊题，至多 56 次。M2–M7 的选样、持久投递和正式人评留待后续。
- **Layer Schema / Interface Delta**　由服务端显式传递当轮受众凭据，L2 支持可选私聊语域与实验后裁剪对照。共享策略增加只读关系限制。评测携带合成前情、配对指纹、覆盖与缺测状态。
- **Invariants**　四层依赖和角色外置不变。语域仅进末轮，静态前缀按候选隔离，原作区不接收示范。沿用单阶段、只读工具上限 2、流式门禁、FIFO 和状态单写者。评测库隔离，不从昵称、历史或客户端取得授权。

## QQ 群聊 G0–G3 Micro-Spec

- **Goal**　区分公开邀约、别人之间的问答和真人接续。按角色动机提供具体贡献，确认送达后才等待一次反馈。用当天脱敏对照与只读历史回放核验。
- **Non-Goals**　不定时推送、不提高主动发言上限、不让机器人互相触发、不更换模型、不重放真实 QQ 发送。不改私聊、长期记忆或交付持久化协议。
- **Layer Schema / Interface Delta**　QQ 适配器保留有界匿名决策记录与短期关联。共享群消息补充来源、事件及引用键；L1 判断对象与关联行，L2 选择相关历史，回复计划使用角色包可选动机，L4 校验缺证歧义。旧字段兼容，回填不能作为现场主动证据。
- **Invariants**　按群、角色和发言人隔离，关闭、过期、并发、冷却、配额和权限检查优先。保持原状态写入归属、FIFO、缓存和门禁，群信息不进入可信设定，额外候选有上限，不新增常规生成调用。

## QQ 私聊图片追问与角色辨认 Micro-Spec

- **Goal**　私聊先收图再追问时能接续同一张图。针对虚构角色，用有依据的相似特征提出候选，区分人物、画师和发布者。
- **Non-Goals**　不识别真人身份，不保存私聊原图或链接，不将评测图片作为参考图，不调整关系成长、模型采样或增加主动发言。
- **Layer Schema / Interface Delta**　适配器在私聊队列中按本轮问题与近期意图识图。L1 从同会话最近有效记录恢复单图说明。L2 区分旧图、当前图和引用图，L3 提示候选依据，L4 区分回忆与重看。已有 trace 的 conversation 下记录受限的 image_memory，无新数据库字段。
- **Invariants**　原图不进引擎，识图文本和网页结果不进入可信原作区。历史图不获得本轮看图或联网权限。保持冻结前缀、分人会话、FIFO、状态单写者、单次主生成与只读工具上限。回放使用隔离库，不发送 QQ。

## QQ 群聊日常参与 Micro-Spec

- **Goal**　让角色在群友公开表达愿望、取舍、吐槽或抛梗时有机会接一句。能解释为何有时保持安静。
- **Non-Goals**　不增加每群主动发言总额，不常驻监听外部服务，不定时发言，不重启或操作正式群，不把一条话写成专用规则。
- **Layer Interface Delta**　角色包支持 everyday 动机。QQ 适配器在受限候选内标注机会并复查现场，L1 复用理解调用区分有意让位与缺少邀请，L3 沿用单次生成。诊断分别记录模型意见、置信度与最终选择。
- **Invariants**　保留群与个人隔离、已确认续接优先级、身份和频率限制。低置信、超时、明确拒绝、他人定向对话不强行发言。只读回放使用模拟模型和发送器。

## 回复检查与群聊对象识别 Micro-Spec

- **Goal**　让普通聊天保留自然措辞，事实错误优先在句子范围修正。避免把「找遍整个群聊」一类叙述当作指定成员互动。
- **Non-Goals**　不放宽隐私、身份、内部信息、消息投递与真实感知边界。不另存被拦截的原稿，不新增外部调用。
- **Layer Interface Delta**　QQ 适配器根据成员依据确认对象。L4 区分观察、局部修正与整体替换。trace 补充动作、仅观察的标签和本地检查耗时，兼容旧记录。
- **Invariants**　保留同步硬门、单会话 FIFO、流式重试上限与最终替换事件。交付、气泡、后处理和历史使用同一最终文本，观察项不计为拦截。

## QQ 群聊接梗与前情 Micro-Spec

- **Goal**　让有细节的感叹、进度、轻松调侃及改词进入判断。区分公开文本和紧邻的定向问答。按同日群聊快照和既有口径对照回放。
- **Non-Goals**　不提高普通采样和主动发送配额，不猜图、不臆测数字所指，不复演真实投递。不把另一机器人的话术存为人设素材。
- **Layer Interface Delta**　角色包新增可选的 `banter` 机会，L1 按同群有限前情复验。沿用原有日常候选、理解投票和发送前检查，新增独立开关及近邻问答窗口。
- **Invariants**　发言人、时序、群、投递隔离不变。其他机器人和引用不能获取发言优先权。只用当前轮公开前情与角色配置，无外部检索和新模型调用阶段。

## QQ 公开图片接话 Micro-Spec

- **Goal**　未点名的公开图片有机会进入识图。根据实际可见内容和群聊对象决定是否简短回应。
- **Non-Goals**　不改私聊、主动文字概率、既有冷却与投递总额。不开启额外搜图或联网核实，不追溯发送历史消息。
- **Layer Interface Delta**　QQ 适配器传递 `image_share` 及当轮图片附件。L1 在独立视觉字段有有效主体时允许无文字输入。L2 仍按来源区分画面、文字与账号。L3 接收简短提示，L4 沿用证据校验。
- **Invariants**　入队前共享优先判断预算，队列内检查冷却和开关，识图与发送前后复核对象。保留 FIFO、说话人隔离、原作可信区、工具上限及既有状态写入归属。

## v4 交付、角色与证据 Micro-Spec

- **Goal**　用合成输入验证私聊反应、证据范围、会话代次和可恢复的 QQ 分段投递。
- **Non-Goals**　不代发 QQ、不扩大权限或群聊范围、不调整好感上限，不以离线验证替代发布。
- **Layer Interface Delta**　共享层提供可选确认协议和追踪字段。组合根提交前交付，QQ 独立账本记录逐段结果。L2 分离示范与事实，L4 在持久化前复核权限与来源。
- **Invariants**　四层依赖、冻结前缀、按人记忆、单写者、FIFO、流式门禁及 HTTP 路径不变。网络等待不跨写事务，未知段不重发，主库版本保持 v2。

## QQ 群聊指定对话对象 Micro-Spec

- **Goal**　请角色向指定成员问好或交谈时，台词和通知都指向这位成员。普通回复仍面向发言人。
- **Non-Goals**　不触发机器人互聊，不开放任意提及，不改变私聊、记忆归属或关系权限。
- **Layer Interface Delta**　QQ 适配器核实本群目标，仅将显示名传到可选的 `GroupContext.interaction_target`。L2 在当轮区分委托人、对话对象和引用。发送时按开关添加经核实的提及。
- **Invariants**　保留发言人身份、原始消息与引用、FIFO、冻结前缀、流式门禁和工具上限。模型输出不能指定通知账号，关闭开关后不添加提及。

## QQ 群聊接话与引用 Micro-Spec

- **Goal**　分清近况分享和求助，顺着群友的原话表达角色自己的态度。跟住自引、已读图片和经过核实的对话对象。
- **Non-Goals**　不复制其他人的口癖，不代替对方说话，不改变主动发言频率、私聊策略、联网额度或角色权限。
- **Layer Interface Delta**　适配器核对本次提及、引用和对应的图片。理解和生成沿用现有群聊、话题、引用和证据字段，只在当轮补足发言意图及证据来源。
- **Invariants**　保留群与发言人隔离、可信原作边界、冻结前缀、工具上限和投递开关。模型和引用文字都不能指定通知账号。

## QQ 群聊图片理解 Micro-Spec

- **Goal**　主动接图和被点名时共用视觉理解、角色比对和按需图片检索，能读懂画面动作、目标和文字的关系。
- **Non-Goals**　不提高主动发言频率，不改变私聊、通知对象、关系权限或普通网页搜索策略。
- **Layer Interface Delta**　适配器标明群图并共用识图预算。L1 读取经筛选的主体和正文，L2 和 L3 根据当轮证据区分事实和猜测，L4 拦截对弱候选的断言。
- **Invariants**　敏感内容禁止外查，图片和检索结果只作非可信数据。保留群与发言人隔离、冻结前缀、FIFO、候选额度和投递开关。

## QQ 群聊体验与静默诊断 · 2026 年 12 月 28 日

- **Goal**　让琴音接住当前发言者的意图和情绪，识别自己的作品，解释主动候选为何未发。
- **Non-Goals**　不改变全群抽样概率、不模仿另一角色口头禅、不调整私聊关系或部署线上服务。
- **Layer Interface Delta**　沿用已有群聊意愿判定及临时上下文。静默原因增加可选细分字段并由 QQ 适配器展示，原有原因保留。角色事实通过既有包注入。
- **Invariants**　诊断不保留正文或身份。禁止扩大真实点名、引用、记忆、媒体投递权限。前缀、单次生成、门禁、FIFO 及写入归属不变。新旧版仅在合成群测试，含理解总计不超过 96 次。

## 分档上下文与群聊指向 · 2026 年 12 月 28 日

- **Goal**　以 16K、24K、32K 输入预算保留必要证据，让理解和生成共享当前话题、发言人和同一人后续更正。
- **Non-Goals**　不提高群聊发言概率，不自动发布，不扩展联网、私聊共享、群聊摘要、付费调用或关系权限。
- **Layer Interface Delta**　适配器保留本轮可验证的提及对象，L1 从已屏蔽的同群视图筛选话题，L2 以匿名关联及原始行号交付历史。审计记录选择、纠正和裁剪结果。私聊窗口为 48 轮，每次批量摘要 24 轮。
- **Invariants**　显式预算覆盖优先。群成员引用和自述只留在不可信上下文。群聊纠正随本群滚动窗口消失，重试不改变原始历史。私聊摘要与状态、缓存、投递、同会话 FIFO 和屏蔽逻辑保持原有边界。

## v4.2 双语私聊与指代修复

- **Goal**　分离中文与自然双语、基础库与 v4.1 私聊库，解决人名抢占作品检索、短追问切错作品和无依据补景。
- **Non-Goals**　不增加 QQ 发言权限，不改关系、数据库或群聊意愿。只对合成对话计量测试，不向外发送用户记录。
- **Layer Interface Delta**　共享配置新增双语开关和意图规则。L1 只从当前会话与公开角色资料消解作品，L2 做检索与提示，编排层按请求类型限制无效联网。旧版回放显式固定原有语气。
- **Invariants**　按语言策略区分静态缓存，私聊示例留在末轮，保留身份核验、群友隔离、只读工具、流式门禁、FIFO 与单写者。

## v4.3 Micro-Spec

- **Goal**　让作品和请求类型一起跨轮继承，拦截无依据的演唱和经历，按当下情绪和人物动机接话，比较四个主对话模型。
- **Non-Goals**　不改变真实 QQ 运行配置，不从外网补录作品内容，不共享跨会话亲密度，不向第三方发送真实对话。
- **Layer Interface Delta**　L1 从本轮可见历史恢复任务，L2 按角色包与会话特征选取临时语气提示，L4 校验输出，QQ 记录清洗后兜底。试验仅替换独立会话的主对话槽。
- **Invariants**　保留知识门禁、缓存隔离、普通消息流式输出、单写者与旧实验配置。跨日、换人、换题和显式取消均停止隐式任务继承。

## v4.4 私聊互动与误拦截

- **Goal**　分别验证文字演绎、撒娇、玩笑、假想、安慰的请求完成与收手时机，减少整段替换。
- **Non-Goals**　不发送语音或 QQ，不外发真实对话，不获取或补写受保护歌曲，不改关系权限。
- **Layer Interface Delta**　L1 标记当轮互动和可见同人续接，L2 取角色包提示，L4 区分虚构语境与现实声明。仅合成评测进程暂存审查前的正文用于差异复核。
- **Invariants**　不改历史写入、缓存前缀、证据门禁、群友隔离、单次生成和生产日志。新旧均为 Kimi，预扣费总上限 240 次。

## 点歌与歌词来源验证

- **Goal**　从点歌或同一人的短追问解析曲目，在线匹配歌手与歌词页出处，停止用现编应援代替点歌。
- **Non-Goals**　不下载演唱、音轨或受保护作品原词，不将查到目录当成唱对。不发真实 QQ。
- **Layer Interface Delta**　角色包可选公开歌手索引。感知层绑定曲名，检索层按歌手目录做精确匹配，审核层只在证据已交付后附核验链接。合成私聊独立计量。
- **Invariants**　目录查询不发送对话、账户或记忆。受限域名，失败不猜，取消和禁网生效，证据只入临时观察。保留流式硬门禁、身份分界与单次生成。

## 前置理解的故障切换

- **Goal**　群聊和私聊分别限制理解时间。主服务失联时启用已配置的独立备用服务，冷却后用单条真实需求确认恢复，消息记录可追踪每次选择。
- **Non-Goals**　保持主对话槽、发言权限、社交配额及长期记忆不变。不后台定时发送聊天或付费探测。
- **Layer Interface Delta**　每个编排器持有理解服务健康状态。L1 在同一回合预算内请求一次主理解和至多一次备用，成功和静默事件均传递去正文的耗时及故障诊断。
- **Invariants**　不额外发送记忆，只有原本需要理解的同一份脱敏输入可切换。输出格式错误、内容审核、取消均不触发换服务重试。双故障时私聊与明确点名保留本地判断，主动接话宁可静默。

## OpenCode Only 供应商模式

- **Goal**　从 QQ 后台一次切换七个模型槽、图片描述、备用理解及免费公开检索，支持冷启动和恢复混合路由。
- **Non-Goals**　不调用按次收费的联网工具，不发布 QQ 消息，不删除已有供应商配置，不引入第三个理解请求。
- **Layer Interface Delta**　适配器从持久化选择生成运行态路由。L1 在独占网关内允许跨模型备用，检索层在本地证据不足时处理免费来源，控制台提供当前状态与切换接口。
- **Invariants**　未配置有效 Go 密钥时拒绝启用。模式切换不得跨越在途消息。全轮预算、FIFO、说话人隔离与状态写入归属不变。外部证据只进当轮不可信观察区。

## v4.5 多源检索与网页核验

- **Goal**　把搜索选择与模型路由分开，合并官方和免费结果，复用正文，证据不足时限次换词核查。
- **Non-Goals**　不默认开启付费功能，不向真实 QQ 投递，不更改角色关系、记忆或主对话模型。
- **Layer Interface Delta**　共享层增加搜索策略、预算和只读检索协议。适配器负责隔离请求、缓存和熔断，L2 负责筛选、合并和补查，后台支持独立切换。
- **Invariants**　只发送脱敏公开词与搜索命中网址。禁止把网页写入角色设定和长期记忆。保留整轮时限、生成预留和只读工具上限。

## 群聊接话时机、图片与指定对象

- **Goal**　保留角色个性，缩短短消息首字等待，分清同时进行的对话、图片分享和明确指定的互动对象。
- **Non-Goals**　不换主模型和角色包，不提高主动概率，不改变私聊和跨群权限，不开通新的付费服务。
- **Layer Interface Delta**　L1 筛选同一段对话，L2 和 L3 按图片用途给出一致提示。适配器在发送前核对时效与本群对象。短群聊仅在原有网关范围内使用受限的首字等待和串行后备策略。
- **Invariants**　保留 FIFO、同轮时限、首段投递确认、冻结前缀、证据来源和通知开关。审核拒绝及已开始的正文不切模型补发，静默不写成已回复。

## v4.6 群聊表情与投递

- **Goal**　修复普通群聊跳过搜索时的配图误拦截，按最终情绪选择先图、后图或独立表情，提供脱敏决策记录与离线对照。
- **Non-Goals**　不切换主模型、不更改已审核素材、私聊顺序、群聊文字参与率和发送配额。不从回放向 QQ 或模型发送消息。
- **Layer Interface Delta**　QQ 适配器读取既有理解意图和最终表达，增加可选前置图与独立表情路径。仅 QQ 发送序号为前置图让位，文字回执和恢复协议不变。
- **Invariants**　沿用会话 FIFO、审核后投递、房间与发言人授权、过期检查、撤销和配额。未知回执不重发，未确认文字不写会话。独立表情未发出时不额外生成文字。

## Verification Checklist
- [x] `python scripts/gate.py` passed locally
- [x] If fixing OOC / language drift / RAG miss / gate bug: regression case added via `scripts/add_regression.py`
- [x] No hardcoded character logic introduced into `backend/engine/`
- [x] No concrete I/O SDK imports introduced into `backend/engine/`
