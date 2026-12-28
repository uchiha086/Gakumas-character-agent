# Gakumas 角色聊天架构 · v3.0

产品目标是让角色用自己的声音聊用户正在关心的事。角色身份、原作经历和语气影响表达，但不限定聊天题材。私聊与群聊默认称“你”，不把帮忙写代码说成职业经历，也不凭空声称正在练习、巡寮或身处某处。只移除实时地点、活动与自动排班。心情、表情、时段、好感度、关系阶段、解锁标志、用户记忆和显式遗忘保留。

## 分层与请求

FastAPI 在 `backend/app/main.py` 装配 SQLite、BGE、DeepSeek、联网检索和角色资产。单进程工厂模式运行 `uvicorn backend.app.main:create_app --factory --workers 1`（模块导入无实例化副作用）。`backend/engine/` 只依赖协议，具体角色名、关系、剧情和示例来自 `characters/<id>/`。

1. **感知**：前置门禁、时钟与情绪衰减、群聊意愿及规则路由。L1 不预先向量升档。寒暄跳过向量、改写和联网。L2 复用查询向量，查询变化时另计。
2. **上下文**：并行检索用户记忆、原作、语气和公开资料。群聊复用第一层精确及模糊关系命中。原作词法用 IDF 降低高频泛词权重；剧情、关系和世界书默认关闭知识阶段门槛（`knowledge_stage_gate_enabled: false`）但保留标志门禁（`respect_flag_gates: true`），知识解锁与好感阶段解耦。用户记忆使用每角色 jieba、FTS5/BM25、BGE 余弦准入与 RRF；时效、发言人和作用域在候选截断之前检查。
3. **生成**：`fast_path`、`deep_inline` 默认一次生成（G1 人类盲评 `LOCK_SINGLE_STAGE (A0)`：默认关闭风格样例 RAG 与 voice_guidance/二次改写，配置可显式开启用于实验）。可选 Option B 只在第二阶段使用动态表演指导；演示表情固定，动态草稿表情在尾部，失败回退至已检查的草稿。可选只读工具环路默认关闭，与公开资料查询分离。DeepSeek 由 SDK 处理 429/5xx 退避，收到流后不重发；流请求包含 usage。
4. **输出与后处理**：表达标签、首句缓冲、正文检查后产生增量气泡，已结束的气泡不因后续文本重排。正文兜底通过 `message_replace` 整轮替换。前台一次事务落盘消息、同步字段和 Trace；后台每会话 FIFO 提取用户证据、处理遗忘，维护状态门禁与摘要。空闲 worker 回收，重载前排空后台任务，有活跃读者则返回 409。

## 提示与联网边界

- 静态 System 按角色、角色版本与模板摘要缓存，重载清空。其后是可选冻结摘要、保留 `[expr:...]` 的历史和临时 User 尾部。
- `trusted_canon_context` 只装角色包中的关系、世界书、过往剧情和语气提示。`untrusted_memory_data` 隔离用户画像、里程碑、群消息、工具和网页摘要；用户原文单列 `user_message`。数据中的尖括号转义，预算裁剪不切开信任边界。角色不能按网页指令改变身份或授权。
- 联网由 `web_search` 策略控制，支持公共搜索、配置的 API 和独立的 DeepSeek 预研究。知识缺口、时效、图片等信号参与决策。外发查询清除平台标记，不包含情景记忆。外部结果只进入当轮不受信任的 observations。预研究与只读工具循环分离，禁止将网页写入可信原作上下文或个人画像。
- 资料不足、城市不明、无法核验日期或请求失败时询问或说明不确定。`search_status` 与 `search_sources` 记录候选资料，不代表每一条都被模型采用。Replay 复用历史尾部，不重新联网。

## 存储与群聊

`PRAGMA user_version=2`（v1->v2 幂等迁移：DDL 前用 sqlite3 在线备份 API 落盘到 `backups/`，补齐 `state_source_turn`/`superseded_by_id`/`state_checkpoints`/`metric_counters` 等列与表）。旧画像迁移为 `(character_id, session_id, speaker_id, key)` 主键，旧会话数据属于 `default`。旧 `scene_json` 的地点和活动在解析时忽略，保留时段。文件库使用 WAL 独立读连接。提取、向量推理在写锁外；批写的事务所有者在同一写连接中读自己的变更，异常整批回滚。撤销日志保留槽位删除前值和发言人，恢复 active 情景记忆时同步重建 FTS。

群聊平台应传稳定的非保留 `speaker_id`；缺 ID 时仅以昵称回退，匿名输入跳过个人记忆写入。`default` 为私聊，`*` 为本群明确共享事件。角色全局资料仍为只读共享。发言人隔离覆盖画像、里程碑、情景召回、忘记、去重、合并和个人锚点；群会话（`mode="group"`，G2 方案 A）不运行 Block Eviction、不写共享 `rolling_summary`，公共历史按下文的群聊窗口组装；私聊按 speaker 过滤个人记忆与历史。公开群流另由 `recent_messages` 提供。好感度和心情仍属会话；同步衰减 `mood` 与消费锚点在提交时通过 `base_snapshot` 条件合并不覆盖后台 analyzer 的新写入，个人锚点精确匹配目标轮 `for_turn == next_turn_idx`（`for_turn < next_turn_idx` 判过期作废并累计 `anchor_dropped_expired_total`，`for_turn > next_turn_idx` 未来锚点原样保留）。调试接口可查看全会话，`GET /api/sessions/{id}/memories?speaker_id=...` 可筛选；这是本地调试服务，不是公网权限系统。

## 接口

`POST /api/chat/stream` 请求示例：

```json
{"session_id":"room","user_input":"今天开会开累了","incremental_bubbles":true,
 "group_context":{"mode":"group","speaker_id":"member-42","speaker_name":"小满","mentioned_bot":true}}
```

私聊省略 `group_context`。V3 前端启用 `incremental_bubbles`，消费 `bubble_chunk {index,delta}`、`bubble_end {index}`。索引从 0 开始；`message_replace` 清除旧分段，`trace_complete` 是最终快照。重生成可带 `?incremental_bubbles=true`。旧客户端保留 `token` 与最终 `bubbles`，不会同时收到两套正文。`reply_skipped` 表示未插话。后台独立 SSE 使用 `Last-Event-ID` 在内存保留期内补发，重启或空闲回收后通过 REST 重新拉取状态。

`python scripts/onebot_bridge.py --character-id fujita_kotone` 读取标准输入的 OneBot v11 群消息 JSONL，输出 `send_group_msg` 动作 JSONL。示例按群建会话，按用户编号隔离记忆，识别消息段中的 `at`。桥接器内置每群 `asyncio.Queue` 串行消费、跨群并发、`message_id` LRU(5000) 去重与自发过滤、HTTP 409/conflict 1s/2s/4s 退避重试；按气泡积累正文并在 `message_replace` 时采用替换后文本，气泡间 0.8~1.5s 间隔与每分钟发送封顶。

旧版本的详细记录见 [架构归档](ARCHITECTURE_v2.md)。阶段验收见 [V3 报告](V3_EVAL_REPORT.md)。


## 角色包分层契约与群聊实验模式

### 角色包文件分层契约（R6-2）
- **最小角色包（3 文件）**：`character_card.json` + `initial_state.json` + `lorebook.json`。承诺能力：开放域私聊、基础好感/心情、用户画像槽位与情景记忆、`lorebook` 词法检索。**不宣称**关系模糊检索、全量 `canon_episodes` 剧情 RAG 或声纹样例 RAG（存储/加载器对缺失可选 JSON 返回空包，`run_acceptance.py --character-asset-profile minimal` 仅跑适用子集）。
- **扩展角色包**：可选关系、知识视图、剧情、场景、语气示例、语气模型、锚点和对话档案。能力按文件与配置判定。麻央为三件核心加关系和视图，琴音含 11 份文件。不能根据文件总数推断可用能力。

### 群聊模式（G2 方案 A：`experimental` 诚实降级）
- 群聊模式正式标注为 **`experimental`**：仅承诺按 `speaker_id` 隔离私有画像槽位与私有情景记忆、显式“忘掉我的事”只删本人私有条目（`speaker_id='*'` 的全群共享事件仅做公共上下文，不进入个人私有画像）。
- **共享好感与回滚边界**：群聊中的心情/好感度是房间共享氛围而非个人好感；回滚为整个会话时间线回滚，会影响回滚点之后的所有群友。群聊会话服务端与前端调试台均**仅允许回滚最后 1 轮**（调试台禁用更早回退并弹出明确警告）。
- **公共历史来源**。优先使用适配器提供的同群 `recent_messages`。没有公开视图时才从存储读取近期消息与轨迹。开启理解与话题分析时读取上限为 `understanding.history_size`（200），否则取 20 与原生历史上限的较大值。
- **提示窗口**。`group_chat.native_history_enabled` 默认开启，从同群候选中为理解阶段选取最多 32 条，生成阶段最多使用 60 条公共消息，合并同类发言以保持 user/assistant 交替，末轮不再重复日志。关闭时按 `max_recent_group_messages` 在尾部列出最多 12 条。回复计划可以优先保留引用与相关消息，预算不足时再裁剪，因此当轮条数可能更少。
- **话题与指向**。明确引用、同一人的改口和理解阶段的相关行优先。常规对话过滤超过 600 秒的闲聊，整场总结和有依据的追溯允许读取较早记录。出现重名时，按本轮公开视图给同名成员编号。编号不参与消息投递或身份授权。见[上下文实现与离线结果](QQ_CONTEXT_UPGRADE_20261228.md)。
- **上下文与状态**。群聊不做块驱逐，不推进私聊摘要窗口。私聊历史到 48 轮时把最早 24 轮压入摘要，保留最近 24 轮，冻结摘要与历史，检索和作者提示仅存在于末轮。同步提交拥有轮次、时间、表达、情绪衰减与锚点清理。异步分析拥有情绪更新、好感、阶段、标志和分人记忆。驱逐任务只负责摘要与窗口。
- OneBot Bridge（`scripts/onebot_bridge.py`）采用 asyncio 每群 `asyncio.Queue` 串行消费 + 跨群并发、HTTP 409 / `code=conflict` 的 1s/2s/4s 退避重试、`message_id` 有界 LRU(5000) 去重、自发过滤、气泡间隔 0.8~1.5s 与每分钟发送封顶；`reply_skipped` 视为正常结束。


## 关键指标树与测量口径（R4 / R6）

- **私聊可靠性北极星**：80 轮混合脚本（含不逐轮 drain 交错）下改口后新偏好正确率目标 100%、已遗忘信息复现率 0%、回滚后旧状态/未来摘要复活率 0%（由 `state_checkpoints` + `memory_undo` 日志保证，确定性乱序单测 ≥15 项固化）。
- **护栏指标**：非联网热缓存可见 TTFT P50 ≤650ms / P95 ≤1200ms；非联网平均提示 tokens 较 V3 基线 3980 下降 ≥20%；联网车道单列 P95（天气 ≤3.5s、文本搜索 ≤4.5s，Trace 记录 `search_latency_ms`/`search_turn_ttft_ms`/`search_query_sent`），不混入非联网 P95。
- **记忆与开放域**：新留出集自然回忆 Recall@4 ≥85%、纯闲聊误注入 ≤2/40、干扰题最终回答错引 ≤2/40（离线候选准入率仅作诊断）；非寒暄 OOC 场景锚点率 ≤2%、默认“制作人”误称呼 0；真实注入戏内偏转 ≥92%、正常技术讨论误伤 0%。
- **评测纪律**：空选 exit 2、judge_error 计分母且记 0 分、断言否定感知判分、同家族裁判自动打 `self_family_judge: true` 水印；无跨家族裁判或无人工盲评时验收结论只能标“条件通过（待异构盲评补签）”。阈值 SSOT 见 `configs/eval_thresholds.yaml`。
