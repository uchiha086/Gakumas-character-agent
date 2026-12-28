# v4 检索、视觉与群公共来源操作

本页对应[开发计划](V4_DEVELOPMENT_PLAN.md)的 M3 和 M4b。验收使用合成消息、模拟模型及临时数据库。真实搜索延迟、平台回包、原图识别准确率和真人体验仍要分别测量。

## G2 怎样核对模型拿到的证据

配置见 [pipeline.config.yaml](../configs/pipeline.config.yaml)，规则见 [gates.rules.yaml](../configs/gates.rules.yaml)。

- `understanding.typed_evidence_filter` 默认开启。原问题决定是否调取场景或台词，模型扩写出来的人名不能单独触发台词。档案事实可以和邀约同轮出现。先核对 `rag_retrieval.retrieval_status` 中的检索路径，再比对 `injected_world_fact_ids`、`injected_canon_ids`、`injected_canon_scene_ids`、`injected_canon_line_ids` 和 `ephemeral_tail`，最后核对实际回答。检索命中并不保证模型采用证据。
- `understanding.short_chat_bypass` 默认关闭。启用后，仅匹配规则的短私聊可跳过理解模型。引用、图片、群消息和继承话题有单独的限制。
- HTTP 和 QQ 使用同一[搜索装配](../backend/adapters/search_factory.py)。关闭 `web_search.enabled` 会停用两种文本搜索。关闭 `auto_knowledge_lookup` 仍保留明确请求和天气查询。显式 API 查询使用 `provider: api` 及其 HTTPS 端点，`fallback_to_public` 控制失败时是否使用公开搜索。默认提供方为 `public`，启用独立研究客户端时可由它处理非天气的公开查证。模型给出的 `knowledge_gap=false` 无权否定明确的查证请求，身份隐私和歧义检查仍生效。网页观察只进入当轮非受信区。
- `turn_budget.total_seconds` 默认 45 秒，`generation_reserve_seconds` 为回答预留 5 秒。QQ 在工作队列取出消息后计时，HTTP 在引擎开始生成流程时计时。理解、队内识图、联网、生成和重试共享剩余时长。排队、队列外的旧群图补读、数据库提交、平台发送及后台任务单独计时。该值不能作为用户端延迟上限。
- 查看 `rag_retrieval.retrieval_status.conversation.visual`。有图时，`preferred` 表示有首选猜测，`candidate` 表示还有候选，`unrecognized` 表示没认出。逐图记录来源及主体、作者、发布者字段是否存在。冲突候选不能充当确证。无图和旧引用不可用分别显示 `no_attachment`、`reference_missing`。私聊旧图的 `reference` 可区分过期、多图和缺失可用说明，追问不会延长原图寿命。

## G3 先确定要清理的对象

| 目标 | 操作 | 保留范围 |
|---|---|---|
| 清除自己的个人信息 | 在对应 QQ 个人会话发送 `/forget` | 保留关系、群公共事件、平台原消息及已有备份。个人会话历史、画像、个人记忆、里程碑和标记随之清除 |
| 同时重置关系 | 在对应个人会话发送 `/reset` | 不代替群公共来源撤销 |
| 撤销某条公开消息的贡献 | 使用下面的本机控制台接口 | 仅作用于指定角色和群。某事实还有独立证据时保留它 |
| 删除整条公共事实 | 控制台 `POST /api/qq/ops/group-public-memory/delete`，指定 `group_openid`、`character_id`、`memory_id` | 删除这一事实，阻止其已知消息再次参与提取。需要按消息清除全部关联时使用逐源撤销 |

### 逐源撤销

默认地址是 `http://127.0.0.1:8088`。在运行控制台的同一台电脑上执行下列 PowerShell，先填入目标群和角色，检查返回的消息与发言者配对。命令仅访问本机。控制台具有管理权限，请勿把它反向代理到外部。

```powershell
$ops = 'http://127.0.0.1:8088/api/qq/ops/group-public-memory'
$group = '填写群 openid'
$character = '填写角色 ID'
$query = @{ group_openid = $group; character_id = $character; include_expired = 'true' }
$view = Invoke-RestMethod -Method Get -Uri $ops -Body $query
$view.items | Select-Object memory_id, active, expired, content, sources | ConvertTo-Json -Depth 5
```

从 `sources` 选取要撤销的 `message_id`。这里使用平台消息 ID，不能填发言者、记忆 ID 或列表序号。一次操作会检查这个来源参与的所有事实。

```powershell
$message = '填写目标 message_id'
$body = @{ group_openid = $group; character_id = $character; message_id = $message } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$ops/revoke-source" -ContentType 'application/json' -Body $body
Invoke-RestMethod -Method Get -Uri $ops -Body $query
```

返回 `masked=true` 表示记录了屏蔽标记，`affected` 表示被重算或删除的事实条数。若重复调用、尚未提取或 ID 填错，可能为 0。第一次写入也会挡住仍在运行的提取任务。仅本机回环连接可以调用这一接口，`shared_group` 拒绝写入。不能在 JSON 里自报管理员或其他成员身份。

### 撤销边界与兼容性

- 同一次提取引用多条消息时，它们共同支撑一个结论。撤销其中任何一条，这组证据失效。另一组独立证据仍然有效时，会按它重算发言者、置信度、关键词、次数和期限。重复提取同一来源不会延长期限。回滚群回合时也撤销该回合的触发消息。
- 屏蔽按角色和群隔离。明确撤销会移除对应触发轮的本地消息及可按轮定位的会话派生信息，清理全文索引和向量缓存，并过滤近期窗口里的来源、图片和引用。无法从文本中识别其他人独立转述的内容，已经发送的答案、模型请求、审计记录和外部平台数据也不会被回收。
- 数据库继续使用 SQLite `user_version=2`。来源存入现有 JSON 列，无法恢复消息与作者配对的旧记录显示为非活动且不进入检索。无正文的屏蔽记录保存在同一张表内，使用摘要键，不随普通过期清理自动删除。旧版程序不理解该格式，降级前请先隔离数据库。恢复撤销前的备份会丢失其后的屏蔽记录，重新提供服务前须重做相应撤销并复核。

## 可重复的离线检查

在仓库根目录使用 Python 3.12。下列测试不需要模型密钥或 QQ 登录。

```powershell
& 'E:\Anaconda\python.exe' -m pytest -q backend/tests/test_m3_evidence.py backend/tests/test_private_image.py backend/tests/test_visual_followup_evidence.py
& 'E:\Anaconda\python.exe' -m pytest -q backend/tests/test_m4_group_sources.py backend/tests/test_group_public_memory.py backend/tests/test_m0_safety.py
```
