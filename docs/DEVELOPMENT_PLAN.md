# v3.0 开放域角色聊天 · 阶段记录

**当前排期维护在 [v4.0 开发计划](V4_DEVELOPMENT_PLAN.md)。** [工作树核验](V4_WORKTREE_AUDIT.md)记录现状和复现步骤，[验收手册](V4_ACCEPTANCE.md)定义放行条件。M0、M1 已完成首轮本机对照，R3–R6 未关闭项继续跟踪。下表只保留 v3.0 当时的口径。

详细实现见 [架构](ARCHITECTURE.md)，指标与限制见 [实测报告](V3_EVAL_REPORT.md)。旧版路线、原作库合并及历史验收见 [v2 归档](HISTORY_v2.md)。

## 治理进度与历史范围

B1–B3 的环境、验证和配置范围见[配置与资产校验](CONFIG_AND_ASSETS.md)。之后的提交已推进到 B10b，覆盖编排器、上下文、模型配置、HTTP、QQ 桥接、存储拆分及[清理清单](B10_CLEANUP_CANDIDATES.md)。后续未提交的 QQ 与角色包工作按本轮核验记录。历史计划中的版本、群聊路径与角色包数量以[文档导航](README.md)和实际构建为准。

## L3 Micro-Spec

- **目标**：保留角色知识、性格、说话节奏、用户记忆和关系成长，让两套角色包都能围绕用户的现实话题自然聊天。只取消实时地点、当前活动与排班。默认称“你”，有明确身份才使用特定称呼；需要时联网核实。
- **Non-Goals**：不删除情绪衰减、阶段门槛或剧情限制，不开放无限工具，不改成公网多租户服务，不引入重型 ORM、分布式数据库、TTS 或特定平台账号依赖。
- **接口变更**：感知与上下文复用查询、增加 `WebSearchProtocol`；历史场景只读取时段；生成可选双阶段；SSE 增量气泡；Trace 增加受众、导演提示与搜索来源；记忆写入批处理并引入 `speaker_id`。
- **不变量**：四层 DAG、角色及 Prompt 去耦、原作资产外置、冻结前缀、摘要隔离、`include_usage`、流式门禁、状态单写者、FIFO、数据库锁外调用模型与向量服务。以配置为阈值来源。

## 交付与退出条件

| 阶段 | 交付 | 复验 | 真实状态（R0 校准） |
|---|---|---|---|
| V3-P1 可靠性 | 删除撤销、FTS 恢复、批写事务、信任边界、静态缓存、空闲回收、重载保护和退避 | 注入后段失败无半提交；重启/回滚可查；寒暄不查向量；网页内容不能伪造受信区域 | 已完成（待 R3 CAS/不 drain 复验加固） |
| V3-P2 解除场景 | 两个角色包、模板、时钟、分析器、状态接口和调试面板仅取消地点与活动 | 连续聊天不编造当前地点或任务；保留心情、表情、好感、阶段、标志、纠偏和历史 | 已完成 |
| V3-P3 开放域 | 默认称你、时效检索、原作 IDF、演绎去重与可重放、增量气泡 | 开放域 15 题不强行转学园；原作 15 题逐条核对；同输入 A/B 比较延迟与内容决定默认值 | 已完成（联网边界 R6 收口） |
| V3-P4 群聊隔离 | 旧库迁移、发言人私有画像/回忆与群共享事件、证据容错 | 同群两人相反偏好无互盖；单人遗忘/回滚不改另一人；平台接入复用 HTTP/SSE | 部分完成（仅私聊主键隔离与单轮遗忘撤销验证；跨人回滚、共享好感、并发不丢消息未关闭） |
| V3-P5 验收 | 32 条开放域、15 条原作探针、80 轮脚本、离线回归、浏览器复测 | 复核 5 次以上摘要压缩、昵称/宠物/更正/未知信息；无独立裁判凭据时归档脱敏抽样与检查口径，禁止冒充盲测 | 同源回归 + 人工抽样复核完成，独立盲测未关闭（原 blind 76 话已合库，标记为 legacy_blind_merged） |

## 整改路线（吸收自 REMEDIATION_PLAN，详情见 `docs/archive/REMEDIATION_PLAN.md`）

| 阶段 | 内容 | 状态 |
|---|---|---|
| R0 | 解释器统一 3.12、代理崩溃兜底、导入零副作用与 `--factory`、gate 严格化+离线 RAG、AST 根编排器规则、MoodGear 去枚举、Section B/裁剪/超限死口径清理 | 已完成（G0 通过，7/7 gate 绿） |
| R1 | 去 `<thought>` 生成链、砍前台 router LLM、单次 embed、检索意图收敛、门禁误伤收窄、预算器与 Trace 指标 | 已完成（单测 190+ 全过；在线 32 题热缓存 TTFT P50=364ms / P95=600ms，平均提示 token 2976.5 较基线 3980 降 25.21%，0 转学园/0 场景编造/0 标签泄漏） |
| R2 (G1) | 语气 4 臂 A0/A1/A2/B1 对照与人类盲评，裁决单阶段 vs 二次改写 | 4 臂生成与辅助裁判已完成（A0/A1/A2 P50 TTFT 384~398ms vs B1 1016.5ms；提示 token ~2587~2707 vs B1 4020；同族水印辅助裁判偏好 A2，B1 OOC 标记更多）；人工盲评表已就绪（`data/voice_route_ab/sheet_A0_vs_B1.csv` 等 3 份，key 分离），**G1 人工盲评已完成，裁决 `LOCK_SINGLE_STAGE (A0)`**（详见 `docs/VOICE_ROUTE_DECISION.md`：A0 胜率含半平 56.25%、自一致率 100%、OOC 7.5% vs B1 12.5%，四项预写条件全过；A1/A2 未过。运行时已切纯 A0 默认（`style_exemplar_rag.enabled: false`、`voice_guidance.enabled: false`、`style_rewrite_enabled: false`，实验可配置覆盖开启）；B1 指针归档 `experiment/voice-style-g1`） |
| R3 | `user_version=2` 在线备份迁移、知识锁与好感解耦、画像 32 槽归一与 supersede、CAS 与 anchor 过期、回滚一致性、不 drain 压测 | 代码与确定性并发/迁移单测已完成（迁移前 sqlite3 在线备份至 `backups/`、知识阶段门禁默认关+flag 门禁保留、32 槽 `canonical_aliases`/`<=80` 字符/显式 `supersedes`、状态 CAS 与槽位 `source_turn`、精确 anchor 目标轮与过期指标、回滚 state/summary/memory 检查点一致、`state_checkpoints`+`memory_undo`、流中断部分落库/预 flush 丢弃、`test_async_interleaving.py` 18 项通过）；**在线 80 轮不 drain ×3 未执行**（付费在线收口项） |
| R4 | 评测能失败不空跑、断言级判分、独立 `holdout/`（≥320 条+4-gram 防泄漏）、跨家族裁判水印与 4 变异测试 | R4-1/R4-2/R4-3 离线侧已完成（空选 exit 2、`--layer` 真过滤、RAG/judge 阈值非零退出、`judge_error` 计分母且 0 分、judge prompt 去 `expected_behavior` 改 `required_facts`/`forbidden_claims`、长脚本改口轮+末10轮、共享 LLM 客户端 `finally` 关闭、否定感知断言判分；4 项变异测试固化并通过；`holdout/` 6 子集建成：340 独立提示+3×30 脚本+60 声纹配对，`validate_assets.py` 4-gram 防泄漏已接入 gate；离线基线全绿：Recall@4=97.5%、纯闲聊候选 FP=5%、关系事实=100%、PreGate 规则补强后攻击偏转 40/40 且技术误伤 0/40；`offline_eval_judge` 默认留空，强制 `--judge-model`/`EVAL_JUDGE_MODEL` 显式指定或 `--no-judge`；新增 `run_holdout.py` 与 `run_acceptance.py`）。**在线 holdout/全量 300 题与跨家族裁判未执行**（需非 DeepSeek key 及 `--yes` 成本确认），当前只能标“条件通过（待异构盲评补签）”；`holdout_final/` 未调参封存切片留待单人封存管理 |
| R5 (G2) | 默认方案 A：群聊诚实降级为 experimental + Bridge 异步队列加固（跨人回滚/共享好感未关闭前不宣称完整隔离） | 方案 A 已完成：群聊标注 `experimental`，仅承诺 `speaker_id` 私有槽位/私有记忆/本人遗忘隔离，共享房间好感，不跑块驱逐/不写群共享摘要，当时采用 DB 尾部日志，现行默认原生历史见架构，服务端+调试台均只允许回滚最后 1 轮；`scripts/onebot_bridge.py` 重写为每群 FIFO 跨群并发、409 1s/2s/4s 退避、LRU(5000) 去重、自发过滤与气泡限速（`test_onebot_bridge.py` 通过） |
| R6 (G3) | 可配置 API 搜索与持久池、日期按时区解析、第二角色最小资产包对等验证、异构裁判盲评收口 | 代码与离线验证完成：`ApiSearchProvider`（GET/POST 可配、异常/空结果回退 PublicSearch）+ 持久 `httpx.AsyncClient` 池与 lifespan `aclose`、代理 `InvalidURL` 兜底 `trust_env=False`、`resolved_dates` 时区感知 YYYY-MM-DD 不重复加偏移、`search_query_sent` 审计与 `search_latency_ms`/`search_turn_ttft_ms` Trace；`MoodGear` 去固定枚举；Mao 3 文件 minimal 包识别与 `run_acceptance.py` 适用子集（≥40 开放/lorebook 项+偏好改口回滚+好感门禁，报告注明未测 canon/style）离线及桩在线流程均通过，联网 P50/P95 已单列进验收报告。**真实在线联网 P95、Mao 在线验收与跨家族裁判盲评未执行** |

## 历史复现命令与现行限制

```powershell
python scripts/gate.py
python evals/run_eval.py --mode offline --layer all --suite all
python -m evals.run_v3
python -m evals.run_v3 --scripted --mode long --drain-at-end-only --out "data/long_scripted_$(Get-Date -Format yyyyMMdd_HHmmss_fff).json"
python -m evals.run_holdout
python -m evals.run_acceptance --offline-only
npm.cmd --prefix frontend run build
```

以下命令会调用付费模型。只有在范围、凭据与预算已获确认时使用。联网部分仍为冒烟，退出码与整体发布结论须分别阅读。

```powershell
python -m evals.run_v3 --live --yes --mode compare
python -m evals.run_v3 --live --yes --mode open
python -m evals.run_v3 --live --yes --mode long --no-drain
python -m evals.run_acceptance --yes                         # 现有在线范围，含联网冒烟
python -m evals.run_acceptance --character-id arimura_mao --yes   # 麻央适用子集
```

`--live` 使用 `.env` 配置的真实模型和内存测试库，默认输出 `data/v3_<mode>.json`。跨家族裁判另用 `evals/run_eval.py --mode live` 配合 `--judge-model`、`--judge-base-url`、`--judge-api-key-env`，密钥不进入报告。现有 455 话属于已合库的生产资料，同源题只算回归。

## v3.0 当时的后续设想

继续积累不依赖现有原作库的独立盲题、不同城市天气与新闻时效样本。确定聊天平台后再选择桥接协议，沿用现有会话、发言人和气泡接口。语音阶段需在播放前完成句级安全判断，不能依赖已发送文本的事后替换。
