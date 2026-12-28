# v4.0 私聊对照、独立评测与发布证据

当前入口对应[开发计划](V4_DEVELOPMENT_PLAN.md)的 M0、M2、M7 以及[验收手册](V4_ACCEPTANCE.md)的 G1、G5–G7。样机在本地可以验证谁收到专属提示、选择了什么示范、提交的请求和预期是否一致。付费生成、真实平台、真实试用和独立人评仍需各自授权和证据。

**扩展盲测**　[20 组新话题实答与评分](V4_PRIVATE_TRANSFER.md)单独比较了上轮修补后的候选与本轮私聊优化。实验开关默认关闭。

**后续开发对照**　[真实主模型私聊实测](V4_PRIVATE_EXPERIENCE.md)记录了 144 次真实生成、两批盲评和交换左右后的复核。下文脚本续聊使用的固定替身与这批实答分开统计。当前候选在实测后又做了局部修复，真实语气分不沿用。

## 本机如何复跑

在仓库根目录使用 Python 3.12。以下命令不会发 QQ 消息、调用远程聊天模型或打开正式会话库。每次对照自动创建独立目录。显式传 `--out` 时须为新目录，避免覆盖前一批。

```powershell
python -m evals.run_v4_voice --suite baseline --rag lexical
python -m evals.run_v4_voice --suite all --rag bge
python scripts/build_voice_anchors.py --target private-anchors
python scripts/validate_assets.py
python -m pytest -q backend/tests/test_v4_private_voice.py backend/tests/test_v4_release.py
python -m evals.run_acceptance --offline-only --character-id fujita_kotone
python -m evals.run_acceptance --offline-only --character-id arimura_mao
python -m evals.run_v4_release build
```

- `baseline` 对当前 rc2 卡运行 14 道合成题、4 种受众、3 种历史，共 168 条，再单测缺证明和已撤权。运行前把固定题、哈希、受众、阈值和触发条件写入 `manifest.json`，结果写入同目录的 `report.json`。
- `matrix` 将同一 168 条分别送入五组。A 用当前卡与原示范，E 固定候选只换已审答句，F0 先换新版候选库，F 只切选择器，G 在 F 上加节奏提示。报告逐项给出前后组的末轮哈希、去除示范后的差异、实际入模 ID、候选、方向、裁剪、预算和回复计划哈希。群内两种身份必须得到与 A 相同的请求。
- `all` 在矩阵后追加三段公开剧本，每段 8 轮，四类受众，各在 A 与 G 的独立会话上运行一次。共 192 轮，每个剧本第 3、6 轮为转折，得到 24 个配对检查点。这些剧本使用固定替身回答验证历史接续和方向，不能评价真实对话的自然度。
- BGE 只加载本地缓存，缺模型会报错。默认词法模式可供冒烟。可用 `--console-settings 路径` 记录五个白名单展示开关与概率，默认不读取控制台文件。网络、识图、选图与控制台覆盖都不参与此回放。实验设置与仓库默认、识图和选图默认模型分栏记录。
- M1 历史入口 `python -m evals.run_v4_c2c` 仍按 rc1 快照检查 A–D。运行机、软件和 YAML 随时可能变化，只有实际请求哈希匹配才可复用某次生成答案。

## 本轮实测记录

2026 年 12 月 27 日，本机使用 `v4-private-voice-receipts-v2` 配置和 BGE、本地替身跑完 168 × 5 组请求、2 条身份负例和 192 轮连续剧本。运行号为 `20261227T075529693705Z`，当前对照指纹为 `90acc0f9c6b462e65b21dba94724ab5c24d767ee42c53f7f402b830e6c957c2f`。运行报告在本机 `data/v4_c2c/v4_delivery_20261227/voice/report.json`。

| 检查 | 结果 |
|---|---|
| 身份与静态缓存 | 42 个制作人私聊命中专属语气，另外 126 个场景越界 0。缺证明、撤权都未注入，静态输入指纹仅 1 种 |
| 固定前情的 14 个制作人私聊 | 本次 A 按旧规则将 12 题分入普通闲聊。F 和 G 让 12 题各有一条匹配示范，问原作、问烘焙方法各不选。其余四受众和历史组合单独核对 |
| 全部 84 个私聊样本 | F 和 G 各选中并实际送入 72 条，12 次按预期留空，方向误配 0，裁剪丢失 0。G 的最高估算提示为 5,055 tokens。该分布不能用于判定热缓存基准 |
| 续聊 | 192 轮完成，成对转折点 24 个，群内请求未改变。只验证流程、提示和上下文 |
| 双角色 | 两次离线均通过各自请求范围，各 67 条硬门通过，琴音前四召回率 97.5%，麻央词条命中率 100%。三核心文件兼容性通过。两份总体验收都保持未完成 |

以上是当前构建环境的开发检查结果。代码、配置或资产变化后须重新冻结。尚无独立可信依据证明 G 的真实回答比 A 更受欢迎。

## 资产与启用规则

[原示范](../characters/fujita_kotone/voice_anchors.json)保留给历史组及群聊。[私聊候选库](../characters/fujita_kotone/private_voice_anchors.json)独立存放。原来的 112 条逐项标记，71 条只改答句、36 条保留、3 条停用、2 条限已核验的 Owner 私聊。另写 12 组示范，补关心方向、转认真、技术求教之外的练习方法、被听出细节、明确请客等。全部为编写台词。没有从玩家对话或原作复制台词。三条停用项涉及对人生困惑的敷衍、无依据的健康建议和假设已经发生的肢体互动。

[构建器](../scripts/build_voice_anchors.py)默认只做预览，`--target private-anchors` 仅生成私聊候选。用 `--output-dir` 导出到仓库外的空目录审查，确认后再按资产流程执行 `--apply`。检测到母版变化时停止，旧卡构建器拒绝覆写 rc2。若今后添加 `train_adaptation`，须提供已登记来源、对应训练故事和分集，`start_line`、`end_line` 为从 0 开始的闭区间，`source_ref` 为原文件引用加起止行，末行说话人必须匹配角色登记名。校验见[来源检查](../scripts/asset_provenance.py)。

[运行配置](../configs/pipeline.config.yaml)中 `context_budget.voice_anchor_rag` 的三个独立设置如下。保留原版对照，待小批真实回答有收益且没有新增关键错误之后，再选择是否上线。

| 组 | private_library | private_selective | private_rhythm |
|---|---|---|---|
| A，仓库默认 | base | false | false |
| E | edited | false | false |
| F0 | reviewed | false | false |
| F | reviewed | true | false |
| G | reviewed | true | true |

开启选择器时只使用已审的定向条目。先分析当前输入，听众与互动方向通过后按命中词排序，同分才避开近期已确认的开头。未标注的旧卡不提供新策略示范，缺私聊证明不开放专属项。明确问原作、询问做法但没有匹配条目、谁付款还说不清时可不选。技术问题不回退到情绪桶。最终预算仍能移除整组示范。G 的动机提示只在私聊生效，关心她与本人求安慰分别处理。回退顺序为关节奏、关新选择器、恢复 base，同步复核实际请求哈希。

## 真实评测的离线导入

[证据检查器](../evals/run_v4_release.py)只处理已经取得的文件。不会抓取聊天、替人投票、向参与者发消息或部署。以下命令用 `$study` 表示一个独立、访问受控、位于代码和题库外的本地目录。

```powershell
python -m evals.run_v4_release schema --out "$study/contracts.json"
python -m evals.run_v4_release seal $study
python -m evals.run_v4_release export $study
python -m evals.run_v4_release score $study
python -m evals.run_acceptance --v4-release $study
```

| 阶段 | 输入、产物和限制 |
|---|---|
| build | 打印当前 Python 文件、配置、角色包、世界资料、模板与数据集的联合指纹，同时在临时目录加载只有三个核心文件的麻央。它只验证包兼容性。 |
| schema | 导出 Study、Responses、Vote、Evidence 的 JSON Schema。所有资料应脱敏，使用无个人信息的代号。 |
| seal | 读取 `study.json`，校验两侧构建、模型、旁路开关、时间组、成本币种和测量任务。独立题包含私聊六类各十题、跨角色三十题、群聊六类各二十题、三段八轮新剧本。剧本各预选两个转折，自动展开四受众。比对旧开发输入及留出题、归一别名并检测四字重叠。保管者持有 `private/lock.json`，内含 234 项配对清单和每题指纹。 |
| export | 读取 `responses.json`，逐题匹配运行、构建、实际模型、题目指纹。普通题 a 为当前对照，g 为候选。辨认题 a 为琴音，g 为麻央。回答运行故障填 null，保留分母。剧本须提供截至该轮之前双方各自的回答序列。私下保管 `private/key.json`，只分发 `blind.json` 中所需票。 |
| score | 按原票格式汇总为 `ratings.json`，每张票填一个 Vote，保留原题和答案。只计主评。每类额外抽取至少两成独立复核，主评和复核意见不一致须在 resolutions 按主票 ticket 记录裁决说明。匿名复评与私聊主评须由不同评审小组完成。输出含折半计平、零分项、各维均分、按题重采样区间、角色辨认 Wilson 区间、匿名偏好变化和群线程汇总。 |
| check | 另读取 `evidence.json`、`faults.json`、`long-0.json` 至 `long-3.json` 和每个评审记录引用的分项报告。缺失文件返回 4，格式或阈值失败返回 1。完整核对通过也不会自动取得部署授权。 |

非角色辨认题按 `left/right/tie/neither` 投票。每侧填写 `task,relationship,second,natural,continue_chat`，分值 0 至 2，第二句不适用可填 null。群题每侧改为 `task,character,continue_chat,recovery`。辨认题选择左边是 `kotone` 或 `mao`，左右评分对象留空。真实评委填写 human，评委、题目编写者及答案键保管者分开。匿名版遮人名、头衔和部分装饰，仍须人工检查提示性线索。

### 封存分母和复核缺答

封存前在 `study.json` 填两份清单。每组使用非空、去重的用例 ID 数组，清单长度就是本组的预定分母。清单随研究指纹冻结。旧清单缺少这些字段时需先重新封存，不能从已有通过记录反推计划。

- `gate_cases` 包含 G0、G1、G2、G3、G4、resources、full、minimal、memory、rollback。每份工程记录的 `checks[].case_id` 集合须与对应组完全相同。G4 的注入明细仍由独立故障报告逐项核对。
- `judge_cases` 包含 canon 和 behavior。交卷时 `evidence.json` 的 `judges` 里，每类填入实际独立判分的 `scored_ids`，并报告 expected、attempted、scored、errors 和 model。少测、换题、重复记分、同家族判分均不能通过。
- 同一剧本、同一受众的后一个转折必须保留前一个转折的前情和当时各自的回答。A、G 两边分别核对，不允许拼接不同运行。群聊或剧本任一侧缺答时仍保留题目和原分母，评分输出 `missing`，结果不能通过。独立作者、答案键保管者和盲评人员各自分开。

### G5 与 G7 的证据格式

- 性能先在 Study.performance 固定顺序、输入指纹、场景、受众、缓存档、是否带图和时段。Evidence.performance 逐题相邻提交 A/G，下一题换成 G/A。错误、超时和静默都保留。最近秩计算 P50、P90、P95，另外核算每个完整交付的费用与失败浪费。每种查证任务至少 100 个不同输入、至少 3 个时段。旁路样本不足时保留关闭。阈值在[评测配置](../configs/eval_thresholds.yaml)。
- `gate_approvals` 须包含 G0–G4、resources、full、minimal、memory、rollback 各自的复核人、证据文件名、内容指纹、适用数、实测数和失败数。每个证据文件记录 gate、candidate_build、run_id 及逐项 checks，每项有唯一 case_id 和 status。full、minimal 还须注明实际 model 和 injected_clients=false。G4 另绑定 faults_hash，检查[故障回放](../evals/run_v4_faults.py)输出的每一行，模拟投递不代表真实平台回包。文件指纹由 `evals.voice_pairs.fingerprint` 对解析后的 JSON 计算。
- 真实长测共四份独立原始输出，第一份逐轮等待，其余三份用 `--no-drain`。真实执行须另行授权费用，`run_v3` 使用 `--live --yes`。逐份核对 80 轮、9 个检查点、至少 5 次驱逐、后台结算和重开。脚本回复不会被当作真实对话。
- 真实试用提前获得同意，Trial 的 participant_alias 只接受 `participant_` 加小写字母或数字。至少各 30 条明确应答的私聊和群聊输入，小群至少两名普通成员。按渠道算完整接受率，角色体验按私聊、普通群友、群内 Owner 分开。缺失败恢复评分不输出综合分。回退须记录入口停发、旧代清理、去重、确认核对、删除标记优先恢复、静态缓存清理、验证重开及恢复放行。
- 工具可以检测遗漏、错配、重复和格式异常。评审人身份、原始授权、来源真实性、任务效果和真实用户反馈仍依赖独立保管与人工核验。没有封存新题、真实模型、平台回包和真人评审的批次不能宣称通过发布验收。
