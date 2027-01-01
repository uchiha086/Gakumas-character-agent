# 项目文档索引

首次安装见[根目录说明](../README.md#快速开始门控与评测命令)。运行行为以对应版本的代码和 [pipeline.config.yaml](../configs/pipeline.config.yaml) 为准。评测通过线见 [eval_thresholds.yaml](../configs/eval_thresholds.yaml)。

## 现行入口

| 要解决的问题 | 入口 |
|---|---|
| 群聊为什么错过接话、下一版先修什么 | [12 月 31 日复盘](V49_FIELD_SUMMARY.md) · [v4.9 开发计划](V49_GROUP_RELIABILITY_PLAN.md) · [匿名统计](V49_FIELD_SUMMARY.json) |
| 如何核实联网回答并保留角色语气 | [v4.8 修改报告与回退](V48_WEB_RELIABILITY.md) · [首轮盲测](V48_WEB_BLIND.md) · [开发计划](V48_WEB_RELIABILITY_PLAN.md) |
| 查看日系角色还原、私聊分寸与去称呼辨识测试 | [琴音 v4.1 开发与盲测](V41_PRIVATE_VOICE.md) |
| 看 v4.0 私聊优化、20 段新话题实答和评分 | [琴音私聊扩展盲测](V4_PRIVATE_TRANSFER.md) |
| 看前轮真实主模型回复与三轮匿名评审 | [私聊体验测试](V4_PRIVATE_EXPERIENCE.md) |
| 复跑 v4 新能力、查阅验收结果 | [本地开发交付](V4_IMPLEMENTATION.md) · [语气与发布](V4_VOICE_RELEASE.md) · [检索与公共来源](V4_EVIDENCE_AND_SOURCES.md) |
| 当前迭代先做什么、怎样判断可发布 | [v4.0 开发计划](V4_DEVELOPMENT_PLAN.md) · [工作树核验与复现](V4_WORKTREE_AUDIT.md) · [验收手册](V4_ACCEPTANCE.md) |
| 看琴音的人物侧写、剧情出处、关系变化和中文语气 | [人物侧写与原文依据](FUJITA_KOTONE_PORTRAIT.md) · [现用角色卡 rc2](../characters/fujita_kotone/character_card.json) |
| 查看改写前的四组私聊对照 | [M0 与 M1 实测、用法和限制](V4_M0_M1_REPORT.md) · [合成开发题](../evals/datasets/v4_c2c_dev.json) |
| 追溯最初的优先级和历史指标 | [12 月 27 日首轮评审](PROJECT_REVIEW_20261227.md) · [v3 阶段记录](DEVELOPMENT_PLAN.md) |
| 如何开发、分层和验收 | [协作约束](../AGENTS.md) · [架构与群聊边界](ARCHITECTURE.md) |
| 如何启动 QQ 和定位问题 | [QQ 操作指南](QQ_BOT_GUIDE.md) · [表情工坊与回执](QQ_STICKERS.md) · [控制台工具设计](CONSOLE_DEBUG_TOOLKIT_MICRO_SPEC.md) |
| 群聊为何开口或旁听 | [参与和续接](QQ_SOCIAL_REPLAY.md) · [日常接话](QQ_EVERYDAY_REPLAY.md) · [接梗与样本校正](QQ_BANTER_REPLAY.md) |
| 如何维护角色与来源 | [语料工作流](GAKUMAS_CORPUS_PLAYBOOK.md) · [数据契约](../schemas/) · [配置与资产校验](CONFIG_AND_ASSETS.md) · [来源与评测边界](../evals/README.md) |
| 如何验证变更 | [评测入口](../evals/README.md) · [本地门控](../scripts/gate.py) |

## 版本口径

| 标记 | 范围 |
|---|---|
| 3.0.0 | 根 pyproject.toml 中的项目版本。v3.0 指当前产品架构 |
| v4.0 / 4.0.0-rc2 | 前者为目标产品版本，后者为琴音角色卡版本。首批四组实答采用 rc1 及实验副本 |
| 2.1.0 | frontend/package.json 的调试台版本，独立维护 |
| v4、v5、v60 等测试与代码命名 | 内部迭代标记，不能推断发布版本 |
| SQLite user_version=2 | 迁移协议。角色包版本、语料 manifest 和 JSON Schema 分别演进 |

## 设计决策与历史记录

- [语气路线决策](VOICE_ROUTE_DECISION.md) 和 [语气群聊方案](VOICE_GROUP_OVERHAUL_PLAN.md) 记录方案背景。具体开关见运行配置。
- [v2 架构](ARCHITECTURE_v2.md)、[历史路线](HISTORY_v2.md)、[旧整改提案](archive/REMEDIATION_PLAN.md) 供追溯。
- [P1–P3](P1_P3_ACCEPTANCE.md)、[P3.5](P35_ACCEPTANCE.md)、[P4](P4_EVAL_REPORT.md)、[P4.5 合库批准](P45_CLOSURE_EVAL_REPORT.md)、[V3](V3_EVAL_REPORT.md)、[留出集首跑](HOLDOUT_BASELINE_REPORT.md) 只代表报告记录的代码、数据及测试条件。合库后的旧 blind 仅作回归。复盘原始聊天日志不随仓库分发。
