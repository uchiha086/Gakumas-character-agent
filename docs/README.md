# 项目文档索引

首次安装见[根目录说明](../README.md#快速开始门控与评测命令)。运行行为以对应版本的代码和 [pipeline.config.yaml](../configs/pipeline.config.yaml) 为准。评测通过线见 [eval_thresholds.yaml](../configs/eval_thresholds.yaml)。

## 现行入口

| 要解决的问题 | 入口 |
|---|---|
| 如何开发、分层和验收 | [协作约束](../AGENTS.md) · [架构与群聊边界](ARCHITECTURE.md) · [治理进度](DEVELOPMENT_PLAN.md) |
| 如何启动 QQ 和定位问题 | [QQ 操作指南](QQ_BOT_GUIDE.md) · [控制台工具设计](CONSOLE_DEBUG_TOOLKIT_MICRO_SPEC.md) |
| 如何维护角色与来源 | [语料工作流](GAKUMAS_CORPUS_PLAYBOOK.md) · [数据契约](../schemas/) · [配置与资产校验](CONFIG_AND_ASSETS.md) · [来源与评测边界](../evals/README.md) |
| 如何验证变更 | [评测入口](../evals/README.md) · [本地门控](../scripts/gate.py) |

## 版本口径

| 标记 | 范围 |
|---|---|
| 3.0.0 | 根 pyproject.toml 中的项目版本。v3.0 指当前产品架构 |
| 2.1.0 | frontend/package.json 的调试台版本，独立维护 |
| v4、v5、v60 等测试与代码命名 | 内部迭代标记，不能推断发布版本 |
| SQLite user_version=2 | 迁移协议。角色包版本、语料 manifest 和 JSON Schema 分别演进 |

## 设计决策与历史记录

- [语气路线决策](VOICE_ROUTE_DECISION.md) 和 [语气群聊方案](VOICE_GROUP_OVERHAUL_PLAN.md) 记录方案背景。具体开关见运行配置。
- [v2 架构](ARCHITECTURE_v2.md)、[历史路线](HISTORY_v2.md)、[旧整改提案](archive/REMEDIATION_PLAN.md) 供追溯。
- [P1–P3](P1_P3_ACCEPTANCE.md)、[P3.5](P35_ACCEPTANCE.md)、[P4](P4_EVAL_REPORT.md)、[P4.5 合库批准](P45_CLOSURE_EVAL_REPORT.md)、[V3](V3_EVAL_REPORT.md)、[留出集首跑](HOLDOUT_BASELINE_REPORT.md) 只代表报告记录的代码、数据及测试条件。合库后的旧 blind 仅作回归。复盘原始聊天日志不随仓库分发。
