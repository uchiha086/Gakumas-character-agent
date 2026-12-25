# B10 清理与归档候选清单（R0～R1 清单 #32）

> [!NOTE]
> 本批**不删除或移动任何仓库文件**。以下清单基于仓库内 `git grep` 全量调用点与测试引用审计生成；所有删除或归档动作均需用户单独确认，并以独立回退快照提交执行。

## 一、保留项（活跃调用或测试覆盖）

| 路径 | 证据与调用点 | 结论 |
| :--- | :--- | :--- |
| `scripts/onebot_bridge.py` | 被 `backend/tests/test_onebot_bridge.py` 与 `backend/tests/test_voice_group_overhaul.py` 导入；在 [ARCHITECTURE.md](./ARCHITECTURE.md) 与 [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md) 中有架构与演进说明 | **保留** |
| `evals/voice_route_ab.py` | 被 `backend/tests/test_blind_review_server.py` 与 `backend/tests/test_voice_route_ab.py` 导入 | **保留** |
| `evals/voice_style_ab.py` | 被 `backend/tests/test_voice_p0_p1.py` 导入 | **保留** |
| `scripts/build_mao_relationships.py` | 人工角色关系构建 CLI，供资产维护按需调用 | **保留** |

## 二、归档 / 删除候选（零运行时与测试引用）

| 路径 | 仓库引用核查 | 建议 | 风险与备注 |
| :--- | :--- | :--- | :--- |
| `spike/`（`kotone_draft.py`、`llm_probe.py`、`rag_probe.py`、`README.md`）及 `pyproject.toml` 中的 `[project.optional-dependencies].spike` | 仅历史文档提及（[HISTORY_v2.md](./HISTORY_v2.md)、[P1_P3_ACCEPTANCE.md](./P1_P3_ACCEPTANCE.md)、[REMEDIATION_PLAN.md](./archive/REMEDIATION_PLAN.md)），无运行时/测试引用 | **归档或删除候选** | 删除前需同步确认是否保留历史探针参考及 optional-dependency `spike` |
| `scripts/eval_p45_voice_compare.py` | `git grep` 0 处引用 | **删除候选** | 历史阶段对比脚本，需确认无外部个人命令依赖 |
| `scripts/build_style_exemplars.py` | `git grep` 0 处引用；G1 已裁决 `style_exemplar_rag.enabled: false` | **归档或删除候选** | 若未来重新开启风格示例实验可从 Git 历史恢复 |
| `scripts/learn_voice_model.py` | `git grep` 0 处引用 | **删除候选** | 需确认无外部手工调用流程 |

## 三、回退与门控策略

1. 任何获批的删除或归档必须落在独立快照分支提交中，确保可单提交回退。
2. 外部 CI 配置、模型缓存策略与付费在线评测不在本批范围内，须单独申请确认。
3. 私有文档、真实数据库、日志与密钥继续严禁纳入公开提交或清理自动化。
