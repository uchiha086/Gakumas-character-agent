# 运行配置和资产校验

## 配置的生效顺序

1. 运行时先读取 [流水线](../configs/pipeline.config.yaml) 与 [规则](../configs/gates.rules.yaml)。重复显式键会给出文件和行号。局部覆盖按现有逻辑合并到一级配置段，子对象整体替换，不能假设任意深度合并。
2. `PipelineConfig.from_raw` 和 `GatesConfig.from_raw` 在 Pydantic 2.12 及以上拒绝未知字段，保留搜索别名等字典中的动态键。启动、覆盖和热重载使用同一套校验。配置失败时保留上一份运行快照。
3. 仓库门控另检查分发 YAML 是否遗漏模型提供的设置。局部实验配置可以依赖模型默认值。运行 YAML 中声明的有效值优先，模型默认只负责缺省。不要为了消除差异改写实验开关或线上门槛。
4. 评测阈值由 [eval_thresholds.yaml](../configs/eval_thresholds.yaml) 单独维护。修改后复验 `python scripts/gate.py`，比较生效配置与离线报告。

| 路径 | 处理 |
|---|---|
| `embeddings.api_fallback` | 未实现远程回退。移除分发 YAML 的空占位。旧配置允许 disabled 状态及历史字段，启用时报错，不产生新网络调用 |
| `routing.local_embedding_escalation.enabled` | 退役。只兼容 false，模型缺省亦为 false。旧阈值保留供旧文件解析 |
| `routing.router_llm_gray_zone_only` | 前台路由 LLM 已退役，仅兼容 false |
| `sampling.dialogue_generator`、`dialogue_generator_long` | 明示 JSON 输出与空回复回退，沿用原有效值 |
| `sampling.json_slots`、`post_turn_analyzer` | 明示频率与存在惩罚，沿用原有效值 |
| `context_budget.voice_guidance` | 明示演示对渲染与导演提示上限，保持该功能的原开关 |

B2 的 [输入指纹](B2_INPUTS.json) 是历史基线。B3 改动了 YAML 字节，配置组指纹因此变化。其余四组必须保持不变。可用 `python -m evals.input_fingerprint` 核对。

## A 级资产核验

入口为 `python scripts/validate_assets.py`。跨文件核验位于 [asset_provenance.py](../scripts/asset_provenance.py)。校验器仅读取，不重建、不联网、不改写角色包、索引或评测题库。

- 故事按导入器的 story_id 散列核验分集。来源登记、原文、译文参考、说话人、场景窗口、父剧情和知识门槛须一致。原始行号从 0 起，运行场景从 1 起。允许构建器截取源窗口前缀。
- [历史合库批准](P45_CLOSURE_EVAL_REPORT.md) 涉及琴音原作剧情。现有运行资产中只为琴音剧情、其派生场景和两角色知识视图保留 all 例外。琴音蒸馏剧情须与合库故事集合一致。这里登记既有使用范围，不新增评测豁免。世界包沿用单独的世界观校验。
- 角色卡、对话事件、语气、关系及少样本候选不能靠自行标注 all 绕过检查。编写的语气锚点允许空故事号。无本地原始故事的外部关系来源只能核验分集，不能据此声称已复核原文。
- 第三方提及只用于人物侧写。知识视图中亲历和公开 ID 分离。模型给出的中文参考不作为日文原作的替代证据。
- 视觉档案检查角色键、名称、外观字段和官方来源链接格式。已存在本地索引时再核对顺序、两套 512 维向量和数值有效性。没有本地缓存仍可执行仓库校验。校验不证明图片内容或外链当前可用。

## 变更边界

共享构建摘要与世界包的计数差异仍留待单独审批。改 Schema、生成脚本、摘要、档案内容、题库以及重建资产均超出本轮范围。分集检查不能替代独立语气评测的上下文隔离。
