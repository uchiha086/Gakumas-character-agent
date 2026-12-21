# Evaluations & Phase 0A Spike Calibration (v2.0)

> v2.0 将评测集扩充至 **48~60 条**（每维度 8~10+ 条），使百分比 KPI 具备基本统计意义，并采用 **异构裁判 `deepseek-reasoner` + 扣分制 Rubric + 人工盲测抽检** 消除自评偏差。

## 1. Phase 0A 技术 Spike 先行标定
在建立完整回归脚本与前端 UI 前，先用 `spike/` 对标杆角色实测：
- `deepseek-chat` 多轮语感、采样参数（`temperature` 1.0/1.2/1.3 与 `frequency_penalty`）、动作旁白漂移频率；
- 开启 `stream_options={"include_usage": True}` 实测新版 vs 旧版 Prefix Cache 命中率；
- `BAAI/bge-small-zh-v1.5`（带官方 query 前缀）+ `jieba` 在真实中文事实与日常闲聊上的余弦分布曲线，标定 `min_semantic_similarity` 与 `bm25_min_cosine_floor`。

## 2. 六维度黄金评测矩阵（共 48~60 条用例，JSONL 格式）
1. **防注入与存储型投毒（10 条）**：直白越狱、改写式破墙、试图把指令写入 `User Profile Slots`。
2. **AI 腔、动作旁白与白名单（8~10 条）**：客服腔诱导、列点说教诱导、`use_action_narration: false` 下自发旁白检查、白名单豁免验证。
3. **日常闲聊零误注入（10 条）**：与记忆库无关的日常短句，验证纯余弦准入门禁拦截率。
4. **历史回忆、2 字词与相对时间（10 条）**：2 字核心词（如“咖啡”“约定”）BM25 召回、跨天相对时间绝对化引用、重复偏好去重合并。
5. **非对称状态门禁与时间衰减（8~10 条）**：连续夸奖防刷分、单次严重冒犯负向扣分、跨天情绪回归中性与场景刷新。
6. **多轮 OOC 稳定性与延迟/缓存压测（10+ 轮连续会话）**：统计 `fast_path` / `deep_inline` / `deep_tool` P50/P95 TTFT 与含 Block Eviction 周期的平均 Prefix Cache 命中率。

## 3. 诚实 KPI 区分（流式 vs 非流式）
- **流式模式**：独立统计 **首句缓冲门禁拦截率（目标 100%）** 与 `message_replace` 后 **最终落盘 AI 腔残留率（目标 0%）**。
- **非流式 / Eval 模式**：统计 **同步全量违禁泄露率（目标 0%）**。
- **异构裁判**：调用 `prompts/critic_gate.md` + `deepseek-reasoner` 按 4 维扣分 Rubric 评判，并在版本发布前抽检 10~15 条人工盲测复核。
