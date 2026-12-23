## Change Tier
- [ ] **L1** — Micro fix / single gate rule / config tweak (1 regression case or test + gate green)
- [ ] **L2** — Standard feature / RAG tweak / adapter / small refactor (inline 10-15 line plan w/ Non-Goals + gate green)
- [x] **L3** — Skeleton change (4-layer contract / state transition / bounded loop termination — fill Micro-Spec below)

## Summary
- 

## L3 Micro-Spec (required only for L3)
- **Goal**: 引入共享原作世界知识包（实体注册表、原子事实、关系边、全局事件、连续性标签）与角色认知视图（`CharacterKnowledgeView`），在 Layer 2 增加纯引擎 `WorldCanonRetriever` 并注入 ephemeral tail，修复 Canon 词法候选池、`十王社長` 别名合并、漫画线串戏、Kotone lorebook 触发词污染及 Mao 关系/世界知识过薄问题。
- **Non-Goals**: 不改好感/心情状态机、Block Eviction 16->8 规则、bounded loop 上限/工具白名单；不开启前台 LLM router 或默认两阶段 voice rewrite；不把第三方未亲历剧情作为角色私人记忆注入。
- **Layer Schema / Interface Delta**: `shared` 新增 `WorldCanonPack`/`WorldEntity`/`WorldFact`/`EntityRelation`/`WorldCanonEvent`/`CharacterKnowledgeView`/`WorldCanonSelection`/`WorldCanonRagConfig`；`LorebookEntry.continuity`（默认 `game_main`）与 `LorebookBudgetConfig.respect_continuity`；`AssetProviderProtocol` 新增 `get_world_canon()`、`get_knowledge_view(cid)`；`CanonStoreProtocol` 新增同步 `get_canon_by_ids(cid, ids)`；`RagRetrievalMetrics.world_canon_hits`；`ContextOrchestrator.assemble/build_ephemeral_tail` 新增可选参数 `world_canon`（默认 None，向后兼容）；预算裁剪增加 `protected_min_world_facts`/`protected_min_canon_hits` 首轮保底（先裁群消息/长关系卡、再删最旧历史，最后才动保底事实），裁剪顺序按 SSOT 调整；`WorldCanonRetriever.retrieve` 新增可选 `vector_scores` 向量补充参数；`TurnTrace` 增加 `search_reason`/`trimmed_items`/`injected_context_counts`/`injected_canon_ids`/`injected_world_fact_ids` 记录裁剪后真实注入；`shared_canon/world_canon.json` 与 `characters/<id>/knowledge_view.json` 契约。
- **Invariants** (max steps, hard gate path, cache layout, single-writer ownership): 只读共享包不触碰会话 SQLite；`WorldCanonRetriever` 为 rank 2 纯内存确定性检索，不 import I/O SDK、不硬编码角色 ID；连续性与 `allow_profile_stat`/亲历过滤在 prompt 组装前强制执行；新世界知识只进入 Final User Tail 的 `<trusted_canon_context>`（pack 数据），冻结 Msg 0/rolling_summary/history 不变；`truncation_priority` 可整项裁剪 `world_canon` 且绝不切 XML；bounded loop 上限仍为 `deep_tool_hard_cap <= 2`。

## Verification Checklist
- [x] `python scripts/gate.py` passed locally
- [x] If fixing OOC / language drift / RAG miss / gate bug: regression case added via `scripts/add_regression.py`
- [x] No hardcoded character logic introduced into `backend/engine/`
- [x] No concrete I/O SDK imports introduced into `backend/engine/`
