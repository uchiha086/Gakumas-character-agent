# Layer 2: Prefix-Cache Orchestrator & Chinese Hybrid RAG (Spec v2.0)

> 注：本目录保存**设计规格契约**；正式 Python 实现统一落地于 `backend/engine/layer2_context_rag/`。

## 职责
- `LorebookRetriever.match(query, state, max_entries) -> list[LorebookEntry]`
  - 确定性关键词精确匹配 + 关系阶梯（`min_relationship_stage`）与 `required_flags` 解锁过滤；热更新时同步注册词条至 `jieba` 自定义词典。
- `EpisodicMemoryRetriever.search(query, scope_filter, config) -> RetrievalResult`
  - `jieba.cut_for_search()` 中文分词 + SQLite FTS5/BM25 + 本地 `BAAI/bge-small-zh-v1.5`（Query 必加官方检索前缀，跑在 `asyncio.to_thread()`）。
  - **两阶段尺度对齐**：准入严格卡纯余弦（`raw_cosine >= min_semantic_similarity` 或 BM25 命中且 `raw_cosine >= bm25_min_cosine_floor`）；重排使用 **RRF 融合 + recency + importance**。
- `ContextOrchestrator.assemble(...) -> ContextBundle`
  - **Prefix-Cache 友好消息数组**：`[Message 0: 冻结静态人设+Few-shot]` -> `[Message 1: 冻结 rolling_summary]` -> `[Messages 2..N-1: 冻结历史窗口]` -> `[Final user: 动态状态 + Time-Delta + <untrusted_memory_data>三层记忆/世界书</untrusted_memory_data> + 工具观测 + 锚点 + <user_message>]`。
  - **Block Eviction**：历史达高水位 `16` 轮时批量压缩最早 `8` 轮。
  - 保守 Token 估算与确定性裁剪优先级（绝不裁剪静态前缀、当前用户输入与门禁指令）。

## 契约关联
- Schema：`schemas/character_card.schema.json`、`schemas/character_state.schema.json`、`schemas/memory_item.schema.json`
- Prompt：`prompts/dialogue_generator.md`（Section A / Section B）
- Trace 字段：`rag_retrieval`、`rendered_messages`、`state_snapshot`
