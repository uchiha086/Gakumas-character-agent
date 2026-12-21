# Layer 2: Context Orchestrator & Hybrid RAG

## 职责
- `LorebookRetriever.match(query, recent_turns, max_entries) -> list[LorebookEntry]`
  - 确定性关键词 / 实体精确匹配，按 `priority` 排序截断。
- `EpisodicMemoryRetriever.search(query, character_id, config) -> RetrievalResult`
  - 混合检索（向量 + BM25），综合公式：`w_sim * sim + w_rec * recency_decay + w_imp * importance`。
  - **相似度阈值门禁**：严格过滤低于 `min_similarity_threshold` 的条目，并记录丢弃数量到 Trace。
- `ContextOrchestrator.assemble(character_card, state, lore_hits, memory_hits, history, budget) -> ContextBundle`
  - 按固定优先级与 Token 预算拼装最终上下文。

## 输入 / 输出契约
- 数据契约：`schemas/character_card.schema.json`、`schemas/character_state.schema.json`、`schemas/memory_item.schema.json`
- 配置文件：`configs/pipeline.config.yaml`
- Trace 字段：`turn_trace.rag_retrieval`
