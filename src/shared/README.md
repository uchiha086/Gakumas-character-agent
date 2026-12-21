# Shared Infrastructure Adapters (Spec v2.0)

> 注：本目录保存抽象接口规格；正式 Python 实现统一落地于 `backend/adapters/`。

- `LLMProvider`：封装 `AsyncOpenAI` -> DeepSeek (`stream_options={"include_usage": True}`、各槽位采样参数、JSON 模式 `max_tokens` 与空串兜底、`HTTP 400 Content Exists Risk` 专用异常映射、客户端断流取消联动)。
- `EmbeddingProvider`：默认本地 `fastembed` (`BAAI/bge-small-zh-v1.5`)，自动处理 Query/Document 不同指令前缀、封装 `asyncio.to_thread()`、支持 `HF_ENDPOINT` 与本地缓存目录，保留可插拔云端 API 接口。
- `VectorStore`：默认单文件 SQLite (`aiosqlite` + WAL) + `jieba` 分词 FTS5/BM25 + 进程内 `numpy` 余弦索引（**硬约束：`uvicorn --workers 1`**；未来多进程部署可切换 Qdrant / pgvector）。
- `StateStore`：支持字段级单写者原子 SQL `UPDATE`、`state_version` 乐观并发检查，以及按 `session_id` 细粒度加锁。
- `SessionEventBus`：支撑独立长连接 SSE `GET /api/sessions/{id}/events` 推送 `async_post_done` / `eviction_done`。
- `TraceLogger`：持久化含 `state_snapshot` 与 `rendered_messages` 的完整 `TurnTrace`。
