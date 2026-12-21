# Shared Infrastructure Adapters

用于屏蔽具体编程语言、模型厂商与存储引擎差异的抽象接口层：

- `LLMProvider`：统一封装 `complete()`、`complete_json()`、`stream()`，支持按槽位（`router` / `planner_and_tools` / `dialogue_generator` / `critic_gate`）路由到不同模型。
- `VectorStore`：封装 Episodic Memory 的写入、混合检索（向量 + BM25）与去重更新。
- `StateStore`：封装 `CharacterState` 与短期对话窗口的持久化（可对接 SQLite / PostgreSQL / Redis）。
- `TraceLogger`：封装 `TurnTrace` 的结构化落盘（JSONL / SQLite / OpenTelemetry）。
