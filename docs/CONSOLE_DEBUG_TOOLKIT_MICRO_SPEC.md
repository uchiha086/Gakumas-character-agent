# Console Debug Toolkit — Micro-Spec (L3 additive contract note)

## Goal
Provide a full console debugging & operations toolkit on the `QQbot` branch (20 features: selective memory/session reset, read/write memory switches, pin/disable locks, presets, advanced memory injection, cross-session memory copy, force/block knowledge injection, flag & canon browser, batch RAG dry-run, message/cache inspector, sandbox chat + temperature compare + multi-speaker script simulator, post-turn audit, state gate trial, anchor/flag editor, fault injection, queue inspector/cancel, 3-tier reload/restart, group param live overrides, audit log + DB snapshot).

## Non-Goals
- Default production turn behavior (QQ messages without overrides) is unchanged.
- Sandbox chat / dry-run / scripts NEVER write to the production SQLite DB and NEVER send real QQ messages (sandbox uses an isolated in-memory `SQLiteSessionStore` and no QQ sender; `simulate` keeps existing `simulated=True` Noop sender behavior).
- No changes to 4-layer dependency DAG, `user_version` DDL, `propose_state_delta` tool exposure, or bounded loop caps (`deep_tool_hard_cap <= 2`).
- No automatic cross-speaker memory merging: memory copy/migrate requires explicit target speaker/scope parameters.

## Layer Interface Delta
- `shared.models`: add `TurnDebugOverrides` (all optional defaults = normal behavior); `TurnTrace` adds optional `speaker_policy` and `dry_run`; `RagRetrievalMetrics` adds `canon_top_candidates` and `retrieval_status` with defaults.
- `run_turn_stream` / `_run_turn_inner` / `_generate`: add optional `overrides: TurnDebugOverrides | None = None` parameter.
- `ContextOrchestrator.assemble`: add optional `max_total_tokens_override: int | None = None`.
- `CanonStoryRetriever.retrieve_with_pool`: add optional `pool_diag: list[dict[str, Any]] | None = None` output collector (does not change return tuple).
- `PerSessionAsyncQueue`: add optional in-process `add_event_listener` hook called synchronously on `publish_event` (default no listeners).
- `SQLiteSessionStore` (adapter): add selective clear, trace-by-id lookup, online backup, and milestone pin toggle helpers (no DDL change).

## Invariants
- Prefix cache order unchanged: Msg 0 static system -> frozen summary -> frozen history -> ephemeral tail; dry-run stops BEFORE generation, `commit_turn`, and post-turn enqueue.
- Group rollback stays limited to the last 1 turn; selective clear drains async jobs and runs under store session lock.
- Engine never imports `app` or concrete I/O SDKs, and never hardcodes concrete character IDs.
- Threshold SSOT remains `pipeline.config.yaml`; runtime group overrides go through Pydantic `GroupChatConfig` validation and are reapplied after config reload.
