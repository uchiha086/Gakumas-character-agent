# AGENTS.md — Gakumas-character-agent

Character-agnostic anime character agent framework (v2.2, Gakuen Idolmaster canon-backed flagship; Chinese-primary output with JP-character/bilingual-entity support). This file is a concise map (kept `<= 100` lines and checked mechanically).

## Repo Map
- `docs/` — Architecture blueprint (`ARCHITECTURE.md`), phased plan (`DEVELOPMENT_PLAN.md`), Gakumas corpus playbook (`GAKUMAS_CORPUS_PLAYBOOK.md`), and acceptance/eval reports (`P1_P3_ACCEPTANCE.md`, `P35_ACCEPTANCE.md`, `P4_EVAL_REPORT.md`).
- `.agents/skills/gakumas-corpus-research/` — Reusable workspace skill for Gakuen Idolmaster canon corpus research & ingestion.
- `configs/` — `pipeline.config.yaml` (SSOT thresholds/routing/RAG/cache/sampling) & `gates.rules.yaml` (regex rules only).
- `schemas/` — JSON Schema (Draft 2020-12) contracts for card, state, memory/lorebook, corpus, canon episodes, and turn trace.
- `prompts/` — Character-agnostic templates (`dialogue_generator`, `block_eviction_summarizer`, `tool_planner`, `router`, `post_turn_analyzer`, `critic_gate`).
- `templates/` — Blank v2.1 character pack templates (`char_template_001`).
- `corpus/` — Canon research corpora (`corpus/<id>/`: sources, canon facts, stories, third-party profiles, derived pools; strict `train`/`dev`/`blind` isolation).
- `characters/` — Externalized character packs (`characters/<id>/`); never hardcode character logic in engine.
- `evals/` — 2-layer Eval framework (`schemas/`, `datasets/` incl. isolated `blind/`, `run_eval.py`, `runner_offline.py`, `runner_live.py`, `judge.py`).
- `scripts/` — Mechanical guardrails, flywheel & corpus CLIs (`gate.py`, `check_architecture.py`, `validate_assets.py`, `add_regression.py`, `import_corpus.py`, `distill_canon_episodes.py`, `build_derived_and_evals.py`, `launch_dev.py`).
- `pyproject.toml` — Single root Python config (do NOT add a duplicate `backend/pyproject.toml`).
- `backend/` — Python runtime (`app/`, `engine/`, `adapters/`, `tests/`).
- `frontend/` — React/TypeScript/Vite debug console.
- **Forbidden**: Do NOT recreate root `src/` (retired to prevent ambiguous dual source trees).

## 4-Layer Architecture & Dependency DAG (`backend/engine/`)
Lower layers must never import higher layers:
1. `shared` (rank 0) — Protocols, DTOs, config models, error types.
2. `layer1_perception` (rank 1) — `PreGate` (injection -> `deflect_in_character`), `TimeDeltaHook` (mood decay & cross-day refresh, sync DB commit), `LaneRouter` (rules -> local fastembed reused in Layer 2 -> gray-zone `router.md`).
3. `layer2_context_rag` (rank 2) — `LorebookRetriever` (stage/flag-gated, per-character `jieba.Tokenizer()`), `EpisodicMemoryRetriever` (FTS5 + BGE + pure-cosine admission + RRF), read-only `CanonStoryRetriever` (canon episode semantic RAG), `ContextOrchestrator` (prefix-cache array + Block Eviction).
4. `layer3_agent_loop` (rank 3) — Core 2-lane (`fast_path`, `deep_inline` single streaming `<thought>`) + optional Phase 3 `deep_tool` (read-only Native FC, default disabled).
5. `layer4_post_gate` (rank 4) — Streaming buffer gate (strip unexpected `<thought>` in `fast_path`; `message_replace` text-only), asymmetric `StateTransitionGate` (with demotion hysteresis), unified async `PostTurnAnalyzer` (`max_tokens: 1000`, 2-3 turns context, `flag_updates`).

Boundary rules (enforced by `scripts/check_architecture.py` via AST once `backend/` exists):
- `backend/engine/**` may only import lower/same layer ranks and `shared`.
- `backend/engine/**` must NOT import `app` / `backend.app` or concrete I/O SDKs (`openai`, `aiosqlite`, `fastembed`, `fastapi`, `uvicorn`). Use adapter protocols.
- `backend/engine/**` must NOT hardcode concrete character IDs from `characters/<id>/`.

## Non-Negotiable v2.1 Invariants
- **Prefix Cache & Isolation**: Frozen Static System (Msg 0, Chinese-primary output lock) -> Frozen `rolling_summary` wrapped in `<untrusted_memory_data type="rolling_summary">` (Block Eviction 16 -> 8, never cut by routine truncation) -> Frozen History (keep `[expr:...]`, strip `<thought>`) -> Ephemeral Final User Tail. Always pass `stream_options={"include_usage": True}`.
- **Hard Gates**: `pipeline.config.yaml` is SSOT for thresholds/buffer settings; `gates.rules.yaml` holds regexes only. Streaming buffer gate must NOT flush on `，` / `,` / `~`; `message_replace` is Phase 1-5 text-only (Phase 6 TTS gates before audio playback). Profile slots: key regex, `<= 50` chars, anti-injection. Low-info turns skip async LLM. State gate: asymmetric `[-10, +3]` (cooldown + hourly positive cap; negative exempt; demotion hysteresis buffer).
- **Bounded Loop**: Optional `deep_tool` allows only read-only tools (`search_memory`, `lookup_lore`), `deep_tool_hard_cap <= 2`, and must NEVER expose `propose_state_delta` or `get_world_context`.
- **Embeddings & Tokenization**: BGE Query requires official Chinese retrieval prefix; Document prefix must be empty `""`. Run sync ONNX inference via `asyncio.to_thread()`. Use per-character `jieba.Tokenizer()` instances.
- **Concurrency & Safety**: Per-session serial FIFO async queue runs `PostTurnAnalyzer` & `Block Eviction` (drained on graceful shutdown). Single-writer ownership: sync path (`turn_count`/`last_interaction_at`/`expression`/Time-Delta commit/Consume-Once clear of `next_turn_anchor`); `PostTurnAnalyzer` (`mood`/`affection`/`relationship_stage`/`scene_patch`/`next_turn_anchor` write/`custom_flags`/`affection_gate_meta`); `Block Eviction` (`rolling_summary`/`active_window_start_turn`). `per-session asyncio.Lock` wraps DB writes only (never LLM calls). Run `uvicorn --workers 1` while using in-memory `numpy`.

## Lightweight Dev Workflow (L1 / L2 / L3)
- **L1 (micro fix / single rule / bug)**: Add 1 regression case or unit test -> edit -> run gate. Zero doc overhead.
- **L2 (RAG tweak / new adapter or tool / small refactor)**: Ask 3-5 edge questions -> confirm 10-15 line inline plan (with Non-Goals) -> implement -> run gate.
- **L3 (4-layer contract / state flow / bounded loop change)**: Fill the 4-item Micro-Spec in `.github/pull_request_template.md` (Goal, Non-Goals, Layer Interface Delta, Invariants).

## Compound Flywheel ("踩坑即入库")
Whenever chat testing reveals OOC, language drift, RAG miss, loop drift, or gate false-positive/miss:
- Append a regression case immediately via `scripts/add_regression.py` (1 minute).
- If an AI coding mistake violated a boundary, tighten `scripts/check_architecture.py` or add one concise line here.

## Verification Commands
- Local gate (run before handing back changes): `python scripts/gate.py`
- AST boundary self-test: `python scripts/check_architecture.py --self-test`
- Eval scaffold validation: `python evals/run_eval.py --layer all --mode scaffold`
- Append regression case: `python scripts/add_regression.py --help`
