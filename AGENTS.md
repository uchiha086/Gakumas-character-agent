# AGENTS.md — Gakumas-character-agent

Character-agnostic open-domain chat (v3.0, Gakuen Idolmaster canon-backed flagship; Chinese-primary output with JP-character/bilingual-entity support). Keep this map <= 100 lines.

## Repo Map
- `docs/` — Architecture blueprint (`ARCHITECTURE.md`), phased plan (`DEVELOPMENT_PLAN.md`), Gakumas corpus playbook (`GAKUMAS_CORPUS_PLAYBOOK.md`), and acceptance/eval reports (`P1_P3_ACCEPTANCE.md`, `P35_ACCEPTANCE.md`, `P4_EVAL_REPORT.md`).
- `.agents/skills/gakumas-corpus-research/` — Reusable workspace skill for Gakuen Idolmaster canon corpus research & ingestion.
- `configs/` — `pipeline.config.yaml` (SSOT thresholds/routing/RAG/cache/sampling) & `gates.rules.yaml` (regex rules only).
- `schemas/` — JSON Schema (Draft 2020-12) contracts for card, state, memory/lorebook, corpus, canon episodes, and turn trace.
- `prompts/` — Character-agnostic templates (`dialogue_generator`, `block_eviction_summarizer`, `tool_planner`, `router`, `post_turn_analyzer`, `critic_gate`).
- `templates/` — Blank character pack templates (`char_template_001`).
- `evals/run_v3.py` — V3 open-domain, paired voice A/B and 80-turn probes. Results: `docs/V3_EVAL_REPORT.md`.
- `corpus/` — Canon research corpora (`corpus/<id>/`: sources, canon facts, stories, third-party profiles, derived pools; strict `train`/`dev`/`blind` isolation).
- `characters/` — Externalized character packs (`characters/<id>/`); never hardcode character logic in engine.
- `shared_canon/` — Shared read-only world canon pack (`world_canon.json`: entity registry, atomic facts, 1-hop relations, global events, `continuity` tags); per-character epistemic view in optional `characters/<id>/knowledge_view.json`. Layer 2 `WorldCanonRetriever` injects only gated pack items into ephemeral `<trusted_canon_context>`.
- `evals/` — 2-layer Eval framework (`schemas/`, `datasets/` incl. isolated `blind/`, `run_eval.py`, `runner_offline.py`, `runner_live.py`, `judge.py`).
- `scripts/` — Mechanical guardrails, flywheel & corpus CLIs (`gate.py`, `check_architecture.py`, `validate_assets.py`, `add_regression.py`, `import_corpus.py`, `distill_canon_episodes.py`, `build_derived_and_evals.py`, `launch_dev.py`).
- `pyproject.toml` — Single root Python config (do NOT add a duplicate `backend/pyproject.toml`).
- `backend/` — Python runtime (`app/`, `engine/`, `adapters/`, `tests/`).
- `frontend/` — React/TypeScript/Vite debug console.
- **Forbidden**: Do NOT recreate root `src/` (retired to prevent ambiguous dual source trees).

## 4-Layer Architecture & Dependency DAG (`backend/engine/`)
Lower layers must never import higher layers:
1. `shared` (rank 0) — Protocols, DTOs, config models, error types.
2. `layer1_perception` (rank 1) — `PreGate`, local clock + mood decay, group willingness and routing. No runtime location, activity or schedule. Phatic turns skip vectors, rewrite and external lookup.
3. `layer2_context_rag` (rank 2) — `LorebookRetriever` (flag-gated; knowledge stage gate off by default, per-character `jieba.Tokenizer()`), `EpisodicMemoryRetriever` (FTS5 + BGE + pure-cosine admission + RRF), read-only `CanonStoryRetriever` (canon episode semantic RAG), `voice_anchor_selector` (local 0ms social-act full dialogue pair anchors from optional `voice_anchors.json`; `voice_anchor_rag` separate from disabled G1 `style_exemplar_rag`), `ContextOrchestrator` (prefix-cache array + Block Eviction).
4. `layer3_agent_loop` (rank 3) — `fast_path` / `deep_inline`, single generation by default. Optional voice rewrite keeps acting guidance exclusive to Stage 2. L3+L4 streaming/gate/rewrite stage lives in `engine/dialogue_pipeline.py` (composition root); post-turn job in `layer4_post_gate/post_turn_job.py`.
5. `layer4_post_gate` (rank 4) — Streaming buffer gate (strip unexpected `<thought>` in `fast_path`; `message_replace` text-only), asymmetric `StateTransitionGate` (with demotion hysteresis), unified async `PostTurnAnalyzer` (`max_tokens: 1000`, 2-3 turns context, `flag_updates`).

Boundary rules (enforced by `scripts/check_architecture.py` via AST once `backend/` exists):
- `backend/engine/**` may only import lower/same layer ranks and `shared`.
- `backend/engine/**` must NOT import `app` / `backend.app` or concrete I/O SDKs (`openai`, `aiosqlite`, `fastembed`, `fastapi`, `uvicorn`). Use adapter protocols.
- `backend/engine/**` must NOT hardcode concrete character IDs from `characters/<id>/`.

## Non-Negotiable v3.0 Invariants
- Address the user as “你” by default. Preserve mood, affection, relationship stages, flags and gated knowledge. No invented real-time setting. Only pack data in `<trusted_canon_context>`; no webpage, user memory or group input there.
- **Prefix Cache & Isolation**: Frozen Static System (Msg 0, Chinese-primary output lock) -> Frozen `rolling_summary` wrapped in `<untrusted_memory_data type="rolling_summary">` (Block Eviction 48 -> 24 via pipeline.config.yaml, never cut by routine truncation) -> Frozen History (keep `[expr:...]`, strip `<thought>`) -> Ephemeral Final User Tail. Always pass `stream_options={"include_usage": True}`.
- **Hard Gates**: `pipeline.config.yaml` is SSOT for thresholds/buffer settings; `gates.rules.yaml` holds regexes only. Streaming buffer gate must NOT flush on `，` / `,` / `~`; `message_replace` is Phase 1-5 text-only (Phase 6 TTS gates before audio playback). Profile slots: canonical alias -> key regex, `<= 80` chars, anti-injection. Low-info turns skip async LLM. State gate: Gakumas 亲爱度 Lv `0~37` (`affection_min/max`), asymmetric `[-3, +1]` + hourly `+3` cap (negative exempt, demotion hysteresis `1.0`). Non-owner policy: `lock_relationship=False`, capped at `close` / Lv `20` (`max_affection`/`max_stage` enforced even when `lock_relationship=False`), friendship milestones allowed, romance/Owner title forbidden.
- **Grounded Stance & Filler Retry**: Supplement cards are pack-only (`relationships.json`) and group_role-gated. Protected min lore/supplement floors yield to group history (safety pass drops floors before `exceeds_budget`). Filler retry keeps live token streaming (never `hold_until_finish`), max `post_gate.filler_retry.max_retries`, and emits final `message_replace` so bubbles/QQ/UI replace earlier draft text.
- **Schema & Pack Tiers**: SQLite `user_version=2` (online backup into `backups/` before DDL; CAS on `state_source_turn`; exact `for_turn == next_turn_idx` anchors). Minimal packs are 3 core files (card/initial_state/lorebook, optional `relationships.json`/`knowledge_view.json`); full packs 7+ files (optional `voice_anchors.json`, `split_policy="train_only"`). Group mode is `experimental` (no block eviction/rolling summary; `group_chat.native_history_enabled` renders DB public messages as native `user`/`assistant` history with strict role alternation, otherwise bullet log in tail; per-speaker familiarity & group register in `<author_note>` inside ephemeral tail; rollback limited to last 1 turn).
- **Bounded Loop**: Optional `deep_tool` allows only read-only tools (`search_memory`, `lookup_lore`), `deep_tool_hard_cap <= 2`, and must NEVER expose `propose_state_delta` or `get_world_context`.
- **External Web Research**: `deepseek_web_search` runs only as an isolated adapter pre-research call (never mixed with `deep_tool` function tools); briefs go only into ephemeral-tail untrusted `observations` (never `<trusted_canon_context>` or profile slots), outbound text strips `<@id>`/`<faceType>` and never includes episodic memory.
- **Embeddings & Tokenization**: BGE Query requires official Chinese retrieval prefix; Document prefix must be empty `""`. Run sync ONNX inference via `asyncio.to_thread()`. Use per-character `jieba.Tokenizer()` instances.
- **Concurrency & Safety**: FIFO per session. Sync owns turn count, timestamp, expression, clock, mood decay and anchor clear. Analyzer owns mood, affection, relationship stage, flags, gate metadata, anchor write and speaker-scoped memory. Eviction owns summary/window. Embed before atomic batch; never hold DB locks across model/network calls. Single uvicorn worker. Undo, FTS, dedup, retrieval and forgetting must preserve speaker boundaries.

## Lightweight Dev Workflow (L1 / L2 / L3)
- **L1 (micro fix / single rule / bug)**: Add 1 regression case or unit test -> edit -> run gate. Zero doc overhead.
- **L2 (RAG tweak / new adapter or tool / small refactor)**: Ask 3-5 edge questions -> confirm 10-15 line inline plan (with Non-Goals) -> implement -> run gate.
- **L3 (4-layer contract / state flow / bounded loop change)**: Fill the 4-item Micro-Spec in `.github/pull_request_template.md` (Goal, Non-Goals, Layer Interface Delta, Invariants).

## Compound Flywheel ("踩坑即入库")
Whenever chat testing reveals OOC, language drift, RAG miss, loop drift, or gate false-positive/miss:
- Append a regression case immediately via `scripts/add_regression.py` (1 minute).
- If an AI coding mistake violated a boundary, tighten `scripts/check_architecture.py` or add one concise line here.

## Runtime & Startup (Python 3.12 Only)
- Single interpreter: **Python 3.12** (`.python-version` = 3.12.4; on this machine `E:\Anaconda\python.exe`). `gate.py` re-execs via `py -3.12` when launched with another `python`.
- Server startup (factory mode, import has zero side effects): `python -m uvicorn backend.app.main:create_app --factory --workers 1`.

## Verification Commands
- Local gate (run before handing back changes): `python scripts/gate.py` (`--no-rag` only for pure-doc edits)
- AST boundary self-test: `python scripts/check_architecture.py --self-test`
- Eval scaffold validation: `python evals/run_eval.py --layer all --mode scaffold`
- Voice & group bench scaffold: `python evals/run_voice_bench.py --mode scaffold` (live A/B requires explicit `--yes` cost confirmation)
- Append regression case: `python scripts/add_regression.py --help`
