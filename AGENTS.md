# AGENTS.md — Gakumas-character-agent

Character-agnostic open-domain chat (v3.0, Gakuen Idolmaster canon-backed flagship; Chinese-primary output with JP/bilingual-entity support). **Keep this file <= 100 lines** (enforced by `scripts/check_architecture.py`).

## 1. Tech Stack & Top-Level Modules
- **Backend**: Python **3.12 only** (`>=3.12,<3.13`, `.python-version` = `3.12.4`), FastAPI + Uvicorn (single worker, dual SSE), Pydantic v2 (`>=2.12`), SQLite (`aiosqlite` + FTS5), `openai==2.36.0`, `httpx==0.28.1`, `fastembed` + `onnxruntime==1.20.1` (Win x64) + `numpy` + `jieba`, `pyyaml`, `jsonschema`; optional QQ bot (`qq-botpy`, `pillow`).
- **Frontend**: React 19 + TypeScript (`^5.7`, `strict`) + Vite 6 + Tailwind CSS v4 (`@tailwindcss/vite`) + `lucide-react` (`npm`, `frontend/package-lock.json`).
- **QA Tooling**: `ruff>=0.6`, `mypy>=1.11`, `pytest>=8.0` + `pytest-asyncio`. Single root `pyproject.toml` (do NOT add `backend/pyproject.toml`).
- `backend/` — FastAPI HTTP/SSE (`app/`), 4-layer core engine (`engine/`), I/O & QQ adapters (`adapters/`, incl. `qq_bot/`), CLI/QQ entrypoints (`cli.py`, `qq_bot.py`), unit tests (`tests/`).
- `frontend/` — React/TS/Vite debug console (`src/`, `tsconfig.json`, `vite.config.ts`).
- `configs/` — `pipeline.config.yaml` (SSOT thresholds/routing/RAG/cache/sampling) & `gates.rules.yaml` (regex rules only).
- `schemas/` — JSON Schema (Draft 2020-12) contracts for cards, state, memory/lorebook, corpus, canon episodes, and turn traces.
- `prompts/` — Character-agnostic templates (`dialogue_generator`, `block_eviction_summarizer`, `tool_planner`, `router`, `post_turn_analyzer`, `critic_gate`, `voice_rewriter`, `group_memory_extractor`).
- `characters/` & `templates/` — Externalized character packs (`characters/<id>/`; minimal 3 core files / full 7+ files) & blank `char_template_001` templates.
- `shared_canon/` & `corpus/` — Read-only shared world canon (`world_canon.json`, per-char `knowledge_view.json`) and canon research corpora (`train`/`dev`/`blind` isolated).
- `evals/` — 2-layer eval, offline RAG/gates, holdout, QQ sticker & voice suites (`schemas/`, `datasets/`, `run_eval.py`, `run_voice_bench.py`, `run_holdout.py`, `run_qq_stickers.py`, `run_v3.py`).
- `scripts/` — Guardrails, dev launcher & corpus CLIs (`gate.py`, `check_architecture.py`, `validate_assets.py`, `check_hygiene.py`, `add_regression.py`, `launch_dev.py`, `import_corpus.py`, `distill_canon_episodes.py`, `build_derived_and_evals.py`).
- `docs/` & `.agents/skills/gakumas-corpus-research/` — Architecture/eval docs and Gakumas corpus ingestion skill.
- **Forbidden**: Do NOT recreate root `src/` (retired dual source tree) or duplicate `pyproject.toml` under `backend/`.

## 2. Verified Commands (Run From Repo Root, Python 3.12 Only)
Use Python 3.12 (`py -3.12` or `AGENT_PYTHON`; on this machine `E:\Anaconda\python.exe`). `gate.py` auto-re-execs via Python 3.12.
- **Install**: `python -m pip install -e ".[backend,dev,qq]"` · `npm --prefix frontend ci`
- **Full Gate (run before handing back)**: `python scripts/gate.py` (`--no-rag` only for pure-doc edits)
- **Build (Frontend)**: `npm --prefix frontend run build` (`tsc --noEmit && vite build`; no frontend ESLint/Prettier configured)
- **Typecheck**: `python -m mypy backend scripts evals` · Frontend TS: `npm --prefix frontend exec -- tsc -p frontend/tsconfig.json --noEmit` (or `npm --prefix frontend run build`)
- **Lint**: `python -m ruff check backend scripts evals`
- **Test**: `python -m pytest` (`pyproject.toml`: `testpaths = ["backend/tests"]`, `addopts = "-q"`; gate uses `python -m pytest -ra -o addopts= -q`) · Frontend: `npm --prefix frontend run test`
- **Guardrails**: `python scripts/check_architecture.py` (and `--self-test`) · `python scripts/validate_assets.py` · `python scripts/check_hygiene.py`
- **Offline Evals**: `python evals/run_eval.py --layer all --mode scaffold` · `python evals/run_eval.py --mode offline --suite all --require-rag` · `python -m evals.run_qq_stickers` · `python evals/run_voice_bench.py --mode scaffold` (live A/B requires `--yes`) · `python -m evals.run_holdout`
- **Dev Startup**: `python scripts/launch_dev.py` (backend + frontend) · `python -m uvicorn backend.app.main:create_app --factory --workers 1` · `npm --prefix frontend run dev` · `python -m backend.qq_bot --open-browser`
- **Regression Flywheel**: `python scripts/add_regression.py --help`

## 3. Code Style & Mechanical Hygiene
- **Python (`pyproject.toml`)**: Ruff `line-length = 100`, `target-version = "py312"`, `src = ["scripts", "evals", "backend"]`, `select = ["E", "F", "I", "W", "B", "UP"]`, `ignore = ["E501"]`. Mypy `python_version = "3.12"`, `warn_return_any = true`, `warn_unused_configs = true`, `ignore_missing_imports = true`.
- **TypeScript (`frontend/tsconfig.json`)**: `strict`, `noUnusedLocals`, `noUnusedParameters`, `noFallthroughCasesInSwitch`, `noEmit`.
- **File Scale & Doc Links (`scripts/check_hygiene.py`)**: New source files under `backend/{engine,adapters,app}/**/*.py` and `frontend/src/**/*.{ts,tsx}` MUST stay `<= 800` lines (legacy files capped by `LEGACY_LINE_CEILINGS`). Relative Markdown links in `README.md`, `AGENTS.md`, `docs/**/*.md` must exist and must NOT target `logs/`, `data/`, `.env`, `botpy.log`, or `QQ_GROUP_REVIEW_*`.

## 4. 4-Layer Architecture & AST Boundaries (`backend/engine/`)
Lower layers must never import higher layers (enforced via AST by `scripts/check_architecture.py`):
1. `shared` (rank 0) — Protocols, DTOs, config models, error types.
2. `layer1_perception` (rank 1) — `PreGate`, clock + mood decay, group willingness/routing. No runtime location/activity/schedule; phatic turns skip vectors, rewrite & external lookup.
3. `layer2_context_rag` (rank 2) — `LorebookRetriever` (flag-gated, per-char `jieba.Tokenizer()`), `EpisodicMemoryRetriever` (FTS5 + BGE + cosine admission + RRF), read-only `CanonStoryRetriever` & `WorldCanonRetriever`, `voice_anchor_selector`, `ContextOrchestrator` (prefix-cache + Block Eviction).
4. `layer3_agent_loop` (rank 3) — `fast_path` / `deep_inline` (single generation default; optional voice rewrite keeps acting guidance exclusive to Stage 2).
5. `layer4_post_gate` (rank 4) — Streaming buffer gate, asymmetric `StateTransitionGate`, async `PostTurnAnalyzer` (`max_tokens: 1000`, `flag_updates`), `post_turn_job.py`, `replay.py` (rank 4). Engine root composition (`orchestrator.py`, `dialogue_pipeline.py` = rank 5) must NOT be imported by rank 0–4 layers.
- **Forbidden in `backend/engine/**`**: importing `app` / `backend.app`, concrete I/O SDKs (`openai`, `aiosqlite`, `fastembed`, `fastapi`, `uvicorn`, `httpx`, `sqlite3` — use adapter protocols), or hardcoding character IDs/names/alias substrings from `characters/<id>/` (also forbidden in `prompts/*.md`).

## 5. Non-Negotiable v3.0 Invariants
- **Persona & Trust Boundary**: Address user as “你” by default; no invented real-time setting; preserve mood, affection, relationship stages, flags, and gated knowledge. Only pack data enters `<trusted_canon_context>` (never webpages, user memory, or group input).
- **Prefix Cache & Isolation**: Frozen Static System (Msg 0, Chinese-primary lock) -> Frozen `rolling_summary` (`<untrusted_memory_data type="rolling_summary">`, Block Eviction `48 -> 24`, never cut by routine truncation) -> Frozen History (keep `[expr:...]`, strip `<thought>`) -> Ephemeral Final User Tail. Always pass `stream_options={"include_usage": True}`.
- **Hard Gates & State**: `pipeline.config.yaml` is SSOT for thresholds/buffer settings; `gates.rules.yaml` holds regexes only. Streaming buffer gate must NOT flush on `，` / `,` / `~`; filler retry keeps live streaming (never `hold_until_finish`, max `post_gate.filler_retry.max_retries`) + final `message_replace` (text-only Phase 1–5). Low-info turns skip async LLM. Profile slots: canonical alias -> key regex, `<= 80` chars, anti-injection. State gate: affection Lv `0~37`, asymmetric `[-3, +1]` + hourly `+3` cap (negative exempt, demotion hysteresis `1.0`); non-owner (`lock_relationship=False`) capped at `close` / Lv `20`, no romance/Owner title.
- **Grounded Stance, Bounded Loop & Web**: Supplement cards (`relationships.json`) are pack-only and `group_role`-gated; min lore/supplement floors yield to group history before `exceeds_budget`. Optional `deep_tool` allows read-only tools only (`search_memory`, `lookup_lore`), `deep_tool_hard_cap <= 2`, NEVER expose `propose_state_delta` or `get_world_context`. `deepseek_web_search` runs isolated pre-research only; briefs go only into ephemeral untrusted `observations`; outbound text strips `<@id>`/`<faceType>` and omits episodic memory.
- **Embeddings, Storage & Concurrency**: BGE Query uses official Chinese prefix; Document prefix `""`; sync ONNX via `asyncio.to_thread()`; per-char `jieba.Tokenizer()`. SQLite `user_version=2` (online backup to `backups/` before DDL; CAS on `state_source_turn`; exact `for_turn == next_turn_idx` anchors). Single uvicorn worker; per-session FIFO; single-writer ownership (sync: turn/time/expr/decay/anchor-clear; analyzer: mood/affection/stage/flags/speaker-memory/anchor-write; eviction: summary/window); never hold DB locks across model/network calls; preserve speaker boundaries everywhere. Group mode is `experimental` (no block eviction/summary; `group_chat.native_history_enabled` or bullet log; 1-turn rollback).

## 6. Dev Workflow (L1 / L2 / L3) & Compound Flywheel
- **L1** (micro fix/rule/bug): Add 1 regression case or unit test -> edit -> run gate. Zero doc overhead.
- **L2** (RAG/adapter/tool/small refactor): Ask 3–5 edge questions -> 10–15 line inline plan (w/ Non-Goals) -> implement -> run gate.
- **L3** (4-layer contract/state/bounded loop): Fill Micro-Spec in `.github/pull_request_template.md` (Goal, Non-Goals, Layer Interface Delta, Invariants).
- **Flywheel ("踩坑即入库")**: On OOC/drift/RAG/gate bugs, add a regression via `scripts/add_regression.py`; on AI boundary violations, tighten `scripts/check_architecture.py` or add 1 concise rule here.
