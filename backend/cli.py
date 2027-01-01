"""Minimal terminal streaming chat CLI for Phase 1A (`python -m backend.cli`)."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
from backend.adapters.deepseek_client import DeepSeekLLMClient
from backend.adapters.llm_router_client import MultiProviderLLMClient
from backend.adapters.runtime_bootstrap import (
    MockLLMClient as MockLLMClient,
)
from backend.adapters.runtime_bootstrap import (
    normalize_no_proxy_env,
    standalone_go_client,
)
from backend.adapters.search_factory import build_web_search
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.adapters.web_search import PublicSearch
from backend.engine.orchestrator import TurnOrchestrator

REPO_ROOT = Path(__file__).resolve().parent.parent


def _configure_utf8() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


async def _run_turn(orchestrator: TurnOrchestrator, session_id: str, text: str) -> None:
    async for evt in orchestrator.run_turn_stream(session_id=session_id, user_input=text):
        if evt.event == "thought_complete":
            print(f"  \033[90m<thought>{evt.data.get('thought', '')}</thought>\033[0m")
        elif evt.event == "expression":
            print(f"  [{evt.data.get('expression', 'neutral')}] ", end="", flush=True)
        elif evt.event == "token":
            print(evt.data.get("delta", ""), end="", flush=True)
        elif evt.event == "message_replace":
            print(f"\n  [REPLACED] {evt.data.get('final_text', '')}")
        elif evt.event == "trace_complete":
            cache = evt.data.get("cache_metrics", {})
            pt = cache.get("prompt_tokens", 0) or 0
            ht = cache.get("prompt_cache_hit_tokens", 0) or 0
            hit_pct = (ht / pt * 100.0) if pt > 0 else 0.0
            lat = evt.data.get("latency_ms", {})
            print(
                f"\n  (path={evt.data.get('execution_path')} | "
                f"ttft={lat.get('visible_ttft_ms', 0)}ms | "
                f"cache={hit_pct:.1f}%)"
            )


async def _main_async(args: argparse.Namespace) -> int:
    load_dotenv_file(REPO_ROOT)
    normalize_no_proxy_env()
    overrides: dict[str, Any] = {}
    if args.evict_watermark:
        overrides["context_budget"] = {
            "short_term_window_high_watermark": args.evict_watermark,
            "evict_batch_turns": max(1, args.evict_watermark // 2),
        }
    assets = FileSystemAssetProvider(REPO_ROOT, pipeline_overrides=overrides)
    cfg = assets.get_config()
    chars = assets.list_characters()
    if not chars:
        print("No character packs found under characters/.", file=sys.stderr)
        return 1
    char_id = args.character or chars[0].id
    try:
        go = None if args.mock else standalone_go_client(REPO_ROOT, cfg.pipeline)
    except ValueError as exc:
        print(f"[CLI] {exc}", file=sys.stderr)
        return 2
    db_target = ":memory:" if args.mock else str(REPO_ROOT / cfg.pipeline.storage.sqlite_path)
    store = SQLiteSessionStore(db_target, wal_mode=cfg.pipeline.storage.wal_mode)
    await store.initialize()

    llm: Any
    if args.mock:
        llm = MockLLMClient()
    elif go is not None:
        llm = go
    else:
        api_key = os.environ.get(cfg.pipeline.llm_provider.api_key_env, "").strip()
        if not api_key or api_key.startswith("sk-replace"):
            print("DEEPSEEK_API_KEY not set. Use --mock for offline testing.", file=sys.stderr)
            await store.close()
            return 2
        base_url = os.environ.get("DEEPSEEK_BASE_URL") or cfg.pipeline.llm_provider.base_url
        llm = DeepSeekLLMClient(api_key=api_key, base_url=base_url,
                                max_retries=cfg.pipeline.llm_provider.max_retries,
                                trust_env=cfg.pipeline.llm_provider.trust_env)

    search: Any = None
    if not args.mock and cfg.pipeline.web_search.enabled:
        only = cfg.pipeline.llm_provider.opencode_only
        if only or cfg.pipeline.web_search._strategy != "auto":
            search = build_web_search(cfg.pipeline.web_search, opencode_only=only)
        else:
            search = PublicSearch()
    orchestrator = TurnOrchestrator(assets=assets, store=store, llm_client=llm, web_search=search)
    session_id = args.session or "cli_default"
    try:
        await store.get_state(session_id)
    except Exception:
        await store.create_session(assets.get_initial_state(char_id, session_id))

    try:
        if args.once:
            await _run_turn(orchestrator, session_id, args.once)
            await orchestrator.async_queue.drain_session(session_id)
            return 0

        print(f"Connected to '{char_id}' (session={session_id}, mock={args.mock}). Commands: /state /rollback K /quit")
        while True:
            try:
                user_text = input("\n你 > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_text:
                continue
            if user_text == "/quit":
                break
            if user_text == "/state":
                st = await store.get_state(session_id)
                print(st.model_dump_json(indent=2))
                continue
            if user_text.startswith("/rollback "):
                k = int(user_text.split(" ", 1)[1])
                st = await orchestrator.rollback_session(session_id, k)
                print(f"Rolled back to turn {st.turn_count}.")
                continue
            await _run_turn(orchestrator, session_id, user_text)
    finally:
        await orchestrator.shutdown()
        await store.close()
        if hasattr(search, "aclose"):
            await search.aclose()
        if isinstance(llm, (DeepSeekLLMClient, MultiProviderLLMClient)):
            await llm.close()
    return 0


def main() -> int:
    _configure_utf8()
    parser = argparse.ArgumentParser(description="Phase 1A streaming terminal CLI.")
    parser.add_argument("--character", default="", help="Character ID under characters/.")
    parser.add_argument("--session", default="cli_default", help="Session ID.")
    parser.add_argument("--mock", action="store_true", help="Use offline mock LLM client.")
    parser.add_argument("--evict-watermark", type=int, default=0, help="Override Block Eviction watermark.")
    parser.add_argument("--once", default="", help="Run a single turn and exit.")
    args = parser.parse_args()
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
