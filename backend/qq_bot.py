"""Entrypoint for QQ Bot official WebSocket adapter + Live Debug Console (P2-P4.5 full stack).

Usage:
  python -m backend.qq_bot --mock --console-port 8088 --open-browser
  python -m backend.qq_bot --console-port 8088 --open-browser
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn

from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.deepseek_client import DeepSeekLLMClient
from backend.adapters.embedding_provider import FastEmbedProvider
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.qq_bot.botpy_client import run_botpy_client
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import load_qq_bot_config
from backend.adapters.qq_bot.console import create_qq_console_app
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.adapters.style_store import InMemoryStyleStore
from backend.adapters.web_search import PublicSearch
from backend.app.main import _load_all_jieba_terms
from backend.cli import MockLLMClient
from backend.engine.orchestrator import TurnOrchestrator

REPO_ROOT = Path(__file__).resolve().parent.parent


def _configure_utf8() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def _probe_http_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1.0) as resp:
            return int(resp.status) == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def build_live_orchestrator(
    assets: FileSystemAssetProvider,
    store: SQLiteSessionStore,
    llm: Any,
    embed: FastEmbedProvider | None,
    canon_store: InMemoryCanonStore | None,
    style_store: InMemoryStyleStore | None,
    external_research: Any | None = None,
) -> TurnOrchestrator:
    """Live QQ orchestrator with the same public web-search wiring as the API app."""
    return TurnOrchestrator(
        assets=assets,
        store=store,
        llm_client=llm,
        memory_store=store,
        embedding_provider=embed,
        canon_store=canon_store,
        style_store=style_store,
        web_search=PublicSearch(),
        external_research=external_research,
    )


async def _open_browser_when_ready(url: str, *, timeout_seconds: float = 15.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    probe_url = f"{url}/api/qq/snapshot"
    while loop.time() < deadline:
        ok = await asyncio.to_thread(_probe_http_ok, probe_url)
        if ok:
            print(f"[QQConsole] Opening browser: {url}")
            webbrowser.open(url)
            return
        await asyncio.sleep(0.3)


async def _main_async(args: argparse.Namespace) -> int:
    load_dotenv_file(REPO_ROOT)
    qq_cfg = load_qq_bot_config()
    if args.default_character:
        qq_cfg.default_character_id = args.default_character
    if args.group_scope:
        qq_cfg.group_session_scope = args.group_scope
    if args.max_queue:
        qq_cfg.max_queue_depth = args.max_queue
    if args.console_port:
        qq_cfg.console_port = args.console_port

    assets = FileSystemAssetProvider(REPO_ROOT)
    pipe_cfg = assets.get_config().pipeline
    tokenizer = PerCharacterJiebaTokenizer()
    _load_all_jieba_terms(assets, tokenizer)

    db_path = ":memory:" if args.mock else str(REPO_ROOT / pipe_cfg.storage.sqlite_path)
    store = SQLiteSessionStore(
        db_path, wal_mode=pipe_cfg.storage.wal_mode, tokenizer=tokenizer
    )
    await store.initialize()

    llm: Any
    embed_provider: FastEmbedProvider | None = None
    research_client: Any | None = None
    orchestrator: TurnOrchestrator
    if args.mock:
        llm = MockLLMClient()
        mode_label = "mock"
        orchestrator = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
    else:
        api_key = os.environ.get(pipe_cfg.llm_provider.api_key_env, "").strip()
        if not api_key or api_key.startswith("sk-replace"):
            print("DEEPSEEK_API_KEY not set. Use --mock for offline testing.", file=sys.stderr)
            await store.close()
            return 2
        base_url = os.environ.get("DEEPSEEK_BASE_URL") or pipe_cfg.llm_provider.base_url
        llm = DeepSeekLLMClient(api_key=api_key, base_url=base_url)
        embed = FastEmbedProvider(pipe_cfg.embeddings, base_dir=REPO_ROOT)
        embed_provider = embed
        canon_store = InMemoryCanonStore(
            assets=assets,
            embedding_provider=embed,
            tokenizer=tokenizer,
            cache_dir=REPO_ROOT / pipe_cfg.embeddings.local_cache_dir,
        )
        style_store = InMemoryStyleStore(
            assets=assets,
            embedding_provider=embed,
            tokenizer=tokenizer,
            cache_dir=REPO_ROOT / pipe_cfg.embeddings.local_cache_dir,
        )
        try:
            print("[QQBot] Warming up BGE embeddings, canon & style RAG indices...")
            await embed.warmup()
            for card in assets.list_characters():
                await canon_store.ensure_indexed(card.id)
                await style_store.ensure_indexed(card.id)
            print("[QQBot] P2-P4.5 Hybrid/Canon/Style RAG ready.")
        except Exception as exc:
            print(f"[QQBot] WARNING: Embedding/RAG warmup failed (continuing degraded): {exc}")
        mode_label = "live"
        ws = pipe_cfg.web_search
        if ws.enabled:
            from backend.adapters.deepseek_research import DeepSeekResearchClient

            research_client = DeepSeekResearchClient(
                api_key=api_key,
                base_url=base_url,
                model=ws.research_model,
                timeout_seconds=ws.research_timeout_seconds,
                max_tokens=ws.research_max_tokens,
                brief_max_chars=ws.research_brief_max_chars,
                cache_ttl_seconds=ws.research_cache_ttl_seconds,
            )
        orchestrator = build_live_orchestrator(
            assets, store, llm, embed, canon_store, style_store,
            external_research=research_client,
        )

    sender = NoopReplySender()
    bridge = QQBotBridge(
        config=qq_cfg,
        assets=assets,
        store=store,
        memory_store=store,
        orchestrator=orchestrator,
        sender=sender,
        embedding_provider=embed_provider,
        tokenizer=tokenizer,
    )

    tasks: list[asyncio.Task[Any]] = []
    uvicorn_server: uvicorn.Server | None = None
    try:
        if not args.no_console:
            console_url = f"http://{qq_cfg.console_host}:{qq_cfg.console_port}"
            console_app = create_qq_console_app(
                bridge=bridge, telemetry=bridge.telemetry, mode_label=mode_label
            )
            uv_cfg = uvicorn.Config(
                console_app,
                host=qq_cfg.console_host,
                port=qq_cfg.console_port,
                log_level="warning",
            )
            uvicorn_server = uvicorn.Server(uv_cfg)
            print(
                f"[QQConsole] Live debug console: {console_url} "
                f"(mode={mode_label}, scope={qq_cfg.group_session_scope}, "
                f"max_queue={qq_cfg.max_queue_depth}, sandbox={qq_cfg.sandbox})"
            )
            tasks.append(asyncio.create_task(uvicorn_server.serve()))
            if args.open_browser:
                tasks.append(asyncio.create_task(_open_browser_when_ready(console_url)))

        if not args.mock:
            tasks.append(asyncio.create_task(run_botpy_client(qq_cfg, bridge)))
        else:
            print("[QQBot] Running in --mock mode (use the console simulator to send test messages).")

        if tasks:
            await asyncio.gather(*tasks)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        if uvicorn_server is not None:
            uvicorn_server.should_exit = True
        await bridge.shutdown()
        await orchestrator.shutdown()
        if research_client is not None and hasattr(research_client, "aclose"):
            await research_client.aclose()
        ws_client = getattr(orchestrator, "_web_search", None)
        if ws_client is not None and hasattr(ws_client, "aclose"):
            await ws_client.aclose()
        await store.close()
    return 0


def main() -> int:
    _configure_utf8()
    parser = argparse.ArgumentParser(
        description="QQ Bot WebSocket adapter + Live Debug Console (P2-P4.5 full stack)."
    )
    parser.add_argument("--mock", action="store_true", help="Run offline without QQ/DeepSeek keys.")
    parser.add_argument("--no-console", action="store_true", help="Disable live Web debug console.")
    parser.add_argument("--console-port", type=int, default=0, help="Override console port.")
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Auto-open the live debug console URL once ready.",
    )
    parser.add_argument("--default-character", default="", help="Default character ID.")
    parser.add_argument(
        "--group-scope",
        choices=("per_user", "shared_group"),
        default="",
        help="Group session isolation scope.",
    )
    parser.add_argument("--max-queue", type=int, default=0, help="Per-session max queue depth.")
    args = parser.parse_args()
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
