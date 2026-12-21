"""Entrypoint for QQ Bot official WebSocket adapter + Live Debug Console.

Usage:
  python -m backend.qq_bot --mock --console-port 8088
  python -m backend.qq_bot --console-port 8088
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import uvicorn

from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
from backend.adapters.deepseek_client import DeepSeekLLMClient
from backend.adapters.qq_bot.botpy_client import run_botpy_client
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import load_qq_bot_config
from backend.adapters.qq_bot.console import create_qq_console_app
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.cli import MockLLMClient
from backend.engine.orchestrator import TurnOrchestrator

REPO_ROOT = Path(__file__).resolve().parent.parent


def _configure_utf8() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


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
    db_path = ":memory:" if args.mock else str(REPO_ROOT / pipe_cfg.storage.sqlite_path)
    store = SQLiteSessionStore(db_path, wal_mode=pipe_cfg.storage.wal_mode)
    await store.initialize()

    llm: Any
    if args.mock:
        llm = MockLLMClient()
        mode_label = "mock"
    else:
        api_key = os.environ.get(pipe_cfg.llm_provider.api_key_env, "").strip()
        if not api_key or api_key.startswith("sk-replace"):
            print("DEEPSEEK_API_KEY not set. Use --mock for offline testing.", file=sys.stderr)
            await store.close()
            return 2
        base_url = os.environ.get("DEEPSEEK_BASE_URL") or pipe_cfg.llm_provider.base_url
        llm = DeepSeekLLMClient(api_key=api_key, base_url=base_url)
        mode_label = "live"

    orchestrator = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
    sender = NoopReplySender()
    bridge = QQBotBridge(
        config=qq_cfg,
        assets=assets,
        store=store,
        orchestrator=orchestrator,
        sender=sender,
    )

    tasks: list[asyncio.Task[Any]] = []
    uvicorn_server: uvicorn.Server | None = None
    try:
        if not args.no_console:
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
                f"[QQConsole] Live debug console: http://{qq_cfg.console_host}:{qq_cfg.console_port} "
                f"(mode={mode_label}, scope={qq_cfg.group_session_scope}, max_queue={qq_cfg.max_queue_depth})"
            )
            tasks.append(asyncio.create_task(uvicorn_server.serve()))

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
        await store.close()
    return 0


def main() -> int:
    _configure_utf8()
    parser = argparse.ArgumentParser(description="QQ Bot WebSocket adapter + Live Debug Console.")
    parser.add_argument("--mock", action="store_true", help="Run offline without QQ/DeepSeek keys.")
    parser.add_argument("--no-console", action="store_true", help="Disable live Web debug console.")
    parser.add_argument("--console-port", type=int, default=0, help="Override console port.")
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
