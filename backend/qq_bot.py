"""Entrypoint for QQ Bot official WebSocket adapter + Live Debug Console (P2-P4.5 full stack).

Usage:
  python -m backend.qq_bot --mock --console-port 8088 --open-browser
  python -m backend.qq_bot --console-port 8088 --open-browser
"""

from __future__ import annotations

import argparse
import asyncio
import http.client
import json
import os
import signal
import socket
import subprocess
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
from backend.adapters.qq_bot.config import QQBotConfig, load_qq_bot_config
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


def _existing_console_mode(host: str, port: int) -> str | None:
    # Only inspect the configured endpoint. Do not follow redirects or use HTTP proxies.
    conn = http.client.HTTPConnection(host, port, timeout=1.5)
    try:
        conn.request("GET", "/api/qq/snapshot?limit=1")
        response = conn.getresponse()
        if response.status != 200:
            return None
        data = json.loads(response.read(1024 * 1024))
        if not isinstance(data, dict):
            return None
        stats, extra, mode = data.get("stats"), data.get("extra"), data.get("mode")
        if (mode in ("live", "mock") and isinstance(stats, dict) and "total_calls" in stats
                and isinstance(extra, dict) and "group_session_scope" in extra and "reply_enabled" in extra):
            return str(mode)
    except (OSError, http.client.HTTPException, ValueError):
        pass
    finally:
        conn.close()
    return None


def _console_url(host: str, port: int) -> str:
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def _port_listener_pids(port: int) -> set[int]:
    """PIDs of processes currently listening on TCP ``port`` (excluding this process)."""
    pids: set[int] = set()
    try:
        if os.name == "nt":
            out = subprocess.run(
                ["netstat", "-ano", "-p", "TCP"],
                capture_output=True,
                timeout=10,
                check=False,
            ).stdout.decode("utf-8", errors="ignore")
            for line in out.splitlines():
                parts = line.split()
                if (
                    len(parts) >= 5
                    and parts[0].upper() == "TCP"
                    and parts[3].upper() == "LISTENING"
                    and parts[1].rsplit(":", 1)[-1] == str(port)
                ):
                    try:
                        pids.add(int(parts[4]))
                    except ValueError:
                        pass
        else:
            out = subprocess.run(
                ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
                capture_output=True,
                timeout=10,
                check=False,
            ).stdout.decode("utf-8", errors="ignore")
            for token in out.split():
                try:
                    pids.add(int(token))
                except ValueError:
                    pass
    except (OSError, subprocess.SubprocessError):
        pass
    pids.discard(os.getpid())
    return pids


def _terminate_pids(pids: set[int]) -> None:
    """Terminate given process trees so they release the console port."""
    for pid in sorted(pids):
        if pid <= 0 or pid == os.getpid():
            continue
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
            else:
                os.kill(pid, signal.SIGTERM)
        except (OSError, subprocess.SubprocessError):
            pass


def _bind_console_listener(host: str, port: int) -> socket.socket:
    return socket.create_server(
        (host, port), family=socket.AF_INET6 if ":" in host else socket.AF_INET
    )


async def _claim_console_listener(
    host: str, port: int, local_host: str
) -> socket.socket | None:
    """Bind the console port; if occupied, stop existing listener process(es) and rebind."""
    url = _console_url(local_host, port)
    try:
        return _bind_console_listener(host, port)
    except OSError as exc:
        mode = await asyncio.to_thread(_existing_console_mode, local_host, port)
        pids = await asyncio.to_thread(_port_listener_pids, port)
        owner_label = f"QQ 机器人旧实例（{mode} 模式）" if mode else "其他进程"
        if not pids:
            print(
                f"[QQConsole] 无法监听 {url}（{exc}）。检测到被占用但未能找到可关闭的监听 PID，"
                "请检查占用程序或更换 --console-port。",
                file=sys.stderr,
            )
            return None
        print(
            f"[QQConsole] {url} 被{owner_label}占用（PID={sorted(pids)}），"
            "正在关闭旧进程并重启机器人..."
        )
        await asyncio.to_thread(_terminate_pids, pids)

    loop = asyncio.get_running_loop()
    deadline = loop.time() + 20.0
    while True:
        await asyncio.sleep(0.3)
        try:
            listener = _bind_console_listener(host, port)
            print(f"[QQConsole] 旧进程已关闭，{url} 端口已释放。")
            return listener
        except OSError:
            if loop.time() >= deadline:
                remaining = await asyncio.to_thread(_port_listener_pids, port)
                print(
                    f"[QQConsole] 等待 20s 后仍无法监听 {url}（剩余占用 PID={sorted(remaining)}）。"
                    "请手动结束该进程后再启动。",
                    file=sys.stderr,
                )
                return None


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

    if args.no_console:
        return await _run_bot(args, qq_cfg, None, "")

    host, port = qq_cfg.console_host, qq_cfg.console_port
    local_host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    url = _console_url(local_host, port)
    # Keep ownership through warmup and pass this exact socket to Uvicorn.
    listener = await _claim_console_listener(host, port, local_host)
    if listener is None:
        return 1
    with listener:
        return await _run_bot(args, qq_cfg, listener, url)


async def _run_bot(
    args: argparse.Namespace, qq_cfg: QQBotConfig, listener: socket.socket | None, console_url: str,
) -> int:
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
    server_task: asyncio.Task[None] | None = None
    browser_task: asyncio.Task[None] | None = None
    try:
        if listener is not None:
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
            server_task = asyncio.create_task(uvicorn_server.serve(sockets=[listener]))
            tasks.append(server_task)
            if args.open_browser:
                browser_task = asyncio.create_task(_open_browser_when_ready(console_url))

        if not args.mock:
            tasks.append(asyncio.create_task(run_botpy_client(qq_cfg, bridge)))
        else:
            print("[QQBot] Running in --mock mode (use the console simulator to send test messages).")

        if tasks:
            # Let Uvicorn close its listener and lifespan before releasing the socket.
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        if uvicorn_server is not None:
            uvicorn_server.should_exit = True
        if browser_task is not None:
            tasks.append(browser_task)
        for task in tasks:
            if task is not server_task:
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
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
