"""Entrypoint for QQ Bot official WebSocket adapter + Live Debug Console (P2-P4.5 full stack).

Usage:
  python -m backend.qq_bot --mock --console-port 8088 --open-browser
  python -m backend.qq_bot --console-port 8088 --open-browser
"""

from __future__ import annotations

import argparse
import asyncio
import errno
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import webbrowser
from contextlib import suppress
from pathlib import Path
from typing import Any

import uvicorn

from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.embedding_provider import FastEmbedProvider
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.llm_router_client import MultiProviderLLMClient
from backend.adapters.qq_bot.botpy_client import run_botpy_client
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig, load_qq_bot_config
from backend.adapters.qq_bot.console import create_qq_console_app
from backend.adapters.qq_bot.console_lease import ConsoleLease
from backend.adapters.qq_bot.console_reliability import restore_reliability
from backend.adapters.qq_bot.llm_provider_service import (
    apply_stored_models,
    build_runtime_endpoints,
    load_llm_provider_file,
)
from backend.adapters.qq_bot.writer_lease import WriterConflict, writer_lease
from backend.adapters.runtime_bootstrap import (
    MockLLMClient,
    normalize_no_proxy_env,
)
from backend.adapters.runtime_bootstrap import (
    load_all_jieba_terms as _load_all_jieba_terms,
)
from backend.adapters.search_factory import build_external_research, build_web_search
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.adapters.style_store import InMemoryStyleStore
from backend.adapters.voice_model_store import InMemoryVoiceModelStore
from backend.engine.orchestrator import TurnOrchestrator

REPO_ROOT = Path(__file__).resolve().parent.parent
_LEASE_DIR = REPO_ROOT / "data" / ".qq-console"
_WRITER_DIR = Path.home() / ".qqbot" / "writers"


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
    voice_store: InMemoryVoiceModelStore | None = None,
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
        voice_store=voice_store,
        web_search=build_web_search(
            assets.get_config().pipeline.web_search,
            opencode_only=assets.get_config().pipeline.llm_provider.opencode_only,
        ),
        external_research=None if assets.get_config().pipeline.llm_provider.opencode_only else external_research,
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


def _bind_console_listener(host: str, port: int) -> socket.socket:
    return socket.create_server(
        (host, port), family=socket.AF_INET6 if ":" in host else socket.AF_INET
    )


async def _verified_console_owner(
    host: str, port: int, local_host: str, pids: set[int], *, expected_mode: str | None = None,
) -> ConsoleLease | None:
    """Check the project lease and recheck listener ownership after the HTTP probe."""
    if len(pids) != 1:
        return None
    pid = next(iter(pids))
    if pid <= 0 or pid == os.getpid():
        return None
    owner = ConsoleLease.read(_LEASE_DIR, host, port, pid)
    if owner is None or owner.stop_file.exists():
        return None
    mode = await asyncio.to_thread(_existing_console_mode, local_host, port)
    if not mode or (expected_mode is not None and mode != expected_mode):
        return None
    if await asyncio.to_thread(_port_listener_pids, port) != pids or not owner.is_current():
        return None
    return owner if not owner.stop_file.exists() else None


async def _request_console_handoff(
    host: str, port: int, local_host: str, pids: set[int], *, expected_mode: str | None = None,
) -> bool:
    """Never send an OS signal. Only an opted-in local instance can shut itself down."""
    owner = await _verified_console_owner(host, port, local_host, pids, expected_mode=expected_mode)
    if owner is None:
        return False
    try:
        owner.stop_file.touch(exist_ok=False)
    except OSError:
        return False
    try:
        print("[QQConsole] 已通知本项目的旧实例退出，正在等待消息处理和数据保存完成。")
        # Allow the HTTP server to drain, then the bridge and post-turn jobs (15s each).
        async with asyncio.timeout(40.0):
            while owner.marker.exists():
                await asyncio.sleep(0.25)
    except TimeoutError:
        print("[QQConsole] 等待旧实例退出超时。请关闭旧控制台页面，确认旧实例停止后重试。", file=sys.stderr)
        return False
    finally:
        with suppress(OSError):
            owner.stop_file.unlink(missing_ok=True)
    return True


async def _claim_console_listener(
    host: str, port: int, local_host: str, *, replace: bool = False,
    mode: str = "live",
) -> socket.socket | None:
    """Hand off a verified local instance before starting a new bot. Cross-mode is opt-in."""
    url = _console_url(local_host, port)
    try:
        return _bind_console_listener(host, port)
    except OSError as exc:
        if exc.errno in (errno.EADDRINUSE, 10048):
            pids = await asyncio.to_thread(_port_listener_pids, port)
            if not pids or (
                local_host in {"127.0.0.1", "::1", "localhost"}
                and await _request_console_handoff(
                    host, port, local_host, pids, expected_mode=None if replace else mode,
                )
            ):
                try:
                    return _bind_console_listener(host, port)
                except OSError as retry:
                    exc = retry
        print(
            f"[QQConsole] 无法监听 {url}（{exc}）。请检查端口占用和运行模式。"
            "切换正式与模拟模式可加 --replace-console，另开模拟器可用 --mock --console-port 8089。",
            file=sys.stderr,
        )
        return None


async def _main_async(args: argparse.Namespace) -> int:
    load_dotenv_file(REPO_ROOT)
    normalize_no_proxy_env()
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
    # Keep ownership from warmup until the database is closed.
    listener = await _claim_console_listener(
        host, port, local_host, replace=getattr(args, "replace_console", False),
        mode="mock" if args.mock else "live",
    )
    if listener is None:
        return 1
    with listener:
        return await _run_bot(args, qq_cfg, listener, url)


async def _serve_console(server: uvicorn.Server, listener: socket.socket) -> None:
    # Uvicorn closes its socket before workers finish draining. Keep the launcher's
    # descriptor bound so a third launch cannot slip in during that interval.
    with listener.dup() as serving:
        await server.serve(sockets=[serving])


async def _run_bot(
    args: argparse.Namespace, qq_cfg: QQBotConfig, listener: socket.socket | None, console_url: str,
) -> int:
    assets = FileSystemAssetProvider(REPO_ROOT)
    if args.mock:
        # Local simulations must not overwrite the real session generations or ACL.
        with tempfile.TemporaryDirectory(prefix="qqbot-mock-") as root:
            isolated = qq_cfg.model_copy(update={
                "bindings_file": "", "aliases_file": "", "sticker_dir": str(Path(root) / "shelf"),
                "runtime_settings_file": str(Path(root) / "settings.json"),
            })
            return await _start_locked(args, isolated, listener, console_url, assets)
    db_path = str(REPO_ROOT / assets.get_config().pipeline.storage.sqlite_path)
    try:
        with writer_lease(_WRITER_DIR, qq_cfg.appid, db_path):
            return await _start_locked(args, qq_cfg, listener, console_url, assets)
    except WriterConflict as exc:
        print(str(exc), file=sys.stderr)
        return 1


async def _start_locked(
    args: argparse.Namespace, qq_cfg: QQBotConfig, listener: socket.socket | None, console_url: str,
    assets: FileSystemAssetProvider,
) -> int:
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
        saved_llm_path = (
            Path(qq_cfg.runtime_settings_file).parent / "qq_llm_provider.json"
            if qq_cfg.runtime_settings_file
            else None
        )
        try:
            if saved_llm_path is not None:
                restore_reliability(pipe_cfg.web_search, saved_llm_path.parent)
            saved_llm = load_llm_provider_file(saved_llm_path)
            env_key = default_base_url = ""
            if not saved_llm.opencode_only:
                env_key = os.environ.get(pipe_cfg.llm_provider.api_key_env, "").strip()
                if env_key.startswith("sk-replace"):
                    env_key = ""
                default_base_url = os.environ.get("DEEPSEEK_BASE_URL") or pipe_cfg.llm_provider.base_url
            endpoints, def_pid = build_runtime_endpoints(
                saved_llm, default_base_url=default_base_url, env_key=env_key,
            )
        except ValueError as exc:
            print(f"[QQBot] {exc}", file=sys.stderr)
            await store.close()
            return 2
        if not endpoints:
            print("未配置模型密钥。请保存 OpenCode Go 配置或设置 DEEPSEEK_API_KEY，详见 docs/OPENCODE_ONLY.md。", file=sys.stderr)
            await store.close()
            return 2
        apply_stored_models(
            pipe_cfg,
            saved_llm,
            active_provider_ids=set(endpoints),
            default_provider=def_pid,
        )
        llm = MultiProviderLLMClient(
            endpoints,
            default_provider=def_pid,
            max_retries=pipe_cfg.llm_provider.max_retries,
            trust_env=pipe_cfg.llm_provider.trust_env,
        )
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
        voice_store = InMemoryVoiceModelStore(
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
                await voice_store.ensure_indexed(card.id)
            print("[QQBot] P2-P4.5 Hybrid/Canon/Style RAG ready.")
        except Exception as exc:
            print(f"[QQBot] WARNING: Embedding/RAG warmup failed (continuing degraded): {exc}")
        mode_label = "live"
        research_client = build_external_research(pipe_cfg)
        orchestrator = build_live_orchestrator(
            assets, store, llm, embed, canon_store, style_store,
            external_research=research_client,
            voice_store=voice_store,
        )

    sender = NoopReplySender()
    bridge = QQBotBridge(
        config=qq_cfg,
        assets=assets,
        store=store,
        memory_store=store,
        orchestrator=orchestrator,
        sender=sender,
        sticker_llm=None if args.mock else llm,
        embedding_provider=embed_provider,
        tokenizer=tokenizer,
    )

    tasks: list[asyncio.Task[Any]] = []
    uvicorn_server: uvicorn.Server | None = None
    stream_shutdown: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    server_task: asyncio.Task[None] | None = None
    browser_task: asyncio.Task[None] | None = None
    lease: ConsoleLease | None = None
    try:
        for sid in bridge.bindings.pending_sessions():
            await bridge.sessions.reconcile(sid)
        await bridge.delivery.recover_all(bridge)
        if listener is not None:
            console_app = create_qq_console_app(
                bridge=bridge, telemetry=bridge.telemetry, mode_label=mode_label,
                stream_shutdown=stream_shutdown,
            )
            uv_cfg = uvicorn.Config(
                console_app,
                host=qq_cfg.console_host,
                port=qq_cfg.console_port,
                log_level="warning",
                # Long-lived console event streams must not stall the next launcher.
                timeout_graceful_shutdown=3,
            )
            uvicorn_server = uvicorn.Server(uv_cfg)
            def _trigger_shutdown() -> None:
                if not stream_shutdown.done():
                    stream_shutdown.set_result(None)
                uvicorn_server.should_exit = True
            bridge.ops.set_shutdown_trigger(_trigger_shutdown)
            print(
                f"[QQConsole] Live debug console: {console_url} "
                f"(mode={mode_label}, scope={qq_cfg.group_session_scope}, "
                f"max_queue={qq_cfg.max_queue_depth}, sandbox={qq_cfg.sandbox})"
            )
            server_task = asyncio.create_task(_serve_console(uvicorn_server, listener))
            tasks.append(server_task)
            lease = ConsoleLease.new(_LEASE_DIR, qq_cfg.console_host, qq_cfg.console_port, os.getpid())
            try:
                lease.publish()
            except OSError as exc:
                print(f"[QQConsole] 无法登记本地实例，已停用协作替换（{exc}）。", file=sys.stderr)
                lease = None
            else:
                tasks.append(asyncio.create_task(lease.wait_for_stop()))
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
            if not stream_shutdown.done():
                stream_shutdown.set_result(None)
            uvicorn_server.should_exit = True
        if browser_task is not None:
            tasks.append(browser_task)
        for task in tasks:
            if task is not server_task:
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

        async def _safe_async(label: str, coro: Any) -> None:
            try:
                await coro
            except Exception as exc:
                print(f"[QQBot] shutdown warning ({label}): {exc}", file=sys.stderr)

        if bridge._ops is not None:
            await _safe_async("close_sandbox", bridge._ops.close_sandbox())
        await _safe_async("bridge.shutdown", bridge.shutdown())
        await _safe_async("orchestrator.shutdown", orchestrator.shutdown())
        with suppress(Exception):
            bridge.delivery.close()
        research_client = getattr(orchestrator, "_external_research", None)
        if research_client is not None and hasattr(research_client, "aclose"):
            await _safe_async("research.aclose", research_client.aclose())
        ws_client = getattr(orchestrator, "_web_search", None)
        if ws_client is not None and hasattr(ws_client, "aclose"):
            await _safe_async("web_search.aclose", ws_client.aclose())
        if hasattr(llm, "close"):
            await _safe_async("llm.close", llm.close())
        await _safe_async("store.close", store.close())
        if listener is not None:
            with suppress(Exception):
                listener.close()
        if lease is not None:
            try:
                lease.release()
            except OSError as exc:
                print(f"[QQConsole] 未能移除本地实例登记（{exc}）。", file=sys.stderr)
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
        "--replace-console", action="store_true",
        help="Also replace a verified local console in the other mode (live/mock).",
    )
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
