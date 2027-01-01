"""Regression tests for non-deadlocking shutdown, timeout cancellation, and graceful restart."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.console_ops import ConsoleOps
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer4_post_gate.session_queue import PerSessionAsyncQueue
from backend.engine.orchestrator import TurnOrchestrator
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient


@pytest.mark.asyncio
async def test_session_queue_shutdown_cancels_stalled_worker_without_raising() -> None:
    started = asyncio.Event()
    blocked = asyncio.Event()

    async def stalled_handler() -> None:
        started.set()
        await blocked.wait()

    queue = PerSessionAsyncQueue()
    queue.enqueue("s1", stalled_handler)
    await asyncio.wait_for(started.wait(), timeout=2.0)

    await queue.shutdown(timeout_seconds=0.1)
    assert not queue._queues
    assert not queue._workers


@pytest.mark.asyncio
async def test_bridge_shutdown_handles_full_bounded_queue_and_stalled_worker() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
        cfg = QQBotConfig(max_queue_depth=1, bindings_file="", aliases_file="")
        bridge = QQBotBridge(
            config=cfg, assets=assets, store=store, orchestrator=orch, sender=NoopReplySender(cfg)
        )
        blocked = asyncio.Event()

        async def _stall() -> None:
            await blocked.wait()

        q: asyncio.Queue[object] = asyncio.Queue(maxsize=1)
        q.put_nowait(None)  # simulate full bounded queue
        bridge._queues["s_full"] = q  # type: ignore[assignment]
        bridge._workers["s_full"] = asyncio.create_task(_stall())

        await asyncio.wait_for(bridge.shutdown(timeout_seconds=0.15), timeout=2.0)
        assert not bridge._queues
        assert not bridge._workers
        assert not bridge._incoming_tasks
        await orch.shutdown()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_console_ops_delayed_exit_uses_trigger_or_full_drain() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
        cfg = QQBotConfig(bindings_file="", aliases_file="")
        bridge = QQBotBridge(
            config=cfg, assets=assets, store=store, orchestrator=orch, sender=NoopReplySender(cfg)
        )
        ops = ConsoleOps(bridge, exit_delay_seconds=0.0)
        triggered = False

        def _trigger() -> None:
            nonlocal triggered
            triggered = True

        ops.set_shutdown_trigger(_trigger)
        await ops._delayed_exit()
        assert triggered

        # Without shutdown trigger, _delayed_exit drains orchestrator + delivery + store before exit fn.
        called: list[str] = []
        fake_ops = object.__new__(ConsoleOps)
        fake_ops.exit_delay_seconds = 0.0
        fake_ops._shutdown_trigger = None
        fake_ops.close_sandbox = AsyncMock(side_effect=lambda: called.append("close_sandbox"))  # type: ignore[method-assign]
        fake_ops.bridge = SimpleNamespace(
            shutdown=AsyncMock(side_effect=lambda **_kw: called.append("bridge.shutdown")),
            orchestrator=SimpleNamespace(
                shutdown=AsyncMock(side_effect=lambda **_kw: called.append("orchestrator.shutdown"))
            ),
            delivery=SimpleNamespace(close=lambda: called.append("delivery.close")),
            store=SimpleNamespace(close=AsyncMock(side_effect=lambda: called.append("store.close"))),
        )
        fake_ops._exit_fn = lambda code: called.append(f"exit:{code}")
        await fake_ops._delayed_exit()
        assert called == [
            "close_sandbox",
            "bridge.shutdown",
            "orchestrator.shutdown",
            "delivery.close",
            "store.close",
            "exit:0",
        ]
        await bridge.shutdown()
        await orch.shutdown()
    finally:
        await store.close()
