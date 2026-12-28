"""Launcher must settle console ownership before initializing a second bot."""

from __future__ import annotations

import argparse
import asyncio
import socket
from pathlib import Path

import pytest
from backend import qq_bot
from backend.adapters.qq_bot.config import QQBotConfig


def _args(port: int, *, mock: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        console_port=port,
        no_console=False,
        open_browser=True,
        default_character="",
        group_scope="",
        max_queue=0,
        mock=mock,
    )


@pytest.mark.parametrize("mode", ["live", "mock", None])
def test_duplicate_launch_does_not_terminate_another_listener(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mode: str | None,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(qq_bot, "_LEASE_DIR", tmp_path)
    monkeypatch.setattr(qq_bot, "load_dotenv_file", lambda _: None)
    monkeypatch.setattr(qq_bot, "load_qq_bot_config", QQBotConfig)
    monkeypatch.setattr(qq_bot, "_existing_console_mode", lambda host, port: mode)
    monkeypatch.setattr(qq_bot, "_port_listener_pids", lambda port: {4242})
    monkeypatch.setattr(qq_bot, "_terminate_pids", lambda pids: pytest.fail("forced termination"), raising=False)
    monkeypatch.setattr(qq_bot, "FileSystemAssetProvider", lambda _: pytest.fail("second bot"))
    monkeypatch.setattr(qq_bot, "_bind_console_listener", _occupied)
    assert asyncio.run(qq_bot._main_async(_args(18088))) == 1
    assert "--console-port" in capsys.readouterr().err


def _occupied(host: str, port: int) -> socket.socket:
    raise OSError(10048, "address already in use")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode, open_browser", [("live", True), ("mock", True), ("live", False)])
async def test_matching_console_is_stopped_before_starting_new_bot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str,
    open_browser: bool,
) -> None:
    monkeypatch.setattr(qq_bot, "_LEASE_DIR", tmp_path)
    owner = qq_bot.ConsoleLease.new(tmp_path, "127.0.0.1", 18088, 123)
    owner.publish()
    monkeypatch.setattr(qq_bot, "load_dotenv_file", lambda _: None)
    monkeypatch.setattr(qq_bot, "load_qq_bot_config", QQBotConfig)
    monkeypatch.setattr(qq_bot, "_port_listener_pids", lambda port: {123})
    monkeypatch.setattr(qq_bot, "_existing_console_mode", lambda host, port: mode)
    monkeypatch.setattr(qq_bot.webbrowser, "open", lambda url: pytest.fail("reused old console"))
    monkeypatch.setattr(qq_bot.os, "kill", lambda *a: pytest.fail("forced termination"))
    args = _args(18088, mock=mode == "mock")
    args.open_browser = open_browser
    args.max_queue = 7
    sequence: list[str] = []

    async def stop_previous() -> None:
        await owner.wait_for_stop()
        sequence.append("draining")
        await asyncio.sleep(0)
        owner.release()
        sequence.append("closed")

    with socket.socket() as listener:
        def bind(host: str, port: int) -> socket.socket:
            if owner.is_current():
                return _occupied(host, port)
            sequence.append("bound")
            return listener

        async def run(
            opts: argparse.Namespace, cfg: QQBotConfig, new_listener: socket.socket, url: str,
        ) -> int:
            assert opts.open_browser is open_browser and cfg.max_queue_depth == 7
            assert new_listener is listener and url == "http://127.0.0.1:18088"
            sequence.append("started")
            return 0

        monkeypatch.setattr(qq_bot, "_bind_console_listener", bind)
        monkeypatch.setattr(qq_bot, "_run_bot", run)
        async with asyncio.timeout(3), asyncio.TaskGroup() as group:
            group.create_task(stop_previous())
            assert await qq_bot._main_async(args) == 0
        assert sequence == ["draining", "closed", "bound", "started"]
        assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [
    "mode", "unhealthy", "owner_changed", "lease_changed", "multiple", "stopping",
])
async def test_duplicate_launch_refuses_unsafe_or_incompatible_handoff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str,
) -> None:
    monkeypatch.setattr(qq_bot, "_LEASE_DIR", tmp_path)
    owner = qq_bot.ConsoleLease.new(tmp_path, "127.0.0.1", 18088, 123)
    owner.publish()
    args = _args(18088)
    if case == "stopping":
        owner.stop_file.touch()
    owners = iter([{123, 124} if case == "multiple" else {123}, {124} if case == "owner_changed" else {123}])

    def probe(host: str, port: int) -> str | None:
        if case == "lease_changed":
            qq_bot.ConsoleLease.new(tmp_path, host, port, 123).publish()
        return {"mode": "mock", "unhealthy": None}.get(case, "live")

    monkeypatch.setattr(qq_bot, "load_dotenv_file", lambda _: None)
    monkeypatch.setattr(qq_bot, "load_qq_bot_config", QQBotConfig)
    monkeypatch.setattr(qq_bot, "_bind_console_listener", _occupied)
    monkeypatch.setattr(qq_bot, "_port_listener_pids", lambda port: next(owners))
    monkeypatch.setattr(qq_bot, "_existing_console_mode", probe)
    monkeypatch.setattr(qq_bot, "_run_bot", lambda *args: pytest.fail("second bot"))
    monkeypatch.setattr(qq_bot.os, "kill", lambda *a: pytest.fail("forced termination"))
    monkeypatch.setattr(qq_bot.webbrowser, "open", lambda url: pytest.fail("unexpected browser"))
    assert await qq_bot._main_async(args) == 1
    assert list(tmp_path.glob("*.stop")) == ([owner.stop_file] if case == "stopping" else [])


@pytest.mark.asyncio
async def test_permission_error_does_not_probe_an_unrelated_listener(monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(host: str, port: int) -> socket.socket:
        raise PermissionError(13, "permission denied")

    monkeypatch.setattr(qq_bot, "_bind_console_listener", denied)
    monkeypatch.setattr(qq_bot, "_port_listener_pids", lambda p: pytest.fail("not an address collision"))
    assert await qq_bot._claim_console_listener("127.0.0.1", 18088, "127.0.0.1", replace=True) is None


@pytest.mark.asyncio
async def test_handoff_timeout_retracts_request_without_force(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(qq_bot, "_LEASE_DIR", tmp_path)
    monkeypatch.setattr(qq_bot, "_port_listener_pids", lambda port: {123})
    monkeypatch.setattr(qq_bot, "_existing_console_mode", lambda host, port: "mock")
    old = qq_bot.ConsoleLease.new(tmp_path, "127.0.0.1", 18088, 123)
    old.publish()
    timeout = asyncio.timeout
    monkeypatch.setattr(qq_bot.asyncio, "timeout", lambda duration: timeout(0))
    assert not await qq_bot._request_console_handoff("127.0.0.1", 18088, "127.0.0.1", {123})
    assert old.is_current() and not old.stop_file.exists()


@pytest.mark.asyncio
async def test_port_released_while_checking_can_bind_without_signalling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qq_bot, "_port_listener_pids", lambda port: set())
    monkeypatch.setattr(qq_bot, "_existing_console_mode", lambda host, port: None)
    monkeypatch.setattr(qq_bot, "_terminate_pids", lambda pids: pytest.fail("forced termination"), raising=False)
    with socket.create_server(("127.0.0.1", 0)) as listener:
        attempts = iter([False, True])
        def bind(host: str, port: int) -> socket.socket:
            return listener if next(attempts) else _occupied(host, port)
        monkeypatch.setattr(qq_bot, "_bind_console_listener", bind)
        assert await qq_bot._claim_console_listener("127.0.0.1", 18088, "127.0.0.1") is listener


@pytest.mark.asyncio
@pytest.mark.parametrize("first,next_pids,managed", [
    (set(), set(), False), ({123}, {123}, False), ({123}, {124}, True), ({123, 124}, {123, 124}, True),
])
async def test_explicit_replace_never_signals_ambiguous_or_changed_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, first: set[int], next_pids: set[int], managed: bool,
) -> None:
    monkeypatch.setattr(qq_bot, "_LEASE_DIR", tmp_path)
    monkeypatch.setattr(qq_bot, "_bind_console_listener", _occupied)
    calls = iter((first, next_pids))
    monkeypatch.setattr(qq_bot, "_port_listener_pids", lambda p: next(calls))
    monkeypatch.setattr(qq_bot, "_existing_console_mode", lambda host, port: "mock")
    if managed:
        old = qq_bot.ConsoleLease.new(tmp_path, "127.0.0.1", 18088, 123)
        old.publish()
    assert await qq_bot._claim_console_listener("127.0.0.1", 18088, "127.0.0.1", replace=True) is None
    assert not list(tmp_path.glob("*.stop"))


@pytest.mark.asyncio
async def test_explicit_replace_waits_for_local_shutdown_before_rebinding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(qq_bot, "_LEASE_DIR", tmp_path)
    monkeypatch.setattr(qq_bot, "_port_listener_pids", lambda port: {123})
    monkeypatch.setattr(qq_bot, "_existing_console_mode", lambda host, port: "mock")
    old = qq_bot.ConsoleLease.new(tmp_path, "127.0.0.1", 18088, 123)
    old.publish()
    async def release() -> None:
        await old.wait_for_stop()
        old.release()
    with socket.create_server(("127.0.0.1", 0)) as listener:
        def bind(host: str, port: int) -> socket.socket:
            return _occupied(host, port) if old.is_current() else listener
        monkeypatch.setattr(qq_bot, "_bind_console_listener", bind)
        task = asyncio.create_task(release())
        try:
            async with asyncio.timeout(3):
                assert await qq_bot._claim_console_listener(
                    "127.0.0.1", 18088, "127.0.0.1", replace=True
                ) is listener
                await task
        finally:
            task.cancel()
    assert not list(tmp_path.iterdir())


def test_port_listener_pids_parses_netstat(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = (
        "  TCP    127.0.0.1:8088       0.0.0.0:0        LISTENING       111\n"
        "  TCP    0.0.0.0:8088         0.0.0.0:0        LISTENING       111\n"
        "  TCP    127.0.0.1:8088       10.0.0.1:5555    ESTABLISHED     222\n"
        "  TCP    127.0.0.1:18088      0.0.0.0:0        LISTENING       333\n"
    )

    class _Proc:
        stdout = sample.encode()

    monkeypatch.setattr(qq_bot.os, "name", "nt")
    monkeypatch.setattr(qq_bot.subprocess, "run", lambda *a, **kw: _Proc())
    assert qq_bot._port_listener_pids(8088) == {111}


@pytest.mark.asyncio
async def test_fresh_console_releases_listener_on_shutdown(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(qq_bot, "_LEASE_DIR", tmp_path)
    monkeypatch.chdir(tmp_path)
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        cfg = QQBotConfig(console_port=port)
        args = _args(port, mock=True)
        args.open_browser = False
        monkeypatch.setattr(qq_bot, "load_dotenv_file", lambda _: None)
        monkeypatch.setattr(qq_bot, "load_qq_bot_config", lambda: cfg)
        monkeypatch.setattr(socket, "create_server", lambda *a, **kw: listener)
        servers: list[qq_bot.uvicorn.Server] = []
        factory = qq_bot.uvicorn.Server
        shutdown = qq_bot.QQBotBridge.shutdown

        async def drain(bridge: qq_bot.QQBotBridge) -> None:
            assert listener.fileno() != -1
            assert all(not s.is_serving() for s in servers[0].servers)
            await shutdown(bridge)

        def observe(config: qq_bot.uvicorn.Config) -> qq_bot.uvicorn.Server:
            # The console's event stream must not block cooperative shutdown indefinitely.
            assert config.timeout_graceful_shutdown is not None
            assert 0 < config.timeout_graceful_shutdown < 10
            server = factory(config)
            servers.append(server)
            return server

        monkeypatch.setattr(qq_bot.uvicorn, "Server", observe)
        monkeypatch.setattr(qq_bot.QQBotBridge, "shutdown", drain)
        task = asyncio.create_task(qq_bot._main_async(args))
        try:
            async with asyncio.timeout(20):
                while not servers or not servers[0].started:
                    if task.done():
                        pytest.fail(f"Console quit early: {task.result()}")
                    await asyncio.sleep(0.05)
                assert (
                    await asyncio.to_thread(qq_bot._existing_console_mode, "127.0.0.1", port)
                    == "mock"
                )
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                try:
                    writer.write(
                        b"GET /api/qq/stream HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
                    )
                    await writer.drain()
                    assert b"text/event-stream" in await reader.readuntil(b"\r\n\r\n")
                    lease = qq_bot.ConsoleLease.read(tmp_path, "127.0.0.1", port, qq_bot.os.getpid())
                    assert lease is not None
                    lease.stop_file.touch()
                    # End the HTTP chunked stream normally, before Uvicorn's cancellation timeout.
                    assert await asyncio.wait_for(reader.read(), 2) == b"0\r\n\r\n"
                    assert await task == 0
                finally:
                    writer.close()
                    await writer.wait_closed()
        finally:
            task.cancel()
            await asyncio.wait_for(task, 5)
        assert all(not s.is_serving() for s in servers[0].servers)
        assert listener.fileno() == -1
        assert not list(tmp_path.iterdir())
