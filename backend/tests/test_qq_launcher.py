"""Launcher must settle console ownership before initializing a second bot."""

from __future__ import annotations

import argparse
import asyncio
import os
import socket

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
def test_duplicate_launch_stops_existing_and_restarts(
    monkeypatch: pytest.MonkeyPatch, mode: str | None
) -> None:
    monkeypatch.setattr(qq_bot, "load_dotenv_file", lambda _: None)
    monkeypatch.setattr(qq_bot, "load_qq_bot_config", QQBotConfig)
    monkeypatch.setattr(qq_bot, "_existing_console_mode", lambda host, port: mode)
    killed: list[set[int]] = []
    monkeypatch.setattr(qq_bot, "_port_listener_pids", lambda port: {4242})
    monkeypatch.setattr(qq_bot, "_terminate_pids", killed.append)

    real_create_server = socket.create_server
    attempts = 0

    def fake_create_server(*args: object, **kwargs: object) -> socket.socket:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError(10048, "address already in use")
        return real_create_server(("127.0.0.1", 0))

    monkeypatch.setattr(qq_bot.socket, "create_server", fake_create_server)
    started: list[int] = []

    async def fake_run_bot(
        args: argparse.Namespace,
        qq_cfg: QQBotConfig,
        listener: socket.socket | None,
        url: str,
    ) -> int:
        assert listener is not None and listener.fileno() != -1
        started.append(qq_cfg.console_port)
        return 0

    monkeypatch.setattr(qq_bot, "_run_bot", fake_run_bot)
    assert asyncio.run(qq_bot._main_async(_args(18088))) == 0
    assert killed == [{4242}]
    assert started == [18088]
    assert attempts == 2


def test_port_busy_without_listener_pids_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qq_bot, "load_dotenv_file", lambda _: None)
    monkeypatch.setattr(qq_bot, "load_qq_bot_config", QQBotConfig)
    monkeypatch.setattr(qq_bot, "_existing_console_mode", lambda host, port: None)
    monkeypatch.setattr(qq_bot, "_port_listener_pids", lambda port: set())
    killed: list[set[int]] = []
    monkeypatch.setattr(qq_bot, "_terminate_pids", killed.append)
    monkeypatch.setattr(
        qq_bot.socket,
        "create_server",
        lambda *a, **kw: (_ for _ in ()).throw(OSError(10048, "address already in use")),
    )
    monkeypatch.setattr(
        qq_bot,
        "FileSystemAssetProvider",
        lambda _: pytest.fail("bot must not start when port cannot be claimed"),
    )
    assert asyncio.run(qq_bot._main_async(_args(18088))) == 1
    assert killed == []


def test_terminate_pids_never_kills_self(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    class _Result:
        returncode = 0

    def fake_run(cmd: list[str], **kwargs: object) -> _Result:
        calls.append(cmd)
        return _Result()

    monkeypatch.setattr(qq_bot.subprocess, "run", fake_run)
    qq_bot._terminate_pids({os.getpid(), 12345, -1})
    if os.name == "nt":
        assert calls == [["taskkill", "/F", "/T", "/PID", "12345"]]
    else:
        assert len(calls) == 0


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
async def test_fresh_console_releases_listener_on_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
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

        def observe(config: qq_bot.uvicorn.Config) -> qq_bot.uvicorn.Server:
            server = factory(config)
            servers.append(server)
            return server

        monkeypatch.setattr(qq_bot.uvicorn, "Server", observe)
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
        finally:
            task.cancel()
            await asyncio.wait_for(task, 5)
        assert all(not s.is_serving() for s in servers[0].servers)
        assert listener.fileno() == -1
