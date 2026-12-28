"""No real accounts, databases or bot processes."""

import asyncio
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from backend import qq_bot
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.writer_lease import WriterConflict, writer_lease
from backend.tests.test_qq_launcher import _args


def test_writer_claims_independent_keys_and_releases_partial_claim(tmp_path: Path) -> None:
    db = str(tmp_path / "agent.db")
    other = str(tmp_path / "other.db")
    with writer_lease(tmp_path, "one", db):
        with pytest.raises(WriterConflict, match="数据库"):
            with writer_lease(tmp_path, "two", str(tmp_path / "tmp" / ".." / "agent.db")):
                pytest.fail("same database acquired")
        with pytest.raises(WriterConflict, match="账号"):
            with writer_lease(tmp_path, "one", other):
                pytest.fail("same account acquired")
        with writer_lease(tmp_path, "two", other):
            pass
    with writer_lease(tmp_path, "one", db):
        pass
    assert not Path(db).exists()


def test_os_releases_writer_after_unclean_exit(tmp_path: Path) -> None:
    program = """import os,sys
from pathlib import Path
from backend.adapters.qq_bot.writer_lease import writer_lease
with writer_lease(Path(sys.argv[1]), 'one', sys.argv[2]):
    print('ready', flush=True)
    input()
    os._exit(9)
"""
    db = str(tmp_path / "x.db")
    with subprocess.Popen(
        [sys.executable, "-c", program, str(tmp_path), db],
        text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as child:
        assert child.stdout and child.stdout.readline().strip() == "ready"
        try:
            with pytest.raises(WriterConflict):
                with writer_lease(tmp_path, "one", db):
                    pytest.fail("acquired across processes")
        finally:
            child.communicate("\n", timeout=10)
    assert child.returncode == 9
    with writer_lease(tmp_path, "one", db):
        pass


@pytest.mark.asyncio
async def test_port_changes_and_no_console_cannot_bypass_writer_lease(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def run(*args: Any) -> int:
        assert not started.is_set()
        started.set()
        await release.wait()
        return 0

    monkeypatch.setattr(qq_bot, "_WRITER_DIR", tmp_path)
    monkeypatch.setattr(qq_bot, "_start_locked", run)
    monkeypatch.setattr(qq_bot, "load_dotenv_file", lambda _: None)
    monkeypatch.setattr(qq_bot, "load_qq_bot_config", lambda: QQBotConfig(appid="test"))
    monkeypatch.setattr(qq_bot, "_bind_console_listener", lambda *_: socket.socket())
    initial = _args(19001)
    initial.no_console = True
    task = asyncio.create_task(qq_bot._main_async(initial))
    try:
        await asyncio.wait_for(started.wait(), 10)
        for off in (True, False):
            other = _args(19002)
            other.no_console = off
            assert await qq_bot._main_async(other) == 1
    finally:
        release.set()
        assert await task == 0
