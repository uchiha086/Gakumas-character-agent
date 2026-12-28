"""OS-backed exclusive QQ writer leases, independent of the console socket."""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path


class WriterConflict(RuntimeError):
    """Cannot prove exclusive ownership. Do not initialize databases or clients."""


def _lock(fd: int) -> None:
    # Ownership belongs to the open file descriptor. Leave the inode in place:
    # unlinking a locked file would allow a second process to create a new lock.
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def writer_lease(root: Path, appid: str, database: str) -> Iterator[None]:
    """Claim the account and canonical DB independently, releasing both on exit."""
    keys = {"数据库": os.path.normcase(str(Path(database).resolve()))}
    if appid.strip():
        keys["账号"] = appid.strip()
    with ExitStack() as stack:
        for kind, value in keys.items():
            digest = hashlib.sha256(f"{kind}\0{value}".encode()).hexdigest()
            try:
                root.mkdir(mode=0o700, parents=True, exist_ok=True)
                handle = stack.enter_context((root / (digest + ".lock")).open("a+b"))
                handle.seek(0)
                _lock(handle.fileno())
            except OSError as exc:
                raise WriterConflict(
                    f"无法独占 QQ {kind}，请检查其他控制台端口、无控制台实例与锁目录权限。"
                    "核对 QQ_BOT_APPID 和 storage.sqlite_path 后再启动。"
                ) from exc
        yield
