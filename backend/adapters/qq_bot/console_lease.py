"""Cooperative handoff between launchers from the same QQ project directory."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ConsoleLease:
    """Only the owning instance watches this launch-specific, local stop request."""

    marker: Path
    host: str
    instance: uuid.UUID

    @classmethod
    def new(cls, root: Path, host: str, port: int, pid: int) -> ConsoleLease:
        return cls(root / f"console-{port}-{pid}.json", host, uuid.uuid4())

    @classmethod
    def read(cls, root: Path, host: str, port: int, pid: int) -> ConsoleLease | None:
        marker = root / f"console-{port}-{pid}.json"
        try:
            owner = json.loads(marker.read_text(encoding="utf-8"))
            if isinstance(owner, dict) and owner.get("host") == host:
                return cls(marker, host, uuid.UUID(str(owner["instance"])))
        except (KeyError, ValueError, OSError):
            pass
        return None

    @property
    def stop_file(self) -> Path:
        return self.marker.with_suffix(f".{self.instance.hex}.stop")

    def publish(self) -> None:
        self.marker.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.marker.with_suffix(f".{self.instance.hex}.tmp")
        with tmp.open("x", encoding="utf-8") as handle:
            json.dump({"host": self.host, "instance": self.instance.hex}, handle)
        tmp.replace(self.marker)

    def is_current(self) -> bool:
        try:
            data = json.loads(self.marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return bool(data == {"host": self.host, "instance": self.instance.hex})

    async def wait_for_stop(self) -> None:
        while True:
            if self.stop_file.is_file() and self.is_current():
                return
            await asyncio.sleep(0.25)

    def release(self) -> None:
        self.stop_file.unlink(missing_ok=True)
        if self.is_current():
            self.marker.unlink(missing_ok=True)
