"""Read-only web sources. Bodies stay internal and are not trace fields."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from backend.engine.shared.models import SearchHit


@dataclass
class SearchBatch:
    status: str
    hits: list[SearchHit] = field(default_factory=list)
    bodies: dict[str, str] = field(default_factory=dict)
    cached: bool = False


@runtime_checkable
class FusionProvider(Protocol):
    async def lookup(self, channel: str, query: str, *, limit: int) -> SearchBatch: ...
    async def read(self, url: str) -> tuple[str, str]: ...
