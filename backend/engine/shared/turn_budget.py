"""One monotonic deadline for foreground work. Never cancel commits or background jobs."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from backend.engine.shared.config import TurnBudgetConfig


@dataclass(frozen=True)
class TurnDeadline:
    end: float
    reserve: float

    @classmethod
    def start(cls, cfg: TurnBudgetConfig) -> TurnDeadline:
        return cls(time.monotonic() + cfg.total_seconds, cfg.generation_reserve_seconds)

    def seconds(self, cap: float, *, generating: bool = False) -> float:
        remaining = self.end - time.monotonic() - (0 if generating else self.reserve)
        return max(0.0, min(remaining, cap))

    def require(self, cap: float, *, generating: bool = False) -> float:
        seconds = self.seconds(cap, generating=generating)
        if not seconds:
            raise TimeoutError("turn deadline")
        return seconds


# The QQ worker starts this before vision. HTTP starts a fresh value in the
# engine. No ContextVar token is held across an SSE yield or reset by its reader.
_ingress: ContextVar[TurnDeadline | None] = ContextVar("turn_ingress", default=None)


@contextmanager
def ingress_budget(cfg: TurnBudgetConfig) -> Iterator[TurnDeadline]:
    deadline = TurnDeadline.start(cfg)
    token = _ingress.set(deadline)
    try:
        yield deadline
    finally:
        _ingress.reset(token)


def current_budget(cfg: TurnBudgetConfig) -> TurnDeadline:
    return _ingress.get() or TurnDeadline.start(cfg)


async def timed_chunks[T](stream: AsyncIterator[T], deadline: TurnDeadline | None) -> AsyncIterator[T]:
    """Each read sees the same absolute deadline, including filler and rewrite retries."""
    if deadline is None:
        async for chunk in stream:
            yield chunk
        return
    while True:
        try:
            async with asyncio.timeout(deadline.require(float("inf"), generating=True)):
                chunk = await anext(stream)
        except StopAsyncIteration:
            break
        yield chunk
