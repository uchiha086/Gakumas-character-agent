"""Per-session serial FIFO async queue for post-turn tasks & Block Eviction (v2.1).

Guarantees:
  - Single consumer per session -> zero out-of-order overwrites.
  - LLM calls never hold DB locks.
  - Ring buffer with monotonic event_id powers Channel B Last-Event-ID replay.
  - Graceful shutdown drains in-flight jobs before closing SQLite.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from backend.engine.shared.models import SessionAsyncEvent

AsyncJobFn = Callable[[], Awaitable[None]]
FailureHook = Callable[[str, int, str], Awaitable[None]]


@dataclass
class _QueuedJob:
    session_id: str
    fn: AsyncJobFn
    turn_index: int


class PerSessionAsyncQueue:
    def __init__(self, *, max_events_per_session: int = 100, idle_seconds: float = 600) -> None:
        self._on_failure: FailureHook | None = None
        self._idle_seconds = idle_seconds
        self._pending = 0
        self._queues: dict[str, asyncio.Queue[_QueuedJob | None]] = {}
        self._workers: dict[str, asyncio.Task[None]] = {}
        # Epoch-millisecond scaled counter stays strictly monotonic across server restarts
        self._event_counter = int(time.time() * 1000) * 1000
        self._history: dict[str, deque[SessionAsyncEvent]] = {}
        self._subscribers: dict[str, list[asyncio.Queue[SessionAsyncEvent]]] = {}
        self._max_events = max_events_per_session
        self._closing = False
        self._event_listeners: list[Callable[[SessionAsyncEvent], None]] = []

    def add_event_listener(self, listener: Callable[[SessionAsyncEvent], None]) -> None:
        self._event_listeners.append(listener)

    def set_failure_hook(self, hook: FailureHook | None) -> None:
        self._on_failure = hook

    def enqueue(self, session_id: str, job_fn: AsyncJobFn, *, turn_index: int = 0) -> None:
        if self._closing:
            return
        if session_id not in self._queues:
            self._queues[session_id] = asyncio.Queue()
            self._workers[session_id] = asyncio.create_task(self._worker_loop(session_id))
        self._pending += 1
        self._queues[session_id].put_nowait(_QueuedJob(session_id, job_fn, turn_index))

    @property
    def busy(self) -> bool:
        return self._pending > 0

    async def _worker_loop(self, session_id: str) -> None:
        queue = self._queues[session_id]
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=self._idle_seconds)
            except TimeoutError:
                if not queue.empty():
                    continue
                if self._queues.get(session_id) is queue:
                    self._queues.pop(session_id, None)
                    self._workers.pop(session_id, None)
                    if not self._subscribers.get(session_id):
                        self.discard_history(session_id)
                return
            try:
                if item is None:
                    return
                try:
                    await item.fn()
                except Exception as exc:
                    self.publish_event(session_id, "async_failed", {
                        "turn_index": item.turn_index, "error_type": type(exc).__name__,
                    })
                    if self._on_failure is not None:
                        try:
                            await self._on_failure(session_id, item.turn_index, type(exc).__name__)
                        except Exception:
                            pass
            finally:
                if item is not None:
                    self._pending -= 1
                queue.task_done()

    def publish_event(
        self,
        session_id: str,
        event: Literal["async_post_done", "eviction_done", "async_failed", "session_deleted"],
        data: dict[str, Any],
    ) -> SessionAsyncEvent:
        self._event_counter += 1
        evt = SessionAsyncEvent(
            event_id=self._event_counter,
            session_id=session_id,
            event=event,
            data=data,
        )
        buf = self._history.setdefault(session_id, deque(maxlen=self._max_events))
        buf.append(evt)
        for sub in list(self._subscribers.get(session_id, [])):
            try:
                sub.put_nowait(evt)
            except asyncio.QueueFull:
                pass
        for listener in list(self._event_listeners):
            try:
                listener(evt)
            except Exception:
                pass
        return evt

    def get_events_since(self, session_id: str, last_event_id: int) -> list[SessionAsyncEvent]:
        buf = self._history.get(session_id)
        if not buf:
            return []
        return [e for e in buf if e.event_id > last_event_id]

    def subscribe(self, session_id: str) -> asyncio.Queue[SessionAsyncEvent]:
        sub: asyncio.Queue[SessionAsyncEvent] = asyncio.Queue(maxsize=64)
        self._subscribers.setdefault(session_id, []).append(sub)
        return sub

    def unsubscribe(self, session_id: str, sub: asyncio.Queue[SessionAsyncEvent]) -> None:
        subs = self._subscribers.get(session_id)
        if subs and sub in subs:
            subs.remove(sub)
            if not subs:
                self._subscribers.pop(session_id, None)
                if session_id not in self._workers:
                    self.discard_history(session_id)

    async def drain_all(self, timeout: float) -> None:
        queues = list(self._queues.values())
        if queues:
            await asyncio.wait_for(asyncio.gather(*(q.join() for q in queues)), timeout)

    async def drain_session(self, session_id: str, timeout: float = 15.0) -> None:
        queue = self._queues.get(session_id)
        if queue is None:
            return
        await asyncio.wait_for(queue.join(), timeout=timeout)

    def discard_history(self, session_id: str) -> None:
        self._history.pop(session_id, None)

    async def retire(self, session_id: str) -> None:
        """Caller has reserved the session and drained all writes."""
        for sub in self._subscribers.get(session_id, []):
            while not sub.empty():
                sub.get_nowait()
        self.publish_event(session_id, "session_deleted", {})
        self._subscribers.pop(session_id, None)
        self.discard_history(session_id)
        queue = self._queues.pop(session_id, None)
        if queue is not None:
            queue.put_nowait(None)
            await self._workers.pop(session_id)

    async def shutdown(self, timeout_seconds: float = 15.0) -> None:
        self._closing = True
        for queue in self._queues.values():
            queue.put_nowait(None)
        workers = list(self._workers.values())
        if workers:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*workers, return_exceptions=True),
                    timeout=timeout_seconds,
                )
            except TimeoutError:
                for worker in workers:
                    if not worker.done():
                        worker.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
        self._queues.clear()
        self._workers.clear()
