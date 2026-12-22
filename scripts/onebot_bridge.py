"""Async OneBot v11 JSON bridge: group events on stdin, send_group_msg actions on stdout.

Engineering contract (G2 Option A, experimental group mode):
  - One asyncio.Queue + worker task per group_id: strict FIFO per group, concurrent across groups.
  - Session busy (HTTP 409 or SSE code=conflict): retry in-group with 1s/2s/4s backoff.
  - Inbound dedup via bounded LRU on message_id (host handles replay across restarts), self filter.
  - Group public context is loaded by the server from SQLite messages; client deque is not authoritative.
  - Outbound bubble throttling (delay between bubbles, per-group per-minute cap) + failure breaker.
  - reply_skipped terminates a turn cleanly without an error log.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

SleepFn = Callable[[float], Awaitable[None]]
EmitFn = Callable[[dict[str, Any]], None]


class AsyncHttpClientLike(Protocol):
    async def post(self, url: str, **kwargs: Any) -> httpx.Response: ...

    def stream(self, method: str, url: str, **kwargs: Any) -> Any: ...


class MessageIdLRU:
    """Bounded in-memory LRU for recent OneBot message_ids."""

    def __init__(self, capacity: int = 5000) -> None:
        self.capacity = max(16, capacity)
        self._items: OrderedDict[str, None] = OrderedDict()

    def add_if_new(self, message_id: Any) -> bool:
        if message_id is None or str(message_id) == "":
            return True
        key = str(message_id)
        if key in self._items:
            self._items.move_to_end(key)
            return False
        self._items[key] = None
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)
        return True


def parse_group(event: dict[str, Any], self_id: int | str | None = None) -> tuple[str, bool]:
    if event.get("post_type") != "message" or event.get("message_type") != "group":
        return "", False
    sid = event.get("self_id") if self_id is None else self_id
    if not event.get("user_id") or (sid is not None and str(event["user_id"]) == str(sid)):
        return "", False
    segments = event.get("message", [])
    if isinstance(segments, str):
        return segments.strip(), False
    text = ""
    mentioned = False
    for part in segments:
        if not isinstance(part, dict):
            continue
        data = part.get("data", {}) or {}
        if part.get("type") == "text":
            text += str(data.get("text", ""))
        elif part.get("type") == "at" and sid is not None and str(data.get("qq")) == str(sid):
            mentioned = True
    return text.strip(), mentioned


@dataclass
class BridgeStats:
    received: int = 0
    deduped: int = 0
    replied: int = 0
    reply_skipped: int = 0
    failed: int = 0
    retries: int = 0
    cap_waits: int = 0


class OneBotBridge:
    def __init__(
        self,
        *,
        character_id: str,
        base_url: str = "http://127.0.0.1:8000",
        bubble_delay_range: tuple[float, float] = (0.8, 1.5),
        max_sends_per_minute: int = 20,
        lru_size: int = 5000,
        max_attempts: int = 4,
        emit: EmitFn | None = None,
        sleep_fn: SleepFn = asyncio.sleep,
        http_client: httpx.AsyncClient | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self._character_id = character_id
        self._base_url = base_url.rstrip("/")
        self._delay_range = bubble_delay_range
        self._max_per_min = max(1, max_sends_per_minute)
        self._max_attempts = max(1, max_attempts)
        self._emit: EmitFn = emit or self._stdout_emit
        self._sleep = sleep_fn
        self._rng = rng or random.Random()
        self._client: httpx.AsyncClient = http_client or httpx.AsyncClient(
            base_url=self._base_url, timeout=httpx.Timeout(60.0), trust_env=False
        )
        self._owns_client = http_client is None
        self._lru = MessageIdLRU(lru_size)
        self._queues: dict[int, asyncio.Queue[dict[str, Any]]] = {}
        self._workers: dict[int, asyncio.Task[None]] = {}
        self._ready_groups: set[int] = set()
        self._send_times: dict[int, deque[float]] = {}
        self._clock = 0.0
        self._consec_errors = 0
        self._closing = False
        self.stats = BridgeStats()

    @staticmethod
    def _stdout_emit(action: dict[str, Any]) -> None:
        print(json.dumps(action, ensure_ascii=False), flush=True)

    async def handle_event(self, event: dict[str, Any]) -> bool:
        """Filter, dedup, and enqueue one inbound event without blocking on HTTP."""
        if self._closing:
            return False
        if event.get("post_type") == "message" and event.get("message_type") == "group":
            self.stats.received += 1
        self_id = event.get("self_id")
        if event.get("user_id") and self_id is not None and str(event["user_id"]) == str(self_id):
            return False
        if not self._lru.add_if_new(event.get("message_id")):
            self.stats.deduped += 1
            return False
        text, _ = parse_group(event, self_id)
        if not text:
            return False
        group_id = int(event["group_id"])
        q = self._queues.get(group_id)
        if q is None:
            q = asyncio.Queue()
            self._queues[group_id] = q
            self._workers[group_id] = asyncio.create_task(
                self._group_worker(group_id), name=f"onebot-group-{group_id}"
            )
        q.put_nowait(event)
        return True

    async def _ensure_session(self, session_id: str) -> None:
        resp = await self._client.post(
            f"{self._base_url}/api/sessions",
            json={"character_id": self._character_id, "session_id": session_id},
        )
        if resp.status_code not in (200, 201, 409):
            resp.raise_for_status()

    async def _group_worker(self, group_id: int) -> None:
        q = self._queues[group_id]
        sid = f"onebot_{self._character_id}_{group_id}"
        while not self._closing:
            event = await q.get()
            try:
                await self._process_group_event(group_id, sid, event)
            except asyncio.CancelledError:
                q.task_done()
                raise
            except Exception as exc:
                self.stats.failed += 1
                self._consec_errors += 1
                print(f"bridge_error: group={group_id} {type(exc).__name__}", file=sys.stderr)
                if self._consec_errors >= 5:
                    await self._sleep(30.0)  # circuit breaker cool-down
                    self._consec_errors = 0
            finally:
                q.task_done()

    async def _process_group_event(self, group_id: int, sid: str, event: dict[str, Any]) -> None:
        text, mentioned = parse_group(event, event.get("self_id"))
        if not text:
            return
        if group_id not in self._ready_groups:
            await self._ensure_session(sid)
            self._ready_groups.add(group_id)

        sender = event.get("sender", {}) or {}
        name = sender.get("card") or sender.get("nickname") or "群友"
        body = {
            "session_id": sid,
            "user_input": text,
            "incremental_bubbles": True,
            "group_context": {
                "mode": "group",
                "speaker_id": str(int(event["user_id"])),
                "speaker_name": str(name),
                "mentioned_bot": mentioned,
                "recent_messages": [],  # server loads last 20 public room messages from DB
            },
        }

        last_err = ""
        for attempt in range(self._max_attempts):
            if self._closing:
                return
            status_code, parts, skipped, conflict = await self._stream_once(body)
            if conflict:
                self.stats.retries += 1
                if attempt < self._max_attempts - 1:
                    backoff = float(2**attempt)  # 1s / 2s / 4s
                    await self._sleep(backoff)
                    continue
                last_err = f"busy after {self._max_attempts} attempts (http={status_code})"
                break
            if skipped:
                self.stats.reply_skipped += 1
                self._consec_errors = 0
                return
            if parts:
                self._consec_errors = 0
                await self._emit_parts_throttled(group_id, parts)
                self.stats.replied += 1
                return
            last_err = f"empty reply http={status_code}"

        if last_err:
            self.stats.failed += 1
            self._consec_errors += 1
            print(f"bridge_failed: group={group_id} {last_err}", file=sys.stderr)

    async def _stream_once(
        self, body: dict[str, Any]
    ) -> tuple[int, list[str], bool, bool]:
        parts: list[str] = []
        skipped = False
        conflict = False
        url = f"{self._base_url}/api/chat/stream"
        async with self._client.stream("POST", url, json=body) as response:
            status_code = int(response.status_code)
            if status_code == 409:
                return status_code, [], False, True
            if status_code >= 400:
                await response.aread()
                return status_code, [], False, False
            kind = ""
            async for field in response.aiter_lines():
                if field.startswith("event:"):
                    kind = field.split(":", 1)[1].strip()
                elif field.startswith("data:"):
                    try:
                        data = json.loads(field.split(":", 1)[1].strip())
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(data, dict):
                        continue
                    if kind == "reply_skipped":
                        skipped = True
                    elif kind == "error" and data.get("code") == "conflict":
                        conflict = True
                    elif kind == "bubble_chunk":
                        idx = int(data.get("index", 0))
                        while len(parts) <= idx:
                            parts.append("")
                        parts[idx] += str(data.get("delta", ""))
                    elif kind == "message_replace":
                        parts = [str(data.get("final_text", ""))]
        clean_parts = [p for p in parts if p and p.strip()]
        return 200, clean_parts, skipped, conflict

    async def _emit_parts_throttled(self, group_id: int, parts: list[str]) -> None:
        now = self._clock
        window = self._send_times.setdefault(group_id, deque())
        while window and now - window[0] >= 60.0:
            window.popleft()
        for i, part in enumerate(parts):
            if len(window) >= self._max_per_min:
                wait_for = max(0.0, 60.0 - (now - window[0]))
                if wait_for > 0:
                    await self._sleep(wait_for)
                now += wait_for
                while window and now - window[0] >= 60.0:
                    window.popleft()
                self.stats.cap_waits += 1
            self._emit({
                "action": "send_group_msg",
                "params": {"group_id": group_id, "message": part, "auto_escape": True},
            })
            window.append(now)
            if i < len(parts) - 1:
                delay = self._rng.uniform(*self._delay_range)
                await self._sleep(delay)
                now += delay
            self._clock = now

    async def drain(self) -> None:
        for q in self._queues.values():
            await q.join()

    async def close(self) -> None:
        self._closing = True
        for task in self._workers.values():
            task.cancel()
        for task in self._workers.values():
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._workers.clear()
        if self._owns_client:
            await self._client.aclose()

    async def run_stdin_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._closing:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                await self.drain()
                return
            try:
                evt = json.loads(line)
                if isinstance(evt, dict):
                    await self.handle_event(evt)
            except (ValueError, KeyError, TypeError) as exc:
                print(f"bridge_parse_error: {type(exc).__name__}", file=sys.stderr)


async def _amain(args: argparse.Namespace) -> None:
    bridge = OneBotBridge(
        character_id=args.character_id,
        base_url=args.base_url,
        bubble_delay_range=(args.bubble_delay_min, args.bubble_delay_max),
        max_sends_per_minute=args.max_per_minute,
        lru_size=args.lru_size,
    )
    try:
        await bridge.run_stdin_loop()
    finally:
        await bridge.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character-id", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--bubble-delay-min", type=float, default=0.8)
    parser.add_argument("--bubble-delay-max", type=float, default=1.5)
    parser.add_argument("--max-per-minute", type=int, default=20)
    parser.add_argument("--lru-size", type=int, default=5000)
    args = parser.parse_args()
    asyncio.run(_amain(args))


if __name__ == "__main__":
    main()
