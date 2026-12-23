"""Async OneBot v11 JSON bridge: group events on stdin, send_group_msg actions on stdout.

Group-chat P1 contract:
  - Per-group coordinator: debounce burst window merges rapid short messages into one turn.
  - Preemption: before any visible bubble text is emitted to the group, a high-priority new
    message (@bot / reply-to-bot / same speaker follow-up) cancels the in-flight SSE stream,
    closing the HTTP connection so the server aborts upstream LLM and discards pre-flush turns.
  - OneBot `at` and `reply` segments parsed structurally; bot's own message IDs learned from
    self-message events so replies quoting bot messages are recognized as `reply_to_is_bot`.
  - Outbound first bubble carries a native OneBot `reply` segment when addressing cross-talk,
    mentions, or quoted replies (or always with `--quote-all`).
  - Strict FIFO per session via server session lock (HTTP 409 backoff preserved), LRU dedup,
    self filter, per-minute send cap, and exact `task_done()` pairing for every `queue.get()`.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass, field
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


@dataclass
class KnownMessage:
    user_id: str
    name: str
    text: str
    is_bot: bool = False


@dataclass
class ParsedGroupMessage:
    text: str = ""
    mentioned: bool = False
    speaker_id: str = ""
    speaker_name: str = ""
    trigger_message_id: str = ""
    reply_to_message_id: str = ""
    reply_to_speaker: str = ""
    reply_to_is_bot: bool = False
    reply_to_excerpt: str = ""


_CQ_RE = None


def _compile_cq_re() -> Any:
    global _CQ_RE
    if _CQ_RE is None:
        import re

        _CQ_RE = re.compile(r"\[CQ:([a-zA-Z_]+)((?:,[^\]]*)?)\]")
    return _CQ_RE


def _iter_segments(message: Any) -> Iterator[tuple[str, dict[str, Any]]]:
    if isinstance(message, list):
        for part in message:
            if isinstance(part, dict):
                data = part.get("data")
                yield str(part.get("type", "")), dict(data) if isinstance(data, dict) else {}
        return
    if isinstance(message, str):
        last = 0
        for m in _compile_cq_re().finditer(message):
            if m.start() > last:
                yield "text", {"text": message[last : m.start()]}
            kind = m.group(1)
            kv: dict[str, str] = {}
            tail = m.group(2) or ""
            for pair in tail.lstrip(",").split(","):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    kv[k.strip()] = v.strip()
            yield kind, kv
            last = m.end()
        if last < len(message):
            yield "text", {"text": message[last:]}


def parse_group_segments(
    event: dict[str, Any],
    self_id: int | str | None = None,
    known: Mapping[str, KnownMessage] | None = None,
    bot_name: str = "",
) -> ParsedGroupMessage:
    if event.get("post_type") != "message" or event.get("message_type") != "group":
        return ParsedGroupMessage()
    sid = event.get("self_id") if self_id is None else self_id
    uid = event.get("user_id")
    if not uid or (sid is not None and str(uid) == str(sid)):
        return ParsedGroupMessage()

    sender = event.get("sender") or {}
    name = str(sender.get("card") or sender.get("nickname") or "群友")
    text_parts: list[str] = []
    mentioned = False
    reply_mid = ""
    for kind, data in _iter_segments(event.get("message", [])):
        if kind == "text":
            text_parts.append(str(data.get("text", "")))
        elif kind == "at":
            qq = str(data.get("qq", ""))
            if sid is not None and qq == str(sid):
                mentioned = True
            elif qq:
                label = data.get("name")
                text_parts.append(f"@{label or qq} ")
        elif kind == "reply":
            mid = data.get("id")
            if mid is not None and str(mid) != "":
                reply_mid = str(mid)

    reply_to_speaker = ""
    reply_to_is_bot = False
    reply_to_excerpt = ""
    if reply_mid and known and reply_mid in known:
        km = known[reply_mid]
        reply_to_speaker = bot_name if (km.is_bot and bot_name) else km.name
        reply_to_is_bot = bool(km.is_bot or (bot_name and km.name == bot_name))
        reply_to_excerpt = km.text[:40]

    return ParsedGroupMessage(
        text="".join(text_parts).strip(),
        mentioned=mentioned,
        speaker_id=str(uid),
        speaker_name=name,
        trigger_message_id=str(event.get("message_id", "")) if event.get("message_id") is not None else "",
        reply_to_message_id=reply_mid,
        reply_to_speaker=reply_to_speaker,
        reply_to_is_bot=reply_to_is_bot,
        reply_to_excerpt=reply_to_excerpt,
    )


def parse_group(event: dict[str, Any], self_id: int | str | None = None) -> tuple[str, bool]:
    parsed = parse_group_segments(event, self_id)
    return parsed.text, parsed.mentioned


@dataclass
class BridgeStats:
    received: int = 0
    deduped: int = 0
    replied: int = 0
    reply_skipped: int = 0
    failed: int = 0
    retries: int = 0
    cap_waits: int = 0
    preempted: int = 0
    merged_batches: int = 0


@dataclass
class _QueuedItem:
    parsed: ParsedGroupMessage
    done: bool = False


@dataclass
class _InflightContext:
    items: list[_QueuedItem]
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    emitted_visible: bool = False


@dataclass
class _StreamResult:
    status_code: int
    parts: list[str]
    skipped: bool = False
    conflict: bool = False
    preempted: bool = False


def build_group_batch_request(
    batch: list[ParsedGroupMessage], *, chat_mode: str = ""
) -> dict[str, Any]:
    """Pure builder: merges one or more parsed group messages into a /api/chat/stream body."""
    if not batch:
        raise ValueError("batch must not be empty")
    last = batch[-1]
    if len(batch) == 1:
        user_input = last.text
    else:
        speaker_ids = {p.speaker_id for p in batch}
        if len(speaker_ids) == 1:
            user_input = "\n".join(p.text for p in batch)
        else:
            user_input = "\n".join(f"{p.speaker_name}：{p.text}" for p in batch)

    reply_speaker = next((p.reply_to_speaker for p in reversed(batch) if p.reply_to_speaker), "")
    reply_mid = next((p.reply_to_message_id for p in reversed(batch) if p.reply_to_message_id), "")
    reply_excerpt = next((p.reply_to_excerpt for p in reversed(batch) if p.reply_to_excerpt), "")
    chat_mode_norm = chat_mode if chat_mode in ("quiet", "normal", "active") else ""

    return {
        "user_input": user_input,
        "incremental_bubbles": True,
        "group_context": {
            "mode": "group",
            "speaker_id": last.speaker_id,
            "speaker_name": last.speaker_name,
            "mentioned_bot": any(p.mentioned for p in batch),
            "reply_to_speaker": reply_speaker,
            "trigger_message_id": last.trigger_message_id,
            "reply_to_message_id": reply_mid,
            "reply_to_is_bot": any(p.reply_to_is_bot for p in batch),
            "reply_to_excerpt": reply_excerpt,
            "chat_mode": chat_mode_norm,
            "recent_messages": [],  # server loads authoritative public room history from DB
        },
    }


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
        debounce_seconds: float = 0.0,
        enable_preempt: bool = True,
        preempt_grace_seconds: float = 2.0,
        max_preemptions: int = 3,
        group_chat_mode: str = "",
        quote_all: bool = False,
        known_capacity: int = 1000,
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
        self._debounce_seconds = max(0.0, float(debounce_seconds))
        self._enable_preempt = bool(enable_preempt)
        self._preempt_grace_seconds = max(0.05, float(preempt_grace_seconds))
        self._max_preemptions = max(0, int(max_preemptions))
        self._group_chat_mode = group_chat_mode if group_chat_mode in ("quiet", "normal", "active") else ""
        self._quote_all = bool(quote_all)
        self._known_capacity = max(50, int(known_capacity))
        self._known: OrderedDict[str, KnownMessage] = OrderedDict()
        self._bot_name = ""
        self._bot_name_loaded = False
        self._queues: dict[int, asyncio.Queue[_QueuedItem]] = {}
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

    def _remember_known(self, message_id: str, entry: KnownMessage) -> None:
        if not message_id:
            return
        self._known[message_id] = entry
        self._known.move_to_end(message_id)
        while len(self._known) > self._known_capacity:
            self._known.popitem(last=False)

    async def handle_event(self, event: dict[str, Any]) -> bool:
        """Filter, dedup, and enqueue one inbound event without blocking on HTTP."""
        if self._closing:
            return False
        if event.get("post_type") != "message" or event.get("message_type") != "group":
            return False
        self.stats.received += 1
        self_id = event.get("self_id")
        if event.get("user_id") and self_id is not None and str(event["user_id"]) == str(self_id):
            # Record bot's own messages so users quoting them later resolve to reply_to_is_bot=True.
            parsed_self = self._parse_self(event)
            mid = str(event.get("message_id", "")) if event.get("message_id") is not None else ""
            if mid and parsed_self:
                self._remember_known(
                    mid,
                    KnownMessage(user_id=str(self_id), name=self._bot_name or "bot", text=parsed_self, is_bot=True),
                )
            return False
        if not self._lru.add_if_new(event.get("message_id")):
            self.stats.deduped += 1
            return False
        parsed = parse_group_segments(event, self_id, self._known, self._bot_name)
        if not parsed.text:
            return False
        self._remember_known(
            parsed.trigger_message_id,
            KnownMessage(user_id=parsed.speaker_id, name=parsed.speaker_name, text=parsed.text, is_bot=False),
        )
        group_id = int(event["group_id"])
        q = self._queues.get(group_id)
        if q is None:
            q = asyncio.Queue()
            self._queues[group_id] = q
            self._workers[group_id] = asyncio.create_task(
                self._group_worker(group_id), name=f"onebot-group-{group_id}"
            )
        q.put_nowait(_QueuedItem(parsed=parsed))
        return True

    def _parse_self(self, event: dict[str, Any]) -> str:
        parts: list[str] = []
        for kind, data in _iter_segments(event.get("message", [])):
            if kind == "text":
                parts.append(str(data.get("text", "")))
        return "".join(parts).strip()

    @staticmethod
    def _release_items(q: asyncio.Queue[_QueuedItem], items: list[_QueuedItem]) -> None:
        for item in items:
            if not item.done:
                item.done = True
                q.task_done()

    async def _ensure_bot_name(self) -> None:
        if self._bot_name_loaded:
            return
        self._bot_name_loaded = True
        try:
            resp = await self._client.get(f"{self._base_url}/api/characters")
            if resp.status_code == 200:
                data = resp.json()
                rows = data if isinstance(data, list) else data.get("characters", []) if isinstance(data, dict) else []
                for row in rows:
                    if isinstance(row, dict) and row.get("id") == self._character_id and row.get("name"):
                        self._bot_name = str(row["name"])
                        break
        except Exception:
            # Bot-name lookup is best-effort; structured IDs and server DB still work without it.
            pass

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
        loop = asyncio.get_running_loop()
        owned: list[_QueuedItem] = []
        pending: list[_QueuedItem] = []
        inflight: asyncio.Task[str] | None = None
        ctx: _InflightContext | None = None
        chain_preemptions = 0

        async def start_batch(items: list[_QueuedItem]) -> None:
            nonlocal inflight, ctx
            batch_copy = list(items)
            ctx = _InflightContext(items=batch_copy)
            inflight = asyncio.create_task(self._execute_batch(group_id, sid, ctx))

        try:
            while not self._closing:
                if inflight is None:
                    if not pending:
                        first = await q.get()
                        owned.append(first)
                        pending.append(first)
                        if self._debounce_seconds > 0:
                            deadline = loop.time() + self._debounce_seconds
                            while not self._closing:
                                remaining = deadline - loop.time()
                                if remaining <= 0:
                                    break
                                try:
                                    nxt = await asyncio.wait_for(q.get(), timeout=remaining)
                                except TimeoutError:
                                    break
                                owned.append(nxt)
                                pending.append(nxt)
                    batch_now = list(pending)
                    pending.clear()
                    if len(batch_now) > 1:
                        self.stats.merged_batches += 1
                    await start_batch(batch_now)
                    continue

                # An inflight turn is running: watch for new group messages and turn completion.
                get_task = asyncio.create_task(q.get())
                done, _ = await asyncio.wait({get_task, inflight}, return_when=asyncio.FIRST_COMPLETED)
                new_item: _QueuedItem | None = None
                if get_task in done:
                    new_item = get_task.result()
                    owned.append(new_item)
                    pending.append(new_item)
                else:
                    get_task.cancel()
                    await asyncio.gather(get_task, return_exceptions=True)

                inflight_done = inflight in done
                preempted_now = False

                if new_item is not None and not inflight_done and ctx is not None:
                    if self._can_preempt(ctx, new_item.parsed, chain_preemptions):
                        ctx.cancel_event.set()
                        try:
                            done_wait, _ = await asyncio.wait({inflight}, timeout=self._preempt_grace_seconds)
                            if not done_wait:
                                inflight.cancel()
                        except Exception:
                            pass
                        inflight_done = True
                        preempted_now = True

                if inflight_done and inflight is not None:
                    status = "done"
                    try:
                        status = inflight.result()
                    except asyncio.CancelledError:
                        status = "preempted"
                    except Exception as exc:
                        print(f"bridge_error: group={group_id} {type(exc).__name__}", file=sys.stderr)
                        status = "done"

                    active_ctx = ctx
                    visible_emitted = bool(active_ctx and active_ctx.emitted_visible)
                    if (status == "preempted" or preempted_now) and not visible_emitted and active_ctx is not None:
                        # Pre-flush preemption: nothing was shown or committed -> safely requeue.
                        chain_preemptions += 1
                        self.stats.preempted += 1
                        requeue = [it for it in active_ctx.items if not it.done]
                        # Put requeued items before any newer pending items, preserving order.
                        pending_ids = {id(it) for it in pending}
                        requeue = [it for it in requeue if id(it) not in pending_ids]
                        pending = requeue + pending
                    else:
                        chain_preemptions = 0
                        if active_ctx is not None:
                            self._release_items(q, active_ctx.items)
                        owned = [it for it in owned if not it.done]
                    inflight = None
                    ctx = None
        finally:
            if inflight is not None and not inflight.done():
                inflight.cancel()
                await asyncio.gather(inflight, return_exceptions=True)
            self._release_items(q, owned)
            owned.clear()
            pending.clear()

    def _can_preempt(
        self, ctx: _InflightContext, new_msg: ParsedGroupMessage, chain_preemptions: int
    ) -> bool:
        if self._debounce_seconds <= 0 or not self._enable_preempt:
            return False
        if ctx.cancel_event.is_set() or ctx.emitted_visible:
            return False
        if chain_preemptions >= self._max_preemptions:
            return False
        if new_msg.mentioned or new_msg.reply_to_is_bot or (
            ctx.items and new_msg.speaker_id == ctx.items[-1].parsed.speaker_id
        ):
            return True
        return False

    async def _execute_batch(self, group_id: int, sid: str, ctx: _InflightContext) -> str:
        batch = [it.parsed for it in ctx.items]
        if not batch:
            return "done"
        try:
            if any(p.reply_to_message_id for p in batch) and not self._bot_name_loaded:
                await self._ensure_bot_name()
            if group_id not in self._ready_groups:
                await self._ensure_session(sid)
                self._ready_groups.add(group_id)
            body = build_group_batch_request(batch, chat_mode=self._group_chat_mode)
            body["session_id"] = sid
        except asyncio.CancelledError:
            return "preempted"
        except Exception as exc:
            self.stats.failed += 1
            print(f"bridge_session_error: group={group_id} {type(exc).__name__}", file=sys.stderr)
            return "done"

        last_err = ""
        for attempt in range(self._max_attempts):
            if self._closing or ctx.cancel_event.is_set():
                return "preempted"
            try:
                res = await self._stream_once(body, ctx)
            except asyncio.CancelledError:
                return "preempted"
            if ctx.cancel_event.is_set() and not res.parts:
                return "preempted"
            if res.conflict:
                self.stats.retries += 1
                if attempt < self._max_attempts - 1:
                    backoff = float(2**attempt)  # 1s / 2s / 4s
                    await self._sleep(backoff)
                    continue
                last_err = f"busy after {self._max_attempts} attempts (http={res.status_code})"
                break
            if res.preempted:
                return "preempted"
            if res.skipped:
                self.stats.reply_skipped += 1
                self._consec_errors = 0
                return "done"
            if res.parts:
                self._consec_errors = 0
                quote_id = self._quote_message_id(batch)
                await self._emit_parts_throttled(group_id, res.parts, quote_message_id=quote_id)
                self.stats.replied += 1
                return "done"
            last_err = f"empty reply http={res.status_code}"

        if last_err:
            self.stats.failed += 1
            self._consec_errors += 1
            print(f"bridge_failed: group={group_id} {last_err}", file=sys.stderr)
        return "done"

    def _quote_message_id(self, batch: list[ParsedGroupMessage]) -> str:
        if self._quote_all:
            return batch[-1].trigger_message_id
        last = batch[-1]
        multi_speaker = len({p.speaker_id for p in batch}) > 1
        if last.mentioned or last.reply_to_is_bot or last.reply_to_speaker or multi_speaker:
            return last.trigger_message_id
        return ""

    async def _stream_once(self, body: dict[str, Any], ctx: _InflightContext | None = None) -> _StreamResult:
        parts: list[str] = []
        skipped = False
        conflict = False
        url = f"{self._base_url}/api/chat/stream"
        async with self._client.stream("POST", url, json=body) as response:
            status_code = int(response.status_code)
            if status_code == 409:
                return _StreamResult(status_code=status_code, parts=[], conflict=True)
            if status_code >= 400:
                await response.aread()
                return _StreamResult(status_code=status_code, parts=[])

            kind = ""
            line_iter = response.aiter_lines().__aiter__()
            cancel_task = asyncio.create_task(ctx.cancel_event.wait()) if ctx is not None else None
            try:
                while True:
                    if cancel_task is None:
                        try:
                            field_line = await line_iter.__anext__()
                        except StopAsyncIteration:
                            break
                    else:
                        next_task = asyncio.ensure_future(line_iter.__anext__())
                        done, _ = await asyncio.wait(
                            {next_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED
                        )
                        if cancel_task in done and not next_task.done():
                            next_task.cancel()
                            await asyncio.gather(next_task, return_exceptions=True)
                            return _StreamResult(status_code=status_code, parts=[], preempted=True)
                        try:
                            field_line = next_task.result()
                        except StopAsyncIteration:
                            break

                    if field_line.startswith("event:"):
                        kind = field_line.split(":", 1)[1].strip()
                    elif field_line.startswith("data:"):
                        try:
                            data = json.loads(field_line.split(":", 1)[1].strip())
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(data, dict):
                            continue
                        if kind == "reply_skipped":
                            skipped = True
                        elif kind == "error" and data.get("code") == "conflict":
                            conflict = True
                        elif kind == "bubble_chunk":
                            delta = str(data.get("delta", ""))
                            idx = int(data.get("index", 0))
                            while len(parts) <= idx:
                                parts.append("")
                            parts[idx] += delta
                            if delta and ctx is not None:
                                ctx.emitted_visible = True
                        elif kind == "token":
                            delta = str(data.get("delta", ""))
                            if delta:
                                parts.append(delta)
                                if ctx is not None:
                                    ctx.emitted_visible = True
                        elif kind == "message_replace":
                            parts = [str(data.get("final_text", ""))]
                            if parts[0] and ctx is not None:
                                ctx.emitted_visible = True
                        elif kind == "trace_complete":
                            break
            finally:
                if cancel_task is not None:
                    cancel_task.cancel()
                    await asyncio.gather(cancel_task, return_exceptions=True)

        clean_parts = [p for p in parts if p and p.strip()]
        return _StreamResult(
            status_code=200, parts=clean_parts, skipped=skipped, conflict=conflict
        )

    async def _emit_parts_throttled(
        self,
        group_id: int,
        parts: list[str],
        *,
        quote_message_id: str = "",
    ) -> None:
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
            params: dict[str, Any] = {"group_id": group_id}
            if i == 0 and quote_message_id:
                qid: Any = int(quote_message_id) if str(quote_message_id).isdigit() else quote_message_id
                params["message"] = [
                    {"type": "reply", "data": {"id": qid}},
                    {"type": "text", "data": {"text": part}},
                ]
            else:
                params["message"] = part
                params["auto_escape"] = True
            self._emit({"action": "send_group_msg", "params": params})
            window.append(now)
            if i < len(parts) - 1:
                delay = self._rng.uniform(*self._delay_range)
                await self._sleep(delay)
                now += delay
            self._clock = now

    async def drain(self) -> None:
        for q in list(self._queues.values()):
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
        debounce_seconds=args.debounce_seconds,
        enable_preempt=not args.no_preempt,
        group_chat_mode=args.group_chat_mode,
        quote_all=args.quote_all,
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
    parser.add_argument("--debounce-seconds", type=float, default=2.5)
    parser.add_argument("--no-preempt", action="store_true")
    parser.add_argument("--group-chat-mode", default="", choices=["", "quiet", "normal", "active"])
    parser.add_argument("--quote-all", action="store_true")
    args = parser.parse_args()
    asyncio.run(_amain(args))


if __name__ == "__main__":
    main()
