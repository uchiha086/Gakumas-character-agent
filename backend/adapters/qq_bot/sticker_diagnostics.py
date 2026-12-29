"""Small local decision history. Never persist QQ identities, chat text or files."""

from __future__ import annotations

import asyncio
import json
from collections import Counter, deque
from pathlib import Path
from typing import Any

from backend.adapters.qq_bot.sticker_library import _atomic_write
from backend.adapters.qq_bot.sticker_policy import EMOJI

_LIMIT = 200
_MAX_BYTES = 128 * 1024
_MODES = {"append", "prepend", "solo", "request", "repeat", "quote", "native"}
_REASONS = {
    "unsupported", "missing_reference", "sampled_out", "other_target", "media_context",
    "unsafe_history", "no_cue", "model_skip", "context", "guard", "group_cooldown",
    "speaker_cooldown", "hourly", "duplicate", "pending", "no_match", "participation",
    "sent", "upload_failed", "uncertain", "skipped", "error", "claim_blocked", "repeat",
    "search_guard", "unsafe_context", "quote_guard", "unverified_image", "disabled",
    "unavailable", "text_incomplete",
}


def _clean(event: object) -> dict[str, Any] | None:
    """Apply the same allowlist before writing and after reading untrusted local JSON."""
    if not isinstance(event, dict):
        return None
    stamp = event.get("time")
    if type(stamp) is not int or not 0 < stamp < 10_000_000_000:
        return None
    result: dict[str, Any] = {"time": stamp}
    for field, allowed in (("channel", {"group", "c2c"}), ("mode", _MODES), ("reason", _REASONS)):
        value = event.get(field)
        if not isinstance(value, str) or value not in allowed:
            return None
        result[field] = value
    for field, options in (
        ("tag", EMOJI),
        ("selector", {"local", "fallback", "model"}),
        ("selection_reason", {"timeout", "invalid", "unavailable", "error"}),
    ):
        value = event.get(field)
        if isinstance(value, str) and value in options:
            result[field] = value
    probability, strong = event.get("probability"), event.get("strong")
    if (
        type(strong) is bool and isinstance(probability, (int, float))
        and not isinstance(probability, bool) and 0 <= probability <= 1
    ):
        result.update(strong=strong, probability=probability)
    return result


def _read(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open("rb") as stream:
            raw = stream.read(_MAX_BYTES + 1)
    except FileNotFoundError:
        return []
    if len(raw) > _MAX_BYTES:
        raise ValueError("oversized sticker diagnostics")
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("invalid sticker diagnostics")
    return [item for row in data[-_LIMIT:] if (item := _clean(row))]


class StickerDiagnostics:
    """The bridge loop owns the ring. A single background writer coalesces changes."""

    def __init__(self, database: Path | None) -> None:
        self._path = (
            database.with_name(database.name + ".stickers.json")
            if isinstance(database, Path) and database.name not in {"", ":memory:"}
            else None
        )
        self._events: deque[dict[str, Any]] = deque(maxlen=_LIMIT)
        self._loaded = self._path is None
        self._dirty = self._problem = False
        self._writer: asyncio.Task[None] | None = None

    def note(self, event: dict[str, Any]) -> None:
        if item := _clean(event):
            self._events.append(item)
            if self._path:
                self._dirty = True
                self._schedule()

    def _schedule(self) -> None:
        if not self._path or (self._writer and not self._writer.done()):
            return
        if self._loaded and not self._dirty:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Synchronous callers can flush later without touching the filesystem here.
            return
        self._writer = loop.create_task(self._sync(self._path))

    async def _sync(self, path: Path) -> None:
        try:
            if not self._loaded:
                previous = await asyncio.to_thread(_read, path)
                self._events = deque([*previous, *self._events], maxlen=_LIMIT)
                self._loaded = True
            while self._dirty:
                self._dirty = False
                payload = json.dumps(list(self._events), ensure_ascii=False).encode()
                await asyncio.to_thread(_atomic_write, path, payload)
            self._problem = False
        except (OSError, ValueError, RecursionError, RuntimeError):
            # Keep in-memory decisions usable and never overwrite an unreadable history.
            self._problem = True
            if self._loaded:
                self._dirty = True

    async def flush(self) -> None:
        self._schedule()
        if self._writer and not self._writer.done():
            await asyncio.shield(self._writer)

    async def snapshot(self) -> dict[str, Any]:
        await self.flush()
        events = [row.copy() for row in reversed(self._events)]
        return {
            "limit": _LIMIT,
            "persistent": self._path is not None and not self._problem,
            "problem": self._problem,
            "events": events,
            "stats": dict(Counter(f"{e['mode']}.{e['reason']}" for e in events)),
        }
