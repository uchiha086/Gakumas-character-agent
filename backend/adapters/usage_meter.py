"""Process-local, daily token accounting. Never persist prompts or identify speakers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Any

from backend.engine.shared.config import UnderstandingConfig
from backend.engine.shared.models import CacheMetrics

_lock = Lock()
_day = ""
_totals: dict[str, Counter[str]] = {}
_capture: ContextVar[list[dict[str, Counter[str]]] | None] = ContextVar("usage_capture", default=None)
_purpose: ContextVar[str] = ContextVar("usage_purpose", default="")


@contextmanager
def collect_usage(rows: dict[str, Counter[str]]) -> Iterator[None]:
    """Isolate concurrent foreground tasks without taking differences of global totals."""
    sink = [rows]
    token = _capture.set(sink)
    try:
        yield
    finally:
        # Background queues may inherit this context. Once delivery closes,
        # those later calls contribute only to the process-wide daily report.
        sink.clear()
        _capture.reset(token)


@contextmanager
def usage_purpose(name: str) -> Iterator[None]:
    token = _purpose.set(name)
    try:
        yield
    finally:
        _purpose.reset(token)


def _reset() -> str:
    global _day
    day = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    if day != _day:
        _totals.clear()
        _day = day
    return day


def extract_cache_metrics(usage_obj: Any) -> CacheMetrics:
    if usage_obj is None:
        return CacheMetrics()
    get = usage_obj.get if isinstance(usage_obj, dict) else lambda k, d=None: getattr(usage_obj, k, d)
    prompt = int(get("prompt_tokens") or get("input_tokens") or 0)
    completion = int(get("completion_tokens") or get("output_tokens") or 0)
    hit = int(get("prompt_cache_hit_tokens") or get("cache_read_input_tokens") or 0)
    if not hit:
        details = get("prompt_tokens_details") or get("input_tokens_details")
        if details is not None:
            dget = details.get if isinstance(details, dict) else lambda k, d=None: getattr(details, k, d)
            hit = int(dget("cached_tokens") or 0)
    miss_raw = get("prompt_cache_miss_tokens")
    miss = int(miss_raw) if miss_raw is not None else max(0, prompt - hit)
    return CacheMetrics(
        prompt_tokens=prompt,
        prompt_cache_hit_tokens=hit,
        prompt_cache_miss_tokens=miss,
        completion_tokens=completion,
    )


def record_usage(stage: str, usage: Any, model: str) -> dict[str, int]:
    if not usage:
        return {}

    def read(k: str) -> int:
        return max(0, int((usage.get(k) if isinstance(usage, dict) else getattr(usage, k, 0)) or 0))

    result = {k: read(k) for k in ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens")}
    stage = _purpose.get() or stage
    rows = _capture.get()
    if rows:
        captured = rows[0].setdefault(f"{stage}/{model}", Counter())
        captured.update(result)
        captured["calls"] += 1
    with _lock:
        _reset()
        item = _totals.setdefault(f"{stage}/{model}", Counter())
        item.update(result)
        item["calls"] += 1
    return result


def snapshot(opt: UnderstandingConfig) -> dict[str, Any]:
    if not opt.telemetry:
        return {}
    with _lock:
        day = _reset()
        rows = {k: dict(v) for k, v in _totals.items()}
    # Range at configurable Flash rates. Other model names are estimates at the same benchmark.
    cold, warm, output = opt.flash_rates
    cost = 0.0
    for row in rows.values():
        hit = row["prompt_cache_hit_tokens"]
        cost += (
            max(0, row["prompt_tokens"] - hit) * cold
            + hit * warm
            + row["completion_tokens"] * output
        ) / 1e6
    return {
        "day": day,
        "stages": rows,
        "low": round(cost, 5),
        "high": round(cost * opt.peak_multiplier, 5),
    }
