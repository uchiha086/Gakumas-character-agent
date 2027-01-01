"""Content-free performance samples. Offsets use a monotonic clock, not the QQ event timestamp."""

from __future__ import annotations

import math
import time
from collections import Counter, deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from backend.engine.shared.config import UnderstandingConfig

if TYPE_CHECKING:
    from backend.adapters.qq_bot.group_social import Decision
    from backend.engine.shared.models import TurnTrace


@dataclass
class Measurements:
    started: float = field(default_factory=time.monotonic)
    ms: dict[str, float] = field(default_factory=dict)
    usage: dict[str, Counter[str]] = field(default_factory=dict)
    queued: bool = False
    recorded: bool = False
    attempts: int = 0
    rejection: str = ""

    def offset(self, name: str) -> None:
        self.ms[name] = round((time.monotonic() - self.started) * 1000, 2)

    def acknowledge(self, key: str) -> None:
        """A successful send is independent of an earlier upload or draft."""
        self.ms.setdefault("first_ack", self.ms[key])
        self.ms["last_ack"] = self.ms[key]

    @contextmanager
    def duration(self, name: str) -> Iterator[None]:
        start = time.monotonic()
        try:
            yield
        finally:
            self.ms[name] = round(self.ms.get(name, 0) + (time.monotonic() - start) * 1000, 2)

    def engine(self, trace: TurnTrace) -> None:
        latency = trace.latency_ms
        self.ms.update({
            "perception": latency.layer1,
            "retrieval": latency.ttft_breakdown.get("retrieval_ms", latency.layer2),
            "generation": latency.layer3,
            "review": latency.layer4_sync,
        })
        if latency.visible_ttft_ms > 0:
            self.ms["visible_first"] = latency.visible_ttft_ms
        if latency.search_latency_ms > 0:
            self.ms["search"] = latency.search_latency_ms
        info = trace.rag_retrieval.retrieval_status.get("understanding", {})
        if info.get("elapsed_ms"):
            self.ms["understanding"] = info["elapsed_ms"]


def outcome(audit: Decision) -> str:
    if audit.detail in {"partial", "duplicate", "queue_full", "expired", "human_burst_limit",
                        "cancelled", "stale", "shutdown", "merged", "stale_before_send"}:
        return audit.detail
    if audit.status == "sent":
        return "confirmed"
    if audit.metrics.rejection or audit.status in {"failed", "unknown"}:
        return audit.metrics.rejection or audit.status
    return "silent" if audit.status in {"observed", "skipped"} else "incomplete"


def _percentiles(values: list[float]) -> dict[str, float]:
    samples = sorted(values)
    return {"n": len(samples), **{
        f"p{p}": samples[math.ceil(p * len(samples) / 100) - 1] for p in (50, 90, 95)
    }} if samples else {"n": 0}


class PerformanceBook:
    """A bounded window of single outcomes. Never append message IDs, URLs or chat text."""

    def __init__(self, limit: int) -> None:
        self.rows: deque[dict[str, Any]] = deque(maxlen=limit)

    def finish(self, audit: Decision, channel: str, opt: UnderstandingConfig) -> None:
        data = audit.metrics
        if data.recorded or not opt.telemetry:
            return
        data.recorded = True
        data.offset("end")
        hint = audit.social
        self.rows.append({
            "event": audit.key, "channel": channel, "simulated": audit.simulated,
            "result": outcome(audit), "action": audit.action, "media": audit.media,
            "priority": bool(hint and hint.priority),
            "reason": hint.reason if hint else "", "selected": audit.selected,
            "proposed": bool(audit.model_participation and audit.model_participation != "silent"),
            "generated": audit.generated, "attempted": data.attempts,
            "segments": audit.segments, "ms": dict(data.ms),
            "usage": {k: dict(v) for k, v in data.usage.items()},
        })

    def snapshot(self, opt: UnderstandingConfig) -> dict[str, Any]:
        if not opt.telemetry:
            return {}
        rows = [r for r in self.rows if not r["simulated"]]
        labels = sorted({k for row in rows for k in row["ms"]})
        counts = Counter(row["result"] for row in rows)
        cold, warm, output = opt.flash_rates
        charge = wasted = 0.0
        observations = 0
        for row in rows:
            if not row["usage"]:
                continue
            observations += 1
            for count in row["usage"].values():
                hit = count["prompt_cache_hit_tokens"]
                subtotal = (max(0, count["prompt_tokens"] - hit) * cold + hit * warm
                            + count["completion_tokens"] * output) / 1e6
                charge += subtotal
                if row["result"] != "confirmed":
                    wasted += subtotal
        accepted = counts["confirmed"]
        return {
            "n": len(rows), "limit": self.rows.maxlen, "outcomes": dict(counts),
            "media": dict(Counter(r["media"] for r in rows if r["media"])),
            "reasons": dict(Counter(r["reason"] for r in rows if r["reason"])),
            "stages": {key: sum(bool(r[key]) for r in rows) for key in
                       ("priority", "selected", "proposed", "generated", "attempted")},
            "timings": {key: _percentiles([r["ms"][key] for r in rows if key in r["ms"]])
                        for key in labels},
            "usage_rows": observations,
            "partial_cost": round(charge, 6) if observations else None,
            "noncomplete_cost": round(wasted, 6) if observations else None,
            "per_confirmed": round(charge / accepted, 6) if accepted and observations else None,
        }
