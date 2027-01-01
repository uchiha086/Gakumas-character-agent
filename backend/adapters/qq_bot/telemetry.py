"""Real-time telemetry hub for QQ Bot calls, token/cache loss, queues, and safety alerts."""

from __future__ import annotations

import asyncio
import math
import re
import time
from collections import OrderedDict, deque
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from backend.adapters.qq_bot.performance import PerformanceBook
from backend.adapters.qq_bot.reliability_diagnostics import public_reliability
from backend.engine.shared.config import UnderstandingConfig

InvocationKind = Literal["reply", "command", "overflow", "expired", "error", "cancelled"]


def _utc_now() -> datetime:
    return datetime.now(UTC)


_READER_STATES = ("ok", "timeout", "unavailable", "invalid", "skipped", "budget", "open", "disabled")


def _public_model(value: Any) -> str:
    """Keep route IDs, never provider URLs, account IDs or pasted secrets."""
    if (not isinstance(value, str) or len(value) > 128
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]*(?:/[A-Za-z0-9][A-Za-z0-9_.:-]*){0,2}", value)
            or re.search(r"(?i)(?:^|/)(?:sk[-_]|gh[pousr]_|github_pat_|bearer|token:)|[0-9]{10,}|[a-z0-9]{32,}", value)):
        return ""
    return value


def public_resilience(value: Any) -> dict[str, Any]:
    """Allow only bounded, content-free understanding diagnostics in the QQ console."""
    if (not isinstance(value, dict) or value.get("route") not in ("primary", "fallback", "degraded")
            or value.get("circuit") not in ("closed", "open", "half_open")):
        return {}
    result: dict[str, Any] = {"route": value["route"], "circuit": value["circuit"],
                              "probe": value.get("probe") is True}
    if value.get("gateway") in ("closed", "open", "half_open"):
        result["gateway"] = value["gateway"]
        for name in ("primary_fault", "fallback_fault"):
            if value.get(name) in ("connection", "moderation", "configuration", "schema", "rate_limit", "unknown"):
                result[name] = value[name]
    for key in ("primary", "fallback"):
        result[key] = _public_model(value.get(key))
        status = value.get(key + "_status")
        result[key + "_status"] = status if status in _READER_STATES else ""
    for key in ("primary_ms", "fallback_ms", "elapsed_ms", "retry_after_ms", "failures"):
        n = value.get(key)
        result[key] = n if type(n) is int and 0 <= n <= 2**31 - 1 else 0
    return result


def public_reader_trace(trace: dict[str, Any]) -> dict[str, Any]:
    """Filter new reader diagnostics in the JSON copy, never mutate a saved trace."""
    info = trace["rag_retrieval"]["retrieval_status"].get("understanding")
    research = trace["rag_retrieval"]["retrieval_status"].get("research")
    if isinstance(research, dict) and "reliability" in research:
        research["reliability"] = public_reliability(research["reliability"])
    for record in (info, trace.get("group_willingness")):
        if isinstance(record, dict) and "resilience" in record:
            record["resilience"] = public_resilience(record["resilience"])
    return trace


class QQInvocationRecord(BaseModel):
    event_id: int
    timestamp: datetime = Field(default_factory=_utc_now)
    channel_type: Literal["c2c", "group"]
    session_id: str
    group_openid: str = ""
    actor_openid: str = ""
    msg_id: str
    character_id: str = ""
    kind: InvocationKind = "reply"
    reply_sent: bool = False
    cancelled: bool = False
    preempted: bool = False
    user_input: str = ""
    execution_path: str = ""
    queue_wait_ms: float = 0.0
    visible_ttft_ms: int = 0
    total_ms: int = 0
    prompt_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    completion_tokens: int = 0
    thought_chars: int = 0
    thought_stripped: bool = False
    expression: str = ""
    lorebook_hits: list[str] = Field(default_factory=list)
    gate_retries: int = 0
    review_decision: str = ""
    post_flush_replaced: bool = False
    pre_gate_deflected: bool = False
    qq_safety_blocked: bool = False
    qq_safety_rule: str | None = None
    reply_segments_count: int = 0
    reply_preview: str = ""
    group_decision: dict[str, Any] = Field(default_factory=dict)
    resilience: dict[str, Any] = Field(default_factory=dict)
    reliability: dict[str, Any] = Field(default_factory=dict)
    delivery_result: str = ""
    timings_ms: dict[str, float] = Field(default_factory=dict)
    body_hidden: bool = False
    group_skipped: bool = False
    raw_content: str = ""
    raw_mentions: list[dict[str, Any]] = Field(default_factory=list)
    search_status: str = ""
    search_sources: list[dict[str, Any]] = Field(default_factory=list)
    search_reason: str = ""
    trimmed_items: list[str] = Field(default_factory=list)
    injected_context_counts: dict[str, int] = Field(default_factory=dict)
    injected_canon_ids: list[str] = Field(default_factory=list)
    injected_world_fact_ids: list[str] = Field(default_factory=list)
    trace_id: str = ""
    trace_turn_index: int = 0
    is_owner: bool = False
    speaker_role_label: str = ""
    simulated: bool = False
    error: str | None = None

    @field_validator("resilience", mode="before")
    @classmethod
    def _public_reader(cls, value: Any) -> dict[str, Any]:
        return public_resilience(value)

    @field_validator("reliability", mode="before")
    @classmethod
    def _public_reliability(cls, value: Any) -> dict[str, Any]:
        return public_reliability(value, summary=True)


class QQSessionStatus(BaseModel):
    session_id: str
    channel_type: Literal["c2c", "group"]
    group_openid: str = ""
    actor_openid: str = ""
    character_id: str = ""
    queue_depth: int = 0
    in_flight: bool = False
    turn_count: int = 0
    total_calls: int = 0
    total_tokens: int = 0
    cache_hit_tokens: int = 0
    prompt_tokens: int = 0
    overflow_count: int = 0
    last_active_at: datetime = Field(default_factory=_utc_now)


class QQAggregateStats(BaseModel):
    total_calls: int = 0
    c2c_calls: int = 0
    group_calls: int = 0
    command_calls: int = 0
    overflow_count: int = 0
    expired_count: int = 0
    safety_block_count: int = 0
    gate_retry_count: int = 0
    post_flush_replace_count: int = 0
    pre_gate_deflect_count: int = 0
    error_count: int = 0
    prompt_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_rate: float = 0.0
    avg_total_ms: float = 0.0
    p95_total_ms: float = 0.0
    avg_queue_wait_ms: float = 0.0
    avg_visible_ttft_ms: float = 0.0
    in_flight_sessions: int = 0
    queued_messages: int = 0


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(len(ordered) * p) - 1)
    return round(ordered[idx], 1)


class QQTelemetryHub:
    """In-memory bounded telemetry buffer with SSE fan-out."""

    def __init__(self, *, max_records: int = 200, diagnostic_body_hours: float = 0.0) -> None:
        self.performance = PerformanceBook(max_records)
        hours = max(0.0, min(24.0, diagnostic_body_hours))
        self._expires = time.monotonic() + hours * 3600 if hours else 0.0
        self._purge_timer: asyncio.TimerHandle | None = None
        self._records: deque[QQInvocationRecord] = deque(maxlen=max_records)
        self._sessions: OrderedDict[str, QQSessionStatus] = OrderedDict()
        self._session_limit = max(1, max_records)
        self._subscribers: list[asyncio.Queue[dict[str, Any]]] = []
        self._counter = 0

        # Cumulative counters (never lost when ring buffer rolls)
        self._stats = QQAggregateStats()
        self._latencies: deque[float] = deque(maxlen=500)
        self._queue_waits: deque[float] = deque(maxlen=500)
        self._ttfts: deque[float] = deque(maxlen=500)

    def next_event_id(self) -> int:
        self._counter += 1
        return self._counter

    def decision_summary(self, opt: UnderstandingConfig) -> dict[str, Any]:
        return {
            "performance": self.performance.snapshot(opt),
            "priority_limits": {"all": opt.social_candidate_limit, "everyday": opt.everyday_candidate_limit,
                                "image": opt.image_candidate_limit},
            "enabled": opt.enabled, "limit": opt.quota_limit,
            "cooldown": opt.cooldown_seconds, "quota_window": opt.quota_window,
        }

    @staticmethod
    def _hide(rec: QQInvocationRecord) -> None:
        rec.body_hidden = True
        rec.raw_content = rec.user_input = ""
        if not rec.group_skipped:
            rec.reply_preview = ""
        rec.raw_mentions = []
        rec.search_sources = [{"title": str(s.get("title", ""))} for s in rec.search_sources]
        if rec.error:
            code = rec.error.split(":", 1)[0]
            rec.error = code if code in {
                "send_reply_failed", "worker_loop", "passive_reply_ttl_expired_before_llm",
                "passive_reply_ttl_expired_mid_send", "TimeoutError",
            } else "processing_error"

    def _purge(self) -> None:
        self._expires = 0
        self._purge_timer = None
        for record in self._records:
            if not record.simulated:
                self._hide(record)
        for subscriber in self._subscribers:
            while not subscriber.empty():
                subscriber.get_nowait()
        self._broadcast({"type": "diagnostic_expired"})

    def _retain(self, rec: QQInvocationRecord) -> None:
        if rec.simulated:
            return
        remaining = self._expires - time.monotonic()
        if remaining <= 0:
            self._hide(rec)
            return
        if self._purge_timer is None:
            try:
                self._purge_timer = asyncio.get_running_loop().call_later(remaining, self._purge)
            except RuntimeError:
                self._hide(rec)  # No event loop to enforce automatic clearing.

    def _touch(self, sid: str) -> None:
        self._sessions.move_to_end(sid)
        if len(self._sessions) <= self._session_limit:
            return
        for key in tuple(self._sessions):
            status = self._sessions[key]
            if key != sid and not status.in_flight and status.queue_depth == 0:
                del self._sessions[key]
            if len(self._sessions) <= self._session_limit:
                break

    def update_session_queue(
        self,
        *,
        session_id: str,
        channel_type: Literal["c2c", "group"],
        group_openid: str,
        actor_openid: str,
        character_id: str,
        queue_depth: int,
        in_flight: bool,
    ) -> None:
        st = self._sessions.get(session_id)
        if st is None:
            st = QQSessionStatus(
                session_id=session_id,
                channel_type=channel_type,
                group_openid=group_openid,
                actor_openid=actor_openid,
                character_id=character_id,
            )
            self._sessions[session_id] = st
        st.character_id = character_id or st.character_id
        st.queue_depth = max(0, queue_depth)
        st.in_flight = in_flight
        st.last_active_at = _utc_now()
        self._touch(session_id)
        self._broadcast({"type": "session_update", "session": st.model_dump(mode="json")})

    def record(self, rec: QQInvocationRecord, *, turn_count: int | None = None) -> None:
        self._retain(rec)
        self._records.append(rec)
        s = self._stats
        s.total_calls += 1
        if rec.channel_type == "c2c":
            s.c2c_calls += 1
        else:
            s.group_calls += 1

        if rec.kind == "command":
            s.command_calls += 1
        elif rec.kind == "overflow":
            s.overflow_count += 1
        elif rec.kind == "expired":
            s.expired_count += 1
        elif rec.kind == "error":
            s.error_count += 1

        if rec.qq_safety_blocked:
            s.safety_block_count += 1
        if rec.gate_retries > 0:
            s.gate_retry_count += rec.gate_retries
        if rec.post_flush_replaced:
            s.post_flush_replace_count += 1
        if rec.pre_gate_deflected:
            s.pre_gate_deflect_count += 1

        s.prompt_tokens += rec.prompt_tokens
        s.prompt_cache_hit_tokens += rec.prompt_cache_hit_tokens
        s.prompt_cache_miss_tokens += rec.prompt_cache_miss_tokens
        s.completion_tokens += rec.completion_tokens
        s.cache_hit_rate = (
            round(s.prompt_cache_hit_tokens / s.prompt_tokens, 4) if s.prompt_tokens > 0 else 0.0
        )

        if rec.kind == "reply":
            self._latencies.append(float(rec.total_ms))
            self._queue_waits.append(float(rec.queue_wait_ms))
            if rec.visible_ttft_ms > 0:
                self._ttfts.append(float(rec.visible_ttft_ms))
            s.avg_total_ms = round(sum(self._latencies) / len(self._latencies), 1)
            s.p95_total_ms = _percentile(list(self._latencies), 0.95)
            s.avg_queue_wait_ms = round(sum(self._queue_waits) / len(self._queue_waits), 1)
            if self._ttfts:
                s.avg_visible_ttft_ms = round(sum(self._ttfts) / len(self._ttfts), 1)

        st = self._sessions.get(rec.session_id)
        if st is None:
            st = QQSessionStatus(
                session_id=rec.session_id,
                channel_type=rec.channel_type,
                group_openid=rec.group_openid,
                actor_openid=rec.actor_openid,
                character_id=rec.character_id,
            )
            self._sessions[rec.session_id] = st
        st.character_id = rec.character_id or st.character_id
        st.total_calls += 1
        st.prompt_tokens += rec.prompt_tokens
        st.cache_hit_tokens += rec.prompt_cache_hit_tokens
        st.total_tokens += rec.prompt_tokens + rec.completion_tokens
        if rec.kind == "overflow":
            st.overflow_count += 1
        if turn_count is not None:
            st.turn_count = turn_count
        st.last_active_at = _utc_now()
        self._touch(rec.session_id)

        self._broadcast(
            {
                "type": "invocation",
                "record": rec.model_dump(mode="json"),
                "stats": self.get_stats().model_dump(mode="json"),
                "session": st.model_dump(mode="json"),
            }
        )

    def record_simulated(self, rec: QQInvocationRecord) -> None:
        """Append a simulated debug record and broadcast it without mutating live stats or sessions."""
        rec.simulated = True
        self._records.append(rec)
        self._broadcast(
            {
                "type": "invocation",
                "record": rec.model_dump(mode="json"),
                "stats": self.get_stats().model_dump(mode="json"),
            }
        )

    def get_stats(self) -> QQAggregateStats:
        s = self._stats.model_copy()
        s.in_flight_sessions = sum(1 for st in self._sessions.values() if st.in_flight)
        s.queued_messages = sum(st.queue_depth for st in self._sessions.values())
        return s

    def get_snapshot(self, *, limit: int = 100) -> dict[str, Any]:
        if self._expires and self._expires <= time.monotonic():
            self._purge()
        records = list(self._records)[-limit:]
        records.reverse()
        sessions = sorted(
            self._sessions.values(),
            key=lambda x: x.last_active_at,
            reverse=True,
        )
        return {
            "stats": self.get_stats().model_dump(mode="json"),
            "sessions": [st.model_dump(mode="json") for st in sessions],
            "records": [r.model_dump(mode="json") for r in records],
        }

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=128)
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)

    def _broadcast(self, payload: dict[str, Any]) -> None:
        for sub in list(self._subscribers):
            try:
                sub.put_nowait(payload)
            except asyncio.QueueFull:
                pass
