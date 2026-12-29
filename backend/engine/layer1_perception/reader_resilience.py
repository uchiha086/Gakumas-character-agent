"""Bounded failover for interpretation only. Never change the dialogue model or the prompt."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from time import monotonic
from typing import Any

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.errors import ContentModerationError
from backend.engine.shared.models import ConversationUnderstanding, RetrievalPlan
from backend.engine.shared.turn_budget import TurnDeadline
from backend.engine.shared.understanding_health import UnderstandingHealth


def independent_model(llm: Any, cfg: RuntimeConfig) -> str:
    """Never let a missing provider prefix silently route back to the default endpoint."""
    opt = cfg.pipeline.understanding
    route = cfg.pipeline.llm_provider
    candidate = (route.go_backup_model if route.opencode_only else opt.fallback_model).strip()
    active = getattr(llm, "active_provider_ids", None)
    if candidate == "dialogue_generator":
        # Single-provider clients and fixed-budget evaluation wrappers cannot opt in implicitly.
        if not callable(active):
            return ""
        candidate = cfg.pipeline.models.dialogue_generator.strip()
    provider, _, name = candidate.partition("/")
    if not provider or not name.strip() or not callable(getattr(llm, "understand_json", None)):
        return ""
    default = getattr(llm, "default_provider", "")
    primary = opt.model.split("/", 1)[0] if "/" in opt.model else default
    providers = active() if callable(active) else []
    if callable(active):
        if provider not in providers:
            return ""
        if primary not in providers:
            primary = default
    if route.opencode_only:
        # One gateway, distinct model families. Never send a missing prefix to the default.
        if provider != primary or len(providers) != 1 or not opt.model.startswith(provider + "/"):
            return ""
        return candidate if name.casefold() != opt.model.split("/", 1)[-1].casefold() else ""
    if not isinstance(primary, str) or not primary or provider.casefold() == primary.casefold():
        return ""
    return candidate


@dataclass
class _Attempt:
    status: str = "skipped"
    ms: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    plan: RetrievalPlan | None = None


async def _read(
    llm: Any, model: str, messages: list[dict[str, str]], tokens: int, cap: float,
    deadline: TurnDeadline | None,
) -> _Attempt:
    timeout = deadline.seconds(cap) if deadline else cap
    if not timeout:
        return _Attempt("budget")
    params: dict[str, Any] = dict(
        model=model, messages=messages, temperature=0.0, max_tokens=tokens, timeout_seconds=timeout,
    )
    result = _Attempt()
    started = monotonic()
    try:
        async with asyncio.timeout(timeout):
            call = getattr(llm, "understand_json", None)
            if callable(call):
                raw, result.usage = await call(**params)
            else:
                raw = await llm.complete_json(**params)
        result.plan = RetrievalPlan.model_validate_json(raw, strict=True)
        result.status = "ok"
    except TimeoutError:
        # Time lost to vision or other upstream work is not evidence of a reader outage.
        result.status = "budget" if timeout < cap else "timeout"
    except (ContentModerationError, ValueError, TypeError):
        result.status = "invalid"
    except Exception:
        result.status = "unavailable"
    result.ms = round((monotonic() - started) * 1000)
    return result


async def read_plan(
    llm: Any, messages: list[dict[str, str]], cfg: RuntimeConfig,
    *, private: bool, health: UnderstandingHealth | None, deadline: TurnDeadline | None,
) -> ConversationUnderstanding:
    opt = cfg.pipeline.understanding
    model = opt.model
    cap = opt.private_timeout_seconds if private else opt.timeout_seconds
    route = cfg.pipeline.llm_provider
    if route.opencode_only:
        cap = route.go_reader_seconds
    backup_cap = route.go_backup_seconds if route.opencode_only else opt.fallback_timeout_seconds
    backup = independent_model(llm, cfg)
    # With no independent route a persistent open circuit would suppress the only reader.
    circuit = health if health is not None and backup else UnderstandingHealth()
    started = monotonic()
    ticket = circuit.acquire(model, now=started)
    main = _Attempt("open")
    second = _Attempt()
    if ticket.mode != "open":
        try:
            main = await _read(llm, model, messages, opt.max_tokens, cap, deadline)
        finally:
            circuit.finish(
                ticket, result="cancelled" if main.status in {"open", "budget"} else main.status,
                now=monotonic(), threshold=opt.failure_threshold, cooldown=opt.recovery_seconds,
            )
    picked = main
    if main.status in {"open", "timeout", "unavailable"}:
        # The admin console may replace a route while the primary request is in flight.
        if backup and cfg.pipeline.understanding.model == model and independent_model(llm, cfg) == backup:
            second = await _read(llm, backup, messages, opt.max_tokens, backup_cap, deadline)
            picked = second
        else:
            second.status = "disabled"
    elapsed = round((monotonic() - started) * 1000)
    snapshot = circuit.snapshot(model, now=monotonic())
    result = ConversationUnderstanding(
        status="timeout" if picked.status == "budget" else picked.status,
        plan=picked.plan, usage=picked.usage, elapsed_ms=elapsed,
    )
    if opt.telemetry:
        result.resilience = {
            "primary": model, "primary_status": main.status, "primary_ms": main.ms,
            "fallback": backup, "fallback_status": second.status, "fallback_ms": second.ms,
            "route": "primary" if main.plan else "fallback" if second.plan else "degraded",
            "circuit": snapshot["state"], "failures": snapshot["failures"],
            "retry_after_ms": snapshot["retry_after_ms"], "probe": ticket.mode == "probe",
            "elapsed_ms": elapsed,
        }
    return result
