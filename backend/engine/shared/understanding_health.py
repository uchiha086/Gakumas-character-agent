"""Single-event-loop circuit breaker for the current understanding model."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(slots=True)
class Ticket:
    mode: Literal["primary", "probe", "open"]
    _epoch: object | None = field(default=None, repr=False)


class UnderstandingHealth:
    """Use monotonic seconds. No timers, background requests or chat data."""

    def __init__(self) -> None:
        self._gateway: UnderstandingHealth | None = None
        self._model: str | None = None
        self._epoch = object()
        self._failures = 0
        self._until: float | None = None
        self._probing = False

    def gateway(self) -> UnderstandingHealth:
        if self._gateway is None:
            self._gateway = UnderstandingHealth()
        return self._gateway

    def acquire(self, model: str, *, now: float) -> Ticket:
        if model != self._model:
            self._model = model
            self._epoch = object()
            self._failures = 0
            self._until = None
            self._probing = False
        if self._until is None:
            return Ticket("primary", self._epoch)
        if now < self._until or self._probing:
            return Ticket("open")
        self._probing = True
        return Ticket("probe", self._epoch)

    def finish(
        self, ticket: Ticket, *, result: str, now: float, threshold: int, cooldown: float,
    ) -> None:
        # Open, already consumed, superseded and foreign tickets cannot change this breaker.
        if ticket._epoch is not self._epoch:
            return
        ticket._epoch = None
        if ticket.mode == "probe":
            self._probing = False
        if result == "cancelled":
            return
        if result in {"ok", "invalid"}:
            # A malformed response still proves availability and breaks the failure streak.
            self._failures = 0
            self._until = None
            return
        if result not in {"timeout", "unavailable"}:
            raise ValueError("Unknown understanding result")
        self._failures += 1
        if ticket.mode == "probe" or self._failures >= threshold:
            # Invalidate all outstanding primary calls, even if they finish after recovery.
            self._epoch = object()
            self._until = now + cooldown

    def snapshot(self, model: str, *, now: float) -> dict[str, str | int]:
        """A read cannot switch models, claim a probe or extend the cooldown."""
        if model != self._model:
            return {"state": "closed", "failures": 0, "retry_after_ms": 0}
        state = "closed"
        retry_ms = 0
        if self._until is not None:
            if now < self._until:
                state = "open"
                retry_ms = max(1, round((self._until - now) * 1000))
            else:
                state = "half_open"
        return {"state": state, "failures": self._failures, "retry_after_ms": retry_ms}
