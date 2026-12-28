"""Optional provider acceptance barrier. No adapter or store ownership here."""
from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Protocol

from backend.engine.shared.models import TurnTrace


@dataclass
class PendingTurn:
    trace: TurnTrace
    sync: dict[str, Any]
    input_text: str
    low_info: bool
    untrusted: bool

    def accept(self, key: str, text: str, complete: bool) -> None:
        # Discard all draft bubbles, including unaccepted suffixes and pre-moderation bodies.
        self.trace.delivery_key = key
        self.trace.delivery_complete = complete
        self.trace.final_output = text
        self.trace.output_bubbles = []
        self.trace.inner_monologue = ""

    def jobs(self, current: Callable[[], bool]) -> dict[str, Any]:
        trace = self.trace
        ctx = trace.group_context
        return dict(
            session_id=trace.session_id, turn_index=trace.turn_index,
            user_input=self.input_text, final_output=trace.final_output,
            skipped_low_info=self.low_info, skip_untrusted=self.untrusted,
            speaker_id=ctx.memory_owner if ctx else "default",
            speaker_name=ctx.speaker_name if ctx else "", current_time=trace.timestamp,
            speaker_policy=trace.speaker_policy, is_group=bool(ctx and ctx.mode == "group"),
            group_context=ctx, delivery_key=trace.delivery_key, current=current,
        )


write_authorized: ContextVar[Callable[[], bool] | None] = ContextVar("write_authorized", default=None)


class StaleDelivery(Exception):
    """Queued post-processing lost its authorization before the write."""


def check_authorization() -> None:
    check = write_authorized.get()
    if check is not None and not check():
        raise StaleDelivery


class SettlementProtocol(Protocol):
    def current(self) -> bool: ...
    def committed(self) -> None: ...
    def settled(self) -> None: ...
    def interrupted(self) -> None: ...


class DeliveryProtocol(SettlementProtocol, Protocol):
    async def deliver(self, turn: PendingTurn) -> bool: ...
