"""Fold committed replies on read. Rollback and failed turns need no extra state writes."""
from __future__ import annotations

import re

from backend.engine.shared.config import ConversationConfig, GatesConfig
from backend.engine.shared.models import ConversationState, TurnMessage


def fold_replies(
    state: ConversationState, history: list[TurnMessage], speaker: str,
    phrases: list[str], config: ConversationConfig, rules: GatesConfig | None = None,
) -> None:
    replies = [
        m.content for m in history[-2 * config.history_turns:]
        if m.role == "assistant" and m.speaker_id == speaker and not m.aborted
    ]
    if rules and replies:
        hedge = re.compile(rules.conversation_hedge)
        state.pending = state.followup and bool(hedge.search(replies[-1]))
        state.repeated_hedge = sum(bool(hedge.search(r)) for r in replies) >= config.repeat_count
    if not config.rhythm:
        return
    state.repeated = [
        phrase for phrase in phrases
        if phrase and sum(phrase in text for text in replies) >= config.repeat_count
    ]
    recent = replies[-config.repeat_count:]
    if len(recent) == config.repeat_count:
        state.repeated_question = all("？" in text or "?" in text for text in recent)
        state.repeated_multiline = all("\n" in text.strip() for text in recent)
