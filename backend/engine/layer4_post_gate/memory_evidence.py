"""Admit only claims grounded in a verbatim span of the current user turn."""

from __future__ import annotations

import re
from datetime import date

from backend.engine.shared.dates import resolved_dates
from backend.engine.shared.models import EpisodicMemoryProposal, PostTurnAnalysisResult

_ISO = re.compile(r"\d{4}-\d{2}-\d{2}")


def ground_analysis(
    analysis: PostTurnAnalysisResult, text: str, today: date, *,
    question: re.Pattern[str], consent: re.Pattern[str], refusal: re.Pattern[str], unsafe: re.Pattern[str],
    prior_reply: str, reply: str,
) -> None:
    """Fail closed for missing evidence. A character's own answer is never user evidence."""
    def supported(span: str) -> bool:
        return bool(span.strip() and span in text and not question.search(text)
                    and not unsafe.search(text))

    def grounded(span: str, claim: str) -> bool:
        return supported(span) and not unsafe.search(claim)

    def confirmed(span: str) -> bool:
        if not consent.search(span) or refusal.search(text):
            return False
        # A short affirmative can accept the last offer, never an unrelated prior statement.
        offered = prior_reply and question.search(prior_reply) and not refusal.search(prior_reply)
        return bool((offered and not consent.sub("", span).strip("，。！!啊呀 ")) or
                    (consent.search(reply) and not refusal.search(reply)))

    analysis.profile_slot_updates = [
        item for item in analysis.profile_slot_updates
        if supported(item.evidence) and item.value in item.evidence and not unsafe.search(item.value)
    ]
    milestones = []
    for item in analysis.new_milestones:
        if grounded(item.evidence, item.summary) and not unsafe.search(item.title) and confirmed(item.evidence):
            for phrase, absolute in resolved_dates(item.evidence, today).items():
                item.summary = item.summary.replace(phrase, absolute)
            milestones.append(item)
    analysis.new_milestones = milestones
    accepted = []
    for memory in analysis.new_episodic_memories:
        span = memory.evidence.strip()
        if not grounded(span, memory.content):
            continue
        if memory.source == "mutual_promise" or memory.category == "promise":
            if not confirmed(span):
                continue
            if consent.sub("", span).strip("，。！!啊呀 "):
                memory.content = f"双方确认，用户提议：{span}"
        else:
            # A paraphrase can introduce a new purchase, promise or invented object.
            # Store the user's actual words, not the model's inferred extensions.
            memory.content = f"用户陈述：{span}"
        dates = resolved_dates(span, today)
        if len(dates) == 1:
            phrase, absolute = next(iter(dates.items()))
            memory.event_date = absolute
            memory.content = _ISO.sub(absolute, memory.content).replace(phrase, absolute)
        memory.entities = [entity for entity in memory.entities if entity in text]
        accepted.append(memory)
    # A dated invitation is useful even when the other side hasn't committed.
    # Never promote the invitee's counteroffer to a promise made by the user.
    dates = resolved_dates(text, today)
    if len(dates) == 1 and supported(text) and consent.search(text) and not refusal.search(text):
        phrase, absolute = next(iter(dates.items()))
        if not any(m.event_date == absolute and phrase in m.evidence for m in accepted):
            agreed = confirmed(text)
            label = "双方确认" if agreed else "用户提议（未确认）"
            accepted.append(EpisodicMemoryProposal(
                content=f"{label}：{text.replace(phrase, absolute)}", evidence=text,
                category="promise" if agreed else "shared_event",
                source="mutual_promise" if agreed else "user_fact", event_date=absolute,
            ))
    analysis.new_episodic_memories = accepted
