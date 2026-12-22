"""Admit only claims grounded in a verbatim span of the current user turn.

S2 refinements:
  - Clause-level question check on `evidence` span (not whole-turn `question.search(text)`),
    so natural turns like "我最讨厌香菜了，你呢？" are preserved.
  - Allows normalized `profile_slot.value` (e.g. "我写 Python 的" -> occupation: "程序员")
    as long as `evidence` is verbatim in user input and safe.
  - Preserves PostTurnAnalyzer's coreference-resolved Chinese `memory.content` for non-promise
    `user_fact` items when grounded in a verbatim span (preventing "用户陈述：蓝莓吧").
  - Gates explicit `forget_profile_keys` / `forget_memories` proposals with forget-intent regex.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date

from backend.engine.shared.dates import resolved_dates
from backend.engine.shared.models import EpisodicMemoryProposal, PostTurnAnalysisResult

_ISO = re.compile(r"\d{4}-\d{2}-\d{2}")
_FORGET_INTENT = re.compile(r"忘掉|忘记|别记|不要记|删掉|删除|不再|早就不|现在不|不喜欢了|改掉了")


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[\s,，。.!！、~～]+", "", text)
    return text.replace("喜爱", "喜欢").replace("最爱", "最喜欢").replace("不爱吃", "不喜欢吃")


def ground_analysis(
    analysis: PostTurnAnalysisResult, text: str, today: date, *,
    question: re.Pattern[str], consent: re.Pattern[str], refusal: re.Pattern[str], unsafe: re.Pattern[str],
    prior_reply: str, reply: str,
) -> None:
    """Fail closed for missing evidence. A character's own answer is never user evidence."""
    def supported(span: str) -> bool:
        s = span.strip()
        # Check clause-level question on the evidence span, NOT whole-turn text,
        # so "我最讨厌香菜了，你呢？" with evidence="我最讨厌香菜了" is admitted.
        normalized = _normalize(s)
        return bool(normalized and normalized in _normalize(text)
                    and not question.search(s) and not unsafe.search(text))

    def grounded(span: str, claim: str) -> bool:
        return supported(span) and not unsafe.search(claim)

    def confirmed(span: str) -> bool:
        if not consent.search(span) or refusal.search(text):
            return False
        # A short affirmative can accept the last offer, never an unrelated prior statement.
        offered = prior_reply and question.search(prior_reply) and not refusal.search(prior_reply)
        return bool((offered and not consent.sub("", span).strip("，。！!啊呀 ")) or
                    (consent.search(reply) and not refusal.search(reply)))

    # Profile slots: require verbatim safe evidence; allow clean normalization of `value`.
    analysis.profile_slot_updates = [
        item for item in analysis.profile_slot_updates
        if supported(item.evidence) and not unsafe.search(item.value)
    ]

    # Explicit user forget/correction requests: require verbatim evidence + forget intent.
    analysis.forget_profile_keys = [
        item for item in analysis.forget_profile_keys
        if (
            item.target.strip()
            and item.evidence.strip()
            and item.evidence.strip() in text
            and _FORGET_INTENT.search(item.evidence)
            and not unsafe.search(text)
        )
    ]
    analysis.forget_memories = [
        item for item in analysis.forget_memories
        if (
            item.target.strip()
            and item.evidence.strip()
            and item.evidence.strip() in text
            and _FORGET_INTENT.search(item.evidence)
            and not unsafe.search(text)
        )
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
            # Keep LLM's coreference-resolved Chinese summary when valid and non-empty,
            # preventing bare fragments like "用户陈述：蓝莓吧". Still block ungrounded promise claims.
            resolved_content = memory.content.strip()
            if not resolved_content or (
                consent.search(resolved_content) and not consent.search(span)
            ):
                memory.content = f"用户陈述：{span}"
            else:
                memory.content = resolved_content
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
