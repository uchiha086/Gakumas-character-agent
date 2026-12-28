"""Handle only unsupported categorical answers to ambiguous quoted group questions."""
from __future__ import annotations

import re

from backend.engine.shared.config import GatesConfig
from backend.engine.shared.models import RetrievalPlan


def clarify_required(
    question: str, quote: str, plan: RetrievalPlan | None, rules: GatesConfig, *, supported: bool,
) -> bool:
    return bool(
        not supported and quote.strip() and plan and plan.confidence != "low"
        and plan.intent == "clarify" and re.fullmatch(rules.group_unclear_reference, question.strip())
    )


def clarification_issue(body: str, rules: GatesConfig) -> bool:
    text = re.sub(rules.group_target_claim, "", body)
    return bool(
        re.search(rules.group_unverified_assert, text)
        and not re.search(rules.conversation_hedge, text)
        and not re.search(rules.public_uncertain, text)
        and not re.search(rules.group_question, text)
        and not re.search(rules.echo_redefinition, text)
    )


def clarification_reply() -> str:
    return "光看这句我还真猜不准。前面在说什么呀？"
