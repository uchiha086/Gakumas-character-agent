"""Resolve one adjacent, same-speaker follow-up. Never expose a previous query to a provider."""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import EvidenceLedger, GroupContext
from backend.engine.shared.protocols import SessionStoreProtocol


def image_statuses(ledger: EvidenceLedger, cfg: RuntimeConfig) -> list[str]:
    result = []
    for idx, image in enumerate(ledger.images):
        if image.origin == "recent":
            continue
        status = image.research_status
        if status == "searched" and (idx in ledger.decision.excluded_images or not image.research
                                     or re.search(cfg.gates.web_weak_answer, image.research)):
            status = "inconclusive"
        result.append(status)
    return result


async def followup_action(
    store: SessionStoreProtocol, sid: str, turn: int, question: str, group: GroupContext | None,
    now: datetime, cfg: RuntimeConfig,
) -> str:
    rules = cfg.gates
    if re.search(rules.social_repair, question):
        return "repair"
    if re.search(rules.social_decline, question):
        return ""
    for intent, pattern in (("congratulate", rules.social_congrats), ("wish", rules.social_wish),
                            ("comfort", rules.social_comfort)):
        if re.search(pattern, question):
            return intent
    if re.search(rules.followup_cheer, question):
        return "encourage"
    usage = bool(re.fullmatch(rules.term_usage, question))
    load_failure = bool(re.search(rules.image_failure_query, question))
    challenge = bool(re.search(rules.followup_challenge, question))
    event = bool(re.search(rules.followup_event, question) and re.fullmatch(rules.followup_title, question))
    if not (challenge or event or load_failure or usage) or not turn:
        return ""
    previous = await store.get_trace_by_turn(sid, turn)
    if (not previous or previous.session_id != sid or previous.turn_index != turn
            or previous.aborted or previous.dry_run):
        return ""
    prior = previous.group_context
    if group and group.mode == "group":
        if (not prior or prior.mode != "group" or not group.speaker_id or not group.group_scope
                or prior.speaker_id != group.speaker_id or prior.group_scope != group.group_scope):
            return ""
    elif prior and prior.mode == "group":
        return ""
    stamp = previous.timestamp
    age = (now - stamp.replace(tzinfo=stamp.tzinfo or now.tzinfo)).total_seconds()
    if not 0 <= age <= cfg.pipeline.understanding.topic_ttl:
        return ""
    audit = previous.rag_retrieval.retrieval_status.get("research", {})
    if usage:
        if audit.get("followup") == "term_lookup" and audit.get("delivered"):
            return "term_usage"
        return ""
    if load_failure and previous.has_image:
        states = audit.get("image_statuses", [])
        if len(states) == 1 and str(states[0]).startswith("unreadable"):
            if states[0] == "unreadable:format":
                return "failed_format_explain"
            return failed_image_action(states[0])
        return ""
    if challenge:
        if previous.has_image:
            states = audit.get("image_statuses", [])
            if len(states) == 1 and str(states[0]).startswith("unreadable:"):
                return "image_unreadable"
            if len(states) == 1 and states[0] in {
                "searched", "inconclusive", "cached", "skipped_photo", "skipped", "unavailable", "unverified", "unreadable"
            }:
                return "image_" + str(states[0])
            return "image_unknown"
        if audit.get("searched"):
            # Coverage can qualify a fresh search, never establish that one occurred.
            active = {"guide", "balanced", "enforce"}
            if cfg.pipeline.web_search.reliability_mode in active:
                evidence = audit.get("reliability")
                if (isinstance(evidence, dict) and evidence.get("mode") in active
                        and evidence.get("coverage", "not_checked") not in {"full", "not_checked"}):
                    return "previous_inconclusive"
            return "previous_web" if audit.get("delivered") else "previous_inconclusive"
        if any(item.get("cache") for item in audit.get("rounds", [])):
            return "previous_cached"
        if audit.get("attempted") or "searched" not in audit:
            return "previous_unknown"
        return "previous_not_searched"
    if (audit.get("state") != "inconclusive" or not audit.get("attempted")
            or audit.get("mode") == "public_followup" or previous.has_image):
        return ""
    # Require a shared explicit entity as well as a new event keyword.
    # Compare locally only. The outbound text will be the current title alone.
    old = unicodedata.normalize("NFKC", previous.user_input.split("\n")[0]).casefold()
    new = unicodedata.normalize("NFKC", question).casefold()
    if new in old or not cfg.pipeline.understanding.enabled or not cfg.pipeline.understanding.web_planning:
        return ""
    span = cfg.pipeline.web_search.min_salient_bigrams_for_lookup + 1
    for word in re.findall(r"[\w]+", re.sub(rules.followup_event, " ", new)):
        if any(word[i:i+span] in old for i in range(len(word)-span+1)):
            return "retry_event"
    return ""


def failed_image_action(status: str) -> str:
    code = status.partition(":")[2]
    if code in {"format", "pixels", "size", "decode", "timeout"}:
        return "failed_" + code
    return "failed_review"
