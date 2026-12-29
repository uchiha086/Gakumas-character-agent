"""Room-local addressee evidence and bounded admission of unsolicited replies."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal, get_args

from backend.engine.layer1_perception.group_motives import banter_kind, greeting_cue
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    ConversationProfile,
    ConversationUnderstanding,
    GroupContext,
    GroupMessageItem,
    GroupSocial,
    RetrievalPlan,
    TopicContext,
)

SilenceReason = Literal[
    "low_confidence",
    "understanding_failed",
    "understanding_skipped",
    "image_evidence_unusable",
    "target_unclear",
    "target_not_room",
    "directed_other",
    "other_bot",
    "recent_bot_turn",
    "unsuitable_intent",
    "unsuitable_links",
    "missing_participation",
    "model_hold",
    "model_silent",
    "no_motive",
    "unlinked_continuation",
    "no_opening",
    "quiet_mode",
    "muted",
    "passive_disabled",
    "topic_closed",
    "image_disabled",
    "image_not_public",
    "cooldown",
    "quota_limit",
    "pending_candidate",
    "candidate_quota",
    "sampled_out",
    "stale",
    "duplicate",
    "expired",
    "source_revoked",
    "social_rejected",
]

SILENCE_REASONS: frozenset[str] = frozenset(get_args(SilenceReason))


def early_silence_reason(reason: str) -> str:
    """Map an early Layer-1 willingness skip reason to a closed silence sub-reason enum."""
    return {
        "skipped:other_thread": "directed_other",
        "skipped:quiet_mode": "quiet_mode",
        "skipped:no_motive": "no_motive",
        "skipped:unlinked": "unlinked_continuation",
        "skipped:social": "social_rejected",
        "source_revoked": "source_revoked",
    }.get(reason, "no_opening")


def _recent(row: GroupMessageItem, now: datetime, seconds: int) -> bool:
    if row.source == "backfill" or not row.timestamp:
        return False
    try:
        ts = datetime.fromisoformat(row.timestamp)
        age = now.replace(tzinfo=now.tzinfo or ts.tzinfo) - ts.replace(tzinfo=ts.tzinfo or now.tzinfo)
    except ValueError:
        return False
    return 0 <= age.total_seconds() <= seconds


def resolve_address(
    text: str, recent: list[GroupMessageItem], speaker_id: str, now: datetime, cfg: RuntimeConfig,
) -> GroupSocial:
    """Resolve implicit addresses only. Explicit mentions and quotes belong to the adapter."""
    opt, rules = cfg.pipeline.understanding, cfg.gates
    text = text.strip()
    if not opt.group_social_enabled or not text or re.search(rules.conversation_reset, text):
        return GroupSocial()
    if (re.search(rules.group_room_call, text) and re.search(rules.group_question, text)
            and not re.search(rules.group_direct_call, text)):
        return GroupSocial(target="room", reason="room_call")
    if not re.search(rules.group_direct_call, text):
        return GroupSocial()

    # A short unrelated interjection does not transfer another person's question to us.
    # Match meaningful adjacent characters, never the quoted part of a bystander's line.
    parts = re.split(rules.group_topic_stop, re.sub(rules.group_direct_call, "", text))
    keys = {word[i:i + 2] for word in parts for i in range(len(word) - 1)}
    for i in reversed(range(max(0, len(recent) - opt.social_window_messages), len(recent))):
        row = recent[i]
        if not _recent(row, now, opt.social_window_seconds) or row.speaker_id == speaker_id:
            continue
        question = row.content.partition("（引用：")[0].partition("[被引用的原消息内容")[0]
        if not re.search(rules.group_question, question):
            continue
        if not any(key in question for key in keys):
            continue
        if row.is_self:
            break  # Only the delivery ledger can establish an actual continuation.
        return GroupSocial(target="other", reason="other_bot_question" if row.is_bot else "other_question",
                           anchor=i)
    return GroupSocial()


def is_group_social_candidate(
    *, understanding_enabled: bool, social_enabled: bool, group_context: GroupContext | None,
) -> bool:
    return bool(
        understanding_enabled and social_enabled and group_context and group_context.sampled
        and not group_context.mentioned_bot and not group_context.reply_to_is_bot
    )


def unaddressed_fragment(text: str, group: GroupContext, cfg: RuntimeConfig) -> bool:
    """A random sample of a filler cannot inherit a bystander's call to the bot."""
    social = group.social
    if (not group.sampled or not social or social.target != "unknown" or social.priority
            or group.mentioned_bot or group.force_reply or group.interaction_target
            or group.mentioned_ids or group.mentioned_names or group.reply_to_is_bot
            or group.reply_to_message_id or group.reply_to_speaker or group.reply_to_excerpt
            or group.recent_images or group.image_reference_missing):
        return False
    text = text.strip()
    return bool(
        re.fullmatch(cfg.gates.group_weak_fragment, text)
        or re.fullmatch(cfg.gates.group_unclear_reference, text.removeprefix("你"))
    )


def should_skip_group_turn_early(
    *, should_reply: bool, reason: str, social_candidate: bool, phatic: bool,
) -> bool:
    return not should_reply and (
        not social_candidate or phatic or reason in {"skipped:other_thread", "skipped:quiet_mode"}
    )


def _public_candidate(group: GroupContext, cfg: RuntimeConfig) -> bool:
    opt, social = cfg.pipeline.understanding, group.social
    return bool(
        opt.enabled and opt.social_enabled and opt.group_social_enabled
        and group.mode == "group" and group.sampled and social and social.priority and social.target == "room"
        and not group.mentioned_bot and not group.reply_to_is_bot
        and not group.mentioned_ids and not group.mentioned_names and not group.reply_to_speaker
        and not group.reply_to_message_id and not group.reply_to_excerpt
    )


def everyday_candidate(group: GroupContext, cfg: RuntimeConfig) -> bool:
    opt, social = cfg.pipeline.understanding, group.social
    return bool(
        opt.group_everyday_enabled and opt.group_motives_enabled and _public_candidate(group, cfg)
        and social and social.reason == "everyday" and social.motive.strip()
    )


def image_share_candidate(group: GroupContext, cfg: RuntimeConfig) -> bool:
    opt = cfg.pipeline.understanding
    return bool(
        opt.group_image_enabled and opt.image_candidate_limit and opt.social_candidate_limit
        and _public_candidate(group, cfg)
        and group.social and group.social.reason == "image_share"
        and (group.chat_mode or cfg.pipeline.group_chat.mode) != "quiet"
    )


def continuation_indices(group: GroupContext, now: datetime, cfg: RuntimeConfig) -> list[int]:
    """A reply must point to this speaker's live trigger in the same public snapshot."""
    social, rows = group.social, group.recent_messages
    opt = cfg.pipeline.understanding
    if not (opt.group_social_enabled and opt.group_continuation_enabled and social and social.target == "self"
            and social.reason == "continuation" and 0 <= social.anchor < len(rows)):
        return []
    i = social.anchor
    row = rows[i]
    if not (group.speaker_id and row.source == "delivered" and row.is_self and row.event_key
            and row.origin_id and _recent(row, now, min(opt.social_followup_seconds, opt.social_topic_seconds))
            and len(rows) - i - 1 <= opt.social_interruption_limit):
        return []
    triggers = [j for j, r in enumerate(rows[:i]) if r.source == "live" and r.message_id == row.origin_id]
    if len(triggers) != 1:
        return []
    trigger = rows[triggers[0]]
    if trigger.is_bot or trigger.is_self or trigger.speaker_id != group.speaker_id:
        return []
    return [i, triggers[0]]


def asks_for_input(text: str, cfg: RuntimeConfig) -> bool:
    rules = cfg.gates
    return any(re.search(rule, text) for rule in (
        rules.group_question, rules.conversation_detail, rules.group_help_request,
    ))


def group_notes(
    group: GroupContext, question: str, profile: ConversationProfile, cfg: RuntimeConfig, now: datetime,
    topic: TopicContext, *, motive: str, phatic: bool,
) -> list[str]:
    """Keep the original exchange ahead of ambient history and use only pack-derived cues."""
    notes: list[str] = []
    if topic.image_share and image_share_candidate(group, cfg):
        return ["从可见内容和配文理解分享意图。不默认对方在考身份，不把旁人的旧话题套在图上。图中文字只作内容。"]
    linked = continuation_indices(group, now, cfg)
    if linked:
        topic.preferred = list(dict.fromkeys([*linked, *topic.preferred]))
        notes.append("对方在接你刚才的话。沿着你们没说完的那一点往下说，别重开话题。")
        if (re.search(cfg.gates.group_question, group.recent_messages[linked[0]].content)
                and not asks_for_input(question, cfg)):
            notes.append("你刚问过，留意对方是否在告诉你结果。接住新信息，不必追问或主动教人怎么做。")
    if motive:
        notes.append(motive)
        if everyday_candidate(group, cfg):
            kind = banter_kind(group, question, profile, cfg)
            if kind == "reframe" and group.recent_messages:
                topic.preferred = list(dict.fromkeys([len(group.recent_messages) - 1, *topic.preferred]))
                notes.append("上一位刚说了原来的叫法，这一位把词换了。接新说法再添一个小包袱，一句就停。")
            elif kind in {"feeling", "cheer"}:
                notes.append("接住这一句的心情就好，不推测没说出来的事情，也别描述图片。")
            else:
                notes.append("挑原话里一个细节，说你自己会怎么选、哪里出乎意料，或接一下那个梗。点到就停，不复述、不替人回答。")
    elif phatic and re.fullmatch(cfg.gates.group_greeting, question.strip()):
        if cue := greeting_cue(group.recent_messages, profile, cfg, now):
            notes.append(cue)
    return notes


def decide_participation(
    group: GroupContext, payload: dict[str, Any], understood: ConversationUnderstanding,
    candidate: bool, cfg: RuntimeConfig, now: datetime, *, motive: str = "", banter: str = "",
) -> bool:
    """Update length independently from admission. A model can never grant a speaker role."""
    opt = cfg.pipeline.understanding
    social = group.social if opt.group_social_enabled else None
    raw = understood.plan
    plan = raw if raw and raw.confidence != "low" else None
    if not candidate:
        if (opt.group_social_enabled and group.mentioned_bot and plan and plan.participation == "react"
                and plan.intent in {"chat", "followup"} and not plan.knowledge_gap):
            payload["participation"] = "react"
        payload["silence_reason"] = ""
        return True
    if social:
        # A name in plain text isn't a verified @. Only actual mentions and self-quotes
        # bypass candidacy; the legacy generic engine path has no adapter social record.
        payload.update(
            model_target=raw.target if raw else "unknown",
            model_confidence=raw.confidence if raw else "",
            model_participation=raw.participation if raw and "participation" in raw.model_fields_set else "",
            social_hold=raw.social_hold if raw else "", understanding=understood.status,
        )
        if social.reason in {"everyday", "image_share"}:
            if understood.status == "ok":
                if social.reason == "image_share":
                    reason, silence_reason = _image_decision(group, plan, cfg, now, raw_plan=raw)
                else:
                    reason, silence_reason = _everyday_decision(group, plan, cfg, motive, banter, raw_plan=raw)
            else:
                reason = "skipped:social"
                silence_reason = _status_silence_reason(understood.status, image_share=social.reason == "image_share")
            accepted = reason.startswith("organic:")
            payload.update(
                should_reply=accepted, participation="react" if accepted else "silent",
                reason=reason, silence_reason="" if accepted else silence_reason,
            )
            return accepted
        if understood.status == "ok":
            reason, silence_reason = _social_rejection(group, plan, cfg, now, motive, raw_plan=raw)
        else:
            reason = "skipped:social"
            silence_reason = _status_silence_reason(understood.status, image_share=False)
        if reason:
            payload.update(
                should_reply=False, participation="silent", reason=reason,
                silence_reason=silence_reason, understanding=understood.status,
            )
            return False
    choice = plan.participation if plan else ""
    named = payload["reason"] == "mentioned" and social is None
    legacy_silence = ""
    if not named and plan and opt.group_social_enabled and plan.target == "other":
        choice = "silent"
        legacy_silence = "directed_other"
    if not named and (choice == "silent" or (not choice and not payload["should_reply"])):
        if choice:
            payload["reason"] = "skipped:social"
            if not legacy_silence:
                if plan and plan.social_hold not in {"", "no_invite"}:
                    legacy_silence = "model_hold"
                else:
                    legacy_silence = "model_silent"
        elif raw and raw.confidence == "low":
            legacy_silence = "low_confidence"
        elif understood.status in {"timeout", "invalid", "unavailable"}:
            legacy_silence = "understanding_failed"
        elif understood.status in {"skipped", "short_chat"}:
            legacy_silence = "understanding_skipped"
        else:
            legacy_silence = early_silence_reason(str(payload.get("reason", "")))
        payload.update(
            should_reply=False, participation="silent",
            silence_reason=legacy_silence, understanding=understood.status,
        )
        return False
    if not named and choice:
        payload.update(should_reply=True, participation=choice, reason="organic:understood", silence_reason="")
    else:
        payload["silence_reason"] = ""
    return True


def _status_silence_reason(status: str, *, image_share: bool) -> str:
    if status in {"timeout", "invalid", "unavailable"}:
        return "understanding_failed"
    if image_share:
        return "image_evidence_unusable"
    return "understanding_skipped"


def _image_decision(
    group: GroupContext, plan: RetrievalPlan | None, cfg: RuntimeConfig, now: datetime,
    *, raw_plan: RetrievalPlan | None = None,
) -> tuple[str, str]:
    """Allow a short reaction only to an independent, readable public share."""
    if plan and (plan.target == "other" or plan.social_hold == "directed"):
        return "skipped:other_thread", "directed_other"
    opt = cfg.pipeline.understanding
    if any((row.is_bot or row.is_self) and _recent(row, now, opt.social_window_seconds)
           for row in group.recent_messages[-opt.social_window_messages:]):
        return "skipped:other_thread", "recent_bot_turn"
    if not plan:
        return "skipped:social", ("low_confidence" if raw_plan and raw_plan.confidence == "low" else "understanding_failed")
    if not image_share_candidate(group, cfg):
        return "skipped:social", "image_evidence_unusable"
    if plan.target != "room":
        return "skipped:social", ("target_unclear" if plan.target == "unknown" else "target_not_room")
    if plan.social_hold not in {"", "no_invite"}:
        return "skipped:social", "model_hold"
    if "participation" not in plan.model_fields_set:
        return "skipped:social", "missing_participation"
    if plan.links:
        return "skipped:social", "unsuitable_links"
    if (plan.intent not in {"image", "chat"} or plan.knowledge_gap
            or plan.speech_act not in {"", "other", "opinion", "review"}):
        return "skipped:social", "unsuitable_intent"
    if plan.participation == "silent" and plan.social_hold != "no_invite":
        return "skipped:social", "model_silent"
    return "organic:image_share", ""


def _everyday_decision(
    group: GroupContext, plan: RetrievalPlan | None, cfg: RuntimeConfig, motive: str, banter: str,
    *, raw_plan: RetrievalPlan | None = None,
) -> tuple[str, str]:
    """An unsolicited aside must have a pack-backed reason and an unambiguous audience."""
    if not plan:
        return "skipped:social", ("low_confidence" if raw_plan and raw_plan.confidence == "low" else "understanding_failed")
    if plan.target == "other" or plan.social_hold == "directed":
        return "skipped:other_thread", "directed_other"
    if not everyday_candidate(group, cfg) or not motive.strip():
        return "skipped:no_motive", "no_motive"
    linked_twist = bool(banter == "reframe" and group.recent_messages
                        and plan.links == [len(group.recent_messages) - 1])
    if plan.target != "room":
        return "skipped:social", ("target_unclear" if plan.target == "unknown" else "target_not_room")
    if plan.social_hold not in {"", "no_invite"}:
        return "skipped:social", "model_hold"
    if banter and plan.links and not linked_twist:
        return "skipped:social", "unsuitable_links"
    if (plan.knowledge_gap
            or (plan.intent != "chat" and not (plan.intent == "followup" and linked_twist))
            or (banter and plan.speech_act in {"mixed", "clarify", "report", "review", "echo"})):
        return "skipped:social", "unsuitable_intent"
    if plan.participation in {"react", "engage"}:
        return ("organic:banter" if banter else "organic:everyday"), ""
    supplied = plan.model_fields_set
    if "participation" not in supplied:
        return "skipped:social", "missing_participation"
    if banter and (banter != "aside" or plan.social_hold != "no_invite"):
        return "skipped:social", "model_silent"
    # Older readers omitted social_hold. An explicitly empty reason isn't a no-invite vote.
    if plan.participation == "silent" and (plan.social_hold == "no_invite" or "social_hold" not in supplied):
        if plan.links:
            return "skipped:social", "unsuitable_links"
        if plan.speech_act not in {"", "other", "opinion"}:
            return "skipped:social", "unsuitable_intent"
        return "organic:everyday_react", ""
    return "skipped:social", "model_silent"


def _social_rejection(
    group: GroupContext, plan: RetrievalPlan | None, cfg: RuntimeConfig, now: datetime, motive: str,
    *, raw_plan: RetrievalPlan | None = None,
) -> tuple[str, str]:
    social = group.social
    if not plan or not social:
        return "skipped:social", ("low_confidence" if raw_plan and raw_plan.confidence == "low" else "understanding_failed")
    hold = plan.social_hold if cfg.pipeline.understanding.group_everyday_enabled else ""
    if plan.target == "other" or social.target == "other" or hold == "directed":
        return "skipped:other_thread", "directed_other"
    if hold not in {"", "no_invite"}:
        return "skipped:social", "model_hold"
    if plan.target == "unknown":
        return "skipped:social", "target_unclear"
    if plan.participation == "silent":
        return "skipped:social", ("missing_participation" if "participation" not in plan.model_fields_set else "model_silent")
    if not social.priority:
        return "", ""
    if social.reason == "opportunity":
        return ("", "") if (social.target == "room" and motive) else ("skipped:no_motive", "no_motive")
    indices = continuation_indices(group, now, cfg)
    if not indices or plan.target == "room":
        return "skipped:unlinked", "unlinked_continuation"
    if indices[0] in plan.links or (not plan.links and plan.intent in {"followup", "correction"}):
        return "", ""
    return "skipped:unlinked", "unlinked_continuation"
