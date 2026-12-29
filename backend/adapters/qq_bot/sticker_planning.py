"""Plan a sticker from the final moderated QQ segments, independent of transport."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from backend.adapters.qq_bot.sticker_context import PreparedContext, prepare_context
from backend.adapters.qq_bot.sticker_emotion import group_cue, group_safe, prefer_first
from backend.adapters.qq_bot.sticker_policy import (
    Cue,
    auto_tags,
    recent_sticker_context,
    reply_sticker_cue,
    safe_reply_context,
    unsafe_context,
)
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import TurnTrace

if TYPE_CHECKING:
    from backend.adapters.qq_bot.bridge import QQBotBridge, _QueuedMessage


@dataclass(frozen=True)
class Plan:
    cue: Cue
    expression: str
    context: PreparedContext | None
    first: bool = False


def _own_text(bridge: QQBotBridge, item: _QueuedMessage, cfg: RuntimeConfig) -> bool:
    """A nickname, a copied excerpt or a quoted instruction is never identity evidence."""
    msg = item.msg
    if not msg.ref_msg_idx or item.interaction_target or len(msg.msg_elements) > 1:
        return False
    if item.quote_author_id and item.quote_author_id != msg.room_bot_id(bridge._self_bot_id):
        return False
    history = recent_sticker_context(cfg, item.group_recent)
    refs = [row for row in history if row.matches_reference(msg.ref_msg_idx)]
    if len(refs) != 1 or not refs[0].is_self or refs[0].source != "delivered":
        return False
    text = refs[0].content.strip()
    if not text or unsafe_context(cfg, text) or not group_safe(cfg, text):
        return False
    if msg.msg_elements:
        element = msg.msg_elements[0]
        if (element.get("attachments") or element.get("msg_elements") or element.get("ark")
                or not item.reply_to_excerpt):
            return False
    return not item.reply_to_excerpt or item.reply_to_excerpt.strip() == text


def _meme(item: _QueuedMessage, trace: TurnTrace, cfg: RuntimeConfig) -> bool:
    """Only a current, captioned, playful share. The caption never enters a picker."""
    if (
        not trace.has_image or len(item.attachments) != 1 or len(item.msg.attachments) != 1
        or item.msg.msg_elements or item.msg.mentions or item.msg.raw_mentions
        or trace.image_research_available or trace.image_research_used
    ):
        return False
    image = item.attachments[0]
    if item.original_text:
        playful = bool(item.playful_mode and re.search(cfg.gates.sticker_play, item.original_text))
    else:
        playful = bool(
            item.audit.social and item.audit.social.reason == "image_share"
            and re.search(cfg.gates.sticker_meme_visual, image.parts.subject)
        )
    return bool(
        playful and image.origin == "current" and image.parts.subject and not image.research
        and not image.research_status.startswith("unreadable")
        and not image.comparison and not unsafe_context(cfg, image.parts.public)
        and not re.search(cfg.gates.sticker_meme_avoid, image.visual)
        and not re.search(cfg.gates.sticker_group_serious, image.visual)
        and not any(re.search(p, image.visual) for p in cfg.gates.pre_gate.prompt_injection_patterns)
    )


async def plan_reply(
    bridge: QQBotBridge, item: _QueuedMessage, char: str, reply: str, expression: str,
    trace: TurnTrace | None, available: set[str],
) -> Plan | str:
    """A reason means abstain. All newly admitted contexts stay entirely local."""
    msg = item.msg
    cfg = bridge.assets.get_config()
    opt = cfg.pipeline.stickers
    group = msg.channel_type == "group" and opt.group_expression_enabled
    if item.fact_check_mode or (trace and trace.group_context and trace.group_context.fact_check_mode):
        return "context"
    inferred = bool(item.interaction_target and not item.quote_author_id)
    quoted = bool(msg.ref_msg_idx or msg.message_type == 103
                  or ((item.reply_to_excerpt or (trace and trace.has_quote)) and not inferred))
    image = bool(item.attachments or msg.attachments or (trace and trace.has_image))
    if (
        item.recent_images or item.image_reference_missing or item.pending_image or msg.ark_data
        or msg.message_type == 101 or (msg.msg_elements and not quoted)
    ):
        return "media_context"
    if quoted and (not group or not trace or image or not _own_text(bridge, item, cfg)):
        return "quote_guard"
    if image and (not group or not trace or not _meme(item, trace, cfg)):
        return "unverified_image"
    local_only = quoted or image
    if trace:
        post = trace.post_gate
        if (
            not post.passed or post.used_fallback or post.used_moderation_fallback
            or trace.streaming_buffer_gate.post_flush_violation or post.evidence_gate_triggered
            or trace.pre_gate.get("deflect_in_character") or trace.dry_run or trace.aborted
            or post.decision == "hard"
        ):
            return "guard"
        if (trace.has_web_research or trace.search_query_sent or trace.search_sources
                or trace.image_research_used or trace.image_research_delivered):
            return "search_guard"
        if trace.search_status not in {"not_requested", ""}:
            # "excluded" also covers privacy exclusions. Never send such turns to a picker.
            if not (group and trace.search_status == "skipped" and trace.group_context
                    and trace.search_reason in {"excluded", "social", "opinion", "local_event", "disabled"}):
                return "search_guard"
            local_only = True
        expression = trace.streaming_buffer_gate.expr_parsed or expression
    text = item.original_text or item.clean_text
    if bridge.safety_filter.check(text)[0]:
        return "guard"
    context = await prepare_context(bridge, item, char, reply, trace, local_image=image)
    if context.reason:
        return context.reason
    text, answer = context.text, context.reply
    if not safe_reply_context(cfg, text, answer):
        return "guard"
    if group and trace:
        reader = trace.rag_retrieval.retrieval_status.get("understanding") or {}
        if not isinstance(reader, dict):
            reader = {}
        if (reader.get("knowledge_gap") or reader.get("clarify_required")
                or reader.get("web_hint") in {"private", "public_info", "needs_entity", "image_review"}
                or reader.get("model_target") == "other"):
            return "unsafe_context"
        if not group_safe(cfg, text, answer):
            return "unsafe_context"
        reacting = (
            reader.get("status") == "ok" and reader.get("intent") == "chat"
            and reader.get("participation") == "react" and reader.get("confidence") in {"medium", "high"}
        )
        precise = group_cue(
            cfg, text, answer, expression, available, multi=context.multi, reacting=reacting,
        )
        if precise:
            if image and (precise.tag not in {"大笑", "惊喜", "夸赞", "庆祝"}
                          or re.search(cfg.gates.sticker_meme_avoid, answer)):
                return "no_cue"
            first = not image and not quoted and prefer_first(precise, expression, reacting=reacting)
            return Plan(precise, expression, None, first)
        if re.search(cfg.gates.sticker_relief, answer):
            return "no_cue"
    fallback = reply_sticker_cue(
        cfg, text, answer, expression, item.group_recent, msg.actor_openid, available
    )
    if local_only:
        if image or context.multi or not fallback or fallback.tag not in auto_tags(
            cfg, text, answer, available, multi=context.multi
        ):
            return "no_cue"
        return Plan(fallback, expression, None)
    cue = fallback or Cue("", bool(re.search(cfg.gates.sticker_strong, text + "\n" + answer)))
    return Plan(cue, expression, context)
