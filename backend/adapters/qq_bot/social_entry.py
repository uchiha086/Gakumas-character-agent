"""Choose one QQ group path before either reactions or model generation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from backend.adapters.qq_bot.group_social import Decision, is_group_stop
from backend.adapters.qq_bot.message_content import ParsedQQMessage
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.engine.layer1_perception.group_motives import (
    image_share_open,
    select_everyday,
    select_motive,
)
from backend.engine.shared.models import GroupMessageItem, GroupSocial

if TYPE_CHECKING:
    from backend.adapters.qq_bot.bridge import QQBotBridge, _QueuedMessage


def is_self_bot_author(bridge: QQBotBridge, msg: QQIncomingMessage) -> bool:
    actor = msg.actor_openid.strip()
    if not actor:
        return False
    room_self = msg.room_bot_id(bridge._self_bot_id)
    return actor in {x for x in (bridge._self_bot_id, room_self) if x}


def is_bot_author(bridge: QQBotBridge, msg: QQIncomingMessage) -> bool:
    return bool(msg.author_is_bot or msg.actor_openid in bridge._known_bot_openids)


def social_current(bridge: QQBotBridge, item: _QueuedMessage, char: str) -> bool:
    """Recheck volatile permission and addressee evidence after any async work."""
    if not bridge.ticket_current(item):
        return False
    msg = item.msg
    if msg.channel_type != "group":
        return True
    room = msg.group_openid
    if (
        not bridge.config.reply_enabled
        or is_self_bot_author(bridge, msg)
        or (is_bot_author(bridge, msg) and (not msg.mentioned or item.random_trigger))
        or not bridge.social.current(item.audit, item.session_id, room, char)
    ):
        return False
    if not item.random_trigger:
        return True
    cfg = bridge.assets.get_config()
    hint = item.audit.social
    if not bridge.config.random_reply_enabled:
        return False
    if cfg.pipeline.group_chat.mode == "quiet" and not (hint and hint.reason in {"called", "quoted_self"}):
        return False
    history = list(bridge._group_history.get(room, ()))
    if item.prepend_attempted:
        # Only this reply's confirmed leading image is part of our own turn.
        # A different speaker interrupting during the upload still closes the opening.
        history = [m for m in history if not (m.is_self and m.event_key == item.audit.key + ".prepend")]
    if hint and hint.priority:
        if hint.reason == "image_share" and not bridge.config.vision_enabled:
            return False
        if not bridge.social.still_open(msg, item.audit, history, cfg):
            return False
        if hint.reason in {"opportunity", "everyday"}:
            # An earlier speaker can be identified as a bot while generation is in flight.
            idx = next(i for i, row in enumerate(history) if row.event_key == item.audit.key)
            select = select_everyday if hint.reason == "everyday" else select_motive
            return hint.motive == select(
                item.clean_text, history[:idx], bridge.assets.get_conversation_profile(char), cfg,
                target="room", now=msg.received_at, speaker_id=msg.actor_openid,
            )
    elif hint:
        # The live room can move on while the reader or generator is running.
        # Explicit calls retain their own stop handling. Reactions and repeats
        # have separate admission and delivery checks.
        if (hint.reason not in {"called", "quoted_self", "continuation"} and not msg.simulated
                and not item.repeat and not item.reaction_only):
            return bridge.social.still_open(msg, item.audit, history, cfg)
        for row in reversed(history):
            if row.event_key == item.audit.key:
                break
            if row.speaker_id == msg.actor_openid and is_group_stop(row.content, cfg):
                return False
    return True


def choose_path(
    bridge: QQBotBridge,
    msg: QQIncomingMessage,
    parsed: ParsedQQMessage,
    recent: list[GroupMessageItem],
    audit: Decision,
    session: str,
    char: str,
    quoted_self: bool,
    *,
    repeat: bool = False,
) -> tuple[str, str]:
    """Skip means silence at *all* exits, including native and solo reactions."""
    cfg = bridge.assets.get_config()
    opt = cfg.pipeline.understanding
    enabled = opt.enabled and opt.social_enabled
    room = msg.group_openid
    text = parsed.image_text if parsed.images else parsed.text
    if not bridge.config.reply_enabled:
        bridge.social.close_room(room)
        audit.skip("muted")
        return "", ""
    if is_self_bot_author(bridge, msg) or (not msg.mentioned and is_bot_author(bridge, msg)):
        audit.social = GroupSocial(target="other", reason="bot_author")
        audit.skip("bot_author")
        return "", ""
    name = bridge.assets.get_character_card(char).name
    directed = bool(msg.mentions or msg.raw_mentions or ((msg.ref_msg_idx or parsed.quote_excerpt) and not quoted_self))
    named = any(token and token in text for token in (name, name[-2:]))
    if enabled and opt.group_social_enabled:
        plan = bridge.social.route(
            audit, msg, session, text, recent, cfg, bridge.assets.get_conversation_profile(char),
            quote_self=quoted_self, directed=directed, named=named,
        )
        if plan.target == "other" or plan.reason == "ambiguous":
            audit.skip(plan.reason)
            return "", ""
    if msg.mentioned:
        tag = bridge.stickers.explicit(msg, text, recent)
        audit.mark("selected", "mentioned", "sticker" if tag else "text")
        return ("request" if tag else "text"), tag

    if not bridge.config.random_reply_enabled:
        audit.skip("passive_disabled")
        return "", ""
    if repeat:
        return "repeat", ""
    priority = bool(audit.social and audit.social.priority)
    everyday = False
    shared_image = False
    if enabled:
        if cfg.pipeline.group_chat.mode == "quiet" and not (quoted_self or named):
            audit.skip("quiet")
            return "", ""
        if audit.social and not (quoted_self or named) and is_group_stop(text, cfg):
            audit.skip("end")
            return "", ""
        if parsed.images and audit.social and not (quoted_self or named or directed):
            if not (bridge.config.vision_enabled and opt.group_image_enabled and opt.image_candidate_limit):
                audit.skip("image_disabled")
                return "", ""
            if (not msg.actor_openid or not msg.msg_id or msg.simulated or msg.ref_msg_idx
                    or parsed.quote_lines or parsed.extra_notes or msg.ark_data or msg.message_type == 103
                    or any(im.origin != "current" or not im.url for im in parsed.images)
                    or bridge.safety_filter.check(text)[0]
                    or not image_share_open(text, recent, cfg, msg.received_at, msg.actor_openid)):
                audit.skip("image_not_public")
                return "", ""
            # Lightweight throttling: avoid narrating back-to-back bare image/meme dumps
            # right after we already replied to a previous message.
            if (
                not parsed.image_text
                and len(recent) >= 2
                and recent[-1].is_self
                and recent[-2].source == "live"
                and not recent[-2].is_bot
                and "[附带" in recent[-2].content
            ):
                audit.skip("image_burst")
                return "", ""
            audit.social = GroupSocial(target="room", reason="image_share", priority=True)
            priority = shared_image = True
        # Promote only plain, public remarks. Never interpret a forwarded command,
        # private detail, quoted material or attachment as an invitation to join.
        if (
            opt.group_everyday_enabled and opt.group_motives_enabled and opt.everyday_candidate_limit
            and audit.social and audit.social.target in {"unknown", "room"}
            and not priority and not directed and not named and not quoted_self
            and msg.actor_openid and msg.msg_id and not msg.simulated
            and not (parsed.images or parsed.quote_lines or parsed.extra_notes or msg.ark_data or msg.msg_elements
                     or msg.attachments or msg.message_type in {101, 103})
            and not bridge.safety_filter.check(text)[0]
        ):
            motive = select_everyday(
                text, recent, bridge.assets.get_conversation_profile(char), cfg,
                target=audit.social.target, now=msg.received_at, speaker_id=msg.actor_openid,
            )
            if motive:
                audit.social = GroupSocial(target="room", reason="everyday", motive=motive, priority=True)
                priority = everyday = True
        known = any(e.name_zh and e.name_zh in text for e in bridge.assets.get_world_canon().entities)
        # Adjacency alone is weak evidence when the previous turn was for another member.
        last = recent[-1] if recent else None
        adjacent = not opt.group_social_enabled or bool(
            last and last.is_self and last.origin_id and any(
                row.message_id == last.origin_id and row.speaker_id == msg.actor_openid
                and row.source == "live" and not row.is_bot for row in recent[:-1]
            )
        )
        chosen = bridge._participation.choose(
            room, text, recent, cfg, name,
            quoted_self=quoted_self, directed_elsewhere=directed, familiar=known,
            roll=bridge._rng(), priority=priority, adjacent=adjacent,
            linked=bool(audit.social and audit.social.reason == "continuation"),
        )
        detail = bridge._participation.last_decision
    else:
        chosen = bridge._rng() < bridge.config.random_reply_probability
        detail = "legacy"
    if chosen:
        if priority and not bridge.social.still_open(msg, audit, bridge._group_history.get(room, ()), cfg):
            audit.skip("stale")
            return "", ""
        if priority and not bridge.social.priority_available(room, cfg, everyday=everyday, image=shared_image, audit=audit):
            audit.skip("candidate_quota")
            return "", ""
        audit.mark("selected", "image_share" if shared_image else "everyday" if everyday else detail, "text")
        return "text", ""
    audit.skip(detail)
    if not priority and not directed and bridge.stickers.reaction_candidate(msg, text, recent):
        queue = bridge._queues.get(session)
        if (queue is None or queue.empty()) and session not in bridge._in_flight:
            audit.mark("selected", "reaction", "reaction")
            return "reaction", ""
    # A brief public celebration can receive a standalone picture without also
    # winning the much rarer ambient text draw. Never undo a policy refusal.
    if (enabled and opt.group_social_enabled and not priority and not directed and not named
            and not quoted_self and detail.startswith("sampled_out:")
            and opt.probabilities.get(detail.split(":", 1)[1], opt.passive_baseline) > 0
            and audit.social and audit.social.target in {"room", "unknown"}
            and not (parsed.images or parsed.quote_lines or parsed.extra_notes)
            and session not in bridge._in_flight and room not in bridge._group_in_flight
            and room not in bridge._pending_group_turns
            and (session not in bridge._queues or bridge._queues[session].empty())
            and bridge.stickers.solo_candidate(msg, text, recent)):
        audit.mark("selected", "solo", "sticker")
        return "solo", ""
    return "", ""
