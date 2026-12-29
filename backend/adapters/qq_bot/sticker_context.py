"""Prepare a small, identity-free view of the current conversation for sticker choice."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from backend.adapters.qq_bot.formatter import strip_reply_mentions
from backend.adapters.qq_bot.session_router import QQIncomingMessage, build_session_id
from backend.adapters.qq_bot.sticker_policy import recent_sticker_context, unsafe_context
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import TurnTrace

if TYPE_CHECKING:
    from backend.adapters.qq_bot.bridge import QQBotBridge, _QueuedMessage


@dataclass(frozen=True)
class PreparedContext:
    text: str = ""
    reply: str = ""
    history: list[dict[str, str]] = field(default_factory=list)
    multi: bool = False
    reason: str = ""


def _peer(index: int) -> str:
    names = "甲乙丙丁戊己庚辛壬癸"
    return "同伴" + (names[index] if index < len(names) else str(index + 1))


def _targets(bridge: QQBotBridge, msg: QQIncomingMessage) -> dict[str, str] | None:
    """Use platform identities, never aliases or matching display names, as proof."""
    if msg.raw_mentions and len(msg.raw_mentions) != len(msg.mentions):
        return None
    if not msg.mentions:
        return {}
    if msg.channel_type != "group" or not msg.mentioned:
        return None
    found: dict[str, str] = {}
    peers = 0
    for index, mention in enumerate(msg.mentions):
        oid = mention.openid
        if not oid or oid in found:
            return None
        is_self = oid == bridge._self_bot_id
        if msg.raw_mentions:
            raw = msg.raw_mentions[index]
            if (raw.get("id") or raw.get("member_openid") or raw.get("user_openid")) != oid:
                return None
            if "bot" in raw and raw["bot"] is not mention.is_bot:
                return None
            if "is_you" in raw:
                if type(raw["is_you"]) is not bool or (is_self and not raw["is_you"]):
                    return None
                is_self = raw["is_you"]
                if is_self and not (raw.get("bot") is True and mention.is_bot):
                    return None
        if is_self:
            found[oid] = "角色"
        else:
            found[oid] = _peer(peers)
            peers += 1
    return found if len(found) - peers == 1 else None


def addressed_text(
    bridge: QQBotBridge, msg: QQIncomingMessage, text: str
) -> tuple[str, bool, bool]:
    """Return (local text, multi-party, rejected). Never alter the outbound target."""
    targets = _targets(bridge, msg)
    if targets is None:
        return "", False, True
    original = msg.content
    for oid, label in targets.items():
        markers = (f"<@{oid}>", f"<@!{oid}>")
        if label != "角色" and not any(marker in original for marker in markers):
            return "", False, True
        for marker in markers:
            original = original.replace(marker, "")
            text = text.replace(marker, "" if label == "角色" else label)
    if "<@" in text or "<@" in original:
        return "", False, True
    return text.strip(), len(targets) > 1, False


def _aliases(bridge: QQBotBridge, item: _QueuedMessage) -> dict[str, str]:
    msg = item.msg
    aliases: dict[str, str] = {}

    def add(label: str, *names: str) -> None:
        for name in names:
            if name and name.strip():
                aliases.setdefault(unicodedata.normalize("NFKC", name.strip()).casefold(), label)

    add("发言人", msg.actor_openid, msg.sender_name, bridge.aliases.get_member_name(msg.actor_openid))
    add("角色", bridge._self_bot_id, bridge._self_bot_name)
    add("本次对话", msg.group_openid, msg.msg_id, item.session_id)
    if msg.channel_type == "group":
        add("对话中", bridge.aliases.get_group_alias(msg.group_openid))
        targets = _targets(bridge, msg) or {}
        for index, mention in enumerate(msg.mentions):
            raw = msg.raw_mentions[index] if msg.raw_mentions else {}
            add(targets[mention.openid], mention.openid, mention.name,
                bridge.aliases.get_member_name(mention.openid),
                str(raw.get("member_nickname") or ""), str(raw.get("username") or ""))
        add(targets.get(item.interaction_target_openid, "同伴"),
            item.interaction_target_openid, item.interaction_target)
        for row in item.group_recent:
            add("角色" if row.is_self else "同伴", row.speaker_name, row.speaker_id,
                row.reply_to_speaker, row.message_id, row.origin_id, row.reply_to_message_id)
    return aliases


def _line(raw: str, cfg: RuntimeConfig, aliases: dict[str, str]) -> str:
    """Reject unsafe lines whole. Never forward links, quoted material or metadata."""
    text = " ".join(raw.split())
    norm = unicodedata.normalize("NFKC", text)
    rules = cfg.gates
    if (
        not norm or not norm.isprintable() or "引用" in norm
        or any(c in norm for c in "@<>[]{}／/\\")
        or "." in norm.replace("...", "").rstrip(".")
        or re.search(rules.v6_sensitive, norm.replace("群里", "").replace("本群", ""))
        or any(re.search(rule, norm) for rule in (
            rules.web_search_sensitive, rules.v6_marker, rules.memory_unsafe,
            rules.conversation_private_detail, *rules.pre_gate.prompt_injection_patterns,
        ))
    ):
        return ""
    # Longest match first. Substituted labels must not be interpreted as new aliases.
    names = [name for name in aliases if name in norm.casefold()]
    if not names:
        return text
    pattern = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    return re.sub(pattern, lambda m: aliases.get(m[0].casefold(), "同伴"), norm, flags=re.IGNORECASE)


async def _private_history(
    bridge: QQBotBridge, item: _QueuedMessage, char: str, trace: TurnTrace | None,
    cfg: RuntimeConfig, aliases: dict[str, str],
) -> list[dict[str, str]]:
    # The committed trace is the cutoff. Without it, never guess the latest private turn.
    sid = item.session_id
    if (
        not trace or trace.session_id != sid or trace.character_id != char or trace.group_context
        or trace.aborted
    ):
        return []
    limit = min(cfg.pipeline.conversation.history_turns, cfg.pipeline.understanding.history_for_llm)
    try:
        state = await bridge.store.get_state(sid)
        if state.session_id != sid or state.character_id != char or state.turn_count != trace.turn_index:
            return []
        rows = await bridge.store.get_recent_messages(sid, limit=limit + 2)
    except Exception:
        return []
    ttl = min(cfg.pipeline.stickers.reference_seconds, cfg.pipeline.understanding.topic_ttl)
    now = datetime.now(UTC)
    history = []
    for row in rows:
        if (
            row.aborted or not state.active_window_start_turn <= row.turn_index < trace.turn_index
            or row.speaker_id not in ("default", item.msg.actor_openid)
            or not row.created_at.tzinfo or not 0 <= (now - row.created_at).total_seconds() <= ttl
        ):
            continue
        role = "角色" if row.role == "assistant" else "发言人"
        raw = row.content
        if row.role == "assistant":
            raw = re.sub(cfg.gates.sticker_history_markup, "", raw, count=1)
        if len(raw) > cfg.pipeline.stickers.max_reply_chars or unsafe_context(cfg, raw):
            continue
        if content := _line(raw, cfg, aliases):
            history.append({"speaker": role, "text": content})
    return history[-limit:]


async def prepare_context(
    bridge: QQBotBridge, item: _QueuedMessage, char: str, reply: str, trace: TurnTrace | None = None,
    *, local_image: bool = False,
) -> PreparedContext:
    msg = item.msg
    cfg = bridge.assets.get_config()
    if item.session_id != build_session_id(msg, bridge.config.group_session_scope):
        return PreparedContext(reason="guard")
    # A local-only image reaction must not copy OCR, identity hints or a caption
    # into a text prompt. The short placeholder represents type, never intent.
    actual = item.original_text or ("趣图" if local_image else item.clean_text)
    text, multi, reject = addressed_text(bridge, msg, actual)
    if reject:
        return PreparedContext(reason="other_target")
    # Allow a full QQ text segment per side, independently of the shorter
    # keyword fallback. Never cut a final refusal or sensitive tail off a line.
    limit = bridge.config.max_segment_chars
    if len(text) > limit or len(reply) > limit:
        return PreparedContext(reason="guard")
    aliases = _aliases(bridge, item)
    text, answer = _line(text, cfg, aliases), _line(reply, cfg, aliases)
    if not text or (reply and not answer) or len(text) > limit or len(answer) > limit:
        return PreparedContext(reason="guard")
    if msg.channel_type == "c2c":
        history = await _private_history(bridge, item, char, trace, cfg, aliases)
    else:
        recent = recent_sticker_context(
            cfg, item.group_recent[-cfg.pipeline.understanding.history_for_llm:]
        )
        history = []
        for row in recent:
            if row.source == "backfill" or row.reply_to_speaker or row.message_id == msg.msg_id:
                continue
            # A prior @ tag is routing metadata. Only a fresh, adjacent exchange
            # with this actor may veto an otherwise unrelated current reply.
            raw = strip_reply_mentions(row.content)
            if unsafe_context(cfg, raw):
                if row is recent[-1] and (row.is_self or row.speaker_id == msg.actor_openid):
                    return PreparedContext(reason="unsafe_history")
                continue
            if len(raw) > cfg.pipeline.stickers.max_reply_chars:
                continue
            content = _line(raw, cfg, aliases)
            if content:
                who = "角色" if row.is_self else aliases.get(row.speaker_id.casefold(), "同伴")
                history.append({"speaker": who, "text": content})
    return PreparedContext(text, answer, history, multi or bool(item.interaction_target))
