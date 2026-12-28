"""Run optional QQ media selection and delivery on the existing conversation FIFO."""

from __future__ import annotations

import asyncio
import random
import re
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from backend.adapters.qq_bot.message_content import parse_qq_message
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.qq_bot.sticker_context import PreparedContext, prepare_context
from backend.adapters.qq_bot.sticker_intake import StickerIntake
from backend.adapters.qq_bot.sticker_library import Sticker
from backend.adapters.qq_bot.sticker_picker import Selection, pick_tag, select_for_turn
from backend.adapters.qq_bot.sticker_policy import (
    AUTO_TAG,
    EMOJI,
    Cue,
    Mode,
    Quotas,
    auto_tags,
    followup_tag,
    light_cue,
    recent_sticker_context,
    reply_sticker_cue,
    requested_tag,
    safe_reply_context,
    scope_key,
    unsafe_context,
)
from backend.adapters.qq_bot.sticker_transport import QQStickerTransport
from backend.adapters.usage_meter import usage_purpose
from backend.engine.shared.models import GroupMessageItem, TurnTrace
from backend.engine.shared.protocols import LLMClientProtocol
from backend.engine.shared.sticker_config import StickerControls

if TYPE_CHECKING:
    from backend.adapters.qq_bot.bridge import QQBotBridge, _QueuedMessage

_REQUEST_FEEDBACK = {
    "group_cooldown": "群里的表情包还在冷却，等一会儿再来吧。",
    "speaker_cooldown": "你的表情包还在冷却，稍等一会儿吧。",
    "hourly": "这小时的表情包额度用完啦，晚点再来吧。",
    "pending": "我还在处理上一张图，等一下哦。",
    "no_match": "手头没有合适的表情包，换个表情试试？",
    "repeat": "符合的图刚用过，还在冷却呢。",
    "upload_failed": "这张表情包没传上去，等一下再试吧。",
    "uncertain": "我这边没收到表情包的发送确认，先不重复发啦。",
}

_RECEIPT_QUERY = "receipt_query"
_RECEIPT_TEXT = {
    "sent": "刚才那张表情包发出去了，我这边收到发送确认了。",
    "failed": "刚才那张表情包没发出去。",
    "unknown": "我这边没收到表情包的发送确认，先不重复发啦。",
    "missing": "我这里没有最近给你发表情包的确认记录。",
}


class StickerService(StickerIntake):
    def __init__(self, bridge: QQBotBridge, llm: LLMClientProtocol | None = None) -> None:
        super().__init__(bridge)
        self.llm = llm
        self.roll: Callable[[], float] = random.random
        self.quotas = Quotas()
        self.stats: Counter[str] = Counter()
        self.events: deque[dict[str, Any]] = deque(maxlen=100)
        # Ephemeral transport results only. No chat text, media or private IDs in telemetry.
        self._receipts: OrderedDict[tuple[str, str], tuple[float, str, str]] = OrderedDict()

    @property
    def transport(self) -> QQStickerTransport | None:
        return getattr(self.bridge.sender, "stickers", None)

    @property
    def controls(self) -> StickerControls:
        return self.library.controls(self.bridge.assets.get_config().pipeline.stickers)

    def note(
        self,
        mode: str,
        room: str,
        reason: str,
        tag: str = "",
        sid: str = "",
        *,
        strong: bool | None = None,
        probability: float | None = None,
        selection: Selection | None = None,
    ) -> None:
        self.stats[mode + "." + reason] += 1
        self.events.appendleft(
            {
                "time": int(time.time()),
                "channel": "c2c" if room.startswith("c2c:") else "group",
                "mode": mode,
                "room": scope_key(room)[:8],
                "reason": reason,
                "tag": tag if tag in EMOJI else "",
                "id": sid,
                **(
                    {"selector": selection.selector, "selection_reason": selection.reason}
                    if selection else {}
                ),
                **(
                    {"strong": strong, "probability": probability}
                    if strong is not None and probability is not None else {}
                ),
            }
        )

    @staticmethod
    def scope(msg: QQIncomingMessage) -> str:
        """Use a distinct key for each private chat, never the shared empty group ID."""
        return f"c2c:{msg.user_openid}" if msg.channel_type == "c2c" else msg.group_openid

    def _current(self, item: _QueuedMessage, char: str) -> bool:
        if not self.bridge.ticket_current(item):
            return False
        msg = item.msg
        if msg.channel_type == "c2c":
            return self.bridge.resolve_character_id(item.session_id) == char
        return self.bridge.social.current(item.audit, item.session_id, msg.group_openid, char)

    def _candidates(self, msg: QQIncomingMessage, char: str, tag: str | None = None) -> list[Sticker]:
        if msg.channel_type == "c2c":
            return self.library.private_candidates(char, tag)
        return self.library.candidates(msg.group_openid, char, tag)

    def _available(self, msg: QQIncomingMessage) -> bool:
        private = (
            msg.channel_type == "c2c"
            and not msg.group_openid
            and not msg.member_openid
            and not msg.simulated
            and not msg.author_is_bot
            and bool(msg.user_openid and msg.msg_id)
            and msg.user_openid != self.bridge._self_bot_id
            and msg.user_openid not in self.bridge._known_bot_openids
        )
        return bool(
            (private or self.human(msg))
            and self.transport is not None
            and not self.bridge._closing
            and self.bridge.config.reply_enabled
            and not self.bridge._is_expired(msg)
        )

    def _casual(
        self, msg: QQIncomingMessage, text: str, history: list[GroupMessageItem]
    ) -> Cue | None:
        if (
            not self._available(msg)
            or msg.mentioned
            or msg.mentions
            or msg.raw_mentions
            or msg.attachments
            or msg.msg_elements
            or msg.ref_msg_idx
            or msg.ark_data
            or not self.bridge.config.random_reply_enabled
            or "@" in msg.content
            or self.bridge.safety_filter.check(text)[0]
        ):
            return None
        cfg = self.bridge.assets.get_config()
        if history and (history[-1].is_bot or unsafe_context(cfg, history[-1].content)):
            return None
        return light_cue(cfg, text)

    def _addresses_other(self, msg: QQIncomingMessage) -> bool:
        if msg.raw_mentions and len(msg.raw_mentions) != len(msg.mentions):
            return True
        # A QQ group member OpenID may differ from the login robot ID. Trust
        # only the gateway's self flag on the same, single parsed bot mention.
        if msg.channel_type == "group" and msg.mentioned and len(msg.raw_mentions) == 1:
            raw, mention = msg.raw_mentions[0], msg.mentions[0]
            if (
                raw.get("is_you") is True
                and raw.get("bot") is True
                and mention.is_bot
                and mention.openid
                and mention.openid == (raw.get("id") or raw.get("member_openid"))
            ):
                return False
        for mention in msg.mentions:
            if mention.openid and self.bridge._self_bot_id:
                if mention.openid != self.bridge._self_bot_id:
                    return True
            elif not self.bridge._is_self_mention(mention.openid, mention.name, ""):
                return True
        return False

    def explicit(
        self, msg: QQIncomingMessage, text: str, history: list[GroupMessageItem] | None = None
    ) -> str:
        if (
            (msg.channel_type == "group" and not msg.mentioned)
            or (msg.channel_type == "c2c" and (msg.msg_elements or msg.ref_msg_idx or msg.message_type != 0))
            or msg.attachments
            or msg.ark_data
            or msg.message_type == 101
            or not self._available(msg)
            or not self.controls.enabled
            or self.bridge.safety_filter.check(text)[0]
        ):
            return ""
        if self._addresses_other(msg):
            return ""
        cfg = self.bridge.assets.get_config()
        if len(text) > cfg.pipeline.stickers.max_input_chars:
            return ""
        if re.fullmatch(cfg.gates.sticker_receipt_query, text.strip()):
            if msg.msg_elements or msg.ref_msg_idx or msg.message_type != 0:
                return ""
            return _RECEIPT_QUERY
        tag = requested_tag(cfg, text)
        if not tag and not re.fullmatch(cfg.gates.sticker_followup, text):
            return ""
        recent = recent_sticker_context(cfg, history or [])
        if msg.msg_elements or msg.ref_msg_idx or msg.message_type == 103:
            # Only a single plain-text quote of our own recent offer can disambiguate
            # a request. Neither forwarded messages nor quoted commands are executed.
            if len(msg.msg_elements) != 1 or any(
                msg.msg_elements[0].get(k) for k in ("attachments", "msg_elements", "ark_data")
            ):
                return ""
            quoted = parse_qq_message(msg)
            author = quoted.quote_author_openid
            if author and author != self.bridge._self_bot_id:
                return ""
            words = quoted.quote_excerpt.split()
            recent = [m for m in recent if words and m.content.split() == words]
            if len(recent) != 1 or not recent[0].is_self:
                return ""
            if not re.search(cfg.gates.sticker_topic, recent[0].content):
                return ""
        return tag or followup_tag(cfg, text, recent, msg.actor_openid)

    def _observe(self, msg: QQIncomingMessage, char: str, content: str) -> None:
        if msg.channel_type != "group":
            return
        self.bridge._observe_group(
            msg,
            content,
            is_bot=True,
            speaker_name=self.bridge.assets.get_character_card(char).name,
            speaker_id=f"bot:{char}",
        )

    def invalidate(self, room: str, actor: str) -> None:
        # Keep the independently expiring attempt and quota records.
        self._receipts.pop((room or f"c2c:{actor}", actor), None)
        if room and self._index:
            self._index.forget(room, actor)

    @staticmethod
    def _receipt_version(item: _QueuedMessage, char: str) -> str:
        return f"{item.generation}:{item.auth_version}:{char}:{item.audit.version}"

    def _remember(self, item: _QueuedMessage, char: str, outcome: str) -> None:
        msg = item.msg
        if outcome in {"skipped", "duplicate"} or not self._current(item, char):
            return
        status = {"sent": "sent", "uncertain": "unknown"}.get(outcome, "failed")
        key = self.scope(msg), msg.actor_openid
        version = self._receipt_version(item, char)
        self._receipts[key] = (self.quotas.clock(), version, status)
        self._receipts.move_to_end(key)
        while len(self._receipts) > self.bridge.assets.get_config().pipeline.stickers.max_cache:
            self._receipts.popitem(last=False)

    def _receipt(self, item: _QueuedMessage, char: str) -> str:
        entry = self._receipts.get((self.scope(item.msg), item.msg.actor_openid))
        if entry:
            stamp, version, outcome = entry
            cfg = self.bridge.assets.get_config().pipeline
            ttl = min(cfg.stickers.reference_seconds, cfg.understanding.topic_ttl)
            current = self._receipt_version(item, char)
            if version == current and 0 <= self.quotas.clock() - stamp <= ttl:
                return outcome
        return "missing"

    async def requested(self, item: _QueuedMessage, char: str, cancelled: asyncio.Event) -> None:
        msg = item.msg
        if (
            cancelled.is_set()
            or self.explicit(msg, item.clean_text, item.group_recent) != item.request_tag
        ):
            return
        query = item.request_tag == _RECEIPT_QUERY
        if query:
            # A status query never enters the image picker, quota reservation or upload.
            outcome = self._receipt(item, char)
            feedback = _RECEIPT_TEXT[outcome]
        else:
            outcome, tag = await self._deliver(
                item, char, "request", Cue(item.request_tag), 1, cancelled
            )
            item.audit.picture("request", outcome)
            self._remember(item, char, outcome)
            if outcome == "sent":
                if self._current(item, char):
                    self._observe(msg, char, f"[表情包·{tag}]")
                return
            feedback = _REQUEST_FEEDBACK.get(outcome, "")
            if outcome == "group_cooldown" and msg.channel_type == "c2c":
                feedback = _REQUEST_FEEDBACK["speaker_cooldown"]
        if (
            feedback
            and not cancelled.is_set()
            and self._available(msg)
            and self.controls.enabled
            and self.bridge.resolve_character_id(item.session_id) == char
            and self._current(item, char)
            and not self.bridge.safety_filter.check(feedback)[0]
        ):
            # A timed-out picture may already occupy sequence 1. Never retry it.
            item.audit.feedback = "unknown"
            sent = await self.bridge.sessions.notice(
                msg, feedback, 2 if outcome == "uncertain" else 1, "receipt" if query else "feedback", item.audit,
            )
            item.audit.feedback = "sent" if sent else "failed"
            if query:
                item.audit.mark(item.audit.feedback, "receipt_" + outcome, "text")
                item.audit.segments = int(sent)
            if sent and self._current(item, char):
                self._observe(msg, char, feedback)
        elif query:
            item.audit.skip("receipt_unavailable")

    def reaction_candidate(
        self,
        msg: QQIncomingMessage,
        text: str,
        history: list[GroupMessageItem],
    ) -> bool:
        """Only when ordinary participation declined. No additional turn or competing post."""
        if msg.channel_type != "group" or not self._available(msg):
            return False
        room = msg.group_openid
        ctl = self.controls
        mode = ctl.reaction_mode
        if not ctl.enabled or mode == "off" or not ctl.reaction_probability:
            return False
        if not self._casual(msg, text, history):
            return False
        transport = self.transport
        if not transport or (mode == "native" and not transport.native_available):
            self.note(mode, room, "unsupported")
            return False
        if mode == "quote" and not msg.msg_idx:
            self.note(mode, room, "missing_reference")
            return False
        v6 = self.bridge.assets.get_config().pipeline.understanding
        chance = (
            v6.probabilities.get("ambient", v6.passive_baseline)
            if v6.enabled and v6.social_enabled
            else self.bridge.config.random_reply_probability
        )
        if (
            not chance
            or room in self.bridge._pending_group_turns
            or room in self.bridge._group_in_flight
            or self.bridge._participation.blocked(room, v6)
        ):
            self.note(mode, room, "participation")
            return False
        if self.roll() >= ctl.reaction_probability:
            self.note(mode, room, "sampled_out")
            return False
        return True

    async def _choose(
        self, item: _QueuedMessage, char: str, tag: str,
        context: PreparedContext | None, expression: str,
    ) -> tuple[Sticker | None, str, Selection | None]:
        """Freeze eligible images before asking the model. It can only narrow this set."""
        cfg = self.bridge.assets.get_config()
        room = self.scope(item.msg)
        excluded = self.quotas.excluded(room, cfg.pipeline.stickers)
        candidates = self._candidates(item.msg, char, None if context or tag == AUTO_TAG else tag)
        if context:
            allowed = auto_tags(
                cfg, context.text, context.reply, {s.tag for s in candidates}, multi=context.multi,
            )
            candidates = [s for s in candidates if s.tag in allowed]
        eligible = [st for st in candidates if (st.digest or st.id) not in excluded]
        if not eligible:
            return None, "repeat" if candidates else "no_match", None
        selection = None
        if context:
            selection = await select_for_turn(
                llm=self.llm,
                cfg=cfg,
                character=self.bridge.assets.get_character_card(char).name,
                channel=item.msg.channel_type,
                context=context,
                expression=expression,
                available=sorted({s.tag for s in eligible}),
                fallback=tag,
            )
            tag = selection.tag
            if not tag:
                reason = "model_skip" if selection.selector == "model" else "no_cue"
                return None, reason, selection
        elif tag == AUTO_TAG:
            tag = await pick_tag(
                llm=self.llm if item.msg.channel_type == "group" else None,
                cfg=cfg,
                character=self.bridge.assets.get_character_card(char).name,
                text=item.original_text or item.clean_text,
                history=item.group_recent if item.msg.channel_type == "group" else [],
                actor=item.msg.actor_openid,
                available=list({st.tag for st in eligible}),
            )
        eligible = [st for st in eligible if st.tag == tag]
        # Prefer reviewed in-room material, then character-specific public stickers.
        for sources in ({"group"}, {"web", "local"}, {"builtin"}):
            pool = [st for st in eligible if st.source in sources]
            if pool:
                return pool[min(int(self.roll() * len(pool)), len(pool) - 1)], "", selection
        return None, "no_match", selection

    async def _deliver(
        self,
        item: _QueuedMessage,
        char: str,
        mode: Mode,
        cue: Cue,
        seq: int,
        cancelled: asyncio.Event,
        *,
        context: PreparedContext | None = None,
        expression: str = "",
    ) -> tuple[str, str]:
        msg = item.msg
        room = self.scope(msg)
        reaction = mode in ("quote", "native")
        if msg.channel_type == "c2c" and mode not in {"append", "request"}:
            return "skipped", ""
        opt = self.bridge.assets.get_config().pipeline.stickers
        transport = self.transport
        if cancelled.is_set() or not transport or not self._available(msg) or not 1 <= seq <= 5:
            return "skipped", ""
        blocked = self.quotas.check(opt, room, msg.actor_openid, msg.msg_id, reaction)
        if blocked:
            self.note(mode, room, blocked, cue.tag)
            if mode == "request" and blocked != "duplicate":
                self.quotas.remember(room, msg.msg_id, opt)
            return blocked, ""
        sticker: Sticker | None = None
        selection: Selection | None = None
        tag = cue.tag
        sid = ""

        def allowed() -> bool:
            if (
                cancelled.is_set()
                or not self._available(msg)
                or not self.controls.enabled
                or self.bridge.resolve_character_id(item.session_id) != char
                or not self._current(item, char)
                or (item.random_trigger and not self.bridge.config.random_reply_enabled)
            ):
                return False
            if reaction:
                return self.controls.reaction_mode == mode
            # The operator may have removed the item while QQ was uploading it.
            return sticker is None or sticker in self.library.items()

        # Reserve before the first await, including optional model selection. Re-check
        # the actual sticker before reading it and again before posting the file.
        self.quotas.reserve(room, msg.msg_id, opt)
        result = "skipped"
        uploading = sending = False
        metrics = item.audit.metrics

        def progress(step: str) -> None:
            nonlocal uploading, sending
            if step == "sending":
                self.bridge.delivery.media(item, mode, step, seq)
                metrics.attempts += 1
                metrics.offset("media_send_start")
                sending = True
            else:
                self.bridge.delivery.media(item, mode + ".upload", step, seq)
                uploading = step == "uploading"
                metrics.offset("upload_start" if uploading else "upload_done")
                if not uploading:
                    metrics.ms["media_upload"] = round(metrics.ms.pop("upload_done") - metrics.ms.pop("upload_start"), 2)

        try:
            if mode in ("quote", "native"):
                if allowed():
                    progress("sending")
                    result = await transport.react(msg, EMOJI[cue.tag], mode, opt)
            elif allowed():
                with metrics.duration("sticker_picker"), usage_purpose("sticker_picker"):
                    sticker, result, selection = await self._choose(item, char, tag, context, expression)
                if selection:
                    tag = selection.tag
                if sticker and allowed():
                    sid, tag = sticker.id, sticker.tag
                    data = await asyncio.to_thread(self.library.image, sid, approved=True)
                    if allowed():
                        progress("uploading")
                        result = await transport.picture(msg, data, seq, opt, allowed, progress)
                    else:
                        result = "skipped"
                elif sticker:
                    result = "skipped"
            if result == "sent":
                self.quotas.delivered(
                    room, msg.actor_openid, (sticker.digest or sid) if sticker else "", opt
                )
        except Exception:
            # Removal can also race the worker reading the image before upload.
            result = (
                "skipped"
                if sticker is not None and sticker not in self.library.items()
                else "upload_failed"
            )
        finally:
            self.quotas.pending.discard(room)
            if uploading:
                progress("upload_failed" if result == "upload_failed" else "unknown")
            if sending:
                metrics.offset("media_done")
                metrics.ms["media_send"] = round(metrics.ms.pop("media_done") - metrics.ms.pop("media_send_start"), 2)
                if result == "sent":
                    metrics.offset("media_ack")
                self.bridge.delivery.media(item, mode, "confirmed" if result == "sent" else "unknown", seq)
        self.note(mode, room, result, tag, sid, selection=selection)
        return result, tag

    async def light(self, item: _QueuedMessage, char: str, cancelled: asyncio.Event) -> bool:
        """A solo image replaces only an otherwise sampled, clearly phatic ambient turn."""
        msg = item.msg
        if msg.channel_type != "group" or not item.random_trigger or not self._available(msg):
            return item.reaction_only
        text = item.original_text or item.clean_text
        if (
            item.attachments
            or item.recent_images
            or item.fact_check_mode
            or item.interaction_target
            or item.reply_to_excerpt
            or item.image_reference_missing
        ):
            return item.reaction_only
        cue = self._casual(msg, text, item.group_recent)
        ctl = self.controls
        if not cue or not ctl.enabled:
            return item.reaction_only
        mode: Mode = "solo"
        if item.reaction_only:
            if ctl.reaction_mode == "off":
                return True
            mode = ctl.reaction_mode
        elif self.roll() >= ctl.solo_probability:
            self.note(mode, msg.group_openid, "sampled_out", cue.tag)
            return False
        context = None
        if mode == "solo":
            context = await prepare_context(self.bridge, item, char, "")
            if context.reason:
                self.note(mode, msg.group_openid, context.reason)
                return False
        result, tag = await self._deliver(item, char, mode, cue, 1, cancelled, context=context)
        item.audit.picture(mode, result)
        if mode == "solo" and result in {"sent", "uncertain", "upload_failed"}:
            self._remember(item, char, result)
        if result == "sent":
            self.bridge._participation.delivered(msg.group_openid)
            if mode != "native" and self.bridge.social.current(item.audit, item.session_id, msg.group_openid, char):
                self._observe(msg, char, EMOJI[tag] if mode == "quote" else f"[表情包·{tag}]")
        # Never fall through to text if the upload was sent or the send result is unknown.
        return item.reaction_only or result in {"sent", "uncertain"} or cancelled.is_set()

    async def after_text(
        self,
        item: _QueuedMessage,
        char: str,
        reply: str,
        expression: str,
        trace: TurnTrace | None,
        sent: int,
        cancelled: asyncio.Event,
    ) -> None:
        """Called only after successful completion of all final, moderated text segments."""
        msg = item.msg
        # A solo attempt that abstained or failed may fall through to text.
        # Its decision and receipt remain authoritative for this incoming event.
        if item.audit.media or cancelled.is_set() or not self._available(msg) or not self.controls.enabled:
            return
        room = self.scope(msg)
        if not 1 <= sent < 5 or item.fact_check_mode:
            self.note("append", room, "context")
            return
        # A selected interaction may have an inferred last line from its target.
        # Do not mistake that bridge hint for quoted user-supplied media.
        inferred = bool(item.interaction_target and not item.quote_author_id)
        if (
            item.attachments
            or item.recent_images
            or item.image_reference_missing
            or (item.reply_to_excerpt and not inferred)
            or msg.ref_msg_idx
            or msg.message_type in (101, 103)
            or msg.attachments
            or msg.msg_elements
            or msg.ark_data
        ):
            self.note("append", room, "media_context")
            return
        if trace:
            post = trace.post_gate
            if (
                not post.passed
                or post.used_fallback
                or post.used_moderation_fallback
                or trace.streaming_buffer_gate.post_flush_violation
                or post.evidence_gate_triggered
                or trace.pre_gate.get("deflect_in_character")
                or trace.search_status not in {"not_requested", ""}
                or trace.has_web_research
                or trace.has_image
                or (trace.has_quote and not inferred)
                or trace.dry_run
            ):
                self.note("append", room, "guard")
                return
            expression = trace.streaming_buffer_gate.expr_parsed or expression
        text = item.original_text or item.clean_text
        cfg = self.bridge.assets.get_config()
        if self.bridge.safety_filter.check(text)[0]:
            self.note("append", room, "guard")
            return
        context = await prepare_context(self.bridge, item, char, reply, trace)
        if context.reason:
            self.note("append", room, context.reason)
            return
        if not safe_reply_context(cfg, context.text, context.reply):
            self.note("append", room, "guard")
            return
        available = {st.tag for st in self._candidates(msg, char)}
        fallback = reply_sticker_cue(
            cfg, context.text, context.reply, expression, item.group_recent, msg.actor_openid, available
        )
        # A keyword is only a fallback. An ordinary turn can qualify with no lexical cue.
        cue = fallback or Cue("", bool(re.search(cfg.gates.sticker_strong, text + "\n" + reply)))
        ctl = self.controls
        probability = ctl.strong_probability if cue.strong else ctl.append_probability
        if self.roll() >= probability:
            self.note(
                "append", room, "sampled_out", cue.tag, strong=cue.strong, probability=probability
            )
            return
        result, tag = await self._deliver(
            item, char, "append", cue, sent + 1, cancelled, context=context, expression=expression,
        )
        item.audit.picture("append", result)
        if result in {"sent", "uncertain", "upload_failed"}:
            self._remember(item, char, result)
        if result == "sent" and self._current(item, char):
            self._observe(msg, char, f"[表情包·{tag}]")
