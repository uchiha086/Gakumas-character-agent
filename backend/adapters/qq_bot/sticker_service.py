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
from backend.adapters.qq_bot.session_router import QQIncomingMessage, build_session_id
from backend.adapters.qq_bot.sticker_context import PreparedContext, prepare_context
from backend.adapters.qq_bot.sticker_diagnostics import StickerDiagnostics
from backend.adapters.qq_bot.sticker_emotion import solo_cue
from backend.adapters.qq_bot.sticker_intake import ReceiptBook, StickerIntake
from backend.adapters.qq_bot.sticker_labeler import filter_by_label_token, resolve_label_request
from backend.adapters.qq_bot.sticker_library import Sticker
from backend.adapters.qq_bot.sticker_parallel import (
    PreparedSticker,
    finish_prepared_after_text,
)
from backend.adapters.qq_bot.sticker_parallel import prepare_after_text as _prepare_after_text
from backend.adapters.qq_bot.sticker_picker import Selection, pick_tag, select_for_turn
from backend.adapters.qq_bot.sticker_planning import plan_reply
from backend.adapters.qq_bot.sticker_policy import (
    AUTO_TAG,
    EMOJI,
    UNKNOWN_TAG,
    Cue,
    Mode,
    Quotas,
    auto_tags,
    followup_tag,
    light_cue,
    recent_sticker_context,
    requested_tag,
    scope_key,
    unsafe_context,
)
from backend.adapters.qq_bot.sticker_sources import curated
from backend.adapters.qq_bot.sticker_transport import QQStickerTransport
from backend.adapters.usage_meter import usage_purpose
from backend.engine.shared.models import GroupMessageItem, TurnTrace
from backend.engine.shared.protocols import LLMClientProtocol
from backend.engine.shared.sticker_config import StickerControls

if TYPE_CHECKING:
    from backend.adapters.qq_bot.bridge import QQBotBridge, _QueuedMessage

_REQUEST_FEEDBACK = {
    "original_pending": "投稿的那张还在等审核，这次不能发。",
    "original_missing": "我没找到能回发的那张投稿，不能随便换一张给你。",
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


class StickerService(ReceiptBook, StickerIntake):
    def __init__(self, bridge: QQBotBridge, llm: LLMClientProtocol | None = None) -> None:
        super().__init__(bridge)
        self.llm = llm
        self.roll: Callable[[], float] = random.random
        self.quotas = Quotas()
        self._receipts = OrderedDict()
        self.stats: Counter[str] = Counter()
        self.events: deque[dict[str, Any]] = deque(maxlen=100)
        self.diagnostics = StickerDiagnostics(getattr(getattr(bridge, "store", None), "db_file_path", None))
        # This index is local. It cannot import, approve, relabel or enable an image.
        try:
            self._portrait_tags = {(v.character, v.key): v.tag for v in curated()}
        except (OSError, TypeError, ValueError, KeyError):
            self._portrait_tags = {}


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

        self.diagnostics.note(self.events[0])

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
        self, msg: QQIncomingMessage, text: str, history: list[GroupMessageItem], *, solo: bool = False,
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
        if solo and cfg.pipeline.stickers.group_expression_enabled:
            return solo_cue(cfg, text)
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
        if cfg.pipeline.understanding.action_receipts and not (msg.ref_msg_idx or msg.msg_elements or msg.message_type):
            if (cmd := self.asset_request(msg, text.strip())):
                return cmd
        if re.fullmatch(cfg.gates.sticker_receipt_query, text.strip()):
            if msg.msg_elements or msg.ref_msg_idx or msg.message_type != 0:
                return ""
            return _RECEIPT_QUERY
        if cfg.pipeline.understanding.action_receipts and re.search(cfg.gates.media_action, text):
            # An exact asset request cannot be fulfilled by choosing a similar random image.
            return ""
        tag = requested_tag(cfg, text)
        if not tag:
            sid = build_session_id(msg, self.bridge.config.group_session_scope)
            card = self.bridge.assets.get_character_card(self.bridge.resolve_character_id(sid))
            names = [
                n.strip()
                for n in (card.name, *getattr(card, "aliases", ()), self.bridge._self_bot_name)
                if n and n.strip()
            ]
            for name in sorted(set(names), key=len, reverse=True):
                if text.startswith(name):
                    tail = re.sub(r"^[，,、\s]+", "", text[len(name) :])
                    if tail and (tag := requested_tag(cfg, tail)):
                        break
        if tag in ("", UNKNOWN_TAG):
            sid = build_session_id(msg, self.bridge.config.group_session_scope)
            cands = self._candidates(msg, self.bridge.resolve_character_id(sid))
            tag = resolve_label_request(cfg, text, cands) or tag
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

    def _observe(self, msg: QQIncomingMessage, char: str, content: str, *, event_key: str = "") -> None:
        if msg.channel_type != "group":
            return
        self.bridge._observe_group(
            msg,
            content,
            is_bot=True,
            speaker_name=self.bridge.assets.get_character_card(char).name,
            speaker_id=f"bot:{char}",
            event_key=event_key,
        )

    def invalidate(self, room: str, actor: str) -> None:
        # Keep the independently expiring attempt and quota records.
        self._receipts.pop((room or f"c2c:{actor}", actor), None)
        self.submitted.pop(scope_key(room + "\0" + actor), None)
        if room and self._index:
            self._index.forget(room, actor)

    async def requested(self, item: _QueuedMessage, char: str, cancelled: asyncio.Event) -> None:
        msg = item.msg
        if (
            cancelled.is_set()
            or self.explicit(msg, item.clean_text, item.group_recent) != item.request_tag
        ):
            return
        query = item.request_tag in {_RECEIPT_QUERY, "submission_status"}
        if item.request_tag == "submission_status":
            outcome, feedback = self.submission_status(msg, char)
        elif query:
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

    def solo_candidate(self, msg: QQIncomingMessage, text: str, history: list[GroupMessageItem]) -> bool:
        cfg = self.bridge.assets.get_config()
        if not cfg.pipeline.stickers.group_expression_enabled or msg.message_type in (101, 103):
            return False
        cue = self._casual(msg, text, history, solo=True)
        if not cue or cue.tag not in {"大笑", "夸赞", "庆祝", "震惊", "惊喜"}:
            return False
        ctl = self.controls
        return ctl.enabled and ctl.solo_probability > 0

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
        *, prefer_character: bool = False,
    ) -> tuple[Sticker | None, str, Selection | None]:
        """Freeze eligible images before asking the model. It can only narrow this set."""
        cfg = self.bridge.assets.get_config()
        room = self.scope(item.msg)
        excluded = self.quotas.excluded(room, cfg.pipeline.stickers)
        if tag.startswith("original:"):
            original = self.submission(msg=item.msg, char=char)
            if not original or tag != "original:" + original.id:
                return None, "original_missing", None
            if original.state == "pending":
                return None, "original_pending", None
            if original not in self._candidates(item.msg, char, original.tag):
                return None, "original_missing", None
            if (original.digest or original.id) in excluded:
                return None, "repeat", None
            return original, "", None
        candidates = self._candidates(
            item.msg, char, None if (context or tag == AUTO_TAG or tag.startswith("label:")) else tag
        )
        if context:
            allowed = auto_tags(
                cfg, context.text, context.reply, {s.tag for s in candidates},
                multi=context.multi, expression=expression,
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
        eligible = (
            filter_by_label_token(eligible, tag)
            if tag.startswith("label:")
            else [st for st in eligible if st.tag == tag]
        )
        if prefer_character:
            portraits = [
                st for st in eligible if st.source == "web" and st.character == char
                and self._portrait_tags.get((char, st.public_key)) == st.tag
            ]
            if portraits:
                return portraits[min(int(self.roll() * len(portraits)), len(portraits) - 1)], "", selection
        # A room's own submissions outrank images shared with all group chats.
        for sources in ({"group"}, {"repeated"}, {"web", "local"}, {"builtin"}):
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
        repeat_digest: str = "",
        valid: Callable[[], bool] | None = None,
    ) -> tuple[str, str]:
        msg = item.msg
        room = self.scope(msg)
        reaction = mode in ("quote", "native")
        live = item.repeat if mode == "repeat" else None
        if msg.channel_type == "c2c" and mode not in {"append", "request"}:
            return "skipped", ""
        opt = self.bridge.assets.get_config().pipeline.stickers
        if mode == "prepend":
            opt = opt.model_copy(update={"timeout_seconds": min(opt.timeout_seconds, opt.prepend_timeout_seconds)})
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
                or (mode in {"prepend", "solo"} and valid is not None and not valid())
                or ((item.random_trigger or mode == "repeat") and not self.bridge.config.random_reply_enabled)
                or (mode == "repeat" and (not repeat_digest or valid is None or not valid()))
            ):
                return False
            if reaction:
                return self.controls.reaction_mode == mode
            if live is not None:
                return bool(
                    live.image and live.run and live.run.key == repeat_digest
                    and live.message_id == msg.msg_id and self.bridge.repeats.rooms.get(room) is live.room
                    and self.library.allows_echo(room, char, repeat_digest)
                )
            # The operator may have removed the item while QQ was uploading it.
            return sticker is None or sticker in self._candidates(msg, char, sticker.tag)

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
                if mode == "prepend":
                    item.prepend_attempted = True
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
                data = b""
                if mode == "repeat":
                    if repeat_digest in self.quotas.excluded(room, opt):
                        result = "repeat"
                    elif live is not None:
                        # The current group supplied the bytes. No library read or approval.
                        data = live.image
                    else:
                        # A digest alone still requires an approved image in this scope.
                        sticker = next(
                            (s for s in self._candidates(msg, char) if s.digest == repeat_digest), None
                        )
                        if sticker is None:
                            result = "no_match"
                else:
                    with metrics.duration("sticker_picker"), usage_purpose("sticker_picker"):
                        sticker, result, selection = await self._choose(
                            item, char, tag, context, expression,
                            prefer_character=(
                                opt.group_expression_enabled and msg.channel_type == "group"
                                and mode in {"append", "prepend", "solo"}
                            ),
                        )
                    if context is None and mode in {"append", "prepend", "solo"}:
                        selection = Selection(tag, "local")
                if selection:
                    tag = selection.tag
                if sticker and allowed():
                    sid, tag = sticker.id, sticker.tag
                    data = await asyncio.to_thread(self.library.image, sid, approved=True)
                elif sticker:
                    result = "skipped"
                if data:
                    if allowed():
                        progress("uploading")
                        result = await transport.picture(msg, data, seq, opt, allowed, progress)
                    else:
                        result = "skipped"
            if result == "sent":
                self.quotas.delivered(
                    room, msg.actor_openid, (sticker.digest or sid) if sticker else repeat_digest, opt
                )
        except Exception:
            # Removal can also race the worker reading the image before upload.
            result = "uncertain" if sending else (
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
                    metrics.acknowledge("media_ack")
                self.bridge.delivery.media(item, mode, "confirmed" if result == "sent" else "unknown", seq)
        self.note(mode, room, result, tag, sid, selection=selection)
        return result, tag

    async def repeat(
        self,
        item: _QueuedMessage,
        char: str,
        digest: str,
        cancelled: asyncio.Event,
        valid: Callable[[], bool],
    ) -> bool:
        """Report only confirmed delivery. The bridge owns the shared participation budget."""
        result, tag = await self._deliver(
            item, char, "repeat", Cue(""), 1, cancelled, repeat_digest=digest, valid=valid,
        )
        item.audit.picture("repeat", result)
        item.audit.segments = int(result == "sent")
        if result in {"sent", "uncertain", "upload_failed"}:
            self._remember(item, char, result)
        if result == "sent" and self._current(item, char):
            self._observe(item.msg, char, f"[表情包·{tag}]" if tag else "[表情包]")
        return result == "sent"

    async def light(self, item: _QueuedMessage, char: str, cancelled: asyncio.Event) -> bool:
        """Ordinary samples can fall back to text. Standalone reactions never can."""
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
        cue = self._casual(msg, text, item.group_recent, solo=not item.reaction_only)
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
            # Newly eligible public jokes use only the local intent, never a second model call.
            if item.solo_only or not light_cue(self.bridge.assets.get_config(), text):
                context = None
        valid = None
        if item.solo_only:
            from backend.adapters.qq_bot.social_entry import social_current

            def standalone_open() -> bool:
                return (self.controls.solo_probability > 0 and social_current(self.bridge, item, char)
                        and self.bridge.assets.get_config().pipeline.stickers.group_expression_enabled)

            valid = standalone_open
        result, tag = await self._deliver(item, char, mode, cue, 1, cancelled, context=context, valid=valid)
        item.audit.picture(mode, result)
        if mode == "solo" and result in {"sent", "uncertain", "upload_failed"}:
            self._remember(item, char, result)
        if result == "sent":
            self.bridge._participation.delivered(msg.group_openid)
            if mode != "native" and self.bridge.social.current(item.audit, item.session_id, msg.group_openid, char):
                self._observe(msg, char, EMOJI[tag] if mode == "quote" else f"[表情包·{tag}]")
        # Never fall through to text if the upload was sent or the send result is unknown.
        return item.reaction_only or result in {"sent", "uncertain"} or cancelled.is_set()

    async def before_text(
        self,
        item: _QueuedMessage,
        char: str,
        reply: str,
        expression: str,
        trace: TurnTrace | None,
        sent: int,
        cancelled: asyncio.Event,
        *, valid: Callable[[], bool] | None = None,
    ) -> int:
        """Reserve QQ sequence 1 only if an image could actually have reached QQ."""
        if not trace or not trace.group_context or item.msg.channel_type != "group":
            return 0
        opt = self.bridge.assets.get_config().pipeline.stickers
        if not opt.group_expression_enabled:
            return 0
        ttl = self.bridge.config.passive_reply_ttl_seconds
        if time.time() - item.msg.received_at.timestamp() + opt.prepend_timeout_seconds >= ttl:
            return 0
        await self._automatic(item, char, reply, expression, trace, sent, cancelled, first=True, valid=valid)
        return int(item.prepend_attempted)

    async def prepare_after_text(
        self,
        item: _QueuedMessage,
        char: str, reply: str, expression: str, trace: TurnTrace | None,
        cancelled: asyncio.Event,
    ) -> PreparedSticker | None:
        return await _prepare_after_text(self, item, char, reply, expression, trace, cancelled)

    async def after_text(
        self, item: _QueuedMessage, char: str, reply: str, expression: str,
        trace: TurnTrace | None, sent: int, cancelled: asyncio.Event,
        *, prepared: asyncio.Task[PreparedSticker | None] | None = None,
    ) -> None:
        """Only complete, confirmed text may be followed by optional media."""
        if prepared is None:
            await self._automatic(item, char, reply, expression, trace, sent, cancelled, first=False)
            return
        await finish_prepared_after_text(self, item, char, sent, cancelled, prepared)

    async def _automatic(
        self, item: _QueuedMessage, char: str, reply: str, expression: str,
        trace: TurnTrace | None, sent: int, cancelled: asyncio.Event, *, first: bool,
        valid: Callable[[], bool] | None = None,
    ) -> None:
        msg = item.msg
        if item.audit.media or item.sticker_decided or cancelled.is_set() or msg.simulated:
            return
        room = self.scope(msg)
        ctl = self.controls
        if not ctl.enabled or not self._available(msg):
            if not first:
                self.note("append", room, "unavailable" if ctl.enabled else "disabled")
            return
        if not 1 <= sent < 5:
            if not first:
                self.note("append", room, "context")
            return
        available = {s.tag for s in self._candidates(msg, char)}
        plan = await plan_reply(self.bridge, item, char, reply, expression, trace, available)
        if isinstance(plan, str):
            if not first:
                self.note("append", room, plan)
            return
        if first and not plan.first:
            return
        # There is only one draw per reply, including declines and failed uploads.
        item.sticker_decided = True
        mode: Mode = "prepend" if first else "append"
        cue = plan.cue
        probability = ctl.strong_probability if cue.strong else ctl.append_probability
        if self.roll() >= probability:
            self.note(mode, room, "sampled_out", cue.tag, strong=cue.strong, probability=probability)
            return
        result, tag = await self._deliver(
            item, char, mode, cue, 1 if first else sent + 1, cancelled,
            context=plan.context, expression=plan.expression, valid=valid,
        )
        if first and result in {"sent", "uncertain"}:
            item.prepend_attempted = True
        item.audit.picture(mode, result)
        if result in {"sent", "uncertain", "upload_failed"}:
            self._remember(item, char, result)
        if result == "sent" and self._current(item, char):
            self._observe(msg, char, f"[表情包·{tag}]", event_key=item.audit.key + "." + mode)
