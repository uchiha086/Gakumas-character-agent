"""Deliver the final moderated QQ text and report partial sends to optional media."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from backend.adapters.qq_bot.delivery_ledger import Settlement, event_key
from backend.adapters.qq_bot.formatter import sanitize_for_qq, split_qq_segments
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.engine.layer4_post_gate.sticker_claims import screen_sticker_claims
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.delivery import PendingTurn
from backend.engine.shared.models import TurnTrace

if TYPE_CHECKING:
    from backend.adapters.qq_bot.bridge import QQBotBridge, _QueuedMessage


def _speaker_names(bridge: QQBotBridge, item: _QueuedMessage) -> tuple[str, ...]:
    msg = item.msg
    if msg.channel_type != "group":
        return ()
    raws = (
        msg.sender_name,
        bridge.aliases.get_member_alias(msg.actor_openid) if msg.actor_openid else "",
        bridge.aliases.get_member_name(msg.actor_openid) if msg.actor_openid else "",
    )
    names = {s.strip() for s in raws if isinstance(s, str) and s.strip()}
    return tuple(sorted(names, key=len, reverse=True))


def is_fallback_text(text: str, card: Any) -> bool:
    return any(text == sanitize_for_qq(line) for line in (*card.fallback_lines, *card.moderation_fallback_lines))


def _strip_speaker_prefixes(text: str, names: tuple[str, ...]) -> str:
    if not text or not names:
        return text
    prefixes, out = tuple(f"[{n}]" for n in names), []
    for line in text.split("\n"):
        cur, hit = line.lstrip(" \t"), False
        while (p := next((p for p in prefixes if cur.startswith(p)), None)):
            cur, hit = cur[len(p) :].lstrip(" \t:："), True
        if cur or not hit:
            out.append(cur if hit else line)
    return "\n".join(out).strip()


def guard_reply(
    cfg: RuntimeConfig,
    text: str,
    bubbles: list[dict[str, Any]],
    *,
    user_text: str,
    quote: str = "",
) -> tuple[str, list[dict[str, Any]], bool]:
    """Check actual QQ output again after formatting, including alternate bubble streams."""
    safe, blocked = screen_sticker_claims(cfg.gates, text, user_text, quote)
    if blocked:
        return safe, [], True
    if bubbles:
        visible = "\n".join(sanitize_for_qq(str(b.get("text", ""))) for b in bubbles)
        if visible != text and screen_sticker_claims(cfg.gates, visible, user_text, quote)[1]:
            return text, [], True
    return text, bubbles, False


async def send_final_text(
    bridge: QQBotBridge,
    msg: QQIncomingMessage,
    clean_reply: str,
    bubbles: list[dict[str, Any]],
    receipts: list[str] | None = None,
    *, valid: Callable[[], bool] | None = None, delivery: TextDelivery | None = None,
    prefix_trace: TurnTrace | None = None,
) -> tuple[int, bool, bool]:
    """Return (sent, expired, complete). Never replay a failed first bubble as full text."""
    parts = [
        (sanitize_for_qq(str(b.get("text", ""))), max(0, int(b.get("delay_ms", 0) or 0)))
        for b in bubbles
    ]
    nonempty = [(text, delay) for text, delay in parts if text]
    segments = [
        (seg, delay if n == 1 else 0)
        for text, delay in nonempty or [(clean_reply, 0)]
        for n, seg in split_qq_segments(text, bridge.config.max_segment_chars)
    ]
    if delivery and delivery.turn:
        bridge.delivery.prepare(delivery.item, delivery.turn, [seg for seg, _ in segments])
    # Recovery journals number *text parts* contiguously from one. Only the QQ
    # transport sequence includes a leading image, even when its ACK was lost.
    offset = 0
    if (delivery and prefix_trace and msg.channel_type == "group" and 0 < len(segments) < 5
            and delivery.valid() and not delivery.item.interaction_target_openid):
        try:
            offset = await bridge.stickers.before_text(
                delivery.item, delivery.char, "\n".join(seg for seg, _ in segments),
                prefix_trace.streaming_buffer_gate.expr_parsed or "", prefix_trace, len(segments), delivery.abort,
                valid=valid,
            )
        except Exception:
            delivery.item.sticker_decided = True
            offset = int(delivery.item.prepend_attempted)
            bridge.stickers.note("prepend", bridge.stickers.scope(msg), "error")
    sent = 0
    for seg, delay in segments:
        if sent and delay:
            await asyncio.sleep(delay / 1000)
        if bridge._is_expired(msg):
            return sent, True, False
        if valid and not valid():
            return sent, False, False
        seq = sent + 1
        journal = delivery and delivery.turn
        if delivery and journal:
            bridge.delivery.part(delivery.key, seq, "sending")
        failures: list[str] = []
        if delivery:
            delivery.attempted = True
            delivery.item.audit.metrics.attempts += 1
        if not await bridge._safe_send(msg, seg, seq + offset, receipts=receipts, failures=failures):
            if delivery:
                delivery.item.audit.metrics.rejection = failures[0] if failures else "unknown"
            if delivery and journal:
                bridge.delivery.part(delivery.key, seq, failures[0] if failures else "unknown")
            return sent, False, False
        if delivery:
            metrics = delivery.item.audit.metrics
            if not sent:
                metrics.offset("first_ack")
            metrics.offset("last_ack")
            if journal and receipts:
                bridge.delivery.part(delivery.key, seq, "confirmed", receipts[-1])
            delivery.confirmed.append(seg)
            delivery.item.audit.segments = seq
        sent += 1
    return sent, False, bool(sent)


class PlatformRejected(RuntimeError):
    """An explicit platform error response. Transport errors remain unknown."""


class TextDelivery(Settlement):
    """One normalization path for the engine and scripted adapter replays."""

    def __init__(self, bridge: QQBotBridge, item: _QueuedMessage, char: str, abort: asyncio.Event) -> None:
        super().__init__(bridge.delivery, bridge, event_key(item), item.session_id,
                         item.generation, item.msg.actor_openid, item.auth_version)
        self.item = item
        self.char = char
        self.abort = abort
        self.receipts: list[str] = []
        self.confirmed: list[str] = []
        self.turn: PendingTurn | None = None
        self.attempted = self.complete = self.expired = self.guarded = self.blocked = False
        self.replaced = False
        self.rule = ""

    def valid(self) -> bool:
        from backend.adapters.qq_bot.social_entry import social_current
        return not self.abort.is_set() and self.current() and social_current(self.bridge, self.item, self.char)

    async def deliver(self, turn: PendingTurn) -> bool:
        self.turn = turn
        trace = turn.trace
        self.item.audit.metrics.engine(trace)
        bubbles = [b.model_dump() for b in trace.output_bubbles]
        await self.send(trace.final_output, bubbles, trace)
        if not self.confirmed:
            self.logbook.mark(self.key, "unconfirmed" if self.attempted else "cancelled", wipe=True)
            return False
        turn.accept(self.key, "\n".join(self.confirmed), self.complete)
        return True

    async def send(self, body: str, bubbles: list[dict[str, Any]], trace: TurnTrace | None) -> None:
        b, item = self.bridge, self.item
        item.audit.metrics.offset("filter_start")
        card = b.assets.get_character_card(self.char)
        names = _speaker_names(b, item)
        clean = _strip_speaker_prefixes(sanitize_for_qq(body), names) or sanitize_for_qq(card.fallback_lines[0])
        raw_bubbles = bubbles if b.config.send_bubbles_separately and not self.replaced else []
        clean_bubbles = [
            {**v, "text": t}
            for v in raw_bubbles
            if (t := _strip_speaker_prefixes(sanitize_for_qq(str(v.get("text", ""))), names))
        ]
        clean, bubbles, self.guarded = guard_reply(
            b.assets.get_config(), clean, clean_bubbles,
            user_text=item.original_text or item.clean_text, quote=item.reply_to_excerpt,
        )
        if self.guarded or (trace and "sticker:unconfirmed" in trace.post_gate.evidence_violations):
            self.guarded = True
            if not item.msg.simulated:
                b.stickers.note("append", b.stickers.scope(item.msg), "claim_blocked")
        self.blocked, rule = b.safety_filter.check(clean)
        if not self.blocked and bubbles:
            self.blocked, rule = b.safety_filter.check("\n".join(str(v["text"]) for v in bubbles))
        self.rule = rule or ""
        if self.blocked:
            clean = sanitize_for_qq((card.moderation_fallback_lines or card.fallback_lines)[0])
            bubbles = []
            if self.turn:
                self.turn.untrusted = True
        if self.turn:
            # Store only the final plan in the recovery payload, never an alternate draft.
            self.turn.accept(self.key, "", False)
        msg = item.msg
        # A refusal or fallback is addressed to the requester, never a third party.
        fallback = is_fallback_text(clean, card)
        if trace and (trace.post_gate.used_fallback or trace.pre_gate.get("deflect_in_character")):
            fallback = True
        if item.interaction_target_openid and not (self.blocked or self.guarded or fallback):
            msg = msg.for_group_reply(item.interaction_target_openid)
        item.audit.metrics.offset("filter_done")
        item.audit.metrics.ms["filter"] = round(
            item.audit.metrics.ms.pop("filter_done") - item.audit.metrics.ms.pop("filter_start"), 2,
        )
        with item.audit.metrics.duration("text_send"):
            _, self.expired, self.complete = await send_final_text(
                b, msg, clean, bubbles, self.receipts, valid=self.valid, delivery=self,
                prefix_trace=None if self.blocked or self.guarded or fallback else trace,
            )
