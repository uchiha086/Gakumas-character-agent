"""Parallel post-text sticker preparation and delivery helpers."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING

from backend.adapters.qq_bot.sticker_library import Sticker
from backend.adapters.qq_bot.sticker_planning import plan_reply
from backend.adapters.usage_meter import usage_purpose
from backend.engine.shared.models import TurnTrace

if TYPE_CHECKING:
    from backend.adapters.qq_bot.bridge import _QueuedMessage
    from backend.adapters.qq_bot.sticker_service import StickerService


@dataclass(frozen=True)
class PreparedSticker:
    sticker: Sticker
    tag: str
    data: bytes
    reserved_room: str


async def prepare_after_text(
    service: StickerService,
    item: _QueuedMessage,
    char: str,
    reply: str,
    expression: str,
    trace: TurnTrace | None,
    cancelled: asyncio.Event,
) -> PreparedSticker | None:
    """Select and pre-read an optional post-text sticker concurrently with text delivery.

    Never uploads or calls `transport.picture`; caller must await or cancel cleanly.
    """
    msg = item.msg
    if item.audit.media or item.sticker_decided or cancelled.is_set() or msg.simulated:
        return None
    room = service.scope(msg)
    ctl = service.controls
    if not ctl.enabled or not service._available(msg):
        return None
    available = {s.tag for s in service._candidates(msg, char)}
    plan = await plan_reply(service.bridge, item, char, reply, expression, trace, available)
    if isinstance(plan, str):
        service.note("append", room, plan)
        return None
    item.sticker_decided = True
    cue = plan.cue
    probability = ctl.strong_probability if cue.strong else ctl.append_probability
    if service.roll() >= probability:
        service.note("append", room, "sampled_out", cue.tag, strong=cue.strong, probability=probability)
        return None
    opt = service.bridge.assets.get_config().pipeline.stickers
    blocked = service.quotas.check(opt, room, msg.actor_openid, msg.msg_id, False)
    if blocked:
        service.note("append", room, blocked, cue.tag)
        return None
    service.quotas.reserve(room, msg.msg_id, opt)
    try:
        metrics = item.audit.metrics
        with metrics.duration("sticker_picker"), usage_purpose("sticker_picker"):
            sticker, result, selection = await service._choose(
                item, char, cue.tag, plan.context, plan.expression,
                prefer_character=(opt.group_expression_enabled and msg.channel_type == "group"),
            )
        if cancelled.is_set() or sticker is None or result:
            service.quotas.pending.discard(room)
            return None
        if sticker not in service._candidates(msg, char, sticker.tag):
            service.quotas.pending.discard(room)
            return None
        data = await asyncio.to_thread(service.library.image, sticker.id, approved=True)
        if not data or cancelled.is_set():
            service.quotas.pending.discard(room)
            return None
        return PreparedSticker(
            sticker=sticker,
            tag=(selection.tag if selection else sticker.tag),
            data=data,
            reserved_room=room,
        )
    except asyncio.CancelledError:
        service.quotas.pending.discard(room)
        raise
    except Exception:
        service.quotas.pending.discard(room)
        return None


async def finish_prepared_after_text(
    service: StickerService,
    item: _QueuedMessage,
    char: str,
    sent: int,
    cancelled: asyncio.Event,
    prepared: asyncio.Task[PreparedSticker | None],
) -> None:
    """Await a parallel selection task and upload only after confirmed text delivery."""
    msg = item.msg
    room = service.scope(msg)
    prep: PreparedSticker | None = None
    try:
        if not 1 <= sent < 5 or cancelled.is_set() or item.audit.media:
            if not prepared.done():
                prepared.cancel()
            try:
                prep = await prepared
            except (asyncio.CancelledError, Exception):
                prep = None
            if prep is not None:
                service.quotas.pending.discard(prep.reserved_room)
            return
        prep = await prepared
        if prep is None:
            return
        opt = service.bridge.assets.get_config().pipeline.stickers
        transport = service.transport
        if (
            not transport
            or cancelled.is_set()
            or not service._available(msg)
            or not service.controls.enabled
            or service.bridge.resolve_character_id(item.session_id) != char
            or not service._current(item, char)
            or prep.sticker not in service._candidates(msg, char, prep.sticker.tag)
        ):
            service.quotas.pending.discard(prep.reserved_room)
            return
        sending = False
        metrics = item.audit.metrics
        seq = sent + 1

        def progress(step: str) -> None:
            nonlocal sending
            if step == "sending":
                service.bridge.delivery.media(item, "append", step, seq)
                metrics.attempts += 1
                metrics.offset("media_send_start")
                sending = True
            else:
                service.bridge.delivery.media(item, "append.upload", step, seq)
                uploading = step == "uploading"
                metrics.offset("upload_start" if uploading else "upload_done")
                if not uploading:
                    metrics.ms["media_upload"] = round(
                        metrics.ms.pop("upload_done") - metrics.ms.pop("upload_start"), 2
                    )

        result = "skipped"
        try:
            progress("uploading")
            result = await transport.picture(
                msg, prep.data, seq, opt,
                lambda: (
                    not cancelled.is_set()
                    and service._available(msg)
                    and service.controls.enabled
                    and service.bridge.resolve_character_id(item.session_id) == char
                    and service._current(item, char)
                    and prep.sticker in service._candidates(msg, char, prep.sticker.tag)
                ),
                progress,
            )
            if result == "sent":
                service.quotas.delivered(room, msg.actor_openid, prep.sticker.digest or prep.sticker.id, opt)
        except Exception:
            result = "uncertain" if sending else "upload_failed"
        finally:
            service.quotas.pending.discard(prep.reserved_room)
        item.audit.picture("append", result)
        if result in {"sent", "uncertain", "upload_failed"}:
            service._remember(item, char, result)
        if result == "sent" and service._current(item, char):
            service._observe(msg, char, f"[表情包·{prep.tag}]", event_key=item.audit.key + ".append")
        service.note("append", room, result, prep.tag)
    finally:
        if prep is not None:
            service.quotas.pending.discard(prep.reserved_room)
