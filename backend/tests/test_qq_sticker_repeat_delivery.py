"""Exact, approved image repeats against an isolated shelf and recording QQ transport."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import pytest
from backend.adapters.qq_bot.bridge import QQBotBridge, _QueuedMessage
from backend.adapters.qq_bot.session_router import QQIncomingMessage, build_session_id
from backend.tests.test_qq_group_rhythm import _group_msg
from backend.tests.test_qq_sticker_bridge import chat  # noqa: F401
from backend.tests.test_qq_sticker_transport import private
from backend.tests.test_qq_stickers import sample

pytestmark = pytest.mark.asyncio


def queued(bridge: QQBotBridge, mid: str, msg: QQIncomingMessage | None = None) -> tuple[_QueuedMessage, str]:
    msg = msg or _group_msg(mid, "", mentioned=False)
    sid = build_session_id(msg, bridge.config.group_session_scope)
    char = bridge.resolve_character_id(sid)
    item = _QueuedMessage(msg, sid, "", 0, random_trigger=True)
    item.audit.generation = bridge.session_generation(sid)
    item.audit.auth_version = bridge.auth_version(msg.actor_openid)
    bridge.social.bind(item.audit, msg, sid, char)
    return item, char


async def test_repeat_only_sends_matching_approved_digest_once(chat: Any) -> None:  # noqa: F811
    bridge, sender, orch = chat
    service = bridge.stickers
    shelf = service.library
    item, char = queued(bridge, "echo")
    room = item.msg.group_openid
    image = shelf.stage(sample(), character=char, tag="大笑", source="group", room=room)
    shelf.review(image.id, "approve")
    decoy = shelf.stage(sample("green"), character=char, tag="大笑", source="group", room=room)
    shelf.review(decoy.id, "approve")
    service._choose = AsyncMock(side_effect=AssertionError("repeat must not run the picker"))
    now = 0
    service.quotas.clock = lambda: now
    assert await service.repeat(item, char, image.digest, asyncio.Event(), lambda: True)
    assert sender.stickers._file.await_args.args[1] == shelf.image(image.id)
    assert item.audit.status == "sent" and item.audit.media == "sent" and item.audit.segments == 1
    assert service._receipt(item, char) == "sent"
    assert bridge._group_history[room][-1].content == "[表情包·大笑]"
    assert not bridge._participation.sent and not sender.sent and not orch.calls
    service._choose.assert_not_awaited()
    other, _ = queued(bridge, "cooldown")
    assert not await service.repeat(other, char, image.digest, asyncio.Event(), lambda: True)
    assert other.audit.media == "group_cooldown"
    now = max(shelf.opt.speaker_cooldown, shelf.opt.group_cooldown) + 1
    other, _ = queued(bridge, "repeat-limit")
    assert not await service.repeat(other, char, image.digest, asyncio.Event(), lambda: True)
    assert other.audit.media == "repeat"
    assert len(sender.api.calls) == 1 and sender.api.calls[0]["msg_seq"] == 1


async def test_unapproved_or_out_of_scope_images_never_use_a_substitute(chat: Any) -> None:  # noqa: F811
    bridge, sender, _ = chat
    service = bridge.stickers
    shelf = service.library
    item, char = queued(bridge, "pending")
    image = shelf.stage(sample(), source="group", room=item.msg.group_openid, character=char, tag="大笑")
    assert not await service.repeat(item, char, image.digest, asyncio.Event(), lambda: True)
    shelf.review(image.id, "approve")
    stale, _ = queued(bridge, "chain-stopped")
    assert not await service.repeat(stale, char, image.digest, asyncio.Event(), lambda: False)
    assert stale.audit.media == "skipped"
    denied = shelf.stage(
        sample("red"), source="group", room=item.msg.group_openid, character="other", tag="大笑",
    )
    shelf.review(denied.id, "approve")
    wrong_char, _ = queued(bridge, "character")
    assert not await service.repeat(wrong_char, char, denied.digest, asyncio.Event(), lambda: True)
    other = _group_msg("other", "", mentioned=False)
    other.group_openid = "elsewhere"
    simulation = _group_msg("simulation", "", mentioned=False)
    simulation.simulated = True
    bot = _group_msg("bot", "", mentioned=False)
    bot.author_is_bot = True
    for msg in (other, private(), simulation, bot):
        item, _ = queued(bridge, "", msg)
        assert not await service.repeat(item, char, image.digest, asyncio.Event(), lambda: True)
    for digest in ("", "a" * 64):
        item, _ = queued(bridge, "no-image-" + digest)
        assert not await service.repeat(item, char, digest, asyncio.Event(), lambda: True)
    assert not sender.api.calls and not sender.sent and not service.quotas.recent
    sender.stickers._file.assert_not_awaited()


@pytest.mark.parametrize("change", ["disable", "cancel", "expired", "muted", "off", "remove"])
async def test_repeat_rechecks_after_upload(chat: Any, change: str) -> None:  # noqa: F811
    bridge, sender, _ = chat
    service = bridge.stickers
    item, char = queued(bridge, "guard")
    image = service.library.stage(sample(), character=char, tag="大笑", source="local")
    service.library.review(image.id, "approve")
    cancelled = asyncio.Event()
    valid = True

    async def upload(*args: Any) -> str:
        nonlocal valid
        if change == "disable":
            service.library.configure({"enabled": False})
        elif change == "cancel":
            cancelled.set()
        elif change == "expired":
            valid = False
        elif change == "muted":
            bridge.config.reply_enabled = False
        elif change == "off":
            bridge.config.random_reply_enabled = False
        elif change == "remove":
            service.library.review(image.id, "disable")
        return "uploaded"

    sender.stickers._file.side_effect = upload
    assert not await service.repeat(item, char, image.digest, cancelled, lambda: valid)
    sender.stickers._file.assert_awaited_once()
    assert item.audit.media == "skipped" and not item.audit.segments
    assert not sender.api.calls and not sender.sent and not service.quotas.recent
    assert not service.quotas.pending and not bridge._group_history


async def test_unconfirmed_repeat_is_not_retried(chat: Any) -> None:  # noqa: F811
    bridge, sender, _ = chat
    service = bridge.stickers
    item, char = queued(bridge, "uncertain")
    image = service.library.stage(sample(), character=char, tag="大笑", source="local")
    service.library.review(image.id, "approve")
    sender.api.fail = True
    assert not await service.repeat(item, char, image.digest, asyncio.Event(), lambda: True)
    assert item.audit.status == "unknown" and service._receipt(item, char) == "unknown"
    retry, _ = queued(bridge, "uncertain")
    assert not await service.repeat(retry, char, image.digest, asyncio.Event(), lambda: True)
    assert retry.audit.media == "duplicate" and not service.quotas.recent
    assert len(sender.api.calls) == 1 and not sender.sent and not bridge._group_history


async def test_repeated_is_group_only_and_prefers_local_room_submissions(chat: Any) -> None:  # noqa: F811
    bridge, sender, _ = chat
    service = bridge.stickers
    shelf = service.library
    item, char = queued(bridge, "rank")
    direct, _ = queued(bridge, "", private())
    shared = shelf.stage(sample(), source="repeated", room="source", character=char, tag="")
    shelf.review(shared.id, "approve", tag="大笑", confirmed=True)
    local = shelf.stage(sample("green"), source="local", character=char, tag="大笑")
    shelf.review(local.id, "approve")
    first, _, _ = await service._choose(item, char, "大笑", None, "")
    assert first and first.id == shared.id
    private_pick, _, _ = await service._choose(direct, char, "大笑", None, "")
    assert private_pick and private_pick.id == local.id
    own = shelf.stage(sample("red"), source="group", room=item.msg.group_openid, character=char, tag="大笑")
    shelf.review(own.id, "approve")
    winner, _, _ = await service._choose(item, char, "大笑", None, "")
    assert winner and winner.id == own.id
    assert await service.repeat(item, char, shared.digest, asyncio.Event(), lambda: True)
    assert sender.stickers._file.await_args.args[1] == shelf.image(shared.id)
