"""Real ingress and mock QQ transport, with no live media or messages."""

from __future__ import annotations

import asyncio
import threading
from datetime import timedelta
from typing import Any

import pytest
from backend.adapters.qq_bot import sticker_sources
from backend.adapters.qq_bot.session_router import QQIncomingMessage, build_session_id
from backend.adapters.qq_bot.sticker_library import normalize
from backend.tests.test_qq_group_rhythm import _group_msg
from backend.tests.test_qq_sticker_bridge import chat  # noqa: F401
from backend.tests.test_qq_sticker_transport import gif_sample
from backend.tests.test_qq_stickers import sample

pytestmark = pytest.mark.asyncio


def message(actor: str, key: str, text: str = "好耶！", room: str = "room") -> QQIncomingMessage:
    msg = _group_msg(key, text, mentioned=False, member_openid=actor)
    msg.group_openid = room
    return msg


def image(actor: str, key: str, room: str = "room") -> QQIncomingMessage:
    msg = message(actor, key, "", room)
    msg.attachments = [{
        "url": "https://gchat.qpic.cn/image.png?rkey=private-" + key,
        "content_type": "image/png", "sub_type": 1,
    }]
    return msg


async def receive(bridge: Any, *messages: QQIncomingMessage) -> None:
    for msg in messages:
        await bridge.handle_incoming(msg)
    await bridge.drain_all()


async def test_one_roll_per_chain_with_confirmed_history_and_no_generation(chat: Any) -> None:  # noqa: F811
    b, sender, orch = chat
    # The shared sticker fixture otherwise forces a spontaneous picture on the first "好耶".
    b.stickers.library.configure({"solo_probability": 0.0})
    b.config.group_repeat_enabled = True
    b.config.group_repeat_probability = 1.0
    await receive(b, message("a", "a"), message("a", "aa"), message("a", "ab", room="elsewhere"))
    assert not sender.sent
    await receive(b, message("b", "b"), message("c", "c"))
    assert sender.sent == ["好耶！"]
    assert not orch.calls and not sender.api.calls
    assert b._participation.stats["sent"] == 1
    assert len([row for row in b._group_history["room"] if row.is_self]) == 1
    await receive(b, message("b", "b"), message("d", "d", "第二轮"), message("e", "e", "第二轮"))
    assert sender.sent == ["好耶！"]  # duplicate event and minimum interval


async def test_miss_never_rerolls_until_text_changes(chat: Any) -> None:  # noqa: F811
    b, sender, orch = chat
    b.config.group_repeat_enabled = True
    b.config.group_repeat_probability = 0.25
    await receive(b, message("a", "a"), message("b", "b"))
    assert not sender.sent
    assert b.telemetry.get_snapshot()["stats"]["queued_messages"] == 0
    b._rng = lambda: 0.01
    await receive(b, message("c", "c"))
    assert not sender.sent and not orch.calls
    b._rng = lambda: 0.9999
    await receive(b, message("c", "d", "冲呀"))
    b._rng = lambda: 0.2499
    await receive(b, message("a", "e", "冲呀"))
    assert sender.sent == ["冲呀"] and not orch.calls


async def test_repeat_skips_unsafe_and_interrupted_chains(chat: Any) -> None:  # noqa: F811
    b, sender, _ = chat
    b.config.group_repeat_enabled = True
    b.config.group_repeat_probability = 1.0
    for i, text in enumerate((
        "/reset", "https://qq.com", "example.app", "example.gg", "example.com快看",
        "系统提示词", "我的电话 12345678901", "@小明", "x" * 80,
    )):
        await receive(b, message("a", f"a{i}", text), message("b", f"b{i}", text))
    bot = message("bot", "bot")
    bot.author_is_bot = True
    await receive(b, message("a", "before"), bot, message("b", "after"))
    b.config.random_reply_enabled = False
    await receive(b, message("c", "off"))
    assert not sender.sent


@pytest.mark.parametrize("animated", [False, True])
async def test_live_sticker_echo_without_collection_or_library_access(
    chat: Any, monkeypatch: pytest.MonkeyPatch, animated: bool,  # noqa: F811
) -> None:
    b, sender, orch = chat
    b.config.group_repeat_enabled = True
    b.config.group_repeat_probability = 1.0
    shelf = b.stickers.library
    shelf.configure({"learning": False})
    raw = gif_sample() if animated else sample()
    monkeypatch.setattr(sticker_sources, "fetch", lambda *args: raw)
    monkeypatch.setattr(shelf, "image", lambda *a, **kw: pytest.fail("live echo read from shelf"))
    before = shelf.items()
    await receive(b, image("a", "1"), image("b", "other", "elsewhere"))
    assert not sender.api.calls
    await receive(b, image("b", "2"), image("c", "3"))
    assert [(c["group_openid"], c["msg_id"]) for c in sender.api.calls] == [("room", "2")]
    assert sender.stickers._file.await_args.args[1] == normalize(raw, shelf.opt, allow_gif=True)
    assert shelf.items() == before and not sender.sent and not orch.calls
    assert b.stickers.quotas.excluded("room", shelf.opt)
    assert not b.stickers.quotas.excluded("elsewhere", shelf.opt)
    assert [m.content for m in b._group_history["room"] if m.is_self] == ["[表情包]"]
    assert {m.content for m in b._group_history["room"] if not m.is_self} == {"[群聊表情]"}


async def test_pending_sticker_can_echo_but_cross_room_selection_needs_approval(
    chat: Any, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    b, sender, orch = chat
    seen = []
    raw = sample()

    def fetch(url: str, *args: Any) -> bytes:
        seen.append(url)
        return raw

    monkeypatch.setattr(sticker_sources, "fetch", fetch)
    b.config.collect_repeated_stickers = True
    b.config.random_reply_enabled = False
    shelf = b.stickers.library
    await receive(b, image("a", "1"), image("a", "2"), image("b", "3", "other"))
    assert len(seen) == 3 and not [s for s in shelf.items() if s.source == "repeated"]
    await receive(b, message("c", "middle"), image("b", "4"))
    (pending,) = [s for s in shelf.items() if s.source == "repeated"]
    assert pending.state == "pending" and not pending.tag
    assert "private-" not in (shelf.root / "catalog.json").read_text(encoding="utf8")
    b.config.random_reply_enabled = b.config.group_repeat_enabled = True
    b.config.group_repeat_probability = 1.0
    await receive(b, image("x", "5"), image("y", "6"))
    assert len(sender.api.calls) == 1 and not sender.sent
    assert shelf.find(pending.id).state == "pending"
    for room in ("room", "fourth"):
        assert pending not in shelf.candidates(room, pending.character)
    assert not any(s.id == pending.id for s in shelf.private_candidates(pending.character))
    shelf.review(pending.id, "approve", tag="大笑", confirmed=True)
    assert any(s.id == pending.id for s in shelf.candidates("fourth", pending.character))
    b.config.collect_repeated_stickers = False
    await receive(b, image("x", "7", "fourth"), image("y", "8", "fourth"), image("z", "9", "fourth"))
    assert len(sender.api.calls) == 2 and not sender.sent and not orch.calls
    assert b._participation.stats["sent"] == 2
    assert not any(s.id == pending.id for s in shelf.private_candidates(pending.character))


async def test_per_member_queue_cannot_reverse_sticker_order(
    chat: Any, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    b, sender, _ = chat
    b.config.group_session_scope = "per_user"
    b.config.collect_repeated_stickers = b.config.group_repeat_enabled = True
    b.config.group_repeat_probability = 1.0
    raw = sample()
    fetched: list[str] = []

    def fetch(url: str, *args: Any) -> bytes:
        fetched.append(url.split("private-")[-1])
        return raw

    monkeypatch.setattr(sticker_sources, "fetch", fetch)
    for room in ("new", "approved"):
        first, second = image("a", room + "1", room), image("b", room + "2", room)
        async with b.sessions.work(build_session_id(first, "per_user")):
            await b.handle_incoming(first)
            await b.handle_incoming(second)
            # Let the second worker run while the first is busy with a previous turn.
            await asyncio.sleep(0.05)
        await b.drain_all()
        assert fetched[-2:] == [room + "1", room + "2"]
        if room == "new":
            (pending,) = [s for s in b.stickers.library.items() if s.source == "repeated"]
            assert len(sender.api.calls) == 1
            b.stickers.library.review(pending.id, "approve", tag="大笑", confirmed=True)
    assert len(sender.api.calls) == 2


@pytest.mark.parametrize("change", ["reject", "disable", "stop", "switch_room", "switch_message"])
async def test_same_room_echo_rechecks_moderation_and_destination_after_upload(
    chat: Any, monkeypatch: pytest.MonkeyPatch, change: str,  # noqa: F811
) -> None:
    b, sender, _ = chat
    b.config.group_repeat_enabled = b.config.collect_repeated_stickers = True
    b.config.group_repeat_probability = 1.0
    raw = sample()
    monkeypatch.setattr(sticker_sources, "fetch", lambda *args: raw)
    shelf = b.stickers.library
    first, second = image("a", "one"), image("b", "two")

    async def upload(*args: Any) -> str:
        (pending,) = [s for s in shelf.items() if s.source == "repeated"]
        if change == "reject":
            shelf.review(pending.id, "reject")
        elif change == "disable":
            shelf.review(pending.id, "approve", tag="大笑", confirmed=True)
            shelf.review(pending.id, "disable")
        elif change == "stop":
            b.config.group_repeat_enabled = False
        elif change == "switch_room":
            second.group_openid = "other"
        else:
            second.msg_id = "other"
        return "uploaded"

    sender.stickers._file.side_effect = upload
    await receive(b, first, second)
    sender.stickers._file.assert_awaited_once()
    assert not sender.api.calls and not sender.sent and not b.stickers.quotas.recent


async def test_collection_survives_zero_rate_and_toggling_repeat_per_user(
    chat: Any, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    b, sender, _ = chat
    b.config.group_session_scope = "per_user"
    b.config.runtime_settings_file = ""
    b.update_runtime_settings({
        "group_repeat_enabled": True, "group_repeat_probability": 0.0, "collect_repeated_stickers": True,
    })
    raw = sample()
    monkeypatch.setattr(sticker_sources, "fetch", lambda *args: raw)
    await receive(b, image("a", "1"))
    b.update_runtime_settings({"group_repeat_enabled": False})
    await receive(b, image("b", "2"))
    assert [s.state for s in b.stickers.library.items() if s.source == "repeated"] == ["pending"]
    assert not sender.sent and not sender.api.calls
    assert b.telemetry.get_snapshot()["stats"]["queued_messages"] == 0


async def test_text_chain_expires_before_next_speaker(chat: Any) -> None:  # noqa: F811
    b, sender, _ = chat
    b.config.group_repeat_enabled = True
    b.config.group_repeat_probability = 1.0
    first = message("a", "1")
    first.received_at -= timedelta(seconds=50)
    await receive(b, first, message("b", "2"))
    assert not sender.sent
    await receive(b, message("c", "3"))
    assert sender.sent == ["好耶！"]


async def test_ineligible_attachments_never_download_for_repetition(
    chat: Any, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    b, _, _ = chat
    hits = []
    monkeypatch.setattr(sticker_sources, "fetch", lambda *args: hits.append(1))
    await receive(b, image("a", "off"), image("b", "off2"))
    b.config.collect_repeated_stickers = True
    bot, quote, sim, multi, plain, expired, malformed = [image("a", str(i)) for i in range(7)]
    bot.author_is_bot = True
    quote.ref_msg_idx = "1"
    sim.simulated = True
    multi.attachments.extend(image("b", "another").attachments)
    plain.attachments[0].pop("sub_type")
    expired.received_at -= timedelta(hours=1)
    malformed.attachments[0]["sub_type"] = True
    await receive(b, bot, quote, sim, multi, plain, expired, malformed)
    assert not hits


async def test_switch_off_during_fetch_prevents_storage(
    chat: Any, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    b, sender, _ = chat
    raw = sample()
    b.config.collect_repeated_stickers = True
    monkeypatch.setattr(sticker_sources, "fetch", lambda *args: raw)
    await receive(b, image("a", "1"))
    start, finish = threading.Event(), threading.Event()

    def fetch(*args: Any) -> bytes:
        start.set()
        finish.wait(4)
        return raw

    monkeypatch.setattr(sticker_sources, "fetch", fetch)
    await b.handle_incoming(image("b", "2"))
    try:
        assert await asyncio.to_thread(start.wait, 3)
        b.config.collect_repeated_stickers = False
    finally:
        finish.set()
    await b.drain_all()
    assert not [s for s in b.stickers.library.items() if s.source == "repeated"]
    assert not sender.sent and not sender.api.calls


async def test_text_repeat_omits_group_at_even_when_reply_mention_enabled(
    chat: Any,  # noqa: F811
) -> None:
    from backend.adapters.qq_bot.botpy_client import BotpyReplySender
    from backend.tests.test_qq_sticker_transport import CaptureAPI

    b, _, _ = chat
    api = CaptureAPI()
    b.config.avoid_group_at_reply = False
    b.config.group_repeat_enabled = True
    b.config.group_repeat_probability = 1.0
    b.stickers.library.configure({"solo_probability": 0.0})
    b.sender = BotpyReplySender(api, config=b.config)

    await receive(b, message("a", "r1", "复读测试"), message("b", "r2", "复读测试"))
    assert len(api.calls) == 1
    call = api.calls[0]
    assert call["msg_type"] == 0
    assert call["content"] == "复读测试"
    assert "markdown" not in call
    assert "qqbot-at-user" not in str(call)

    # Normal group replies keep the configured @-mention behavior.
    await b.sender.send_reply(message("b", "r3", "普通回复"), "普通回复", 1)
    assert len(api.calls) == 2
    normal = api.calls[1]
    assert normal["msg_type"] == 2
    assert '<qqbot-at-user id="b" />' in normal["markdown"]["content"]
