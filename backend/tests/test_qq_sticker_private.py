"""Offline replay of ordinary QQ turns and requests with private routing."""

from collections.abc import AsyncIterator
from typing import Any

import pytest
from backend.adapters.qq_bot.botpy_client import extract_botpy_mentions
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.engine.shared.models import StreamEvent
from backend.tests.test_qq_group_rhythm import _group_msg
from backend.tests.test_qq_sticker_bridge import chat  # noqa: F401
from backend.tests.test_qq_stickers import sample


def private(text: str, mid: str = "one", user: str = "alice") -> QQIncomingMessage:
    return QQIncomingMessage(
        channel_type="c2c", user_openid=user, msg_id=mid, content=text, mentioned=False
    )


def answer(orch: Any, text: str, expression: str = "happy") -> None:
    async def stream(**kwargs: Any) -> AsyncIterator[StreamEvent]:
        orch.calls.append(kwargs)
        yield StreamEvent(event="expression", data={"expression": expression})
        yield StreamEvent(event="token", data={"delta": text})

    orch.run_turn_stream = stream


async def run(bridge: Any, msg: QQIncomingMessage) -> None:
    await bridge.handle_incoming(msg)
    await bridge.drain_all()


@pytest.mark.asyncio
async def test_ordinary_greeting_with_qq_self_mention_uses_saved_probability(
    chat: Any,  # noqa: F811
) -> None:
    bridge, sender, orch = chat
    bridge.set_bot_identity("login_id", "测试机器人")
    bridge.stickers.library.configure({"append_probability": 1.0, "strong_probability": 0.25})
    bridge.stickers.roll = lambda: 0.9999
    answer(orch, "早上好……不对，这都下午了吧。\n你可真行。")
    mention = {"id": "room_id", "username": "测试机器人", "bot": True, "is_you": True}
    msg = _group_msg("greet", "<@room_id> 早上好")
    msg.raw_mentions = [mention]
    msg.mentions = extract_botpy_mentions(None, {"mentions": msg.raw_mentions})
    assert bridge.stickers.explicit(msg, "发个表情") == "auto"
    await run(bridge, msg)
    assert len(sender.api.calls) == 1 and sender.api.calls[0]["msg_seq"] == 2
    assert bridge.stickers.events[0]["tag"] == "问候"
    assert bridge.stickers.events[0]["reason"] == "sent"

    answer(orch, "哈哈哈！")
    msg = msg.model_copy(update={"msg_id": "strong", "content": "<@room_id> 哈哈哈"})
    await run(bridge, msg)
    event = bridge.stickers.events[0]
    assert event["reason"] == "sampled_out" and event["strong"] is True
    assert event["probability"] == 0.25 and len(sender.api.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["other", "mixed", "string", "human", "mismatch"])
async def test_qq_self_mention_exception_does_not_accept_another_target(
    chat: Any, case: str,  # noqa: F811
) -> None:
    bridge, sender, orch = chat
    bridge.set_bot_identity("login_id", "测试机器人")
    answer(orch, "早上好！")
    msg = _group_msg("greet", "<@room_id> 早上好")
    msg.raw_mentions = [{
        "id": "room_id", "username": "测试机器人", "bot": case != "human",
        "is_you": "false" if case == "string" else case != "other",
    }]
    if case == "mixed":
        msg.raw_mentions.append({"id": "someone", "bot": False, "is_you": False})
    msg.mentions = extract_botpy_mentions(None, {"mentions": msg.raw_mentions})
    if case == "mismatch":
        msg.mentions[0].openid = "someone"
    assert not bridge.stickers.explicit(msg, "发个表情")
    await run(bridge, msg)
    assert not sender.api.calls and bridge.stickers.events[0]["reason"] == "other_target"


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["group", "c2c"])
@pytest.mark.parametrize("roll,expected", [(0.0, True), (0.99, False)])
async def test_casual_reply_can_append_without_being_asked(
    chat: Any, channel: str, roll: float, expected: bool,  # noqa: F811
) -> None:
    bridge, sender, orch = chat
    answer(orch, "被你这么一夸，我还想再听两句呢！", "shy")
    bridge.stickers.roll = lambda: roll
    msg = private("你真可爱") if channel == "c2c" else _group_msg("one", "你真可爱")
    await run(bridge, msg)
    assert sender.sent == ["被你这么一夸，我还想再听两句呢！"]
    assert len(sender.api.calls) == int(expected)
    if expected:
        assert sender.api.calls[0]["msg_seq"] == 2
        assert sender.api.calls[0]["msg_id"] == "one"
        assert bridge.stickers.events[0]["reason"] == "sent"
    if channel == "c2c":
        assert not bridge._group_history


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["来一张笑的表情", "发一张你最喜欢的表情包", "/发表情 大笑"])
async def test_private_direct_request_and_receipt(chat: Any, text: str) -> None:  # noqa: F811
    bridge, sender, orch = chat
    await run(bridge, private(text))
    assert not orch.calls and not sender.sent
    assert len(sender.api.calls) == 1 and sender.api.calls[0]["openid"] == "alice"
    assert sender.api.calls[0]["msg_seq"] == 1
    await run(bridge, private("发了吗", "two"))
    assert "收到发送确认" in sender.sent[-1]
    await run(bridge, private("发了吗", "three", "bob"))
    assert "没有" in sender.sent[-1]
    assert len(sender.api.calls) == 1 and not bridge._group_history


@pytest.mark.asyncio
async def test_private_cooldowns_and_group_only_images_are_isolated(chat: Any) -> None:  # noqa: F811
    bridge, sender, _ = chat
    shelf = bridge.stickers.library
    char = bridge.config.default_character_id
    group = shelf.stage(sample(), source="group", room="g_rhythm", character=char, tag="比心")
    shelf.review(group.id, "approve")
    await run(bridge, private("发个比心的表情包"))
    assert "没有合适" in sender.sent[-1] and not sender.api.calls
    local = shelf.stage(sample("red"), source="local", character=char, tag="比心")
    shelf.review(local.id, "approve")
    await run(bridge, private("发个比心的表情包", "two"))
    assert bridge.stickers.events[0]["id"] == local.id
    await run(bridge, private("发个比心的表情包", "three"))
    assert "冷却" in sender.sent[-1] and "群里" not in sender.sent[-1]
    await run(bridge, private("发个比心的表情包", "two", "bob"))
    await run(bridge, _group_msg("two", "发个比心的表情包"))
    assert bridge.stickers.events[0]["id"] == group.id
    assert len(sender.api.calls) == 3


@pytest.mark.asyncio
async def test_private_does_not_learn_or_append_on_failure_or_distress(chat: Any) -> None:  # noqa: F811
    bridge, sender, orch = chat
    answer(orch, "我会听你说的。", "sad")
    await run(bridge, private("真的很难过，家人住院了"))
    assert not sender.api.calls
    msg = private("发个表情", "two")
    msg.attachments = [{"url": "https://example.invalid/image.png", "content_type": "image/png"}]
    assert not bridge.stickers.explicit(msg, msg.content)
    assert not await bridge.stickers.intake(msg, msg.content)
    assert not bridge.stickers.index.marked()
    answer(orch, "哈哈哈！")
    bridge._safe_send = lambda *a, **kw: _failed()
    await run(bridge, private("哈哈哈", "three"))
    assert not sender.api.calls


async def _failed() -> bool:
    return False
