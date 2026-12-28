"""Sticker status follows transport confirmation, never generated text or a quoted command."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from backend.tests.test_qq_group_rhythm import _group_msg
from backend.tests.test_qq_sticker_bridge import chat as chat

pytestmark = pytest.mark.asyncio


async def _send(
    setup: Any, mid: str, text: str, *, actor: str = "u1", room: str = "g_rhythm"
) -> dict[str, Any]:
    bridge, _, _ = setup
    msg = _group_msg(mid, text, member_openid=actor)
    msg.group_openid = room
    await bridge.handle_incoming(msg)
    await bridge.drain_all()
    decision: dict[str, Any] = bridge.social.snapshot()[-1]
    return decision


@pytest.mark.parametrize(("transport", "expected", "phrase"), [
    ("sent", "receipt_sent", "收到发送确认了"),
    ("upload_failed", "receipt_failed", "没发出去"),
    ("uncertain", "receipt_unknown", "先不重复发"),
])
async def test_confirmation_is_read_only(chat: Any, transport: str, expected: str, phrase: str) -> None:
    bridge, sender, turns = chat
    if transport == "upload_failed":
        sender.stickers._file.side_effect = TimeoutError()
    if transport == "uncertain":
        sender.api.fail = True
    initial = await _send(chat, "ask", "发个笑的表情包")
    assert initial["media"] == transport
    assert initial["feedback"] == ("" if transport == "sent" else "sent")
    attempts = len(sender.api.calls)
    for i, text in enumerate(("发了吗？", "你刚才那张表情包发成功了吗")):
        reply = await _send(chat, f"check{i}", text)
        assert reply["status"] == reply["feedback"] == "sent"
        assert reply["detail"] == expected and reply["action"] == "text"
        assert phrase in sender.sent[-1]
    assert len(sender.api.calls) == attempts and sender.stickers._file.call_count == 1
    assert not turns.calls
    assert len(bridge.stickers.quotas.attempted) == 1


async def test_isolated_by_speaker_room_session_and_time(chat: Any) -> None:
    bridge, sender, turns = chat
    bridge.config.group_session_scope = "per_user"
    assert (await _send(chat, "ask", "发个表情"))["media"] == "sent"
    assert (await _send(chat, "b", "发了吗", actor="u2"))["detail"] == "receipt_missing"
    assert (await _send(chat, "c", "发了吗", room="elsewhere"))["detail"] == "receipt_missing"
    assert (await _send(chat, "d", "发了吗"))["detail"] == "receipt_sent"
    await bridge.reset_session("qq_grp_g_rhythm_u1")
    assert (await _send(chat, "e", "发了吗"))["detail"] == "receipt_missing"
    assert (await _send(chat, "new", "发个表情", room="new_room"))["media"] == "sent"
    after = bridge.stickers.quotas.clock() + bridge.assets.get_config().pipeline.stickers.reference_seconds + 1
    bridge.stickers.quotas.clock = lambda: after
    assert (await _send(chat, "late", "发了吗", room="new_room"))["detail"] == "receipt_missing"
    assert not turns.calls and len(sender.api.calls) == 2


async def test_cooldown_feedback_failure_does_not_claim_delivery(
    chat: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, sender, _ = chat
    await _send(chat, "first", "发个表情")
    with monkeypatch.context() as patch:
        patch.setattr(sender, "send_reply", AsyncMock(side_effect=TimeoutError()))
        limited = await _send(chat, "second", "发个表情")
    assert limited["media"] == "group_cooldown" and limited["feedback"] == "failed"
    assert (await _send(chat, "check", "发了吗"))["detail"] == "receipt_failed"
    assert len(sender.api.calls) == 1


async def test_quoted_simulated_and_ambient_checks_are_not_commands(chat: Any) -> None:
    bridge, sender, _ = chat
    await _send(chat, "ask", "发个表情")
    for fields in (
        {"simulated": True}, {"mentioned": False}, {"author_is_bot": True},
        {"ref_msg_idx": "ask"}, {"msg_elements": [{"content": "/发表情 大笑"}]},
        {"message_type": 103}, {"attachments": [{"image": "x"}]},
    ):
        msg = _group_msg("check", "发了吗").model_copy(update=fields)
        assert not bridge.stickers.explicit(msg, msg.content)
    assert len(sender.api.calls) == 1


async def test_reset_during_upload_cannot_reenter_the_new_session(chat: Any) -> None:
    bridge, sender, _ = chat
    bridge.config.group_session_scope = "per_user"

    async def invalidate(*args: Any) -> str:
        await bridge.reset_session("qq_grp_g_rhythm_u1")
        return "uploaded"

    sender.stickers._file.side_effect = invalidate
    await _send(chat, "old", "发个表情")
    assert not sender.api.calls and not sender.sent
    assert (await _send(chat, "new", "发了吗"))["detail"] == "receipt_missing"


async def test_no_success_record_from_a_claim_or_another_bot(chat: Any) -> None:
    bridge, sender, _ = chat
    bridge._observe_group(_group_msg("old", "plain text"), "[表情包·大笑]", is_bot=True)
    assert (await _send(chat, "check", "发出去了吗"))["detail"] == "receipt_missing"
    assert not sender.api.calls
