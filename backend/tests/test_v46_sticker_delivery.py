"""Real delivery barrier and in-memory journal with a synthetic QQ transport."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.bridge_delivery import TextDelivery
from backend.adapters.qq_bot.delivery_ledger import digest
from backend.engine.shared.delivery import PendingTurn
from backend.engine.shared.models import GroupContext, GroupSocial, OutputBubble, TurnTrace
from backend.tests.test_qq_group_rhythm import _group_msg
from backend.tests.test_qq_sticker_bridge import chat  # noqa: F401
from backend.tests.test_qq_sticker_repeat_delivery import queued
from backend.tests.test_qq_stickers import sample

pytestmark = pytest.mark.asyncio


async def prepare(bridge: QQBotBridge, count: int = 1) -> tuple[TextDelivery, PendingTurn]:
    """Record a real non-mention opening; never stub the volatile social permission."""
    msg = _group_msg("bonus", "哇，单抽就中了", mentioned=False)
    item, char = queued(bridge, msg.msg_id, msg)
    item.clean_text = item.original_text = msg.content
    item.audit.social = GroupSocial(target="room", reason="ambient")
    bridge._observe_group(msg, msg.content, event_key=item.audit.key)
    shelf = bridge.stickers.library
    sticker = shelf.stage(sample(), character=char, tag="震惊", source="local")
    shelf.review(sticker.id, "approve")
    shelf.configure({"strong_probability": 1.0, "append_probability": 1.0})
    state = await bridge._ensure_session_exists(item.session_id, char)
    assert await bridge.delivery.admit(bridge, item)
    send = TextDelivery(bridge, item, char, asyncio.Event())
    assert send.valid()
    parts = ["诶！？真的假的！", "一发？", "就一发？", "你这手气", "借我一下啦！"][:count]
    trace = TurnTrace(
        session_id=item.session_id, trace_id="tr_bonus", character_id=char, user_input=msg.content,
        state_snapshot=state.model_dump(mode="json"), turn_index=1, memory_journal=True,
        final_output="\n".join(parts), output_bubbles=[OutputBubble(text=text) for text in parts],
        search_status="skipped", search_reason="excluded",
        group_context=GroupContext(
            mode="group", group_scope=msg.group_openid, speaker_id=msg.actor_openid,
            sampled=True, social=item.audit.social,
        ),
    )
    trace.streaming_buffer_gate.expr_parsed = "surprised"
    sync = dict(turn_count=1, expression="surprised", last_interaction_at=trace.timestamp.isoformat())
    return send, PendingTurn(trace, sync, item.clean_text, True, False)


async def after(send: TextDelivery, pending: PendingTurn) -> None:
    assert send.complete
    await send.bridge.stickers.after_text(
        send.item, send.char, pending.trace.final_output, "surprised",
        pending.trace, len(send.confirmed), send.abort,
    )


def journal(send: TextDelivery) -> dict[tuple[str, int], tuple[str, str]]:
    return {
        (kind, seq): (status, receipt)
        for kind, seq, status, receipt in send.logbook.db.execute(
            "SELECT kind,seq,status,receipt FROM parts WHERE k=?", (send.key,),
        )
    }


@pytest.mark.parametrize("count", [1, 2, 4, 5])
async def test_wire_offset_preserves_text_journal_and_opening(
    chat: Any, count: int,  # noqa: F811
) -> None:
    bridge, sender, _ = chat
    send, pending = await prepare(bridge, count)
    expected = pending.trace.final_output.splitlines()
    order: list[tuple[str, int]] = []
    original: Callable[..., Awaitable[dict[str, str]]] = sender.api.post_group_message
    text: Callable[..., Awaitable[str]] = sender.send_reply

    async def picture(**kwargs: Any) -> dict[str, str]:
        order.append(("image", kwargs["msg_seq"]))
        return await original(**kwargs)

    async def reply(msg: Any, body: str, seq: int) -> str:
        order.append(("text", seq))
        return await text(msg, body, seq)

    sender.api.post_group_message = picture
    sender.send_reply = reply
    assert await send.deliver(pending)
    await after(send, pending)
    assert sender.sent == expected == send.confirmed
    assert pending.trace.final_output == "\n".join(expected)
    assert pending.trace.delivery_complete and pending.trace.delivery_key == send.key
    offset = int(count < 5)
    assert order == [("image", 1)] * offset + [("text", i + 1 + offset) for i in range(count)]
    rows = journal(send)
    for n in range(1, count + 1):
        assert rows["text", n] == ("confirmed", digest(f"sim-bonus-{n + offset}"))
    if offset:
        assert rows["media.prepend", 1] == ("confirmed", "")
        assert rows["media.prepend.upload", 1] == ("uploaded", "")
        history = list(bridge._group_history[send.item.msg.group_openid])
        assert history[-1].is_self and history[-1].content == "[表情包·震惊]"
        assert not bridge.social.still_open(
            send.item.msg, send.item.audit, history, bridge.assets.get_config()
        )
        assert send.valid()  # only this turn's own confirmed image is exempt
    else:
        sender.stickers._file.assert_not_awaited()
        assert len(rows) == 5
    assert not await bridge.delivery.admit(bridge, send.item)


@pytest.mark.parametrize("fault", ["upload", "ack", "draw"])
async def test_unconfirmed_image_reserves_a_slot_only_after_post_begins(
    chat: Any, fault: str,  # noqa: F811
) -> None:
    bridge, sender, _ = chat
    send, pending = await prepare(bridge)
    if fault == "upload":
        sender.stickers._file.side_effect = TimeoutError("upload")
    elif fault == "ack":
        sender.api.fail = True
    else:
        bridge.stickers.library.configure({"strong_probability": 0.5})
    draw = bridge.stickers.roll = Mock(return_value=0.8)
    assert await send.deliver(pending)
    attempts = draw.call_count
    assert attempts >= 1 and send.item.sticker_decided
    await after(send, pending)
    assert draw.call_count == attempts
    assert send.receipts == ["sim-bonus-2" if fault == "ack" else "sim-bonus-1"]
    rows = journal(send)
    assert rows["text", 1] == ("confirmed", digest(send.receipts[0]))
    assert len(sender.api.calls) == int(fault == "ack")
    assert len(bridge._group_history[send.item.msg.group_openid]) == 1
    assert not bridge.stickers.quotas.pending
    if fault == "ack":
        assert send.item.prepend_attempted and rows["media.prepend", 1] == ("unknown", "")
    elif fault == "upload":
        assert rows["media.prepend.upload", 1] == ("upload_failed", "")
        assert ("media.prepend", 1) not in rows
    else:
        assert attempts == 1 and len(rows) == 1


@pytest.mark.parametrize("change", ["cancel", "interrupt", "disable", "mute"])
async def test_recheck_permission_between_upload_and_send(
    chat: Any, change: str,  # noqa: F811
) -> None:
    bridge, sender, _ = chat
    send, pending = await prepare(bridge)

    async def upload(*args: Any) -> str:
        if change == "cancel":
            send.abort.set()
        elif change == "interrupt":
            peer = _group_msg("later", "换个话题", member_openid="another")
            bridge._observe_group(peer, peer.content)
        elif change == "disable":
            bridge.stickers.library.configure({"enabled": False})
        else:
            bridge.config.random_reply_enabled = False
        return "file"

    sender.stickers._file.side_effect = upload
    assert await send.deliver(pending) is (change == "disable")
    sender.stickers._file.assert_awaited_once()
    assert not sender.api.calls and not bridge.stickers.quotas.pending
    assert not send.item.prepend_attempted
    if change == "disable":
        await after(send, pending)
        assert send.receipts == ["sim-bonus-1"]
    else:
        assert not sender.sent and not send.valid()
        assert journal(send)["text", 1] == ("planned", "")


async def test_later_peer_still_closes_opening_after_image_went_out(
    chat: Any,  # noqa: F811
) -> None:
    bridge, sender, _ = chat
    send, pending = await prepare(bridge)
    original: Callable[..., Awaitable[dict[str, str]]] = sender.api.post_group_message

    async def interrupt(**kwargs: Any) -> dict[str, str]:
        ack = await original(**kwargs)
        peer = _group_msg("interruption", "快来一下", member_openid="another")
        bridge._observe_group(peer, peer.content)
        return ack

    sender.api.post_group_message = interrupt
    assert not await send.deliver(pending)
    assert len(sender.api.calls) == 1 and not sender.sent
    assert not send.valid()
    rows = journal(send)
    assert rows["media.prepend", 1] == ("confirmed", "")
    assert rows["text", 1] == ("planned", "")


async def test_recovery_commits_only_confirmed_text_after_image(
    chat: Any,  # noqa: F811
) -> None:
    bridge, sender, orch = chat
    send, pending = await prepare(bridge, 2)
    sender.send_reply = AsyncMock(side_effect=["receipt-for-2", TimeoutError("lost text ack")])
    assert await send.deliver(pending)
    assert not send.complete and pending.trace.final_output == "诶！？真的假的！"
    assert [call.args[2] for call in sender.send_reply.await_args_list] == [2, 3]
    rows = journal(send)
    assert rows["text", 1] == ("confirmed", digest("receipt-for-2"))
    assert rows["text", 2] == ("unknown", "")
    # Simulate loss of the worker between platform acceptance and local commit.
    orch.resume_post_turn = Mock(side_effect=lambda turn, ticket: ticket.settled())
    orch.drain_session_jobs = AsyncMock()
    await bridge.delivery.recover(bridge, send.session)
    await bridge.delivery.recover(bridge, send.session)
    recovered = await bridge.store.get_trace_by_turn(send.session, 1)
    assert recovered and recovered.delivery_key == send.key and not recovered.delivery_complete
    assert recovered.final_output == "诶！？真的假的！"
    assert len(sender.api.calls) == 1 and sender.send_reply.await_count == 2
    orch.resume_post_turn.assert_called_once()


async def test_rollback_restores_skipped_search_veto(chat: Any) -> None:  # noqa: F811
    bridge, sender, _ = chat
    send, pending = await prepare(bridge)
    cfg = bridge.assets.get_config().pipeline
    cfg.stickers = cfg.stickers.model_copy(update={"group_expression_enabled": False})
    bridge.stickers.llm = AsyncMock()
    assert await send.deliver(pending)
    await after(send, pending)
    assert send.receipts == ["sim-bonus-1"] and not sender.api.calls
    bridge.stickers.llm.complete_json.assert_not_awaited()
    sender.stickers._file.assert_not_awaited()
    assert bridge.stickers.events[0]["reason"] == "search_guard"
