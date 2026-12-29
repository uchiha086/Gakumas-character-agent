"""Group admission through the real queue and a recording QQ transport. No network."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.session_router import QQIncomingMessage, QQMention
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.shared.models import StreamEvent
from backend.tests.conftest import REPO_ROOT
from backend.tests.test_qq_group_rhythm import _FakeOrchestrator, _group_msg
from backend.tests.test_qq_sticker_bridge import Sender

pytestmark = pytest.mark.asyncio
OFFER = "要不我来，怎么样？"
ACCEPT = "就听你的"
ROOM = "g_rhythm"


class _Turns(_FakeOrchestrator):
    split = False
    wait: tuple[asyncio.Event, asyncio.Event] | None = None

    async def run_turn_stream(self, **kwargs: Any) -> AsyncIterator[StreamEvent]:
        self.calls.append(kwargs)
        if self.wait:
            started, release = self.wait
            started.set()
            await release.wait()
        # Even a second question must not renew a single-use continuation.
        if self.split:
            yield StreamEvent(event="bubbles", data={"bubbles": [{"text": OFFER}, {"text": "我来吧。"}]})
        else:
            yield StreamEvent(event="token", data={"delta": OFFER})


@dataclass
class _Room:
    bridge: QQBotBridge
    turns: _Turns
    sender: Sender

    async def receive(self, msg: QQIncomingMessage) -> dict[str, Any]:
        assert not msg.simulated  # Exercise delivery tracking with the offline sender.
        await self.bridge.handle_incoming(msg)
        await self.bridge.drain_all()
        return self.bridge.social.snapshot()[-1]

    async def ask(self) -> dict[str, Any]:
        return await self.receive(_group_msg("ask", "想个主意吧"))

    async def accept(self, mid: str = "accept", actor: str = "u1") -> dict[str, Any]:
        return await self.receive(_group_msg(mid, ACCEPT, mentioned=False, member_openid=actor))


@pytest.fixture(scope="module")
def packs() -> FileSystemAssetProvider:
    return FileSystemAssetProvider(REPO_ROOT)


@pytest_asyncio.fixture
async def room(
    tmp_path: Path, packs: FileSystemAssetProvider, monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[_Room]:
    cfg = packs.get_config().model_copy(deep=True)
    monkeypatch.setattr(packs, "get_config", lambda: cfg)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    sender, turns = Sender(), _Turns()
    bridge = QQBotBridge(
        config=QQBotConfig(
            bindings_file="", aliases_file="", runtime_settings_file="",
            sticker_dir=str(tmp_path / "stickers"), vision_enabled=False,
            group_session_scope="per_user", random_reply_enabled=True,
        ),
        assets=packs, sender=sender, store=store, orchestrator=turns,  # type: ignore[arg-type]
        rng=lambda: 0.9999,  # Ordinary ambient sampling would decline every example.
    )
    bridge.stickers.roll = lambda: 0.9999
    try:
        yield _Room(bridge, turns, sender)
    finally:
        if turns.wait:
            turns.wait[1].set()
        await bridge.shutdown()
        await store.close()


async def test_public_delivery_opens_one_opportunity_for_the_original_member(room: _Room) -> None:
    first = await room.ask()
    assert first["status"] == "sent" and first["target"] == "self"
    await asyncio.sleep(0)
    await room.bridge.drain_all()
    assert room.sender.sent == [OFFER] and len(room.turns.calls) == 1

    # Same nickname, different actor. Adjacency does not make this their offer.
    other = await room.accept("interjection", "u2")
    assert not other["priority"] and other["status"] == "skipped"
    accepted = await room.accept()
    assert accepted["priority"] and accepted["target"] == "self"
    assert accepted["reason"] == "continuation" and accepted["status"] == "sent"
    context = room.turns.calls[-1]["group_context"]
    source = context.recent_messages[accepted["anchor"]]
    assert source.source == "delivered" and source.is_self
    assert source.origin_id == "ask" and source.message_id != source.origin_id
    assert accepted["linked"] == source.event_key and source.event_key != first["event"]
    assert context.recent_messages[-1].speaker_id == "u2"
    again = await room.accept("again")
    assert not again["priority"] and again["reason"] != "continuation"
    assert len(room.turns.calls) == len(room.sender.sent) == 2


async def test_same_event_is_idempotent_and_room_scoped(room: _Room) -> None:
    first = await room.ask()
    duplicate = await room.ask()
    assert first["status"] == "sent" and duplicate["detail"] == "duplicate"
    assert not duplicate["selected"] and len(room.bridge._group_history[ROOM]) == 2
    elsewhere = _group_msg("accept", ACCEPT, mentioned=False)
    elsewhere.group_openid = "other_room"
    assert not (await room.receive(elsewhere))["priority"]
    assert (await room.accept())["status"] == "sent"
    assert (await room.accept())["detail"] == "duplicate"
    assert len(room.turns.calls) == len(room.sender.sent) == 2
    audit = json.dumps(room.bridge.social.snapshot(), ensure_ascii=False)
    assert all(value not in audit for value in (ROOM, OFFER, ACCEPT, "想个主意吧", "小夜"))


@pytest.mark.parametrize(("partial", "detail"), [(False, "unconfirmed"), (True, "partial")])
async def test_unconfirmed_or_partial_offers_have_no_followup(
    room: _Room, monkeypatch: pytest.MonkeyPatch, partial: bool, detail: str,
) -> None:
    room.turns.split = partial
    replies: list[object] = ["receipt"] if partial else []
    send = AsyncMock(side_effect=[*replies, TimeoutError("transport unavailable")])
    monkeypatch.setattr(room.sender, "send_reply", send)
    result = await room.ask()
    assert result["status"] == "unknown" and result["detail"] == detail
    assert result["segments"] == int(partial)
    assert [row.content for row in room.bridge._group_history[ROOM] if row.is_self] == ([OFFER] if partial else [])
    assert not (await room.accept())["priority"]
    assert send.await_count == 1 + int(partial) and len(room.turns.calls) == 1


@pytest.mark.parametrize("gate", ["muted", "passive_disabled", "quiet", "cooldown", "quota", "candidate_quota"])
async def test_followup_does_not_bypass_limits(room: _Room, gate: str) -> None:
    bridge = room.bridge
    assert (await room.ask())["status"] == "sent"
    pipeline = bridge.assets.get_config().pipeline
    if gate == "muted":
        bridge.config.reply_enabled = False
    elif gate == "passive_disabled":
        bridge.config.random_reply_enabled = False
    elif gate == "quiet":
        pipeline.group_chat.mode = "quiet"
    elif gate == "candidate_quota":
        pipeline.understanding.social_candidate_limit = 0
    else:
        count = 1 if gate == "cooldown" else pipeline.understanding.quota_limit
        for _ in range(count):
            bridge._participation.delivered(ROOM)
    result = await room.accept()
    assert result["status"] == "skipped" and result["detail"] == gate
    assert len(room.turns.calls) == len(room.sender.sent) == 1 and not room.sender.api.calls


async def test_competing_question_closes_a_proposal(room: _Room) -> None:
    await room.ask()
    await room.receive(_group_msg("other", "等下，我们几点走？", mentioned=False, member_openid="u2"))
    result = await room.accept()
    assert result["detail"] == "ambiguous" and result["status"] == "skipped"
    assert not (await room.accept("again"))["priority"]


async def test_motive_and_linked_followup_have_independent_switches(room: _Room) -> None:
    opt = room.bridge.assets.get_config().pipeline.understanding
    opt.group_motives_enabled = False
    first = await room.receive(_group_msg("invite", "大家觉得怎么欢迎新同学？", mentioned=False))
    assert not first["priority"] and not first["motive"]
    await room.ask()
    opt.group_continuation_enabled = False
    assert not (await room.accept())["priority"]
    assert len(room.turns.calls) == 1


async def test_open_topic_does_not_fake_a_positive_reply(room: _Room) -> None:
    room.bridge._participation.unanswered[ROOM] = 1
    result = await room.receive(_group_msg("open", "大家觉得怎么欢迎新同学？", mentioned=False))
    assert result["reason"] == "opportunity"
    assert room.bridge._participation.unanswered[ROOM] == 2


async def test_everyday_quota_leaves_an_opening_for_followups(room: _Room) -> None:
    tracker = room.bridge.social
    cfg = room.bridge.assets.get_config()
    for _ in range(cfg.pipeline.understanding.everyday_candidate_limit):
        assert tracker.priority_available(ROOM, cfg, everyday=True)
    assert not tracker.priority_available(ROOM, cfg, everyday=True)
    assert tracker.priority_available(ROOM, cfg)
    assert not tracker.priority_available(ROOM, cfg)
    assert tracker.priority_available("other", cfg, everyday=True)


@pytest.mark.parametrize("block", ["quiet", "muted", "cooldown", "quota", "feature", "passive", "quoted"])
async def test_everyday_respects_room_and_speaker_boundaries(room: _Room, block: str) -> None:
    bridge = room.bridge
    cfg = bridge.assets.get_config().pipeline
    msg = _group_msg("opening", "今天又加班了", mentioned=False)
    if block == "quiet":
        cfg.group_chat.mode = "quiet"
    elif block == "muted":
        bridge.config.reply_enabled = False
    elif block == "cooldown":
        bridge._participation.delivered(ROOM)
    elif block == "quota":
        for _ in range(cfg.understanding.everyday_candidate_limit):
            assert bridge.social.priority_available(ROOM, bridge.assets.get_config(), everyday=True)
    elif block == "feature":
        cfg.understanding.group_everyday_enabled = False
    elif block == "passive":
        bridge.config.random_reply_enabled = False
    else:
        msg.ref_msg_idx = "not-our-message"
    event = await room.receive(msg)
    assert event["status"] == "skipped"
    if block in {"cooldown", "quota"}:
        assert event["reason"] == "everyday"
        assert event["detail"] == ("candidate_quota" if block == "quota" else "cooldown")
    assert not room.turns.calls and not room.sender.sent and not room.sender.api.calls


async def test_reference_index_beats_copied_self_text(room: _Room) -> None:
    await room.ask()
    copied = _group_msg("human-id", OFFER, mentioned=False, member_openid="u2")
    copied.msg_idx = "human-index"
    await room.receive(copied)
    reply = _group_msg("quote", ACCEPT, mentioned=False)
    reply.ref_msg_idx = copied.msg_idx
    reply.msg_elements = [{"content": OFFER, "msg_idx": copied.msg_idx}]
    result = await room.receive(reply)
    assert result["target"] == "other" and not result["priority"]
    assert room.sender.sent == [OFFER]
    assert room.sender.sent == [OFFER]


@pytest.mark.parametrize("barrier", ["end", "age", "interruptions", "wrong_quote"])
async def test_closed_proposals_do_not_reopen(
    room: _Room, monkeypatch: pytest.MonkeyPatch, barrier: str,
) -> None:
    await room.ask()
    opt = room.bridge.assets.get_config().pipeline.understanding
    if barrier == "end":
        stop = await room.receive(_group_msg("end", "不用了", mentioned=False))
        assert stop["detail"] == "end"
    elif barrier == "age":
        # Advance the tracker clock only, leaving asyncio and passive QQ expiry unchanged.
        after = time.monotonic() + opt.social_followup_seconds + 1
        monkeypatch.setattr(
            "backend.adapters.qq_bot.group_social.time", SimpleNamespace(monotonic=lambda: after)
        )
    elif barrier == "interruptions":
        for i in range(opt.social_interruption_limit + 1):
            await room.receive(_group_msg(f"other{i}", "发条消息", member_openid="u2", mentioned=False))
    else:
        # Quoting the human trigger must not be confused with quoting our delivered reply.
        wrong = _group_msg("wrong", ACCEPT, mentioned=False)
        wrong.ref_msg_idx = "ask"
        result = await room.receive(wrong)
        assert result["target"] == "other" and not result["priority"]
    result = await room.accept()
    assert not result["priority"] and result["status"] == "skipped"
    assert len(room.turns.calls) == len(room.sender.sent) == 1


async def test_open_question_uses_one_pack_motive_and_no_second_suggestion(room: _Room) -> None:
    ask = "大家觉得怎么欢迎新同学？"
    result = await room.receive(_group_msg("open", ask, mentioned=False))
    assert result["priority"] and result["motive"] == "welcome" and result["status"] == "sent"
    assert room.turns.calls[0]["group_context"].social.motive == "welcome"
    other = await room.receive(_group_msg("echo", ask, member_openid="u2", mentioned=False))
    assert not other["priority"] and not other["motive"]
    assert room.sender.sent == [OFFER] and not room.sender.api.calls


async def test_late_message_cannot_consume_or_invent_an_opening(room: _Room) -> None:
    await room.ask()
    stale = _group_msg("stale", ACCEPT, mentioned=False)
    stale.received_at -= timedelta(seconds=600)
    assert (await room.receive(stale))["detail"] == "expired"
    assert room.bridge.telemetry.get_stats().expired_count == 1
    assert len(room.bridge._group_history[ROOM]) == 2
    assert (await room.accept())["reason"] == "continuation"


async def test_old_invite_is_not_promoted_or_budgeted(room: _Room) -> None:
    delayed = _group_msg("stale", "大家觉得怎么欢迎新同学？", mentioned=False)
    delayed.received_at -= timedelta(seconds=120)
    assert (await room.receive(delayed))["detail"] == "stale"
    assert not room.turns.calls and not room.bridge.social._budget


@pytest.mark.parametrize("change", ["muted", "quiet", "bot", "stop", "topic_source"])
async def test_recheck_author_and_mode_during_generation(room: _Room, change: str) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    room.turns.wait = started, release
    bridge = room.bridge
    bridge._rng = lambda: 0.0
    if change == "topic_source":
        bridge._rng = lambda: 0.9999
        await room.receive(_group_msg("before", "新同学今天加入我们", mentioned=False, member_openid="peer"))
    text = "新同学终于进群了" if change == "topic_source" else "给个建议吧"
    await bridge.handle_incoming(_group_msg("ask", text, mentioned=change == "muted"))
    await asyncio.wait_for(started.wait(), timeout=3)
    if change == "muted":
        bridge.config.reply_enabled = False
    elif change == "quiet":
        bridge.assets.get_config().pipeline.group_chat.mode = "quiet"
    elif change == "stop":
        await bridge.handle_incoming(_group_msg("end", "算了", mentioned=False))
    else:
        notice = _group_msg("notice", "额", member_openid="u2", mentioned=False)
        author = "peer" if change == "topic_source" else "u1"
        notice.mentions = [QQMention(openid=author, name="同群机器人", is_bot=True)]
        await bridge.handle_incoming(notice)
    release.set()
    await bridge.drain_all()
    assert not room.sender.sent and not room.sender.api.calls
    decision = bridge.social.snapshot()[1 if change == "topic_source" else 0]
    assert decision["detail"] == "stale_before_send"


@pytest.mark.parametrize("change", ["answered", "topic", "new_mention", "self_reply", "aside", "direct"])
async def test_sampled_text_rechecks_the_opening_at_delivery(room: _Room, change: str) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    room.turns.wait = started, release
    bridge = room.bridge
    bridge._rng = lambda: 0.0
    direct = change == "direct"
    await bridge.handle_incoming(_group_msg("start", "附近的烤肉店周末有折扣呢", mentioned=direct))
    await asyncio.wait_for(started.wait(), timeout=3)
    first = bridge.social.snapshot()[0]
    assert not first["priority"] and first["selected"]
    bridge._rng = lambda: 0.9999
    cfg = bridge.assets.get_config().pipeline.understanding
    if change == "self_reply":
        bridge._observe_group(_group_msg("earlier", "先前的提问"), "刚刚答过了。", is_bot=True)
    elif change == "new_mention":
        bridge._observe_group(_group_msg("direct", "先回答这个", member_openid="u2"), "先回答这个")
    elif change == "answered":
        answer = _group_msg("answer", "已经订好啦", member_openid="u2", mentioned=False)
        answer.ref_msg_idx = "start"
        await bridge.handle_incoming(answer)
    else:
        for i in range(1 if change == "aside" else cfg.social_interruption_limit + 1):
            await bridge.handle_incoming(_group_msg(f"other{i}", "刚才的下载链接好了", member_openid="u2", mentioned=False))
    release.set()
    await bridge.drain_all()
    if change in {"direct", "aside"}:
        assert room.sender.sent == [OFFER]
    else:
        assert not room.sender.sent and not room.sender.api.calls
        assert bridge.social.snapshot()[0]["detail"] == "stale_before_send"


async def test_simulator_cannot_supply_live_history(room: _Room) -> None:
    fake = _group_msg("fake", "今天有新人要加入我们")
    fake.simulated = True
    await room.bridge.handle_incoming(fake)
    await room.bridge.drain_all()
    assert not room.bridge._group_history[ROOM]
    assert not (await room.accept())["priority"]
    assert not room.sender.sent


@pytest.mark.parametrize("action", ["reset", "switch", "disable"])
async def test_invalidated_offer_is_never_reused(room: _Room, action: str) -> None:
    await room.ask()
    session = room.turns.calls[-1]["session_id"]
    if action == "switch":
        await room.bridge.switch_session_character(session, "arimura_mao")
    elif action == "reset":
        await room.bridge.reset_session(session)
    else:
        room.bridge.assets.get_config().pipeline.understanding.group_social_enabled = False
    result = await room.accept()
    assert not result["priority"] and result["status"] == "skipped"
    assert len(room.turns.calls) == len(room.sender.sent) == 1


async def test_bot_reclassification_and_other_addressee_suppress_stickers(
    room: _Room, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = room.bridge
    await room.receive(_group_msg("peer", "要不要准备点什么欢迎她呢？", member_openid="peer", mentioned=False))
    learn = _group_msg("learn", "嗯", mentioned=False)
    learn.mentions = [QQMention(openid="peer", name="旁边的机器人", is_bot=True)]
    await room.receive(learn)
    earlier = bridge._group_history[ROOM][0]
    assert earlier.is_bot and not earlier.is_self
    bridge.stickers.roll = lambda: 0
    candidate = Mock(return_value=True)
    monkeypatch.setattr(bridge.stickers, "reaction_candidate", candidate)
    result = await room.receive(_group_msg("answer", "你可以准备个欢迎她的表情", mentioned=False))
    assert result["target"] == "other" and result["reason"] == "other_bot_question"
    assert result["status"] == "skipped" and result["linked"] == earlier.event_key
    assert (await room.receive(_group_msg("again", "发个表情", member_openid="peer", mentioned=False)))["detail"] == "bot_author"
    another = _group_msg("new_bot", "发个表情", member_openid="other_bot", mentioned=False)
    another.author_is_bot = True
    assert (await room.receive(another))["detail"] == "bot_author"
    candidate.assert_not_called()
    assert not room.turns.calls and not room.sender.api.calls and not room.sender.sent


async def test_explicit_at_from_peer_bot_replies_without_stickers_or_commands(room: _Room) -> None:
    bridge = room.bridge
    bridge.set_bot_identity(bot_id="self_bot", bot_name="藤田琴音")

    # Self-echo must still be rejected even when mentioned=True
    self_echo = _group_msg("self_echo", "你好呀", member_openid="self_bot", mentioned=True)
    self_echo.author_is_bot = True
    res_self = await room.receive(self_echo)
    assert res_self["status"] == "skipped" and res_self["detail"] == "bot_author"
    assert not room.turns.calls and not room.sender.sent

    # Explicit @ from a peer bot with author_is_bot=True replies with text
    peer_at = _group_msg("peer_at", "那个，接下来是什么呀？", member_openid="peer_bot", mentioned=True)
    peer_at.author_is_bot = True
    res_peer = await room.receive(peer_at)
    assert res_peer["status"] == "sent" and res_peer["action"] == "text"
    assert len(room.turns.calls) == 1 and len(room.sender.sent) == 1

    # Explicit @ from a learned _known_bot_openids peer also replies, without triggering stickers
    sticker_at = _group_msg("peer_sticker", "发个表情", member_openid="peer_bot", mentioned=True)
    res_sticker = await room.receive(sticker_at)
    assert res_sticker["status"] == "sent" and res_sticker["action"] == "text"
    assert len(room.turns.calls) == 2 and not room.sender.api.calls

    # Slash commands from a peer bot are not executed as commands
    cmd_at = _group_msg("peer_cmd", "/reset", member_openid="peer_bot", mentioned=True)
    res_cmd = await room.receive(cmd_at)
    assert res_cmd["detail"] != "command" and res_cmd["action"] == "text"
    assert len(room.turns.calls) == 3


async def test_spoken_for_while_generating_drops_stale_reply(room: _Room) -> None:
    await room.ask()
    started, release = asyncio.Event(), asyncio.Event()
    room.turns.wait = started, release
    bridge = room.bridge
    await bridge.handle_incoming(_group_msg("accept", ACCEPT, mentioned=False))
    await asyncio.wait_for(started.wait(), timeout=3)
    later = _group_msg("reply", "这件事已经处理好了", mentioned=False, member_openid="u2")
    later.ref_msg_idx = "accept"
    await bridge.handle_incoming(later)
    release.set()
    await bridge.drain_all()
    late = bridge.social.snapshot()[-2]
    assert late["priority"] and late["status"] == "skipped" and late["detail"] == "stale_before_send"
    assert room.sender.sent == [OFFER] and not room.sender.api.calls
