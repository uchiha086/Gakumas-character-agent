"""Exercise QQ admission, the actual turn engine, and confirmed delivery entirely offline."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import pytest_asyncio
from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.app.main import create_app
from backend.tests.conftest import FakeEmbeddingProvider
from backend.tests.test_group_address import Reader
from backend.tests.test_qq_group_rhythm import _group_msg
from backend.tests.test_qq_sticker_bridge import Sender
from backend.tests.test_v60_pipeline import Research

pytestmark = pytest.mark.asyncio
Room = tuple[QQBotBridge, Reader, Sender]


@pytest_asyncio.fixture
async def room(tmp_path: Path) -> AsyncIterator[Room]:
    reader, sender = Reader("红的还是蓝的，你挑一个？"), Sender()
    app = create_app(
        db_path=":memory:", llm_client=reader, embedding_provider=FakeEmbeddingProvider(),
        external_research=Research(""),
    )
    async with app.router.lifespan_context(app):
        bridge = QQBotBridge(
            config=QQBotConfig(
                bindings_file="", aliases_file="", runtime_settings_file="",
                sticker_dir=str(tmp_path / "stickers"), vision_enabled=False,
                group_session_scope="per_user", random_reply_enabled=True,
            ),
            assets=app.state.assets, store=app.state.store, orchestrator=app.state.orchestrator,
            sender=sender, rng=lambda: 0.9999,
        )
        bridge.stickers.roll = lambda: 0.9999
        try:
            yield bridge, reader, sender
        finally:
            await bridge.shutdown()


async def receive(
    bridge: QQBotBridge, mid: str, text: str, *, actor: str = "u1", mentioned: bool = False,
) -> dict[str, Any]:
    msg = _group_msg(mid, text, member_openid=actor, mentioned=mentioned)
    msg.msg_idx = "scene-" + mid
    await bridge.handle_incoming(msg)
    await bridge.drain_all()
    return bridge.social.snapshot()[-1]


async def test_same_member_can_continue_across_an_interjection(room: Room) -> None:
    bridge, reader, sender = room
    reader.responses.append(["[expr:happy]行，那就红的！"])
    first = await receive(bridge, "ask", "哪种颜色好看？", mentioned=True)
    assert first["status"] == "sent"
    aside = await receive(bridge, "aside", "下雨啦", actor="u2")
    assert aside["status"] == "skipped" and not aside["priority"]
    with patch.dict(reader.plan, intent="followup", target="self", links=[1]):
        reply = await receive(bridge, "accept", "就听你的")
    assert reply["status"] == "sent" and reply["priority"] and reply["reason"] == "continuation"
    assert reply["linked"] == first["event"] + ".text"
    assert reply["model_target"] == "self" and reply["anchor"] == 1
    assert sender.sent == ["红的还是蓝的，你挑一个？", "行，那就红的！"]
    assert len(reader.recorded_messages) == 2
    history = json.loads(reader.requests[-1])["history"]
    assert "自己（回应第0行）" in history[1] and sender.sent[0] in history[1]
    assert "你们没说完的" in reader.recorded_messages[-1][-1]["content"]


async def test_open_invitation_uses_verified_pack_motive(room: Room) -> None:
    bridge, reader, sender = room
    reader.plan.update(target="room")
    reader.responses = [["[expr:happy]先问问她喜欢怎么叫吧！"]]
    reply = await receive(bridge, "open", "大家想怎么欢迎新朋友？")
    assert reply["status"] == "sent" and reply["reason"] == "opportunity"
    assert reply["model_target"] == "room" and reply["motive"] == "welcome"
    assert sender.sent == ["先问问她喜欢怎么叫吧！"]
    profile = bridge.assets.get_conversation_profile(bridge.config.default_character_id)
    assert profile.motives["welcome"].cue in reader.recorded_messages[0][-1]["content"]


async def test_unmentioned_name_does_not_bypass_reader_timeout(room: Room) -> None:
    bridge, reader, sender = room
    with patch.object(reader, "understand_json", side_effect=TimeoutError) as understand:
        result = await receive(bridge, "name", "谁说琴音也喜欢下雨？")
    understand.assert_awaited_once()
    assert result["selected"] and result["status"] == "skipped"
    assert result["model_target"] == "unknown" and result["participation"] == "silent"
    assert not reader.recorded_messages and not sender.sent


async def test_requested_gesture_stays_in_the_text_turn(room: Room) -> None:
    bridge, reader, sender = room
    reader.responses = [["[expr:happy]接好啦，♡"]]
    result = await receive(bridge, "gesture", "能比个心吗？", mentioned=True)
    assert result["motive"] == "gesture" and not result["priority"]
    assert "看得见的 ♡" in reader.recorded_messages[0][-1]["content"]
    assert len(sender.sent) == 1 and "♡" in sender.sent[0] and not sender.api.calls


async def test_everyday_uses_one_reader_one_reply_and_preserves_the_proposal(room: Room) -> None:
    bridge, reader, sender = room
    reader.plan.update(target="room", participation="silent", social_hold="no_invite")
    reader.responses = [["[expr:happy]那我挑冰的，吸管也得够粗才行！"]]
    verdict = await receive(bridge, "drink", "突然想喝冰奶茶了")
    assert verdict["status"] == "sent" and verdict["reason"] == "everyday"
    assert verdict["model_participation"] == "silent" and verdict["participation"] == "react"
    assert verdict["verdict"] == "organic:everyday_react" and verdict["social_hold"] == "no_invite"
    assert len(reader.requests) == len(reader.recorded_messages) == len(sender.sent) == 1
    assert json.loads(reader.requests[0])["everyday"] is True and not sender.api.calls
    pack = bridge.assets.get_conversation_profile(bridge.config.default_character_id)
    prompt = reader.recorded_messages[0][-1]["content"]
    assert pack.motives[verdict["motive"]].cue in prompt
    record = bridge.telemetry.get_snapshot()["records"][0]
    assert record["group_decision"]["event"] == verdict["event"] and not record["group_skipped"]


async def test_specific_hold_is_visible_in_the_console_without_sending(room: Room) -> None:
    bridge, reader, sender = room
    reader.plan.update(target="room", participation="silent", social_hold="repeat")
    usage = {"prompt_tokens": 107, "completion_tokens": 18, "prompt_cache_hit_tokens": 32}
    with patch.object(reader, "understand_json", return_value=(json.dumps(reader.plan), usage)):
        verdict = await receive(bridge, "music", "想听一首老歌")
    assert verdict["status"] == "skipped" and verdict["social_hold"] == "repeat"
    assert verdict["model_target"] == "room" and verdict["model_confidence"] == "medium"
    assert not reader.recorded_messages and not sender.sent and not sender.api.calls
    record = bridge.telemetry.get_snapshot()["records"][0]
    assert record["group_skipped"] and not record["reply_sent"]
    assert record["group_decision"]["event"] == verdict["event"]
    assert record["reply_preview"] == "已有类似回应"
    assert record["total_ms"] == verdict["elapsed_ms"]
    assert record["prompt_tokens"] == 107 and record["completion_tokens"] == 18
    assert record["prompt_cache_hit_tokens"] == 32


@pytest.mark.parametrize(("linked", "allowed"), [([1], True), ([0], False), ([], False)])
async def test_wordplay_requires_the_right_line_for_followup(room: Room, linked: list[int], allowed: bool) -> None:
    bridge, reader, sender = room
    await receive(bridge, "older", "刚到", actor="u3")
    await receive(bridge, "topic", "今天安排下午茶", actor="u2")
    reader.responses = [["[expr:happy]那这顿能不能顺便把午饭钱也省了？"]]
    with patch.dict(reader.plan, target="room", intent="followup", speech_act="continue", links=linked):
        result = await receive(bridge, "twist", "我看该叫中午茶")
    assert result["priority"] and result["motive"] == "little_pleasure"
    assert any("下午茶" in row for row in json.loads(reader.requests[-1])["history"])
    if allowed:
        assert result["verdict"] == "organic:banter" and result["participation"] == "react"
        assert "把词换了" in reader.recorded_messages[0][-1]["content"]
        assert len(sender.sent) == 1
    else:
        assert not sender.sent and not reader.recorded_messages


async def test_new_banter_does_not_overrule_a_missing_reason(room: Room) -> None:
    bridge, reader, sender = room
    reader.plan.update(target="room", participation="silent")
    result = await receive(bridge, "progress", "还剩80%")
    assert result["motive"] == "progress_reaction" and result["participation"] == "silent"
    assert not sender.sent and not reader.recorded_messages


async def test_emotional_bid_never_supplies_an_image_description(room: Room) -> None:
    bridge, reader, sender = room
    await receive(bridge, "image", "[附带1张图片]")
    reader.plan.update(target="room", participation="react")
    reader.responses = [["[expr:happy]这口气听起来，憋了不少话吧？"]]
    result = await receive(bridge, "vent", "谁懂啊")
    assert result["verdict"] == "organic:banter" and result["motive"] == "invite_to_vent"
    assert not json.loads(reader.requests[-1])["visual"]
    assert "别描述图片" in reader.recorded_messages[0][-1]["content"]
    assert len(sender.sent) == 1 and not sender.api.calls
