"""Offline QQ event → vision → actual group routing and dialogue → confirmed delivery."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.session_router import QQIncomingMessage, QQMention, build_session_id
from backend.app.main import create_app
from backend.tests.conftest import FakeEmbeddingProvider
from backend.tests.test_group_address import Reader
from backend.tests.test_qq_group_rhythm import _group_msg
from backend.tests.test_qq_sticker_bridge import Sender
from backend.tests.test_v60_pipeline import Research

pytestmark = pytest.mark.asyncio
SUBJECT = "一只橘猫趴在草莓抱枕上。"
REPLY = "这只橘猫倒是挺会挑枕头的嘛！"


class Vision:
    def __init__(self) -> None:
        self.caption = "画面主体：" + SUBJECT + "\n发布者：@fixture_account"
        self.calls: list[str] = []
        self.started = asyncio.Event()
        self.resume = asyncio.Event()
        self.resume.set()

    async def describe_many_with_status(
        self, items: list[tuple[str, str]], *, max_images: int, context_hint: str,
    ) -> list[tuple[str, str]]:
        self.calls.append(context_hint)
        self.started.set()
        await self.resume.wait()
        status = "searched" if "[联网检索参考]" in self.caption else "skipped"
        return [(self.caption, status) for _ in items[:max_images]]


def photo(mid: str, text: str = "", *, mentioned: bool = False) -> QQIncomingMessage:
    msg = _group_msg(mid, text, mentioned=mentioned, attachments=[
        {"content_type": "image/png", "url": f"https://gchat.qpic.cn/{mid}.png", "size": 80000},
    ])
    msg.msg_idx = "scene-" + mid
    return msg


@dataclass
class Room:
    bridge: QQBotBridge
    vision: Vision
    reader: Reader
    sender: Sender
    research: Research

    async def receive(self, msg: QQIncomingMessage) -> dict[str, Any]:
        await self.bridge.handle_incoming(msg)
        await self.bridge.drain_all()
        return self.bridge.social.snapshot()[-1]


@pytest_asyncio.fixture
async def room(tmp_path: Path) -> AsyncIterator[Room]:
    vision = Vision()
    reader = Reader(REPLY, intent="image", target="room", participation="react")
    research, sender = Research(""), Sender()
    app = create_app(
        db_path=":memory:", llm_client=reader, embedding_provider=FakeEmbeddingProvider(),
        external_research=research,
    )
    async with app.router.lifespan_context(app):
        bridge = QQBotBridge(
            config=QQBotConfig(
                bindings_file="", aliases_file="", runtime_settings_file="",
                sticker_dir=str(tmp_path / "stickers"), vision_enabled=True,
                group_session_scope="per_user", random_reply_enabled=True,
            ),
            assets=app.state.assets, store=app.state.store, orchestrator=app.state.orchestrator,
            sender=sender, vision_captioner=vision, rng=lambda: 0.999,
        )
        bridge.stickers.roll = lambda: 0.999
        try:
            yield Room(bridge, vision, reader, sender, research)
        finally:
            await bridge.shutdown()
        assert not research.calls and not sender.api.calls


@pytest.mark.parametrize("kind", ["photo", "parallel", "face"])
async def test_public_image_reaches_the_reader_and_reply_without_a_lottery(room: Room, kind: str) -> None:
    msg = photo("share")
    if kind == "parallel":
        msg.message_type = 101
        msg.msg_elements = [{"content": "今天拍的，给大家看看"}, {"attachments": msg.attachments}]
        msg.attachments = []
    elif kind == "face":
        msg.content = '<faceType=6,faceId="1",ext="opaque">'
    audit = await room.receive(msg)
    assert audit["reason"] == "image_share" and audit["priority"] and audit["target"] == "room", audit
    assert len(room.vision.calls) == len(room.reader.requests) == len(room.reader.recorded_messages) == 1
    assert room.vision.calls[0].startswith("[群聊图片]") and "[本轮禁止联网]" not in room.vision.calls[0]
    assert "opaque" not in room.vision.calls[0]
    request = json.loads(room.reader.requests[0])
    assert request["image_share"] is True
    assert SUBJECT in request["visual"] and "fixture_account" not in request["visual"]
    prompt = room.reader.recorded_messages[0][-1]["content"]
    assert SUBJECT in prompt and "gchat.qpic.cn" not in prompt
    if kind == "parallel":
        assert "今天拍的，给大家看看" in prompt and "今天拍的，给大家看看" in room.vision.calls[0]
    elif kind == "face":
        assert not request["message"] and "opaque" not in prompt
    assert audit["model_target"] == "room" and audit["participation"] == "react"
    assert audit["status"] == "sent" and audit["detail"] == "delivered" and audit["segments"] == 1
    assert room.sender.sent == [REPLY]
    delivered = room.bridge._group_history[msg.group_openid][-1]
    assert delivered.source == "delivered" and delivered.is_self and delivered.origin_id == msg.msg_id
    trace = await room.bridge.store.get_trace_by_turn(build_session_id(msg, "per_user"), 1)
    assert trace and trace.has_image and trace.group_context and trace.group_context.sampled
    assert not trace.group_context.mentioned_bot and not trace.post_gate.evidence_violations
    assert not trace.has_web_research and trace.final_output == REPLY


@pytest.mark.parametrize("mentioned", [False, True])
async def test_group_meme_keeps_the_same_visual_and_research_evidence(room: Room, mentioned: bool) -> None:
    room.vision.caption = (
        "主体外观：白底绿色小鳄鱼，黑色瞳。\n画面文字：小鳄鱼一脚踢向 HUAWEI 标志，右下角写着「滚！」"
        "\n发布者：无\n水印：fixture_mark"
        "\n[联网检索参考] 形象像“抹茶旦旦”。（来源：抹茶旦旦表情合集）[/联网检索参考]"
    )
    room.reader.responses = [["[expr:happy]这一脚踢得还真准，连个标志都不放过呀！"]]
    msg = photo("meme", "这下踢得可真准", mentioned=mentioned)
    if mentioned:
        room.reader.plan.update(target="self", participation="engage")
    audit = await room.receive(msg)
    assert audit["status"] == "sent", audit
    hint, = room.vision.calls
    assert hint.startswith("[群聊图片]") and hint.endswith(msg.content) and "[本轮禁止联网]" not in hint
    visual = json.loads(room.reader.requests[0])["visual"]
    assert all(word in visual for word in ("鳄鱼", "踢向", "HUAWEI", "滚！"))
    assert all(word not in visual for word in ("fixture", "抹茶旦旦", "https://"))
    trace = await room.bridge.store.get_trace_by_turn(build_session_id(msg, "per_user"), 1)
    assert trace and trace.image_research_delivered and not trace.has_web_research
    tail = trace.ephemeral_tail
    assert "抹茶旦旦" in tail and "HUAWEI" in tail and "别猜身份或出处" not in tail
    assert "抹茶旦旦" not in tail.partition("<trusted_canon_context>")[2].partition("</trusted_canon_context>")[0]


@pytest.mark.parametrize("mentioned", [False, True])
async def test_no_lookup_when_group_sender_opts_out(room: Room, mentioned: bool) -> None:
    await room.receive(photo("offline", "不要联网", mentioned=mentioned))
    assert room.vision.calls == ["[群聊图片]\n[本轮禁止联网]"]


@pytest.mark.parametrize("plan", [
    {"target": "other"}, {"participation": "silent", "social_hold": "repeat"}, {"confidence": "low"},
])
async def test_reader_can_decline_the_picture_before_generation(room: Room, plan: dict[str, str]) -> None:
    room.reader.plan.update(plan)
    audit = await room.receive(photo("decline"))
    assert len(room.vision.calls) == len(room.reader.requests) == 1
    assert audit["status"] == "skipped" and audit["participation"] == "silent"
    assert not room.reader.recorded_messages and not room.sender.sent


async def test_no_spontaneous_reply_without_visual_evidence(room: Room) -> None:
    for i, caption in enumerate(("", "发布者：@fixture_account\n画面文字：来聊天吧")):
        room.vision.caption = caption
        audit = await room.receive(photo(f"blank{i}"))
        assert len(room.vision.calls) == i + 1 and audit["status"] == "skipped"
    assert not room.reader.requests and not room.reader.recorded_messages and not room.sender.sent


async def test_disabling_vision_mid_caption_cancels_before_the_reader(room: Room) -> None:
    room.vision.resume.clear()
    pending = asyncio.create_task(room.receive(photo("pending")))
    try:
        await asyncio.wait_for(room.vision.started.wait(), timeout=5)
        room.bridge.config.vision_enabled = False
    finally:
        room.vision.resume.set()
        audit = await pending
    assert audit["selected"] and audit["status"] == "skipped" and audit["detail"] == "stale"
    assert not room.reader.requests and not room.reader.recorded_messages and not room.sender.sent


async def test_previous_peer_question_yields_before_captioning(room: Room) -> None:
    question = _group_msg("peer", "你刚才拍了什么？", member_openid="u2", mentioned=False)
    assert (await room.receive(question))["status"] == "skipped"
    assert (await room.receive(photo("answer")))["status"] == "skipped"
    assert not room.vision.calls and not room.reader.requests and not room.sender.sent


async def test_other_people_and_quoted_pictures_never_trigger_vision(room: Room) -> None:
    directed = photo("directed")
    directed.mentions = [QQMention(openid="peer", name="小雨")]
    quoted = photo("quote")
    quoted.message_type, quoted.ref_msg_idx = 103, "older"
    quoted.msg_elements = [{"attachments": quoted.attachments, "msg_idx": "older"}]
    quoted.attachments = []
    bot = photo("bot")
    bot.author_is_bot = True
    for msg in (directed, quoted, bot):
        assert (await room.receive(msg))["status"] == "skipped"
    assert not room.vision.calls and not room.reader.requests and not room.sender.sent


@pytest.mark.parametrize("gate", ["vision", "feature", "quiet", "muted", "passive", "cooldown", "quota"])
async def test_public_image_respects_switches_and_delivery_limits_before_vision(room: Room, gate: str) -> None:
    msg, bridge = photo("blocked"), room.bridge
    cfg = bridge.assets.get_config().pipeline
    if gate == "vision":
        bridge.config.vision_enabled = False
    elif gate == "feature":
        cfg.understanding.group_image_enabled = False
    elif gate == "quiet":
        cfg.group_chat.mode = "quiet"
    elif gate == "muted":
        bridge.config.reply_enabled = False
    elif gate == "passive":
        bridge.config.random_reply_enabled = False
    else:
        for _ in range(1 if gate == "cooldown" else cfg.understanding.quota_limit):
            bridge._participation.delivered(msg.group_openid)
    verdict = await room.receive(msg)
    assert verdict["status"] == "skipped"
    assert not room.vision.calls and not room.reader.requests and not room.sender.sent


async def test_image_candidates_spend_the_room_budget_even_without_delivery(room: Room) -> None:
    cfg, tracker = room.bridge.assets.get_config(), room.bridge.social
    opt = cfg.pipeline.understanding
    assert opt.group_image_enabled and opt.image_candidate_limit == 2 and opt.social_candidate_limit == 3
    room.reader.plan.update(target="other")
    for i in range(opt.image_candidate_limit):
        verdict = await room.receive(photo(f"silent{i}"))
        assert verdict["selected"] and verdict["status"] == "skipped"
    msg = photo("third")
    assert (await room.receive(msg))["detail"] == "candidate_quota"
    assert len(room.vision.calls) == len(room.reader.requests) == opt.image_candidate_limit
    assert tracker.priority_available(msg.group_openid, cfg)
    assert not tracker.priority_available(msg.group_openid, cfg)
    assert tracker.priority_available("another", cfg)
    assert not room.sender.sent


async def test_direct_mention_can_still_answer_a_picture_when_passive_mode_is_off(room: Room) -> None:
    room.bridge.config.random_reply_enabled = False
    verdict = await room.receive(photo("ask", mentioned=True))
    assert verdict["status"] == "sent" and verdict["reason"] == "mentioned" and not verdict["priority"]
    assert len(room.vision.calls) == 1 and room.sender.sent == [REPLY]


async def test_quote_with_rendered_mention_recovers_the_right_chart_across_speakers(room: Room) -> None:
    room.bridge.set_bot_identity(bot_id="self", bot_name="机器人")
    room.vision.caption = "无人物或玩偶，白底统计图表截图。\n画面文字：标题：每小时处理的 token，纵轴 1.50B。"
    first = "这条曲线冲得好高。是什么统计？"
    second = "啊，标题写的是每小时处理的 token！"
    room.reader.responses = [["[expr:happy]" + x] for x in (first, second)]
    original = photo("chart")
    assert (await room.receive(original))["status"] == "sent"
    prompt = room.reader.recorded_messages[-1][-1]["content"]
    assert "辨认困难" not in prompt and "不照读图中文字" not in prompt

    # A different group member has posted a newer picture before the follow-up.
    later = photo("newer")
    later.member_openid = "u3"
    await room.receive(later)
    room.reader.plan.update(intent="followup", target="self", participation="engage")
    follow = _group_msg("ask", "<@!self> 你再看下呢，上边有文字", member_openid="u2", sender_name="小风")
    follow.message_type, follow.ref_msg_idx = 103, "qq-rendered-scene"
    follow.msg_elements = [{"msg_idx": follow.ref_msg_idx, "content": "[@小夜] " + first,
                            "author": {"member_openid": "self"}}]
    assert (await room.receive(follow))["status"] == "sent"
    trace = await room.bridge.store.get_trace_by_turn(build_session_id(follow, "per_user"), 1)
    assert trace and trace.group_context and trace.group_context.reply_to_is_bot
    assert [(im.msg_id, im.speaker_id, im.url) for im in trace.group_context.recent_images] == [("chart", "u1", "")]
    assert not trace.has_image and "recent_image_reference" in trace.evidence_sources
    assert "每小时处理的 token" in trace.ephemeral_tail and "1.50B" in trace.ephemeral_tail
    assert "gchat.qpic.cn" not in trace.ephemeral_tail and len(room.vision.calls) == 1
    assert room.sender.sent == [first, second]


@pytest.mark.parametrize("arm", ["A", "B", "C"])
async def test_same_author_adds_detail_while_vision_runs(room: Room, arm: Any) -> None:
    opt = room.bridge.assets.get_config().pipeline.understanding
    previous = opt.image_strategy
    opt.image_strategy = arm
    room.vision.resume.clear()
    pending = asyncio.create_task(room.receive(photo("inflight")))
    try:
        await asyncio.wait_for(room.vision.started.wait(), timeout=5)
        await room.bridge.handle_incoming(_group_msg("extra", "看左边", mentioned=False))
    finally:
        room.vision.resume.set()
        await pending
        opt.image_strategy = previous
    events = room.bridge.social.snapshot()
    assert len(room.vision.calls) == 1 and not room.bridge.picture_flights
    assert events[0]["supplement"] == (arm == "C")
    assert (events[1]["detail"] == "merged") == (arm == "C")
    assert len(room.sender.sent) == int(arm == "C")
    if arm == "C":
        assert events[1]["linked"] == events[0]["event"]
        assert "看左边" in str(room.reader.requests)


@pytest.mark.parametrize("arm", ["A", "B", "C"])
async def test_direct_question_supersedes_inflight_image(room: Room, arm: Any) -> None:
    opt = room.bridge.assets.get_config().pipeline.understanding
    previous = opt.image_strategy
    opt.image_strategy = arm
    room.vision.resume.clear()
    pending = asyncio.create_task(room.receive(photo("low")))
    try:
        await asyncio.wait_for(room.vision.started.wait(), timeout=5)
        await room.bridge.handle_incoming(_group_msg("high", "你喜欢哪种颜色？", mentioned=True, member_openid="u2"))
    finally:
        room.vision.resume.set()
        await pending
        await room.bridge.drain_all()  # The second actor entered after the first drain captured its queues.
        opt.image_strategy = previous
    events = room.bridge.social.snapshot()
    assert not events[0]["supplement"] and events[0]["status"] == "skipped"
    assert events[1]["status"] == "sent" and len(room.sender.sent) == 1
    assert len(room.vision.calls) == 1 and not room.bridge.picture_flights
    assert SUBJECT not in str(room.reader.requests)
