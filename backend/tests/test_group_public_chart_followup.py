"""Offline QQ bridge tests for cross-member follow-ups about public tables.

No network and no real model: all model, embedding, vision, sender and research
collaborators are local doubles. Assertions inspect real bridge/orchestrator outputs.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.session_router import (
    QQIncomingMessage,
    QQMention,
    build_session_id,
)
from backend.app.main import create_app
from backend.tests.conftest import FakeEmbeddingProvider
from backend.tests.test_group_address import Reader
from backend.tests.test_qq_group_rhythm import _group_msg
from backend.tests.test_qq_sticker_bridge import Sender
from backend.tests.test_v60_pipeline import Research

pytestmark = pytest.mark.asyncio

GROUP = "g_rhythm"
OTHER_GROUP = "g_other_chart"
SHARE_TEXT = "校庆摊位的账算完了。"
CHART_CAPTION = (
    "主体外观：手写的摊位结算单，左列周六，右列周日。\n"
    "画面文字：柠檬茶销量，周六 48 杯，周日 65 杯。"
)
CHART_ASK = "刚刚说的到底是卖什么的？周日多卖了几杯？"
CHART_WORDS = ("主体外观", "手写的摊位结算单", "柠檬茶销量", "周六 48 杯", "周日 65 杯")

SECOND_GROUP = "g_festival"
SECOND_SHARE_TEXT = "社团义卖的进货单也整理好了。"
SECOND_CAPTION = (
    "主体外观：方格纸上的手写进货清单，分三行。\n"
    "画面文字：社团义卖进货，徽章 30 个，明信片 52 张。"
)
SECOND_ASK = "刚刚说的到底是卖什么的？明信片进了多少张？"
SECOND_WORDS = ("主体外观", "方格纸上的手写进货清单", "社团义卖进货", "徽章 30 个", "明信片 52 张")

PRIVATE_TEXT = "大家看下我的身份证和住址，手机号 13800138000，别外传。"
PRIVATE_CAPTION = (
    "主体外观：私人聊天记录截图，含手机号和收货地址。\n"
    "画面文字：收货地址：示例小区 3 栋，手机号 13800138000。"
)


class Vision:
    """Deterministic captioner covering both current-image and recent-image calls."""

    def __init__(self) -> None:
        self.caption = CHART_CAPTION
        self.status = "skipped"
        self.calls: list[str] = []
        self.batches: list[list[tuple[str, str]]] = []

    async def describe_many_with_status(
        self,
        items: list[tuple[str, str]],
        *,
        max_images: int,
        context_hint: str,
    ) -> list[tuple[str, str]]:
        self.calls.append(context_hint)
        self.batches.append(list(items))
        return [(self.caption, self.status) for _ in items[:max_images]]

    async def describe_many(
        self,
        items: list[tuple[str, str]],
        *,
        max_images: int,
        context_hint: str = "",
    ) -> list[str]:
        self.calls.append(context_hint)
        self.batches.append(list(items))
        return [self.caption for _ in items[:max_images]]


def group_photo(
    msg_id: str,
    text: str = "",
    *,
    group: str = GROUP,
    member_openid: str = "u1",
    sender_name: str = "小夜",
    mentioned: bool = False,
) -> QQIncomingMessage:
    msg = _group_msg(
        msg_id,
        text,
        mentioned=mentioned,
        attachments=[
            {
                "content_type": "image/png",
                "url": f"https://gchat.qpic.cn/{msg_id}.png",
                "size": 80000,
            },
        ],
        sender_name=sender_name,
        member_openid=member_openid,
    )
    msg.group_openid = group
    msg.msg_idx = "scene-" + msg_id
    return msg


def mention_ask(
    msg_id: str,
    text: str,
    *,
    group: str = GROUP,
    member_openid: str = "u2",
    sender_name: str = "小风",
) -> QQIncomingMessage:
    msg = _group_msg(
        msg_id,
        "<@!self> " + text,
        mentioned=True,
        sender_name=sender_name,
        member_openid=member_openid,
    )
    msg.group_openid = group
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

    async def trace(self, msg: QQIncomingMessage) -> Any:
        return await self.bridge.store.get_trace_by_turn(build_session_id(msg, "per_user"), 1)

    def make_answer_ready(self) -> None:
        self.reader.plan.update(
            intent="followup",
            target="self",
            participation="engage",
            social_hold="",
            confidence="high",
        )


@pytest_asyncio.fixture
async def room(tmp_path: Path) -> AsyncIterator[Room]:
    vision = Vision()
    reader = Reader("柠檬茶卖得不错嘛。", intent="image", target="room", participation="react")
    research, sender = Research(""), Sender()
    app = create_app(
        db_path=":memory:",
        llm_client=reader,
        embedding_provider=FakeEmbeddingProvider(),
        external_research=research,
    )
    async with app.router.lifespan_context(app):
        bridge = QQBotBridge(
            config=QQBotConfig(
                bindings_file="",
                aliases_file="",
                runtime_settings_file="",
                sticker_dir=str(tmp_path / "stickers"),
                vision_enabled=True,
                group_session_scope="per_user",
                random_reply_enabled=True,
            ),
            assets=app.state.assets,
            store=app.state.store,
            orchestrator=app.state.orchestrator,
            sender=sender,
            vision_captioner=vision,
            rng=lambda: 0.999,
        )
        bridge.stickers.roll = lambda: 0.999
        bridge.set_bot_identity(bot_id="self", bot_name="机器人")
        try:
            yield Room(bridge, vision, reader, sender, research)
        finally:
            await bridge.shutdown()
        assert not sender.api.calls


async def share_chart_silently(
    room: Room,
    *,
    group: str = GROUP,
    text: str = SHARE_TEXT,
    caption: str = CHART_CAPTION,
    msg_id: str = "chart-share",
) -> QQIncomingMessage:
    room.vision.caption = caption
    room.reader.plan.update(participation="silent", social_hold="repeat")
    shared = group_photo(msg_id, text, group=group)
    audit = await room.receive(shared)
    assert audit["selected"] and audit["status"] == "skipped"
    assert audit["reason"] == "image_share" and audit["participation"] == "silent"
    assert len(room.vision.calls) == len(room.reader.requests) == 1
    assert not room.reader.recorded_messages and not room.sender.sent
    indexed = room.bridge._recent_images_for_group(group)
    assert [im.image_id for im in indexed] == [f"{shared.msg_id}:0"]
    assert indexed[0].caption == caption
    history = list(room.bridge._group_history[group])
    assert history and history[-1].origin_id == shared.msg_id and history[-1].source == "live"
    return shared


def ephemeral_prompt(room: Room) -> str:
    assert len(room.reader.recorded_messages) == 1
    return room.reader.recorded_messages[-1][-1]["content"]


def trusted_canon(prompt: str) -> str:
    return prompt.partition("<trusted_canon_context>")[2].partition(
        "</trusted_canon_context>"
    )[0]


@pytest.mark.parametrize(
    ("group", "share_text", "caption", "ask", "words"),
    [
        (GROUP, SHARE_TEXT, CHART_CAPTION, CHART_ASK, CHART_WORDS),
        (SECOND_GROUP, SECOND_SHARE_TEXT, SECOND_CAPTION, SECOND_ASK, SECOND_WORDS),
    ],
    ids=["stall-ledger", "charity-inventory"],
)
async def test_cross_member_followup_reuses_safe_public_chart_caption(
    room: Room,
    group: str,
    share_text: str,
    caption: str,
    ask: str,
    words: tuple[str, ...],
) -> None:
    shared = await share_chart_silently(
        room, group=group, text=share_text, caption=caption, msg_id=f"share-{group}"
    )
    room.make_answer_ready()
    follow = mention_ask(f"ask-{group}", ask, group=group)
    audit = await room.receive(follow)
    assert audit["status"] == "sent"
    assert len(room.vision.calls) == 1, "cached caption must not trigger a new vision call"
    trace = await room.trace(follow)
    assert trace and trace.group_context
    recent = trace.group_context.recent_images
    assert [(im.msg_id, im.speaker_id, im.url) for im in recent] == [(shared.msg_id, "u1", "")]
    assert all(word in "\n".join(im.caption for im in recent) for word in words)
    assert not trace.has_image and "recent_image_reference" in trace.evidence_sources
    prompt = ephemeral_prompt(room)
    cleaned_caption = caption.removeprefix("主体外观：")
    cleaned_words = tuple(word for word in words if word != "主体外观")
    assert "画面文字：" in prompt and cleaned_caption in prompt and "主体外观" not in prompt
    assert all(word in prompt for word in cleaned_words)
    assert "画面文字：" in trace.ephemeral_tail and cleaned_caption in trace.ephemeral_tail
    assert "主体外观" not in trace.ephemeral_tail
    assert all(word in trace.ephemeral_tail for word in cleaned_words)
    trusted = trusted_canon(prompt)
    assert all(word not in trusted for word in words)
    assert cleaned_caption not in trusted and "画面文字" not in trusted
    assert all(word not in trusted_canon(trace.ephemeral_tail) for word in words)


async def test_unrelated_followup_does_not_borrow_public_chart(room: Room) -> None:
    await share_chart_silently(room)
    room.make_answer_ready()
    follow = mention_ask("unrelated", "刚刚说的到底是几点集合？")
    audit = await room.receive(follow)
    assert audit["status"] == "sent"
    assert len(room.vision.calls) == 1
    trace = await room.trace(follow)
    assert trace and trace.group_context
    assert not trace.group_context.recent_images
    assert "recent_image_reference" not in trace.evidence_sources
    prompt = ephemeral_prompt(room)
    assert all(word not in prompt for word in CHART_WORDS)
    assert all(word not in trace.ephemeral_tail for word in CHART_WORDS)


async def test_followup_in_another_group_never_inherits_chart(room: Room) -> None:
    await share_chart_silently(room, group=GROUP)
    room.make_answer_ready()
    follow = mention_ask("other-group", CHART_ASK, group=OTHER_GROUP)
    audit = await room.receive(follow)
    assert audit["status"] == "sent"
    assert len(room.vision.calls) == 1
    trace = await room.trace(follow)
    assert trace and trace.group_context
    assert not trace.group_context.recent_images
    assert "recent_image_reference" not in trace.evidence_sources
    prompt = ephemeral_prompt(room)
    assert all(word not in prompt for word in CHART_WORDS)
    assert all(word not in trace.ephemeral_tail for word in CHART_WORDS)


async def test_expired_ttl_index_does_not_serve_chart_caption(room: Room) -> None:
    await share_chart_silently(room)
    room.bridge.config.recent_image_ttl_seconds = 0.05
    await asyncio.sleep(0.15)
    assert not room.bridge._recent_images_for_group(GROUP)
    room.make_answer_ready()
    follow = mention_ask("expired", CHART_ASK)
    audit = await room.receive(follow)
    assert audit["status"] == "sent"
    assert len(room.vision.calls) == 1
    trace = await room.trace(follow)
    assert trace and trace.group_context
    assert not trace.group_context.recent_images
    assert "recent_image_reference" not in trace.evidence_sources
    prompt = ephemeral_prompt(room)
    assert all(word not in prompt for word in CHART_WORDS)
    assert all(word not in trace.ephemeral_tail for word in CHART_WORDS)


async def test_interleaved_member_message_breaks_chart_followup(room: Room) -> None:
    await share_chart_silently(room)
    aside = _group_msg(
        "aside",
        "我先去买杯水，你们慢慢聊。",
        mentioned=False,
        sender_name="小北",
        member_openid="u3",
    )
    aside.group_openid = GROUP
    await room.receive(aside)
    assert room.bridge._group_history[GROUP][-1].origin_id == aside.msg_id
    room.make_answer_ready()
    follow = mention_ask("after-aside", CHART_ASK)
    audit = await room.receive(follow)
    assert audit["status"] == "sent"
    assert len(room.vision.calls) == 1
    trace = await room.trace(follow)
    assert trace and trace.group_context
    assert not trace.group_context.recent_images
    assert "recent_image_reference" not in trace.evidence_sources
    prompt = ephemeral_prompt(room)
    assert all(word not in prompt for word in CHART_WORDS)
    assert all(word not in trace.ephemeral_tail for word in CHART_WORDS)


async def test_private_text_image_refusal_is_not_reused_for_followup(room: Room) -> None:
    room.vision.caption = PRIVATE_CAPTION
    private = group_photo("private-id", PRIVATE_TEXT)
    audit = await room.receive(private)
    assert not audit["selected"] and audit["status"] == "skipped"
    assert audit["detail"] == "image_not_public"
    assert len(room.vision.calls) == 0 and not room.reader.recorded_messages
    room.make_answer_ready()
    follow = mention_ask("ask-private", "刚才那张图里写了什么？")
    audit = await room.receive(follow)
    assert audit["status"] == "sent"
    assert len(room.vision.calls) == 0, "a refused private image must never be captioned for another member"
    trace = await room.trace(follow)
    assert trace and trace.group_context
    assert not trace.group_context.recent_images
    assert "recent_image_reference" not in trace.evidence_sources
    prompt = ephemeral_prompt(room)
    assert PRIVATE_CAPTION not in prompt and PRIVATE_CAPTION not in trace.ephemeral_tail
    assert "13800138000" not in prompt and "13800138000" not in trace.ephemeral_tail


async def test_directed_image_is_not_stuffed_into_another_members_followup(room: Room) -> None:
    room.vision.caption = CHART_CAPTION
    directed = group_photo("directed-only", "看下这张图")
    directed.mentions = [QQMention(openid="peer", name="小雨")]
    directed.mentioned = False
    audit = await room.receive(directed)
    assert not audit["selected"] and audit["status"] == "skipped"
    assert "image_share" != audit["reason"]
    assert len(room.vision.calls) == 0 and not room.reader.recorded_messages
    room.make_answer_ready()
    follow = mention_ask("ask-directed", "刚才那张图里写了什么？")
    audit = await room.receive(follow)
    assert audit["status"] == "sent"
    assert len(room.vision.calls) == 0, "only reviewed public images may be captioned for others"
    trace = await room.trace(follow)
    assert trace and trace.group_context
    assert not trace.group_context.recent_images
    assert "recent_image_reference" not in trace.evidence_sources
    prompt = ephemeral_prompt(room)
    assert all(word not in prompt for word in CHART_WORDS)
    assert all(word not in trace.ephemeral_tail for word in CHART_WORDS)
