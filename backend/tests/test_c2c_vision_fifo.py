"""Drive C2C images through the real bridge, session queue and SQLite store offline."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.tests.conftest import ScriptedLLMClient
from backend.tests.test_qq_message_vision import _make_bridge_with_llm

pytestmark = pytest.mark.asyncio
TASK_HINT = "[近期在辨认虚构角色]\n"
CAPTION = "一只穿青柠色外套的玩偶。"
SID = "qq_c2c_alice"
OTHER = "qq_c2c_bob"


class Captioner:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.hints: dict[str, str] = {}

    async def describe_many_with_status(
        self,
        items: list[tuple[str, str]],
        *,
        max_images: int,
        context_hint: str,
    ) -> list[tuple[str, str]]:
        [(_, url)] = items
        key = url.rsplit("/", 1)[-1]
        self.hints[key] = context_hint
        if key == "slow":
            self.started.set()
            await self.release.wait()
        return [(CAPTION, "skipped")]


def message(
    mid: str, text: str = "", *, image: bool = False, user: str = "alice"
) -> QQIncomingMessage:
    return QQIncomingMessage(
        channel_type="c2c",
        msg_id=mid,
        content=text,
        user_openid=user,
        attachments=[{"content_type": "image/png", "url": f"https://gchat.qpic.cn/{mid}"}]
        if image
        else [],
    )


@pytest_asyncio.fixture
async def client() -> AsyncIterator[tuple[QQBotBridge, Captioner]]:
    cap = Captioner()
    llm = ScriptedLLMClient(responses=[["[expr:happy]这个配色很适合春天。"]] * 10)
    bridge, store = await _make_bridge_with_llm(llm, cap)
    try:
        yield bridge, cap
    finally:
        cap.release.set()
        await bridge.shutdown()
        await bridge.orchestrator.shutdown()
        await store.close()


async def test_c2c_image_reserves_its_turn_before_caption_finishes(client) -> None:
    bridge, cap = client
    # The receiver must return without waiting for the caption. The session worker waits.
    await asyncio.wait_for(bridge.handle_incoming(message("slow", image=True)), 5)
    await asyncio.wait_for(cap.started.wait(), 5)
    await bridge.handle_incoming(message("next", "宝宝这个是谁"))
    await bridge.handle_incoming(message("independent", "今天吃什么呀", user="bob"))
    # A different session can finish while Alice's caption is held. No timing sleeps.
    await asyncio.wait_for(bridge._queues[OTHER].join(), 10)
    assert (await bridge.store.get_state(OTHER)).turn_count == 1
    assert not await bridge.store.get_messages(SID)
    assert (await bridge.store.get_state(SID)).turn_count == 0
    cap.release.set()
    await bridge.drain_all()
    rows = await bridge.store.get_messages(SID)
    assert [(r.turn_index, r.role) for r in rows] == [
        (1, "user"),
        (1, "assistant"),
        (2, "user"),
        (2, "assistant"),
    ]
    assert CAPTION in rows[0].content and rows[2].content == "宝宝这个是谁"
    first = await bridge.store.get_trace_by_turn(SID, 1)
    second = await bridge.store.get_trace_by_turn(SID, 2)
    assert first and first.has_image and len(first.image_ids) == 1
    assert second and not second.has_image and second.history_turn_ids == [1]
    assert list(cap.hints) == ["slow"]


async def test_pure_image_receives_only_the_previous_task_category(client) -> None:
    bridge, cap = client
    await bridge.handle_incoming(message("reference", "雨天暗号，这个是谁？", image=True))
    await bridge.drain_all()
    await bridge.handle_incoming(message("next", image=True))
    await bridge.handle_incoming(message("baseline", image=True, user="bob"))
    await bridge.drain_all()
    ordinary = cap.hints["baseline"]
    assert TASK_HINT not in ordinary
    assert cap.hints["next"] == TASK_HINT + ordinary
    for private in ("雨天暗号", CAPTION, "很适合春天", SID, "gchat.qpic.cn"):
        assert private not in cap.hints["next"]
    await bridge.handle_incoming(message("chat", "我们换个话题吧"))
    await bridge.drain_all()
    await bridge.handle_incoming(message("unrelated", image=True))
    await bridge.drain_all()
    assert cap.hints["unrelated"] == ordinary


async def test_repeated_image_followups_stay_with_the_original_private_session(client) -> None:
    bridge, cap = client
    await bridge.handle_incoming(message("start", image=True))
    await bridge.drain_all()
    await bridge.handle_incoming(message("first", "宝宝这个是谁"))
    await bridge.drain_all()
    await bridge.handle_incoming(message("unrelated", "宝宝这个是谁", user="bob"))
    await bridge.drain_all()
    await bridge.handle_incoming(message("again", "刚才那张里的是谁"))
    await bridge.drain_all()
    other = await bridge.store.get_trace_by_turn(OTHER, 1)
    assert other and not other.has_image and not other.history_turn_ids
    assert not other.rag_retrieval.retrieval_status["conversation"]["image_reference"]
    assert CAPTION not in other.ephemeral_tail
    for turn in (2, 3):
        trace = await bridge.store.get_trace_by_turn(SID, turn)
        assert trace and not trace.has_image and not trace.image_ids
        conv = trace.rag_retrieval.retrieval_status["conversation"]
        assert conv["image_reference"] and conv["image_origins"] == ["recent"]
        assert conv["image_memory"]["source_turn"] == 1
        assert CAPTION in trace.ephemeral_tail and "can_see_image=false" in trace.ephemeral_tail
        assert not trace.image_research_used and not trace.search_query_sent
    assert list(cap.hints) == ["start"]
    await bridge.handle_incoming(message("continuation", image=True))
    await bridge.drain_all()
    assert cap.hints["continuation"] == TASK_HINT + cap.hints["start"]
