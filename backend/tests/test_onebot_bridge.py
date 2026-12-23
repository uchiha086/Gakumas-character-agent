"""Unit tests for async OneBot bridge (zero real network, httpx.MockTransport)."""

from __future__ import annotations

import asyncio
import json
import random
from typing import Any

import httpx
import pytest
from scripts.onebot_bridge import OneBotBridge, parse_group


def _sse_body(text: str) -> bytes:
    lines = [
        'event: bubble_chunk\ndata: {"index": 0, "delta": ' + json.dumps(text) + "}",
        'event: trace_complete\ndata: {"aborted": false}',
        "",
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def _ev(msg_id: int, group_id: int, user_id: int, text: str, self_id: int = 999) -> dict[str, Any]:
    return {
        "post_type": "message",
        "message_type": "group",
        "message_id": msg_id,
        "group_id": group_id,
        "user_id": user_id,
        "self_id": self_id,
        "message": [{"type": "text", "data": {"text": text}}],
        "sender": {"nickname": f"用户{user_id}"},
    }


@pytest.mark.asyncio
async def test_self_filter_lru_dedup_and_parse() -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200)))

    async def fake_sleep(_s: float) -> None:
        return None

    b = OneBotBridge(character_id="fujita_kotone", emit=lambda _a: None, sleep_fn=fake_sleep, http_client=client)
    assert await b.handle_event(_ev(1, 100, 999, "机器人自己说的话")) is False
    assert await b.handle_event(_ev(2, 100, 7, "第一条")) is True
    assert await b.handle_event(_ev(2, 100, 7, "重复投递第一条")) is False
    assert b.stats.deduped == 1
    assert parse_group({"post_type": "message", "message_type": "private", "user_id": 5, "message": "x"}) == ("", False)
    await b.close()


@pytest.mark.asyncio
async def test_same_group_fifo_and_409_backoff_retry() -> None:
    order_seen: list[str] = []
    emitted: list[dict[str, Any]] = []
    sleeps: list[float] = []
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        url = str(request.url)
        if url.endswith("/api/sessions"):
            return httpx.Response(409)  # session already exists -> accepted
        body = json.loads(request.content.decode("utf-8"))
        text = body["user_input"]
        order_seen.append(text)
        attempts += 1
        if attempts == 1:
            return httpx.Response(409)  # busy -> bridge must retry in-group
        return httpx.Response(200, content=_sse_body(f"回复:{text}"))

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test")
    b = OneBotBridge(
        character_id="fujita_kotone", emit=emitted.append, sleep_fn=fake_sleep,
        http_client=client, rng=random.Random(1),
    )
    await b.handle_event(_ev(10, 500, 1, "第一条"))
    await b.handle_event(_ev(11, 500, 2, "第二条"))
    await asyncio.wait_for(b.drain(), timeout=5)
    assert order_seen[0] == "第一条" and order_seen[-1] == "第二条"  # FIFO within group
    assert attempts == 3  # 1st (409) + retry + 2nd
    assert 1.0 in sleeps  # 1s first backoff
    out_msgs = [e["params"]["message"] for e in emitted]
    assert out_msgs == ["回复:第一条", "回复:第二条"]
    assert b.stats.retries == 1 and b.stats.failed == 0
    await b.close()


@pytest.mark.asyncio
async def test_different_groups_concurrent_and_reply_skipped_clean() -> None:
    g1_started = asyncio.Event()
    g2_arrived = asyncio.Event()
    emitted: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/api/sessions"):
            return httpx.Response(200)
        body = json.loads(request.content.decode("utf-8"))
        uid = body["group_context"]["speaker_id"]
        if uid == "1":
            g1_started.set()
            await asyncio.wait_for(g2_arrived.wait(), timeout=3.0)
            return httpx.Response(200, content=_sse_body("G1回复"))
        g2_arrived.set()
        return httpx.Response(200, content=_sse_body("G2回复"))

    async def fake_sleep(_s: float) -> None:
        return None

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test")
    b = OneBotBridge(character_id="fujita_kotone", emit=emitted.append, sleep_fn=fake_sleep, http_client=client)
    await b.handle_event(_ev(20, 1001, 1, "G1消息"))
    await asyncio.wait_for(g1_started.wait(), timeout=2)
    await b.handle_event(_ev(21, 2002, 2, "G2消息"))
    # If groups blocked each other, G1's wait for g2_arrived would time out here.
    await asyncio.wait_for(b.drain(), timeout=5)
    out_msgs = sorted(e["params"]["message"] for e in emitted)
    assert out_msgs == ["G1回复", "G2回复"]
    assert b.stats.failed == 0
    await b.close()


@pytest.mark.asyncio
async def test_reply_skipped_and_send_throttle_cap() -> None:
    emitted: list[dict[str, Any]] = []
    sleeps: list[float] = []
    call_n = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_n
        if str(request.url).endswith("/api/sessions"):
            return httpx.Response(200)
        call_n += 1
        if call_n == 1:
            return httpx.Response(200, content=b'event: reply_skipped\ndata: {"reason": "willingness"}\n\n')
        sse = (
            'event: bubble_chunk\ndata: {"index": 0, "delta": "气泡1"}\n'
            'event: bubble_chunk\ndata: {"index": 1, "delta": "气泡2"}\n'
            'event: bubble_chunk\ndata: {"index": 2, "delta": "气泡3"}\n'
            'event: trace_complete\ndata: {"aborted": false}\n\n'
        )
        return httpx.Response(200, content=sse.encode("utf-8"))

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test")
    b = OneBotBridge(
        character_id="fujita_kotone", emit=emitted.append, sleep_fn=fake_sleep,
        http_client=client, bubble_delay_range=(1.0, 1.0), max_sends_per_minute=2,
        rng=random.Random(1),
    )
    await b.handle_event(_ev(30, 3001, 5, "不需要回复的寒暄"))
    await b.handle_event(_ev(31, 3001, 5, "需要三条气泡"))
    await asyncio.wait_for(b.drain(), timeout=5)
    assert b.stats.reply_skipped == 1 and b.stats.failed == 0
    assert [e["params"]["message"] for e in emitted] == ["气泡1", "气泡2", "气泡3"]
    assert b.stats.cap_waits >= 1  # 3rd bubble in one minute hit per-minute cap and waited
    assert any(s >= 50.0 for s in sleeps)
    await b.close()
