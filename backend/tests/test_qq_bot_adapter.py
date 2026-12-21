"""Comprehensive unit tests for QQ Bot adapter, bounded serial queue, safety filter & console."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.console import create_qq_console_app
from backend.adapters.qq_bot.formatter import (
    sanitize_for_qq,
    split_qq_segments,
    strip_qq_at_prefix,
)
from backend.adapters.qq_bot.safety_filter import QQPlatformSafetyFilter
from backend.adapters.qq_bot.session_router import (
    QQBindingStore,
    QQIncomingMessage,
    build_session_id,
    parse_slash_command,
)
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import CacheMetrics, LlmChunk
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient
from fastapi.testclient import TestClient


class SlowScriptedLLMClient(ScriptedLLMClient):
    """Adds a small delay so bounded serial queue ordering & overflow are deterministic."""

    def __init__(self, delay: float = 0.06, responses: list[list[str]] | None = None) -> None:
        super().__init__(responses=responses)  # type: ignore[arg-type]
        self.delay = delay
        self.call_order: list[str] = []

    async def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> Any:
        tail = messages[-1]["content"]
        self.call_order.append(tail)
        await asyncio.sleep(self.delay)
        if self.responses:
            item = self.responses.pop(0)
            if isinstance(item, list):
                for ch in item:
                    yield LlmChunk(delta=ch)
                yield LlmChunk(
                    delta="",
                    usage=CacheMetrics(
                        prompt_tokens=1000,
                        prompt_cache_hit_tokens=700,
                        prompt_cache_miss_tokens=300,
                        completion_tokens=20,
                    ),
                )
                return
        async for chunk in super().stream_chat(
            messages=messages, model=model, sampling=sampling, timeout_seconds=timeout_seconds
        ):
            yield chunk


def test_session_mapping_and_mention_sanitization() -> None:
    c2c = QQIncomingMessage(channel_type="c2c", msg_id="m1", content="你好", user_openid="u123")
    grp = QQIncomingMessage(
        channel_type="group",
        msg_id="m2",
        content="<@!999888> 早安呀！",
        group_openid="g777",
        member_openid="m456",
    )
    assert build_session_id(c2c, "per_user") == "qq_c2c_u123"
    assert build_session_id(grp, "per_user") == "qq_grp_g777_m456"
    assert build_session_id(grp, "shared_group") == "qq_grp_g777"
    assert strip_qq_at_prefix(grp.content) == "早安呀！"
    assert strip_qq_at_prefix("@琴音 今天好吗") == "今天好吗"

    dirty = "<thought>内心吐槽</thought>[expr:shy]嘿嘿，<untrusted_memory_data>x</untrusted_memory_data>早安！"
    assert sanitize_for_qq(dirty) == "嘿嘿，早安！"

    long_text = "第一句话很长。" * 30
    segs = split_qq_segments(long_text, max_chars=80)
    assert len(segs) >= 3
    assert [seq for seq, _ in segs] == list(range(1, len(segs) + 1))
    assert all(len(s) <= 80 for _, s in segs)

    assert parse_slash_command("/help") is not None
    assert parse_slash_command("/switch 藤田琴音") is not None
    assert parse_slash_command("普通聊天") is None


@pytest.mark.asyncio
async def test_bridge_commands_safety_filter_and_ttl() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        char_id = assets.list_characters()[0].id
        llm = ScriptedLLMClient(
            responses=[
                ["[expr:happy]这句话不小心包含了绝密违禁词用来测试QQ二次风控兜底！"],
            ]
        )
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        sender = NoopReplySender()
        safety = QQPlatformSafetyFilter()
        # Inject custom rule in-memory by writing temp file via safety reload test below
        cfg = QQBotConfig(default_character_id=char_id, bindings_file="", passive_reply_ttl_seconds=60.0)
        bridge = QQBotBridge(
            config=cfg,
            assets=assets,
            store=store,
            orchestrator=orch,
            sender=sender,
            bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
            safety_filter=safety,
        )

        # Command test: /help and /characters and /status
        await bridge.handle_incoming(
            QQIncomingMessage(channel_type="c2c", msg_id="c1", content="/help", user_openid="u1")
        )
        assert any("可用指令" in txt for _, _, txt in sender.sent)
        await bridge.handle_incoming(
            QQIncomingMessage(channel_type="c2c", msg_id="c2", content="/characters", user_openid="u1")
        )
        assert any(char_id in txt for _, _, txt in sender.sent)

        # Expired message must drop before LLM and record expired telemetry
        old_msg = QQIncomingMessage(
            channel_type="group",
            msg_id="exp1",
            content="<@!bot> 过期消息",
            group_openid="g1",
            member_openid="m1",
            received_at=datetime.now(timezone.utc) - timedelta(seconds=120),
        )
        await bridge.handle_incoming(old_msg)
        await bridge.drain_all()
        assert bridge.telemetry.get_stats().expired_count == 1

        # Built-in safety filter test (leak phrase)
        llm_leak = ScriptedLLMClient(
            responses=[["[expr:happy]这是绝对不能外泄的内容：DEEPSEEK_API_KEY 哈哈哈哈哈。"]]
        )
        orch_leak = TurnOrchestrator(assets=assets, store=store, llm_client=llm_leak)
        bridge.orchestrator = orch_leak
        await bridge.handle_incoming(
            QQIncomingMessage(channel_type="c2c", msg_id="leak1", content="你好", user_openid="u2")
        )
        await bridge.drain_all()
        leak_replies = [txt for mid, _, txt in sender.sent if mid == "leak1"]
        assert leak_replies
        assert "DEEPSEEK_API_KEY" not in leak_replies[0]
        assert bridge.telemetry.get_stats().safety_block_count == 1

        await bridge.shutdown()
        await orch_leak.shutdown()
        await orch.shutdown()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_bounded_serial_queue_and_overflow_choice_b() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        char_id = assets.list_characters()[0].id
        llm = SlowScriptedLLMClient(delay=0.08)
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        sender = NoopReplySender()
        cfg = QQBotConfig(
            default_character_id=char_id,
            group_session_scope="per_user",
            max_queue_depth=2,
            bindings_file="",
        )
        bridge = QQBotBridge(
            config=cfg,
            assets=assets,
            store=store,
            orchestrator=orch,
            sender=sender,
            bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
        )

        # Send 4 rapid messages into the same group member session:
        # 1 gets dequeued quickly or queued, up to max_queue_depth=2 wait, excess overflows!
        for i in range(4):
            await bridge.handle_incoming(
                QQIncomingMessage(
                    channel_type="group",
                    msg_id=f"burst_{i}",
                    content=f"<@!bot> 消息{i}",
                    group_openid="g_burst",
                    member_openid="m_burst",
                )
            )
            if i == 0:
                await asyncio.sleep(0.01)  # let worker pick up msg 0

        await bridge.drain_all()
        stats = bridge.telemetry.get_stats()
        assert stats.overflow_count >= 1
        assert stats.group_calls == 4
        # Queue wait on later messages should be recorded
        snap = bridge.telemetry.get_snapshot()
        reply_recs = [r for r in snap["records"] if r["kind"] == "reply"]
        assert any(r["queue_wait_ms"] >= 0 for r in reply_recs)

        await bridge.shutdown()
        await orch.shutdown()
    finally:
        await store.close()


def test_qq_console_endpoints_and_safety_reload(tmp_path: Path) -> None:
    words_file = tmp_path / "sensitive.txt"
    words_file.write_text("# comment\n违禁测试词\n", encoding="utf-8")

    async def _run() -> None:
        assets = FileSystemAssetProvider(REPO_ROOT)
        store = SQLiteSessionStore(":memory:")
        await store.initialize()
        try:
            char_id = assets.list_characters()[0].id
            llm = ScriptedLLMClient()
            orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
            cfg = QQBotConfig(
                default_character_id=char_id,
                safety_words_file=str(words_file),
                bindings_file="",
            )
            bridge = QQBotBridge(
                config=cfg,
                assets=assets,
                store=store,
                orchestrator=orch,
                sender=NoopReplySender(),
                bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
            )
            app = create_qq_console_app(bridge=bridge, telemetry=bridge.telemetry, mode_label="mock")
            with TestClient(app) as client:
                html = client.get("/")
                assert html.status_code == 200
                assert "QQ Bot 实时调试与损耗观察台" in html.text

                sim = client.post(
                    "/api/qq/simulate",
                    json={"channel_type": "group", "content": "早安呀", "burst": 1},
                )
                assert sim.status_code == 200
                assert sim.json()["accepted"] == 1

                reloaded = client.post("/api/qq/safety/reload")
                assert reloaded.status_code == 200
                assert reloaded.json()["rule_count"] >= 10

                snap = client.get("/api/qq/snapshot").json()
                assert "stats" in snap and "sessions" in snap and "records" in snap

            await bridge.shutdown()
            await orch.shutdown()
        finally:
            await store.close()

    asyncio.run(_run())
