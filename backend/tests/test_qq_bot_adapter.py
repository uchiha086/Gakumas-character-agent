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
    QQAliasStore,
    QQBindingStore,
    QQIncomingMessage,
    build_session_id,
    parse_session_id,
    parse_slash_command,
)
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import CacheMetrics, LlmChunk, Milestone, UserProfileSlot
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
                assert "QQ Bot 实时调试控制台" in html.text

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


def test_groups_member_detail_aliases_and_kb_unlock() -> None:
    async def _run() -> None:
        assets = FileSystemAssetProvider(REPO_ROOT)
        store = SQLiteSessionStore(":memory:")
        await store.initialize()
        try:
            char_id = assets.list_characters()[0].id
            llm = ScriptedLLMClient()
            orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
            aliases = QQAliasStore(aliases_file=None)
            cfg = QQBotConfig(
                default_character_id=char_id,
                group_session_scope="per_user",
                bindings_file="",
                aliases_file="",
            )
            bridge = QQBotBridge(
                config=cfg,
                assets=assets,
                store=store,
                memory_store=store,
                orchestrator=orch,
                sender=NoopReplySender(),
                bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
                aliases=aliases,
            )

            # Seed one cold persisted session directly in SQLite (no live telemetry yet)
            cold_sid = "qq_grp_coldgrp_u99"
            cold_state = assets.get_initial_state(char_id, cold_sid)
            cold_state.affection = 33.5
            await store.create_session(cold_state)
            await store.upsert_profile_slot(
                UserProfileSlot(
                    character_id=char_id,
                    session_id=cold_sid,
                    key="user.favorite_drink",
                    value="热可可",
                    confidence=0.95,
                )
            )
            await store.add_milestone(
                Milestone(
                    id="ms_test_1",
                    character_id=char_id,
                    session_id=cold_sid,
                    title="初遇约定",
                    summary="约定定期公演后一起吃拉面",
                )
            )

            # Add two active members in grp_a + one C2C user
            await bridge.handle_incoming(
                QQIncomingMessage(
                    channel_type="group",
                    msg_id="g_m1",
                    content="<@!bot> 你好",
                    group_openid="grp_a",
                    member_openid="mem_1",
                )
            )
            await bridge.handle_incoming(
                QQIncomingMessage(
                    channel_type="group",
                    msg_id="g_m2",
                    content="<@!bot> 早安",
                    group_openid="grp_a",
                    member_openid="mem_2",
                )
            )
            await bridge.handle_incoming(
                QQIncomingMessage(
                    channel_type="c2c",
                    msg_id="c_u1",
                    content="嗨",
                    user_openid="user_1",
                )
            )
            await bridge.drain_all()

            assert parse_session_id("qq_grp_coldgrp_u99", "per_user") == ("group", "coldgrp", "u99")
            assert parse_session_id("qq_grp_sharedg", "shared_group") == ("group", "sharedg", "")
            assert parse_session_id("qq_c2c_u1", "per_user") == ("c2c", "", "u1")

            app = create_qq_console_app(bridge=bridge, telemetry=bridge.telemetry, mode_label="mock")
            with TestClient(app) as client:
                # Set readable aliases
                assert (
                    client.post(
                        "/api/qq/aliases",
                        json={"kind": "group", "openid": "grp_a", "alias": "测试小群A"},
                    ).status_code
                    == 200
                )
                assert (
                    client.post(
                        "/api/qq/aliases",
                        json={"kind": "member", "openid": "mem_1", "alias": "群友一号"},
                    ).status_code
                    == 200
                )

                groups_resp = client.get("/api/qq/groups").json()
                group_ids = {g["group_openid"] for g in groups_resp["groups"]}
                assert {"grp_a", "coldgrp"}.issubset(group_ids)
                grp_a = next(g for g in groups_resp["groups"] if g["group_openid"] == "grp_a")
                assert grp_a["group_alias"] == "测试小群A"
                assert grp_a["member_count"] == 2
                assert any(m["member_alias"] == "群友一号" for m in grp_a["members"])
                assert len(groups_resp["c2c"]) == 1

                # Inspect cold member detail: affection, memories, Lorebook & KB
                detail = client.get(f"/api/qq/sessions/{cold_sid}/detail").json()
                assert detail["state"]["affection"] == 33.5
                assert len(detail["memories"]["profile_slots"]) == 1
                assert len(detail["memories"]["milestones"]) == 1
                assert detail["knowledge_base"]["canon_episodes_total"] >= 1
                assert detail["knowledge_base"]["style_exemplars_total"] >= 1
                assert detail["lorebook"]["total_count"] >= 1

                locked_entries = [e for e in detail["lorebook"]["entries"] if not e["unlocked"]]
                if locked_entries:
                    before_unlocked = detail["lorebook"]["unlocked_count"]
                    # Patch state to intimate + grant all required flags -> unlocks everything enabled
                    all_flags = {
                        f: True
                        for e in locked_entries
                        for f in e.get("required_flags", [])
                    }
                    patch_resp = client.patch(
                        f"/api/qq/sessions/{cold_sid}/state",
                        json={
                            "updates": {
                                "affection": 90,
                                "relationship_stage": "intimate",
                                "custom_flags": all_flags,
                            }
                        },
                    )
                    assert patch_resp.status_code == 200
                    assert patch_resp.json()["affection"] == 90.0

                    detail_after = client.get(f"/api/qq/sessions/{cold_sid}/detail").json()
                    assert detail_after["lorebook"]["unlocked_count"] > before_unlocked

            await bridge.shutdown()
            await orch.shutdown()
        finally:
            await store.close()

    asyncio.run(_run())
