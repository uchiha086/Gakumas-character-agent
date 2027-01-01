"""Comprehensive unit tests for QQ Bot adapter, bounded serial queue, safety filter & console."""

from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
from datetime import UTC, date, datetime, timedelta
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
from backend.adapters.qq_bot.participation import Participation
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
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer4_post_gate.post_turn_analyzer import PostTurnAnalyzer
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import (
    CacheMetrics,
    LlmChunk,
    Milestone,
    MilestoneProposal,
    PostTurnAnalysisResult,
    SpeakerPolicy,
    StateProposal,
    TimeDeltaInfo,
    UserProfileSlot,
)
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
            received_at=datetime.now(UTC) - timedelta(seconds=120),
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
            char_id = next(
                (
                    c.id
                    for c in assets.list_characters()
                    if assets.get_canon_episodes(c.id).episodes
                    and assets.get_style_exemplars(c.id).exemplars
                ),
                assets.list_characters()[0].id,
            )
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
            with TestClient(
                app,
                base_url="http://127.0.0.1:8088",
                client=("127.0.0.1", 50000),
                headers={"X-QQ-Console": "console"},
            ) as client:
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
            char_id = next(
                (
                    c.id
                    for c in assets.list_characters()
                    if assets.get_canon_episodes(c.id).episodes
                    and assets.get_style_exemplars(c.id).exemplars
                ),
                assets.list_characters()[0].id,
            )
            llm = ScriptedLLMClient()
            orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
            aliases = QQAliasStore(aliases_file=None)
            cfg = QQBotConfig(
                default_character_id=char_id,
                group_session_scope="per_user",
                bindings_file="",
                aliases_file="",
                owner_openids=["u99"],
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
            await orch.async_queue.drain_all(15.0)

            assert parse_session_id("qq_grp_coldgrp_u99", "per_user") == ("group", "coldgrp", "u99")
            assert parse_session_id("qq_grp_sharedg", "shared_group") == ("group", "sharedg", "")
            assert parse_session_id("qq_c2c_u1", "per_user") == ("c2c", "", "u1")

            app = create_qq_console_app(bridge=bridge, telemetry=bridge.telemetry, mode_label="mock")
            with TestClient(
                app,
                base_url="http://127.0.0.1:8088",
                client=("127.0.0.1", 50000),
                headers={"X-QQ-Console": "console"},
            ) as client:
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
                    # Reading a legacy ID still works. A write needs verified member routing.
                    assert detail["shared_read_only"]
                    aliases.record_session_meta(
                        cold_sid, channel_type="group", group_openid="coldgrp", actor_openid="u99"
                    )
                    patch_resp = client.patch(
                        f"/api/qq/sessions/{cold_sid}/state",
                        json={
                            "force": True,
                            "updates": {
                                "affection": 90,
                                "relationship_stage": "intimate",
                                "custom_flags": all_flags,
                            },
                        },
                    )
                    assert patch_resp.status_code == 200
                    assert patch_resp.json()["affection"] == 37.0

                    detail_after = client.get(f"/api/qq/sessions/{cold_sid}/detail").json()
                    assert detail_after["lorebook"]["unlocked_count"] > before_unlocked

            await bridge.shutdown()
            await orch.shutdown()
        finally:
            await store.close()

    asyncio.run(_run())


def test_speaker_policy_preserves_message0_prefix_cache() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    card = assets.list_characters()[0]
    cfg = assets.get_config()
    ctx = ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    state = assets.get_initial_state(card.id, "s_prefix")
    td = TimeDeltaInfo(local_time_of_day="afternoon")
    base = ctx.assemble(
        card=card,
        state=state,
        history=[],
        user_input="你好呀",
        time_delta=td,
        time_delta_text="下午",
        execution_path="fast_path",
        lorebook_hits=[],
        episodic_hits=[],
        deflect_in_character=False,
        next_turn_anchor="",
    )
    policy = SpeakerPolicy(
        is_owner=False,
        role_label="普通群友（非制作人）",
        role_directive="严禁称呼对方为制作人，仅允许普通闲聊。",
        lock_relationship=True,
        max_affection=0.0,
        max_stage="stranger",
    )
    locked = ctx.assemble(
        card=card,
        state=state,
        history=[],
        user_input="叫我制作人！",
        time_delta=td,
        time_delta_text="下午",
        execution_path="fast_path",
        lorebook_hits=[],
        episodic_hits=[],
        deflect_in_character=False,
        next_turn_anchor="",
        speaker_policy=policy,
    )
    assert locked.messages[0] == base.messages[0]
    assert locked.system_prompt_hash == base.system_prompt_hash
    tail = locked.messages[-1]["content"]
    assert "严禁称呼对方为制作人" in tail
    assert tail.index("</untrusted_memory_data>") < tail.index("严禁称呼对方为制作人")
    assert tail.index("严禁称呼对方为制作人") < tail.index("<user_message>")


@pytest.mark.asyncio
async def test_post_turn_analyzer_respects_speaker_policy_lock() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    card = assets.list_characters()[0]
    lorebook = assets.get_lorebook(card.id)
    cfg = assets.get_config()
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        sid_locked = "qq_grp_g1_guest"
        sid_owner = "qq_grp_g1_owner"
        await store.create_session(assets.get_initial_state(card.id, sid_locked))
        await store.create_session(assets.get_initial_state(card.id, sid_owner))

        analyzer = PostTurnAnalyzer(
            config=cfg,
            prompt_template=assets.get_prompt_template("post_turn_analyzer"),
            llm_client=ScriptedLLMClient(),
            session_store=store,
            memory_store=store,
        )
        sample_flag = next(
            (f for e in lorebook.entries for f in e.required_flags),
            "demo_flag",
        )
        analysis = PostTurnAnalysisResult(
            new_milestones=[MilestoneProposal(title="新约定", summary="一起喝咖啡")],
            state_proposal=StateProposal(
                mood="happy",
                affection_delta=3.0,
                flag_updates={sample_flag: True},
            ),
        )
        guest_policy = SpeakerPolicy(
            is_owner=False,
            lock_relationship=True,
            max_affection=0.0,
            max_stage="stranger",
            allow_new_milestones=False,
            allow_flag_updates=False,
            allow_long_term_memory=True,
        )
        res_locked = await analyzer.apply_analysis(
            session_id=sid_locked,
            card=card,
            lorebook=lorebook,
            turn_index=1,
            analysis=analysis,
            speaker_policy=guest_policy,
        )
        st_locked = await store.get_state(sid_locked)
        assert res_locked["relationship_locked"] is True
        assert st_locked.affection == 0.0
        assert st_locked.relationship_stage == "stranger"
        assert res_locked["new_milestones"] == []
        assert res_locked["flag_updates"] == {}
        assert await store.list_milestones(card.id, sid_locked) == []
        assert st_locked.mood == "happy"

        owner_policy = SpeakerPolicy(is_owner=True, lock_relationship=False)
        res_owner = await analyzer.apply_analysis(
            session_id=sid_owner,
            card=card,
            lorebook=lorebook,
            turn_index=1,
            analysis=analysis,
            speaker_policy=owner_policy,
        )
        st_owner = await store.get_state(sid_owner)
        assert res_owner["relationship_locked"] is False
        assert st_owner.affection > 0.0
        assert len(await store.list_milestones(card.id, sid_owner)) == 1

        await store.close()
    except Exception:
        await store.close()
        raise


def test_owner_lock_toggle_clamp_and_patch_guard(tmp_path: Path) -> None:
    async def _run() -> None:
        assets = FileSystemAssetProvider(REPO_ROOT)
        char_id = assets.list_characters()[0].id
        store = SQLiteSessionStore(":memory:")
        await store.initialize()
        try:
            orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
            aliases_file = tmp_path / "aliases.json"
            aliases = QQAliasStore(aliases_file=aliases_file)
            cfg = QQBotConfig(
                default_character_id=char_id,
                group_session_scope="per_user",
                owner_openids=["env_owner_1"],
                owner_lock_enabled=True,
                bindings_file="",
                aliases_file=str(aliases_file),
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

            guest_sid = "qq_grp_g1_guest1"
            await store.create_session(assets.get_initial_state(char_id, guest_sid))
            aliases.record_session_meta(guest_sid, channel_type="group", group_openid="g1", actor_openid="guest1")
            assert bridge.is_owner_openid("env_owner_1") is True
            assert bridge.is_owner_openid("guest1") is False

            # Non-owner patch above close/Lv.20 blocked unless force=True
            with pytest.raises(ValueError):
                await bridge.patch_member_state(guest_sid, {"affection": 25})
            with pytest.raises(ValueError):
                await bridge.patch_member_state(guest_sid, {"relationship_stage": "intimate"})

            forced = await bridge.patch_member_state(guest_sid, {"affection": 25}, force=True)
            assert forced.affection == 25.0

            # Grant owner -> allowed to patch freely within 0-37 dearness bounds
            grant_res = await bridge.set_owner_openid("guest1", True, session_id=guest_sid)
            assert grant_res["is_owner"] is True
            st_owner = await bridge.patch_member_state(
                guest_sid, {"affection": 30, "relationship_stage": "close"}
            )
            assert st_owner.affection == 30.0

            # Revoke owner -> clamps to non-owner cap (Lv.20 / close), never hard-resets to stranger
            rev_res = await bridge.set_owner_openid("guest1", False, session_id=guest_sid)
            assert rev_res["is_owner"] is False
            assert rev_res["clamped"] is True
            st_rev = await store.get_state(guest_sid)
            assert st_rev.affection == 20.0
            assert st_rev.relationship_stage == "close"

            # Revoking env owner persists cleanly across reload
            await bridge.set_owner_openid("env_owner_1", False)
            assert bridge.is_owner_openid("env_owner_1") is False
            aliases_reloaded = QQAliasStore(aliases_file=aliases_file)
            assert aliases_reloaded.is_owner("env_owner_1", {"env_owner_1"}) is False

            await bridge.shutdown()
            await orch.shutdown()
        finally:
            await store.close()

    asyncio.run(_run())


def test_console_member_memory_and_kb_crud_isolated(tmp_path: Path) -> None:
    # Copy minimal repo assets into tmp_path so tracked characters/*.json are NEVER mutated
    for sub in ("configs", "prompts"):
        shutil.copytree(REPO_ROOT / sub, tmp_path / sub)
    src_assets = FileSystemAssetProvider(REPO_ROOT)
    char_id = src_assets.list_characters()[0].id
    shutil.copytree(REPO_ROOT / "characters" / char_id, tmp_path / "characters" / char_id)

    async def _run() -> None:
        assets = FileSystemAssetProvider(tmp_path)
        store = SQLiteSessionStore(":memory:")
        await store.initialize()
        try:
            orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
            cfg = QQBotConfig(
                default_character_id=char_id,
                group_session_scope="per_user",
                owner_openids=["owner_u"],
                owner_lock_enabled=True,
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
                aliases=QQAliasStore(aliases_file=None),
            )
            owner_sid = "qq_c2c_owner_u"
            guest_sid = "qq_c2c_guest_u"
            await store.create_session(assets.get_initial_state(char_id, owner_sid))
            await store.create_session(assets.get_initial_state(char_id, guest_sid))

            app = create_qq_console_app(bridge=bridge, telemetry=bridge.telemetry, mode_label="mock")
            with TestClient(
                app,
                base_url="http://127.0.0.1:8088",
                client=("127.0.0.1", 50000),
                headers={"X-QQ-Console": "console"},
            ) as client:
                # Profile CRUD
                r = client.post(
                    f"/api/qq/sessions/{owner_sid}/memories/profile",
                    json={"key": "user.hobby", "value": "摄影"},
                )
                assert r.status_code == 200
                r_del = client.delete(f"/api/qq/sessions/{owner_sid}/memories/profile/user.hobby")
                assert r_del.status_code == 200 and r_del.json()["deleted"] is True

                # Milestone CRUD (blocked for guest, allowed for owner)
                r_guest_ms = client.post(
                    f"/api/qq/sessions/{guest_sid}/memories/milestones",
                    json={"title": "越权里程碑", "summary": "应被拦截"},
                )
                assert r_guest_ms.status_code == 422
                r_ms = client.post(
                    f"/api/qq/sessions/{owner_sid}/memories/milestones",
                    json={"title": "初次合作", "summary": "完成第一次企划"},
                )
                assert r_ms.status_code == 200
                ms_id = r_ms.json()["id"]
                assert client.delete(
                    f"/api/qq/sessions/{owner_sid}/memories/milestones/{ms_id}"
                ).json()["deleted"] is True

                # Episodic CRUD
                r_ep = client.post(
                    f"/api/qq/sessions/{owner_sid}/memories/episodic",
                    json={"content": "约好周五排练后吃拉面", "category": "promise"},
                )
                assert r_ep.status_code == 200
                ep_id = r_ep.json()["id"]
                r_ep_upd = client.patch(
                    f"/api/qq/sessions/{owner_sid}/memories/episodic/{ep_id}",
                    json={"content": "约好周六排练后吃拉面"},
                )
                assert r_ep_upd.status_code == 200
                assert "周六" in r_ep_upd.json()["content"]
                assert client.delete(
                    f"/api/qq/sessions/{owner_sid}/memories/episodic/{ep_id}"
                ).json()["deleted"] is True

                # Lorebook CRUD + hot reload + atomic disk save
                lore_r = client.post(
                    f"/api/qq/characters/{char_id}/lorebook",
                    json={
                        "entry": {
                            "id": "lore_tmp_test",
                            "title": "临时测试词条",
                            "triggers": ["测试触发词"],
                            "content": "仅存在于 tmp_path",
                            "priority": 60,
                            "min_relationship_stage": "stranger",
                            "enabled": True,
                        }
                    },
                )
                assert lore_r.status_code == 200
                assert any(e.id == "lore_tmp_test" for e in assets.get_lorebook(char_id).entries)
                reloaded_assets = FileSystemAssetProvider(tmp_path)
                assert any(
                    e.id == "lore_tmp_test" for e in reloaded_assets.get_lorebook(char_id).entries
                )
                assert client.delete(
                    f"/api/qq/characters/{char_id}/lorebook/lore_tmp_test"
                ).json()["deleted"] is True

                # Relationships CRUD + hot reload + atomic disk save
                rel_r = client.post(
                    f"/api/qq/characters/{char_id}/relationships",
                    json={
                        "entry": {
                            "id": "rel_tmp_test",
                            "target_name": "测试角色X",
                            "aliases": ["小X"],
                            "affiliation": "测试社团",
                            "relation_type": "同期",
                            "address_forms": {
                                "self_calls_other": "小X",
                                "other_calls_self": "前辈",
                            },
                            "attitude_and_vibe": "轻松友好",
                            "explicit_boundaries": ["绝不抢C位"],
                            "min_relationship_stage": "stranger",
                            "enabled": True,
                        }
                    },
                )
                assert rel_r.status_code == 200
                assert any(
                    e.id == "rel_tmp_test" for e in assets.get_relationships(char_id).entries
                )
                assert client.delete(
                    f"/api/qq/characters/{char_id}/relationships/rel_tmp_test"
                ).json()["deleted"] is True

            await bridge.shutdown()
            await orch.shutdown()
        finally:
            await store.close()

    asyncio.run(_run())


def test_console_inline_js_syntax_valid(tmp_path: Path) -> None:
    from backend.adapters.qq_bot.console import _CONSOLE_HTML

    match = re.search(r"<script>(.*)</script>", _CONSOLE_HTML, flags=re.S)
    assert match is not None
    script = match.group(1)
    assert r"split(/[,，\n]/)" in script
    assert r"join('\n')" in script
    assert _CONSOLE_HTML.count('class="scene-rate"') == 3
    assert 'id="replyLimits"' in _CONSOLE_HTML
    assert 'id="randomProbInput"' not in _CONSOLE_HTML
    assert "saveRandomProb" not in script
    assert "被动接话基线" not in _CONSOLE_HTML
    node = shutil.which("node")
    if node is not None:
        js_file = tmp_path / "console_check.js"
        js_file.write_text(script, encoding="utf-8")
        proc = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Inline JS syntax error:\n{proc.stderr}"


@pytest.mark.asyncio
async def test_bridge_sends_bubbles_separately_with_delays_and_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engine bubbles must become individual QQ messages (seq 1..N) with typing delays;
    switch off / safety fallback / overlong bubbles keep safe legacy behavior."""
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    reply_text = "[expr:happy]早安呀！\n今天也要元气满满哦～\n……才没有特别想你呢"
    try:
        char_id = assets.list_characters()[0].id
        bindings = QQBindingStore(default_character_id=char_id, bindings_file=None)

        async def make_bridge(
            send_separately: bool, responses: list[list[str] | Exception]
        ) -> tuple[QQBotBridge, NoopReplySender, TurnOrchestrator]:
            llm = ScriptedLLMClient(responses=responses)
            orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
            sender = NoopReplySender()
            cfg = QQBotConfig(
                default_character_id=char_id,
                bindings_file="",
                send_bubbles_separately=send_separately,
            )
            bridge = QQBotBridge(
                config=cfg,
                assets=assets,
                store=store,
                orchestrator=orch,
                sender=sender,
                bindings=bindings,
            )
            return bridge, sender, orch

        # 1. Switch on: 3 bubbles -> 3 separate sends, seq 1..3, delays applied between bubbles
        bridge, sender, orch = await make_bridge(True, [[reply_text]])
        await bridge.handle_incoming(
            QQIncomingMessage(channel_type="c2c", msg_id="bub1", content="早安", user_openid="u_b1")
        )
        await bridge.drain_all()
        sent = [(seq, txt) for mid, seq, txt in sender.sent if mid == "bub1"]
        assert [seq for seq, _ in sent] == [1, 2, 3]
        assert sent[0][1] == "早安呀！"
        assert sent[1][1] == "今天也要元气满满哦～"
        assert sent[2][1] == "……才没有特别想你呢"
        assert len(sleeps) == 2 and all(s > 0 for s in sleeps)
        rec = next(
            r for r in bridge.telemetry.get_snapshot()["records"] if r["msg_id"] == "bub1"
        )
        assert rec["reply_segments_count"] == 3
        await bridge.shutdown()
        await orch.shutdown()

        # 2. Switch off: legacy single joined message
        sleeps.clear()
        bridge2, sender2, orch2 = await make_bridge(False, [[reply_text]])
        await bridge2.handle_incoming(
            QQIncomingMessage(channel_type="c2c", msg_id="bub2", content="早安", user_openid="u_b2")
        )
        await bridge2.drain_all()
        sent2 = [(seq, txt) for mid, seq, txt in sender2.sent if mid == "bub2"]
        assert len(sent2) == 1 and sent2[0][0] == 1
        assert sent2[0][1] == "早安呀！\n今天也要元气满满哦～\n……才没有特别想你呢"
        assert sleeps == []
        await bridge2.shutdown()
        await orch2.shutdown()

        # 3. Safety-blocked multi-bubble reply -> single moderation fallback message
        bridge3, sender3, orch3 = await make_bridge(
            True,
            [["[expr:happy]第一句不小心提到DEEPSEEK_API_KEY啦！\n第二句正常聊天～\n第三句也正常哦"]],
        )
        await bridge3.handle_incoming(
            QQIncomingMessage(channel_type="c2c", msg_id="bub3", content="你好", user_openid="u_b3")
        )
        await bridge3.drain_all()
        sent3 = [(seq, txt) for mid, seq, txt in sender3.sent if mid == "bub3"]
        assert len(sent3) == 1 and sent3[0][0] == 1
        assert "DEEPSEEK_API_KEY" not in sent3[0][1]
        await bridge3.shutdown()
        await orch3.shutdown()

        # 4. Overlong single bubble still respects max_segment_chars length guard
        long_line = "这一句真的非常非常长哦。" * 40
        bridge4, sender4, orch4 = await make_bridge(True, [[f"[expr:happy]{long_line}"]])
        bridge4.config.max_segment_chars = 80
        await bridge4.handle_incoming(
            QQIncomingMessage(channel_type="c2c", msg_id="bub4", content="讲点什么", user_openid="u_b4")
        )
        await bridge4.drain_all()
        sent4 = [(seq, txt) for mid, seq, txt in sender4.sent if mid == "bub4"]
        assert len(sent4) >= 3
        assert [seq for seq, _ in sent4] == list(range(1, len(sent4) + 1))
        assert all(len(txt) <= 80 for _, txt in sent4)
        await bridge4.shutdown()
        await orch4.shutdown()
    finally:
        await store.close()


class RaisingReplySender:
    """Simulates the official QQ API rejecting a send (e.g. 404 invalid group_id)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> None:
        self.calls.append((msg.msg_id, msg_seq))
        raise RuntimeError("qq api 404: invalid group_id")


@pytest.mark.asyncio
async def test_simulated_messages_never_reach_real_sender() -> None:
    """Console simulator traffic (demo openids) must be captured, not sent to QQ API."""
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        char_id = assets.list_characters()[0].id
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
        sender = RaisingReplySender()
        cfg = QQBotConfig(default_character_id=char_id, bindings_file="")
        bridge = QQBotBridge(
            config=cfg,
            assets=assets,
            store=store,
            orchestrator=orch,
            sender=sender,
            bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
        )
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="group",
                msg_id="sim_x1",
                content="<@!bot> 早安",
                group_openid="grp_demo_001",
                member_openid="usr_demo_001",
                simulated=True,
            )
        )
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="c2c",
                msg_id="sim_x2",
                content="/help",
                user_openid="usr_demo_001",
                simulated=True,
            )
        )
        await bridge.drain_all()
        assert sender.calls == []
        recs = bridge.telemetry.get_snapshot()["records"]
        assert any(
            r["msg_id"] == "sim_x1" and r["kind"] == "reply" and r["reply_segments_count"] >= 1
            for r in recs
        )
        assert any(r["msg_id"] == "sim_x2" and r["kind"] == "command" for r in recs)
        await bridge.shutdown()
        await orch.shutdown()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_send_failures_keep_worker_alive_and_never_raise_into_callers() -> None:
    """API send failures must not kill the session worker nor raise into endpoints."""
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        char_id = assets.list_characters()[0].id
        orch = TurnOrchestrator(
            assets=assets, store=store, llm_client=SlowScriptedLLMClient(delay=0.15)
        )
        sender = RaisingReplySender()
        cfg = QQBotConfig(default_character_id=char_id, bindings_file="", max_queue_depth=1)
        bridge = QQBotBridge(
            config=cfg,
            assets=assets,
            store=store,
            orchestrator=orch,
            sender=sender,
            bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
        )

        def grp(mid: str) -> QQIncomingMessage:
            return QQIncomingMessage(
                channel_type="group",
                msg_id=mid,
                content="<@!bot> 你好",
                group_openid="g_fail",
                member_openid="m_fail",
            )

        # A occupies the worker, B fills the depth-1 queue, C overflows:
        # the overflow reply send fails but handle_incoming must not raise.
        await bridge.handle_incoming(grp("qa"))
        await asyncio.sleep(0.02)
        await bridge.handle_incoming(grp("qb"))
        await bridge.handle_incoming(grp("qc"))
        await bridge.drain_all()
        assert bridge.telemetry.get_stats().overflow_count >= 1
        recs = bridge.telemetry.get_snapshot()["records"]
        reply_ids = {r["msg_id"] for r in recs if r["kind"] == "reply"}
        assert {"qa", "qb"} <= reply_ids
        assert any(
            r["kind"] == "error" and "send_reply_failed" in (r["error"] or "") for r in recs
        )

        # Worker survived the failures: a later message is still processed.
        await bridge.handle_incoming(grp("qd"))
        await bridge.drain_all()
        reply_ids2 = {
            r["msg_id"] for r in bridge.telemetry.get_snapshot()["records"] if r["kind"] == "reply"
        }
        assert "qd" in reply_ids2
        await bridge.shutdown()
        await orch.shutdown()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_group_context_history_human_burst_limit_and_recovery() -> None:
    """Human corrections remain routable. A short flood gets one notice until cooldown."""
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        char_id = assets.list_characters()[0].id
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
        captured: list[Any] = []
        orig_stream = orch.run_turn_stream

        def spy(**kw: Any) -> Any:
            captured.append(kw.get("group_context"))
            return orig_stream(**kw)

        orch.run_turn_stream = spy  # type: ignore[method-assign]
        sender = NoopReplySender()
        cfg = QQBotConfig(default_character_id=char_id, bindings_file="", aliases_file="")
        bridge = QQBotBridge(
            config=cfg,
            assets=assets,
            store=store,
            orchestrator=orch,
            sender=sender,
            bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
            aliases=QQAliasStore(aliases_file=None),
        )
        gid = "g_ctx"

        def gmsg(mid: str, content: str, actor: str, mentioned: bool = True) -> QQIncomingMessage:
            return QQIncomingMessage(
                channel_type="group",
                msg_id=mid,
                content=content,
                group_openid=gid,
                member_openid=actor,
                mentioned=mentioned,
            )

        # 1. Plain chatter: history only, never a reply trigger
        await bridge.handle_incoming(gmsg("h1", "今天天气不错啊", "m_other", mentioned=False))
        await bridge.drain_all()
        assert not any(mid == "h1" for mid, _, _ in sender.sent)
        assert captured == []

        # 2. Mention trigger carries group context including prior chatter
        await bridge.handle_incoming(gmsg("t1", "<@!bot> 你俩聊会", "m_owner"))
        await bridge.drain_all()
        assert len(captured) == 1
        gc = captured[0]
        assert gc is not None and gc.mode == "group" and gc.mentioned_bot is True
        assert any(m.content == "今天天气不错啊" for m in gc.recent_messages)
        assert any(mid == "t1" for mid, _, _ in sender.sent)

        # 3. Our own reply joins history with is_bot=True
        await bridge.handle_incoming(gmsg("t2", "<@!bot> 再说一句", "m_owner"))
        await bridge.drain_all()
        assert any(m.is_bot and m.content for m in captured[1].recent_messages)

        # 4. The fourth and fifth explicit human corrections must still reach the engine.
        bridge.sessions.clock = lambda: 0.0
        for i in range(8):
            await bridge.handle_incoming(gmsg(f"c{i}", f"<@!bot> 连发{i}", "m_guest"))
            await bridge.drain_all()
        assert len(captured) == 2 + 6
        notices = [mid for mid, _, text in sender.sent if "合成一条" in text]
        assert notices == ["c6"]
        assert all(row["detail"] == "human_burst_limit" for row in bridge.social.snapshot()[-2:])

        # 5. A new speaker cannot bypass the original sender's cooldown.
        await bridge.handle_incoming(gmsg("h2", "插句话", "m_other", mentioned=False))
        await bridge.handle_incoming(gmsg("c8", "<@!bot> 再来", "m_guest"))
        assert not any(mid == "c8" for mid, _, _ in sender.sent)
        bridge.sessions.clock = lambda: 16.0
        await bridge.handle_incoming(gmsg("c9", "<@!bot> 再来", "m_guest"))
        await bridge.drain_all()
        assert any(mid == "c9" for mid, _, _ in sender.sent)
        await bridge.shutdown()
        await orch.shutdown()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_group_member_names_and_interaction_context_without_at() -> None:
    """Persisted nicknames and chat targets inform the reply without notifying third parties."""
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        char_id = assets.list_characters()[0].id
        llm = ScriptedLLMClient()
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        captured: list[Any] = []
        orig_stream = orch.run_turn_stream

        def spy(**kw: Any) -> Any:
            captured.append(kw.get("group_context"))
            return orig_stream(**kw)

        orch.run_turn_stream = spy  # type: ignore[method-assign]
        sender = NoopReplySender()
        aliases = QQAliasStore(aliases_file=None)
        cfg = QQBotConfig(default_character_id=char_id, bindings_file="", aliases_file="")
        bridge = QQBotBridge(
            config=cfg,
            assets=assets,
            store=store,
            orchestrator=orch,
            sender=sender,
            bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
            aliases=aliases,
        )
        gid = "g_interaction"

        def gmsg(
            mid: str,
            content: str,
            actor: str,
            *,
            sender_name: str = "",
            mentioned: bool = True,
        ) -> QQIncomingMessage:
            return QQIncomingMessage(
                channel_type="group",
                msg_id=mid,
                content=content,
                group_openid=gid,
                member_openid=actor,
                sender_name=sender_name,
                mentioned=mentioned,
            )

        # Plain chatter records Bob's nickname and public message into the group view.
        await bridge.handle_incoming(
            gmsg("p1", "我周末去大阪", "m_bob", sender_name="鲍勃", mentioned=False)
        )
        await bridge.drain_all()
        assert aliases.get_member_name("m_bob") == "鲍勃"

        # The addressee and excerpt are independent of the sender notification switch.
        await bridge.handle_incoming(
            gmsg("i1", "<@!bot> 你和鲍勃聊两句", "m_owner", sender_name="制作人")
        )
        await bridge.drain_all()
        gc = captured[-1]
        assert gc.reply_to_speaker == "鲍勃"
        assert gc.interaction_target == "鲍勃"
        prompt = llm.recorded_messages[-1][-1]["content"]
        assert "指定对话对象：鲍勃" in prompt
        assert "先说你愿不愿意" not in prompt
        assert "优先回应这个人" not in prompt
        assert "鲍勃" in gc.mentioned_names
        assert gc.reply_to_excerpt == "我周末去大阪"
        interactions = [text for mid, _, text in sender.sent if mid == "i1"]
        assert interactions and all("m_bob" not in text and "qqbot-at" not in text for text in interactions)

        # Bob's next message without a fresh nickname still uses the persisted name.
        await bridge.handle_incoming(gmsg("b1", "<@!bot> 我回来啦", "m_bob", sender_name=""))
        await bridge.drain_all()
        assert captured[-1].speaker_name == "鲍勃"
        bob_replies = [text for mid, _, text in sender.sent if mid == "b1"]
        assert bob_replies and not bob_replies[0].startswith("<@!")
        await bridge.shutdown()
        await orch.shutdown()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_botpy_registers_parser_for_non_at_group_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """botpy lacks a GROUP_MESSAGE_CREATE parser; without registration every plain
    group message logs '_parser unknown event'. Guard the adapter-side registration."""
    pytest.importorskip("botpy")
    import botpy.connection as botpy_connection
    from backend.adapters.qq_bot.botpy_client import create_botpy_client

    monkeypatch.chdir(tmp_path)  # keep botpy file log handlers out of the repo
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        char_id = assets.list_characters()[0].id
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
        bridge = QQBotBridge(
            config=QQBotConfig(default_character_id=char_id, bindings_file=""),
            assets=assets,
            store=store,
            orchestrator=orch,
            sender=NoopReplySender(),
            bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
        )
        client = create_botpy_client(QQBotConfig(default_character_id=char_id), bridge)
        assert hasattr(botpy_connection.ConnectionState, "parse_group_message_create")
        assert hasattr(client, "on_group_message_create")
        await orch.shutdown()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_mention_annotation_avoids_search_sensitive_chars() -> None:
    """Mentions stay in GroupContext.mentioned_names so user_input stays pure for web search,
    and bot self-filtering works even when QQ platform name (JP) differs from card.name (CN)."""
    from backend.adapters.qq_bot.session_router import QQMention
    from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
    from backend.engine.layer2_context_rag.web_retriever import lookup_public
    from backend.engine.shared.models import SearchHit

    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        char_id = assets.list_characters()[0].id
        card = assets.get_character_card(char_id)
        seen_queries: list[str] = []

        class _FakeSearch:
            async def search(self, query: str, *, limit: int) -> list[SearchHit]:
                seen_queries.append(query)
                return [
                    SearchHit(
                        title="南京 · wttr.in",
                        url="https://wttr.in/Nanjing",
                        snippet="3~9°C",
                    )
                ]

        orch = TurnOrchestrator(
            assets=assets,
            store=store,
            llm_client=ScriptedLLMClient(),
            web_search=_FakeSearch(),
        )
        captured: list[dict[str, Any]] = []
        orig_stream = orch.run_turn_stream

        def spy(**kw: Any) -> Any:
            captured.append(kw)
            return orig_stream(**kw)

        orch.run_turn_stream = spy  # type: ignore[method-assign]
        bridge = QQBotBridge(
            config=QQBotConfig(default_character_id=char_id, bindings_file="", aliases_file=""),
            assets=assets,
            store=store,
            orchestrator=orch,
            sender=NoopReplySender(),
            bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
            aliases=QQAliasStore(aliases_file=None),
        )
        # Simulate QQ platform name ("藤田ことね") differing from card.name ("藤田琴音")
        bridge.set_bot_identity(bot_id="botid", bot_name="藤田ことね")
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="group",
                msg_id="sens1",
                content="<@!botid> 宝宝南京今天天气怎么样",
                group_openid="g_sens",
                member_openid="m_sens",
                mentions=[
                    QQMention(openid="botid", name="藤田ことね", is_bot=True),
                    QQMention(openid="riya", name="葛城リーリヤ", is_bot=True),
                ],
            )
        )
        await bridge.drain_all()
        assert len(captured) == 1
        engine_input = captured[0]["user_input"]
        gctx = captured[0]["group_context"]
        # user_input MUST be clean and free of mention roster metadata
        assert engine_input == "宝宝南京今天天气怎么样"
        assert "@" not in engine_input
        assert "藤田ことね" not in engine_input
        assert "葛城リーリヤ" not in engine_input
        assert gctx.mentioned_names == ["葛城リーリヤ"]

        # ContextOrchestrator renders mentioned_names inside <user_message> header,
        # without changing Message 0 (Prefix Cache invariant).
        cfg = assets.get_config()
        ctx = ContextOrchestrator(
            budget_config=cfg.pipeline.context_budget,
            dialogue_template=assets.get_prompt_template("dialogue_generator"),
            eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
        )
        st = assets.get_initial_state(char_id, "s_ctx")
        td = TimeDeltaInfo(local_time_of_day="afternoon")
        p_base = ctx.assemble(
            card=card, state=st, history=[], user_input=engine_input,
            time_delta=td, time_delta_text="下午", execution_path="fast_path",
            lorebook_hits=[], episodic_hits=[], deflect_in_character=False, next_turn_anchor="",
        )
        p_grp = ctx.assemble(
            card=card, state=st, history=[], user_input=engine_input,
            time_delta=td, time_delta_text="下午", execution_path="fast_path",
            lorebook_hits=[], episodic_hits=[], deflect_in_character=False, next_turn_anchor="",
            group_context=gctx,
        )
        assert p_grp.messages[0] == p_base.messages[0]
        assert p_grp.system_prompt_hash == p_base.system_prompt_hash
        assert "（本条提及：葛城リーリヤ）" in p_grp.messages[-1]["content"]

        # Web search ran cleanly and never saw mentioned nicknames
        assert seen_queries and all("葛城" not in q and "藤田" not in q for q in seen_queries)
        status, _ = await lookup_public(engine_input, cfg, None, date.today())
        assert status == "disabled"  # provider None here; 'skipped' would mean gate hit

        # Telemetry surfaces search_status and search_sources
        snap = bridge.telemetry.get_snapshot()
        rec = next(r for r in snap["records"] if r["msg_id"] == "sens1")
        assert rec["search_status"] == "ok"
        assert len(rec["search_sources"]) == 1
        assert rec["search_sources"][0]["title"] == "南京 · wttr.in"

        await bridge.shutdown()
        await orch.shutdown()
    finally:
        await store.close()


def test_qq_live_entrypoint_wires_public_web_search() -> None:
    """Regression: QQ live entrypoint must wire PublicSearch like the API app does."""
    from backend.qq_bot import build_live_orchestrator

    assets = FileSystemAssetProvider(REPO_ROOT)

    async def _run() -> None:
        store = SQLiteSessionStore(":memory:")
        await store.initialize()
        try:
            orch = build_live_orchestrator(assets, store, ScriptedLLMClient(), None, None, None)
            assert orch._web_search is not None
            await orch.shutdown()
        finally:
            await store.close()

    asyncio.run(_run())


def test_group_content_mentions_bot_detection() -> None:
    from backend.adapters.qq_bot.botpy_client import group_content_mentions_bot
    from backend.adapters.qq_bot.session_router import QQMention

    f = group_content_mentions_bot
    assert f("<@!999> 今晚吃什么宝宝", "999", "藤田ことね") is True
    assert f("你好 <@!999> 在吗", "999", "藤田ことね") is True
    assert f("@藤田ことね 今晚吃什么宝宝", "999", "藤田ことね") is True
    # Unknown/other @ target with known bot identity must NOT trigger
    assert f("<@!12345> 他是contributor", "999", "藤田ことね") is False
    assert f("@祭り灬梦魇 你应该fork", "999", "藤田ことね") is False
    # Structured mentions win: @other -> False, @bot (by id or name) -> True
    assert (
        f(
            "@祭り灬梦魇 你应该fork",
            "999",
            "藤田ことね",
            mentions=[QQMention(openid="u_other", name="祭り灬梦魇", is_bot=False)],
        )
        is False
    )
    assert (
        f(
            "帮我问一下",
            "999",
            "藤田ことね",
            mentions=[
                QQMention(openid="u_other", name="祭り灬梦魇", is_bot=False),
                QQMention(openid="999", name="藤田ことね", is_bot=True),
            ],
        )
        is True
    )
    assert (
        f(
            "在吗",
            "999",
            "藤田ことね",
            mentions=[QQMention(openid="bot_openid_x", name="藤田ことね", is_bot=True)],
        )
        is True
    )
    # Only fall back to leading @ when BOTH bot_id and bot_name are unknown
    assert f("<@!12345> 早安", "", "") is True
    # Plain group chatter and mid-text @ of others must stay ignored
    assert f("今晚吃什么宝宝", "999", "藤田ことね") is False
    assert f("大家看 <@!12345> 的说法", "999", "藤田ことね") is False
    assert f("", "999", "藤田ことね") is False


@pytest.mark.asyncio
async def test_full_reception_group_event_forwards_mentions_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """@-messages delivered as GROUP_MESSAGE_CREATE must reach the bridge exactly once;
    plain chatter is ignored and duplicate at/full events are deduped."""
    pytest.importorskip("botpy")
    from types import SimpleNamespace

    from backend.adapters.qq_bot.botpy_client import create_botpy_client

    monkeypatch.chdir(tmp_path)
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        char_id = assets.list_characters()[0].id
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
        sender = NoopReplySender()
        bridge = QQBotBridge(
            config=QQBotConfig(default_character_id=char_id, bindings_file=""),
            assets=assets,
            store=store,
            orchestrator=orch,
            sender=sender,
            bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
        )
        client = create_botpy_client(QQBotConfig(default_character_id=char_id), bridge)
        monkeypatch.setattr(
            type(client),
            "robot",
            property(lambda self: SimpleNamespace(id=999, name="藤田ことね")),
            raising=False,
        )

        def gmsg(mid: str, content: str) -> Any:
            return SimpleNamespace(
                id=mid,
                content=content,
                group_openid="g_real",
                author=SimpleNamespace(member_openid="m_real"),
            )

        await client.on_group_message_create(gmsg("gm1", "<@!999> 今晚吃什么宝宝"))
        await client.on_group_message_create(gmsg("gm2", "今天天气不错啊"))
        # Same message id via the at-event must not produce a second turn
        await client.on_group_at_message_create(gmsg("gm1", "<@!999> 今晚吃什么宝宝"))
        # Let the fire-and-forget handle_incoming tasks enqueue before draining
        await asyncio.sleep(0.05)
        await bridge.drain_all()
        recs = bridge.telemetry.get_snapshot()["records"]
        reply_recs = [r for r in recs if r["kind"] == "reply"]
        assert len(reply_recs) == 1
        assert reply_recs[0]["msg_id"] == "gm1"
        assert reply_recs[0]["session_id"] == "qq_grp_g_real_m_real"
        assert not any(r["msg_id"] == "gm2" for r in recs)
        await bridge.shutdown()
        await orch.shutdown()
    finally:
        await store.close()


def test_strip_reply_mentions_removes_at_tags_and_leading_mentions() -> None:
    from backend.adapters.qq_bot.formatter import strip_reply_mentions

    assert sanitize_for_qq("<@!12345> 嘿嘿，今天辛苦啦！") == "嘿嘿，今天辛苦啦！"
    assert sanitize_for_qq("@张三 晚饭吃什么呢？") == "晚饭吃什么呢？"
    assert sanitize_for_qq("  @张三   @李四  你好呀\n@王五   我来了") == "你好呀\n我来了"
    assert strip_reply_mentions("联系邮箱 test@example.com 哦 <@999>") == "联系邮箱 test@example.com 哦"
    assert sanitize_for_qq('你好 <qqbot-at-user id="x" /> <qqbot-at-everyone /> @everyone') == "你好"
    assert strip_reply_mentions("大家@everyone早，邮箱 a@everyone.com") == "大家早，邮箱 a@everyone.com"
    assert sanitize_for_qq("[expr:happy] <@!abc> 哼，才没有呢") == "哼，才没有呢"


@pytest.mark.asyncio
async def test_mentions_extraction_bot_learning_and_annotation() -> None:
    from types import SimpleNamespace

    from backend.adapters.qq_bot.botpy_client import extract_botpy_mentions
    from backend.adapters.qq_bot.session_router import QQMention

    fake_msg = SimpleNamespace(
        mentions=[
            SimpleNamespace(id="bot_other_1", username="小助手", bot=True),
            {"openid": "u_alice", "name": "爱丽丝", "is_bot": False},
        ]
    )
    extracted = extract_botpy_mentions(fake_msg)
    assert len(extracted) == 2
    assert extracted[0].openid == "bot_other_1" and extracted[0].is_bot is True
    assert extracted[1].openid == "u_alice" and extracted[1].name == "爱丽丝"

    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        char_id = assets.list_characters()[0].id
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
        captured: list[dict[str, Any]] = []
        orig_stream = orch.run_turn_stream

        def spy(**kw: Any) -> Any:
            captured.append(kw)
            return orig_stream(**kw)

        orch.run_turn_stream = spy  # type: ignore[method-assign]
        bridge = QQBotBridge(
            config=QQBotConfig(default_character_id=char_id, bindings_file="", aliases_file=""),
            assets=assets,
            store=store,
            orchestrator=orch,
            sender=NoopReplySender(),
            bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
            aliases=QQAliasStore(aliases_file=None),
        )
        # First message teaches the bridge that bot_other_1 is a bot
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="group",
                msg_id="m_learn",
                content="大家好呀",
                group_openid="g_m",
                member_openid="u_bob",
                mentioned=False,
                mentions=[
                    QQMention(openid="bot_other_1", name="小助手", is_bot=True),
                    QQMention(openid="u_alice", name="爱丽丝", is_bot=False),
                ],
            )
        )
        # Subsequent message sent by bot_other_1 must be flagged is_bot=True in history
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="group",
                msg_id="m_bot",
                content="我是机器人",
                group_openid="g_m",
                member_openid="bot_other_1",
                mentioned=False,
            )
        )
        # Mention trigger referencing 小助手 and 爱丽丝
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="group",
                msg_id="m_trig",
                content="<@!self> 帮我看看他们说的",
                group_openid="g_m",
                member_openid="u_carol",
                mentioned=True,
                mentions=[
                    QQMention(openid="bot_other_1", name="小助手", is_bot=True),
                    QQMention(openid="u_alice", name="爱丽丝", is_bot=False),
                ],
            )
        )
        await bridge.drain_all()

        assert len(captured) == 1
        assert captured[0]["user_input"] == "帮我看看他们说的"
        gctx = captured[0]["group_context"]
        assert gctx.mentioned_names == ["小助手", "爱丽丝"]
        assert gctx.reply_to_speaker == "小助手"
        assert gctx.mentioned_bot is True
        assert gctx.force_reply is False
        bot_item = next(m for m in gctx.recent_messages if m.speaker_id == "bot_other_1")
        assert bot_item.is_bot is True
        # History must keep clean text without the annotation suffix
        hist = list(bridge._group_history["g_m"])
        trig_hist = next(m for m in hist if m.speaker_id == "u_carol")
        assert trig_hist.content == "帮我看看他们说的"
        assert "本条@了" not in trig_hist.content
        assert "本条提及" not in trig_hist.content

        await bridge.shutdown()
        await orch.shutdown()
    finally:
        await store.close()


def test_short_quota_window_does_not_shorten_minimum_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.engine.shared.config import UnderstandingConfig

    admission = Participation()
    opt = UnderstandingConfig(quota_limit=1, quota_window=30, cooldown_seconds=45)
    now = 100.0
    monkeypatch.setattr("backend.adapters.qq_bot.participation.time.monotonic", lambda: now)
    admission.delivered("group")
    assert admission.blocked("group", opt) and admission.last_decision == "quota"
    now += 30
    assert admission.blocked("group", opt) and admission.last_decision == "cooldown"
    assert not admission.blocked("other", opt)
    now += 15
    assert not admission.blocked("group", opt)


def test_zero_casual_rate_does_not_mute_calls_or_character_topics() -> None:
    cfg = FileSystemAssetProvider(REPO_ROOT).get_config()
    cfg.pipeline.understanding.probabilities.update(
        ambient=0.0, open=0.0, meme=0.0, direct=1.0, familiar=0.4
    )
    admission = Participation()

    def chosen(text: str, *, familiar: bool = False, priority: bool = False) -> bool:
        return admission.choose(
            "group", text, [], cfg, "小明", quoted_self=False, directed_elsewhere=False,
            familiar=familiar, roll=0.2, priority=priority,
        )

    assert not chosen("随便聊聊")
    assert chosen("小明在吗")
    assert chosen("老朋友", familiar=True)
    assert chosen("有人来吗", priority=True)
    admission.delivered("group")
    assert not chosen("小明在吗")
    assert not chosen("有人来吗", priority=True)


@pytest.mark.asyncio
async def test_group_mute_and_random_reply_probability() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    # With scene sampling enabled, only the understanding probability table applies.
    assets.get_config().pipeline.understanding.probabilities["ambient"] = 0.1
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        char_id = assets.list_characters()[0].id
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
        captured: list[dict[str, Any]] = []
        orig_stream = orch.run_turn_stream

        def spy(**kw: Any) -> Any:
            captured.append(kw)
            return orig_stream(**kw)

        orch.run_turn_stream = spy  # type: ignore[method-assign]
        sender = NoopReplySender()
        rolls = iter([0.85, 0.05])  # miss first, hit second
        bridge = QQBotBridge(
            config=QQBotConfig(
                default_character_id=char_id,
                bindings_file="",
                aliases_file="",
                runtime_settings_file="",
                reply_enabled=False,
                random_reply_enabled=True,
                random_reply_probability=0.1,
            ),
            assets=assets,
            store=store,
            orchestrator=orch,
            sender=sender,
            bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
            aliases=QQAliasStore(aliases_file=None),
            rng=lambda: next(rolls),
        )
        # Group muted: even @mention produces no reply, yet enters group history
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="group",
                msg_id="m_muted",
                content="<@!bot> 听到吗",
                group_openid="g_mute",
                member_openid="u_1",
                mentioned=True,
            )
        )
        # C2C DM must still reply while group is muted
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="c2c",
                msg_id="c_ok",
                content="私聊你好",
                user_openid="u_dm",
            )
        )
        await bridge.drain_all()
        assert len(bridge._group_history["g_mute"]) == 1
        assert len(captured) == 1 and captured[0]["group_context"] is None

        # Unmute group: plain chatter rolls 0.85 (miss), then 0.05 (hit)
        bridge.update_runtime_settings({"reply_enabled": True})
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="group",
                msg_id="m_miss",
                content="随便聊聊",
                group_openid="g_mute",
                member_openid="u_2",
                mentioned=False,
            )
        )
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="group",
                msg_id="m_hit",
                content="/reset 不要触发命令哦",
                group_openid="g_mute",
                member_openid="u_3",
                mentioned=False,
            )
        )
        await bridge.drain_all()
        assert len(captured) == 2
        gctx = captured[1]["group_context"]
        assert gctx.mentioned_bot is False
        assert not gctx.force_reply and gctx.sampled
        assert any(m.content == "随便聊聊" for m in gctx.recent_messages)

        await bridge.shutdown()
        await orch.shutdown()
    finally:
        await store.close()


def test_runtime_settings_persistence_and_console_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.adapters.qq_bot.config import load_qq_bot_config, save_runtime_settings_file

    settings_file = tmp_path / "qq_runtime_settings.json"
    monkeypatch.setenv("QQ_RUNTIME_SETTINGS_FILE", str(settings_file))
    monkeypatch.setenv("QQ_REPLY_ENABLED", "true")
    monkeypatch.setenv("QQ_RANDOM_REPLY_ENABLED", "false")
    monkeypatch.setenv("QQ_RANDOM_REPLY_PROBABILITY", "0.1")

    save_runtime_settings_file(
        settings_file,
        {
            "send_bubbles_separately": False,
            "reply_enabled": False,
            "random_reply_enabled": True,
            "random_reply_probability": 0.35,
        },
    )
    loaded = load_qq_bot_config()
    assert loaded.send_bubbles_separately is False
    assert loaded.reply_enabled is False
    assert loaded.random_reply_enabled is True
    assert loaded.random_reply_probability == pytest.approx(0.35)

    async def _run() -> None:
        assets = FileSystemAssetProvider(REPO_ROOT)
        store = SQLiteSessionStore(":memory:")
        await store.initialize()
        try:
            char_id = assets.list_characters()[0].id
            orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
            bridge = QQBotBridge(
                config=loaded,
                assets=assets,
                store=store,
                orchestrator=orch,
                sender=NoopReplySender(),
                bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
                aliases=QQAliasStore(aliases_file=None),
            )
            app = create_qq_console_app(bridge=bridge, telemetry=bridge.telemetry, mode_label="mock")
            with TestClient(
                app,
                base_url="http://127.0.0.1:8088",
                client=("127.0.0.1", 50000),
                headers={"X-QQ-Console": "console"},
            ) as client:
                get_r = client.get("/api/qq/settings")
                assert get_r.status_code == 200
                assert get_r.json()["random_reply_probability"] == pytest.approx(0.35)

                bad_r = client.patch("/api/qq/settings", json={"random_reply_probability": 1.5})
                assert bad_r.status_code == 422

                ok_r = client.patch(
                    "/api/qq/settings",
                    json={"reply_enabled": True, "random_reply_probability": 0.25},
                )
                assert ok_r.status_code == 200
                body = ok_r.json()
                assert body["reply_enabled"] is True
                assert body["random_reply_probability"] == pytest.approx(0.25)

            reloaded = load_qq_bot_config()
            assert reloaded.reply_enabled is True
            assert reloaded.random_reply_probability == pytest.approx(0.25)

            await bridge.shutdown()
            await orch.shutdown()
        finally:
            await store.close()

    asyncio.run(_run())


@pytest.mark.asyncio
async def test_outbound_bubbles_strip_mentions() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        char_id = assets.list_characters()[0].id
        llm = ScriptedLLMClient(
            responses=[
                ["[expr:happy]<@!12345> 嘿嘿！\n@路人 才没有呢！"],
            ]
        )
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        sender = NoopReplySender()
        bridge = QQBotBridge(
            config=QQBotConfig(
                default_character_id=char_id,
                bindings_file="",
                aliases_file="",
                runtime_settings_file="",
                send_bubbles_separately=True,
            ),
            assets=assets,
            store=store,
            orchestrator=orch,
            sender=sender,
            bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
            aliases=QQAliasStore(aliases_file=None),
        )
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="group",
                msg_id="m_strip",
                content="<@!bot> 你好",
                group_openid="g_strip",
                member_openid="u_strip",
            )
        )
        await bridge.drain_all()
        assert sender.sent
        for _, _, text in sender.sent:
            assert "<@!" not in text
            assert not text.startswith("@")
        await bridge.shutdown()
        await orch.shutdown()
    finally:
        await store.close()


def test_extract_botpy_mentions_recovers_raw_payload_fields() -> None:
    from backend.adapters.qq_bot.botpy_client import extract_botpy_mentions

    class _LossyGroupUser:
        __slots__ = ("member_openid",)

        def __init__(self, member_openid: str | None) -> None:
            self.member_openid = member_openid

    class _SlottedGroupMessage:
        __slots__ = ("mentions",)

        def __init__(self) -> None:
            self.mentions = [_LossyGroupUser(None)]

    raw_d = {
        "id": "msg_raw_1",
        "mentions": [
            {"id": "u_lilja", "username": "葛城リーリヤ", "bot": True},
            {"member_openid": "u_owner", "nick": "人間の惡", "bot": False},
        ],
    }
    recovered = extract_botpy_mentions(_SlottedGroupMessage(), raw_payload=raw_d)
    assert len(recovered) == 2
    assert recovered[0].openid == "u_lilja"
    assert recovered[0].name == "葛城リーリヤ"
    assert recovered[0].is_bot is True
    assert recovered[1].openid == "u_owner"
    assert recovered[1].name == "人間の惡"
    assert recovered[1].is_bot is False


@pytest.mark.asyncio
async def test_botpy_reply_sender_switch_uses_official_group_markdown() -> None:
    from unittest.mock import AsyncMock

    from backend.adapters.qq_bot.botpy_client import BotpyReplySender

    sdk = pytest.importorskip("botpy.api")
    http = AsyncMock()
    http.request.return_value = {"id": "ok"}
    config = QQBotConfig(avoid_group_at_reply=True)
    sender = BotpyReplySender(sdk.BotAPI(http), config=config)
    msg = QQIncomingMessage(
        channel_type="group",
        msg_id="m_grp_1",
        content="<@!bot> 你好",
        group_openid="g_1",
        member_openid="u_1",
    )

    text = '<@!other> 你好 <qqbot-at-user id="other" /> <qqbot-at-everyone />'
    assert await sender.send_reply(msg, text, 1) == "ok"
    config.avoid_group_at_reply = False
    assert await sender.send_reply(msg, text, 2) == "ok"
    off, on = [call.kwargs["json"] for call in http.request.await_args_list]
    assert off["msg_type"] == 0 and off["content"] == "你好" and not off["markdown"]
    assert on["msg_type"] == 2 and not on["content"]
    assert on["markdown"] == {"content": '<qqbot-at-user id="u_1" /> 你好'}
    assert on["msg_id"] == off["msg_id"] == msg.msg_id
    assert (off["msg_seq"], on["msg_seq"]) == (1, 2)

    http.request.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        await sender.send_reply(msg, "别重发", 3)
    assert http.request.await_count == 3


def test_avoid_group_at_reply_persistence_and_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.adapters.qq_bot.config import load_qq_bot_config, save_runtime_settings_file

    settings_file = tmp_path / "rt.json"
    monkeypatch.setenv("QQ_RUNTIME_SETTINGS_FILE", str(settings_file))
    save_runtime_settings_file(settings_file, {"avoid_group_at_reply": False})
    loaded = load_qq_bot_config()
    assert loaded.avoid_group_at_reply is False

    async def _run() -> None:
        assets = FileSystemAssetProvider(REPO_ROOT)
        store = SQLiteSessionStore(":memory:")
        await store.initialize()
        try:
            char_id = assets.list_characters()[0].id
            orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
            bridge = QQBotBridge(
                config=loaded,
                assets=assets,
                store=store,
                orchestrator=orch,
                sender=NoopReplySender(),
                bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
                aliases=QQAliasStore(aliases_file=None),
            )
            app = create_qq_console_app(bridge=bridge, telemetry=bridge.telemetry, mode_label="mock")
            with TestClient(
                app,
                base_url="http://127.0.0.1:8088",
                client=("127.0.0.1", 50000),
                headers={"X-QQ-Console": "console"},
            ) as client:
                r = client.patch("/api/qq/settings", json={"avoid_group_at_reply": True})
                assert r.status_code == 200
                assert r.json()["avoid_group_at_reply"] is True
            assert load_qq_bot_config().avoid_group_at_reply is True
            await bridge.shutdown()
            await orch.shutdown()
        finally:
            await store.close()

    asyncio.run(_run())


def test_spawn_incoming_tracks_and_cleans_tasks() -> None:
    async def _run() -> None:
        assets = FileSystemAssetProvider(REPO_ROOT)
        store = SQLiteSessionStore(":memory:")
        await store.initialize()
        try:
            orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
            cfg = QQBotConfig(bindings_file="", aliases_file="")
            bridge = QQBotBridge(
                config=cfg, assets=assets, store=store, orchestrator=orch, sender=NoopReplySender(cfg)
            )

            async def _boom(_incoming: Any) -> None:
                await asyncio.sleep(0)
                raise RuntimeError("boom")

            bridge.handle_incoming = _boom  # type: ignore[assignment,method-assign]
            task = bridge.spawn_incoming(
                QQIncomingMessage(channel_type="c2c", msg_id="m_err", content="hi", user_openid="u1")
            )
            assert task in bridge._incoming_tasks
            await asyncio.sleep(0.05)
            assert task not in bridge._incoming_tasks
            await bridge.shutdown()
            await orch.shutdown()
        finally:
            await store.close()

    asyncio.run(_run())
