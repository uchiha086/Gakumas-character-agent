"""Isolated tests for the 20-feature console debug & ops toolkit.

All tests use `:memory:` SQLite stores (or tmp_path file DB for online backup) and
never touch real `data/agent.db`, `data/qq_aliases.json` or real QQ senders.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.console import create_qq_console_app
from backend.adapters.qq_bot.session_router import (
    QQAliasStore,
    QQBindingStore,
    QQIncomingMessage,
)
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import GroupContext, TurnDebugOverrides
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient
from fastapi.testclient import TestClient


async def _make_env(
    tmp_path: Path | None = None, *, file_db: bool = False
) -> tuple[QQBotBridge, SQLiteSessionStore, ScriptedLLMClient, Path]:
    assets = FileSystemAssetProvider(REPO_ROOT)
    char_id = assets.list_characters()[0].id
    db_file = tmp_path / "agent.db" if (tmp_path is not None and file_db) else ":memory:"
    store = SQLiteSessionStore(str(db_file))
    await store.initialize()
    llm = ScriptedLLMClient()
    embed = FakeEmbeddingProvider()
    orch = TurnOrchestrator(
        assets=assets,
        store=store,
        llm_client=llm,
        embedding_provider=embed,
    )
    cfg = QQBotConfig(
        default_character_id=char_id,
        group_session_scope="per_user",
        owner_openids=["owner_openid_1"],
        owner_lock_enabled=True,
        bindings_file="",
        aliases_file="",
    )
    bridge = QQBotBridge(
        config=cfg,
        assets=assets,
        store=store,
        memory_store=store,
        embedding_provider=embed,
        orchestrator=orch,
        sender=NoopReplySender(),
        bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
        aliases=QQAliasStore(aliases_file=None),
    )
    return bridge, store, llm, Path(tmp_path) if tmp_path is not None else REPO_ROOT


async def _seed_turn(bridge: QQBotBridge, session_id: str, text: str = "你好呀") -> None:
    await bridge._ensure_session_exists(session_id, bridge.config.default_character_id)
    policy = bridge.ops._default_policy_for_session(session_id)
    async for _ in bridge.orchestrator.run_turn_stream(
        session_id=session_id, user_input=text, speaker_policy=policy
    ):
        pass
    await bridge.orchestrator.async_queue.drain_session(session_id)


@pytest.mark.asyncio
async def test_dry_run_overrides_no_llm_and_no_db_writes(tmp_path: Path) -> None:
    bridge, store, llm, _ = await _make_env(tmp_path)
    try:
        sid = "qq_c2c_guest_dry"
        await _seed_turn(bridge, sid, "你还记得游乐园约会吗")
        st_before = await store.get_state(sid)
        traces_before = await store.get_traces(sid, limit=10)
        msgs_before = await store.get_messages(sid)
        llm_calls_before = len(llm.recorded_messages)

        res = await bridge.ops.rag_dry_run(
            session_id=sid, query="你还记得游乐园约会吗"
        )
        assert res["ok"] is True
        assert res["dry_run"] is True
        assert res["llm_tokens_used"] == 0
        assert isinstance(res["retrieval_status"], dict)
        assert "canon" in res["retrieval_status"]

        st_after = await store.get_state(sid)
        assert st_after.turn_count == st_before.turn_count
        assert len(await store.get_traces(sid, limit=10)) == len(traces_before)
        assert len(await store.get_messages(sid)) == len(msgs_before)
        assert len(llm.recorded_messages) == llm_calls_before

        # Force/exclude canon overrides shape retrieval without persisting
        fk_sid = "qq_c2c_owner_fk"
        await store.create_session(
            bridge.assets.get_initial_state("fujita_kotone", fk_sid)
        )
        pack = bridge.assets.get_canon_episodes("fujita_kotone")
        ep_id = pack.episodes[0].id
        forced = await bridge.ops.rag_dry_run(
            session_id=fk_sid,
            query="随便聊聊",
            extra_overrides={"force_canon_ids": [ep_id]},
        )
        assert forced["ok"] is True
        assert ep_id in forced["injected_canon_ids"]

        # Normal run with overrides + temperature via run_turn_stream
        async for _ in bridge.orchestrator.run_turn_stream(
            session_id=fk_sid,
            user_input="我们聊点别的",
            overrides=TurnDebugOverrides(
                force_canon_ids=[ep_id], temperature_override=0.11, read_episodic=False
            ),
        ):
            pass
        assert llm.recorded_sampling[-1]["temperature"] == 0.11
        traces_now = await store.get_traces(fk_sid, limit=1)
        assert traces_now[0].dry_run is False
        assert ep_id in traces_now[0].injected_canon_ids
    finally:
        await bridge.ops.close_sandbox()
        await bridge.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_switches_only_tighten_and_apply_per_session(tmp_path: Path) -> None:
    bridge, store, _, _ = await _make_env(tmp_path)
    try:
        ops = bridge.ops
        guest_sid = "qq_c2c_guest_sw1"
        guest_policy = bridge.build_speaker_policy("guest_sw1")
        assert guest_policy is not None
        ops.set_session_switches(
            guest_sid,
            {"read_canon": False, "write_long_term_memory": False, "write_flags": False},
        )
        out = ops.effective_speaker_policy(guest_sid, guest_policy)
        assert out is not None
        assert out.allow_long_term_memory is False and out.allow_flag_updates is False
        # Turning switch back on must NOT loosen a policy flag that was False originally.
        ops.set_session_switches(guest_sid, {"write_long_term_memory": True})
        tightened_orig = guest_policy.model_copy(update={"allow_long_term_memory": False})
        assert ops.effective_speaker_policy(guest_sid, tightened_orig).allow_long_term_memory is False  # type: ignore[union-attr]

        ov = ops.turn_overrides_for_session(guest_sid)
        assert ov is not None and ov.read_canon is False and ov.read_episodic is True
        # Other sessions unaffected
        assert ops.turn_overrides_for_session("qq_c2c_other") is None

        ops.set_injection_overrides(guest_sid, {"force_canon_ids": "a, b, c", "temperature_override": 5.0})
        ov2 = ops.turn_overrides_for_session(guest_sid)
        assert ov2 is not None and ov2.force_canon_ids == ["a", "b", "c"]
        assert ov2.temperature_override == 2.0
        ops.set_injection_overrides(guest_sid, {"temperature_override": None})
        assert "temperature_override" not in ops.get_session_switches(guest_sid)["injection_overrides"]
    finally:
        await bridge.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_selective_reset_and_presets_and_anchor(tmp_path: Path) -> None:
    bridge, store, _, _ = await _make_env(tmp_path)
    try:
        sid = "qq_c2c_guest_reset"
        await _seed_turn(bridge, sid)
        await bridge.upsert_member_profile_slot(sid, key="fav", value="拉面", pinned=True)
        await bridge.add_member_episodic_memory(sid, content="一起吃过拉面")
        await bridge.patch_member_state(
            sid, {"custom_flags": {"f_test": True}}, force=True
        )
        # Selective clear only episodic + flags
        res = await bridge.ops.selective_reset(sid, ["episodic", "flags"])
        assert set(res["scopes"]) == {"episodic", "flags"}
        st = await store.get_state(sid)
        assert st.custom_flags == {} and st.turn_count == 1
        assert len(await store.list_profile_slots(st.character_id, sid)) == 1
        assert (await store.list_episodic_memories(st.character_id, sid)) == []

        # Clear history resets turn_count & messages
        await bridge.ops.selective_reset(sid, ["history"])
        st2 = await store.get_state(sid)
        assert st2.turn_count == 0 and await store.get_messages(sid) == []

        # Guest preset intimate without force raises; with force applies
        with pytest.raises(ValueError):
            await bridge.ops.apply_state_preset(sid, "intimate", force=False)
        forced = await bridge.ops.apply_state_preset(sid, "intimate", force=True)
        assert forced["state"]["relationship_stage"] == "intimate"

        # Stranger preset clears flags
        await bridge.patch_member_state(sid, {"custom_flags": {"k": 1}}, force=True)
        st3 = await bridge.ops.apply_state_preset(sid, "stranger", force=False)
        assert st3["state"]["custom_flags"] == {}
        assert st3["state"]["relationship_stage"] == "stranger"

        # Anchor & flag editor
        st4 = await bridge.ops.update_anchor_and_flags(
            sid, next_turn_anchor="记得买拉面券", flag_key="met_in_shop", flag_value=True
        )
        assert st4["next_turn_anchor"] == "记得买拉面券"
        assert st4["custom_flags"]["met_in_shop"] is True
        assert st4["next_turn_anchor_for_turn"] == st4["turn_count"] + 1
    finally:
        await bridge.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_memory_pin_disable_inject_export_import_copy(tmp_path: Path) -> None:
    bridge, store, _, _ = await _make_env(tmp_path)
    try:
        sid_a = "qq_c2c_guest_memA"
        sid_b = "qq_c2c_guest_memB"
        for s in (sid_a, sid_b):
            await store.create_session(bridge.assets.get_initial_state(bridge.config.default_character_id, s))
        ops = bridge.ops

        slot = await bridge.upsert_member_profile_slot(sid_a, key="color", value="粉色", pinned=False)
        assert slot.pinned is False
        await ops.set_memory_pin_or_status(sid_a, kind="profile", item_id="color", pinned=True)
        st_a = await store.get_state(sid_a)
        slots = await store.list_profile_slots(st_a.character_id, sid_a)
        assert slots[0].pinned is True

        ms = await ops.inject_test_memory(sid_a, {"kind": "milestone", "title": "首次加练", "summary": "一起顺舞步"})
        await ops.set_memory_pin_or_status(sid_a, kind="milestone", item_id=ms["id"], pinned=False)

        mem = await ops.inject_test_memory(
            sid_a,
            {
                "kind": "episodic",
                "content": "拉面团建吃了拉面",
                "event_date": "2026-12-20",
                "speaker_id": "guest_aaa",
                "scope": "session",
                "ttl_days": 14,
                "importance": 0.9,
            },
        )
        assert mem["ttl_days"] == 14 and mem["speaker_id"] == "guest_aaa"
        # Disable hides from active recall but keeps row (include_inactive=True)
        await ops.set_memory_pin_or_status(sid_a, kind="episodic", item_id=mem["id"], enabled=False)
        assert await store.list_episodic_memories(st_a.character_id, sid_a) == []
        assert len(await store.list_episodic_memories(st_a.character_id, sid_a, include_inactive=True)) == 1
        await ops.set_memory_pin_or_status(sid_a, kind="episodic", item_id=mem["id"], enabled=True)
        assert len(await store.list_episodic_memories(st_a.character_id, sid_a)) == 1

        # Export -> import into B with explicit target_speaker_id
        bundle = await ops.export_session_bundle(sid_a)
        imported = await ops.import_session_bundle(
            sid_b, bundle, mode="merge", target_speaker_id="guest_bbb"
        )
        assert imported["imported"]["profile"] == 1 and imported["imported"]["episodic"] == 1
        st_b = await store.get_state(sid_b)
        slots_b = await store.list_profile_slots(st_b.character_id, sid_b)
        assert all(s.speaker_id == "guest_bbb" for s in slots_b)
        eps_b = await store.list_episodic_memories(st_b.character_id, sid_b)
        assert all(e.speaker_id == "guest_bbb" for e in eps_b)

        copied = await ops.export_session_bundle(sid_b)
        assert copied["state"]["session_id"] == sid_b
    finally:
        await bridge.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_sandbox_isolation_script_fault_and_state_gate(tmp_path: Path) -> None:
    bridge, store, llm, _ = await _make_env(tmp_path)
    try:
        real_sid = "qq_c2c_guest_sb"
        await _seed_turn(bridge, real_sid, "正式会话消息")
        real_state_before = await store.get_state(real_sid)
        real_traces_before = len(await store.get_traces(real_sid, limit=20))

        # Sandbox chat writes only to sb_ session in isolated sandbox store
        sb_res = await bridge.ops.sandbox_chat(
            session_id=real_sid,
            text="沙盒里的你好",
            speaker_openid="owner_openid_1",
            speaker_name="制作人",
            sync_from_real=True,
        )
        assert sb_res["error"] is None
        assert sb_res["is_owner"] is True
        assert sb_res["sandbox_session_id"] == f"sb_{real_sid}"
        sb_store, _sb_orch = await bridge.ops._ensure_sandbox()
        sb_state = await sb_store.get_state(f"sb_{real_sid}")
        assert sb_state.turn_count >= 1
        # Real DB unchanged (turn count, traces)
        assert (await store.get_state(real_sid)).turn_count == real_state_before.turn_count
        assert len(await store.get_traces(real_sid, limit=20)) == real_traces_before

        # Fault injection on sandbox only: timeout returns error, real LLM untouched
        bridge.ops.set_fault_mode("llm_timeout")
        bad = await bridge.ops.sandbox_chat(session_id=real_sid, text="触发超时")
        assert bad["error"] and ("TimeoutError" in bad["error"] or bad.get("error_code"))
        bridge.ops.set_fault_mode("")
        with pytest.raises(ValueError):
            bridge.ops.set_fault_mode("not_a_mode")

        # Multi-speaker script in sandbox: guest vs owner
        script = await bridge.ops.run_group_script(
            script_id="t1",
            steps=[
                {"actor_openid": "guest_x", "sender_name": "群友甲", "is_owner": False, "content": "我喜欢吃草莓"},
                {"actor_openid": "owner_openid_1", "sender_name": "制作人", "is_owner": True, "content": "你还记得游乐园约会吗"},
            ],
        )
        assert script["step_count"] == 2
        assert script["steps"][0]["is_owner"] is False
        assert script["steps"][1]["is_owner"] is True

        # State gate trial pure (no DB mutation)
        aff_before = (await store.get_state(real_sid)).affection
        trial = await bridge.ops.state_gate_trial(real_sid, 10.0)
        assert trial["outcome"]["proposed_affection_delta"] == 10.0
        assert (await store.get_state(real_sid)).affection == aff_before
        assert llm.complete_calls >= 0
    finally:
        await bridge.ops.close_sandbox()
        await bridge.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_trace_detail_flag_manager_canon_and_test_cases(tmp_path: Path) -> None:
    bridge, store, llm, _ = await _make_env(tmp_path)
    try:
        sid = "qq_c2c_owner_trace"
        await _seed_turn(bridge, sid, "第一轮")
        await _seed_turn(bridge, sid, "第二轮")
        traces = await store.get_traces(sid, limit=2)
        t = traces[0]
        assert t.speaker_policy is not None  # policy recorded on trace

        d = await bridge.ops.trace_detail(trace_id=t.trace_id)
        assert d["trace"]["trace_id"] == t.trace_id
        assert d["cache_compare"]["has_previous_turn"] is True
        assert "system_prefix_identical" in d["cache_compare"]

        flags = await bridge.ops.flag_gate_manager(sid)
        assert isinstance(flags["gates"], list) and isinstance(flags["custom_flags"], dict)

        canon = bridge.ops.canon_browser(
            bridge.config.default_character_id, producer_only=True
        )
        assert all(x["is_producer_episode"] for x in canon["items"])

        # Test case CRUD + run (dry-run only, no LLM calls)
        tc = bridge.ops.upsert_test_case(
            {
                "name": "寒暄冒烟",
                "session_id": sid,
                "query": "早上好呀",
                "expect_canon_ids": [],
            }
        )
        llm_calls = len(llm.recorded_messages)
        run = await bridge.ops.run_test_cases([tc["id"]])
        assert run["total"] == 1 and run["passed"] == 1
        assert len(llm.recorded_messages) == llm_calls
        assert bridge.ops.delete_test_case(tc["id"]) is True
        assert bridge.ops.list_test_cases() == []
    finally:
        await bridge.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_queue_cancel_abort_audit_backup_and_group_params(tmp_path: Path) -> None:
    bridge, store, _, tmp = await _make_env(tmp_path, file_db=True)
    try:
        ops = bridge.ops
        # Online backup on file-backed DB
        b = await ops.create_backup("unit_test")
        assert Path(b["path"]).exists() and b["size_bytes"] > 0
        assert any(x["name"] == b["name"] for x in ops.list_backups())

        # Cancel & flight abort
        ops.cancel_queued("m_1")
        assert ops.consume_cancelled("m_1") is True
        assert ops.consume_cancelled("m_1") is False
        ev = ops.begin_flight("sess_q", "m_2")
        assert ops.abort_in_flight("sess_q")["abort_signaled"] is True
        assert ev.is_set()
        ops.end_flight("sess_q", "m_2")
        assert ops.queue_status()["flights"] == []

        # Audit redaction
        item = ops.audit("test.secret", after={"api_key": "sk-abcdef123456", "v": 1})
        assert item["after"]["api_key"] == "***"
        assert ops.list_audit(5)

        # Group params validate + persist + restore
        gp = ops.get_group_params()
        assert "reply_threshold" in gp["group_chat"]
        opt = ops.bridge.assets.get_config().pipeline.understanding
        assert gp["participation"]["group_banter_enabled"] == opt.group_banter_enabled
        assert gp["participation"]["everyday_candidate_limit"] == opt.everyday_candidate_limit
        assert "group_banter_enabled" not in gp["understanding"]
        updated = ops.update_group_params({"mode": "quiet", "reply_threshold": 0.77})
        assert updated["group_chat"]["mode"] == "quiet"
        assert abs(updated["group_chat"]["reply_threshold"] - 0.77) < 1e-6
        with pytest.raises(ValueError):
            ops.update_group_params({"mode": "invalid_mode_xyz"})

        # Restart plan dry-run & fake restarter (never exits test process)
        fake_calls: list[tuple[list[str], int, Path]] = []
        ops._restarter = lambda cmd, pid, cwd: fake_calls.append((cmd, pid, cwd))
        ops.exit_delay_seconds = 3600
        plan = await ops.restart_process(confirm=False)
        assert plan["requires_confirm"] is True and fake_calls == []
        res = await ops.restart_process(confirm=True)
        assert res["restarting"] is True and len(fake_calls) == 1
        assert "--open-browser" not in res["command"]
    finally:
        await bridge.shutdown()
        await store.close()


def test_console_http_routes_and_html_injection(tmp_path: Path) -> None:
    async def _run() -> None:
        bridge, store, _llm, _ = await _make_env(tmp_path)
        try:
            app = create_qq_console_app(
                bridge=bridge, telemetry=bridge.telemetry, mode_label="test"
            )
            with TestClient(
                app,
                base_url="http://127.0.0.1:8088",
                client=("127.0.0.1", 50000),
                headers={"X-QQ-Console": "ops"},
            ) as client:
                html = client.get("/").text
                assert "tab-btn-lab" in html and "tab-btn-ops" in html and "tab-btn-gmem" in html
                assert "联网判定=" in html and "openTraceModal" in html
                assert "__DEBUG_NAV__" not in html

                r = client.get("/api/qq/ops/state-presets")
                assert r.status_code == 200 and len(r.json()["presets"]) >= 4

                sid = "qq_c2c_guest_api"
                await _seed_turn(bridge, sid, "你好")
                r2 = client.post(
                    f"/api/qq/ops/switches/{sid}",
                    json={"switches": {"read_canon": False}},
                )
                assert r2.status_code == 200 and r2.json()["switches"]["read_canon"] is False

                r3 = client.post(
                    "/api/qq/ops/dry-run",
                    json={"session_id": sid, "query": "早安"},
                )
                assert r3.status_code == 200 and r3.json()["llm_tokens_used"] == 0

                # Memory DB backup returns clean 422 (not 500)
                r4 = client.post("/api/qq/ops/backups", json={"label": "x"})
                assert r4.status_code == 422

                r5 = client.post(
                    f"/api/qq/ops/sessions/{sid}/state-gate-trial",
                    json={"proposed_delta": 1.0},
                )
                assert r5.status_code == 200 and "outcome" in r5.json()

                r6 = client.get("/api/qq/ops/queue")
                assert r6.status_code == 200 and "queues" in r6.json()

                r7 = client.post(
                    f"/api/qq/ops/sessions/{sid}/selective-reset",
                    json={"scopes": ["bad_scope"]},
                )
                assert r7.status_code == 422

                r8 = client.get("/api/qq/ops/group-params")
                assert r8.status_code == 200
                r9 = client.post(
                    "/api/qq/ops/group-params", json={"data": {"mode": "bad"}}
                )
                assert r9.status_code == 422

                r10 = client.get("/api/qq/ops/group-memory", params={"group_openid": "g_api"})
                assert r10.status_code == 200 and "members" in r10.json()
                r11 = client.post(
                    "/api/qq/ops/group-memory/broadcast",
                    json={"group_openid": "g_api", "content": "x", "session_ids": [sid]},
                )
                assert r11.status_code == 422  # sid belongs to another group, rejected
        finally:
            await bridge.ops.close_sandbox()
            await bridge.shutdown()
            await store.close()

    import asyncio

    asyncio.run(_run())


@pytest.mark.asyncio
async def test_sender_name_persisted_and_backfilled_in_groups(tmp_path: Path) -> None:
    bridge, store, _, _ = await _make_env(tmp_path)
    try:
        incoming = QQIncomingMessage(
            channel_type="group",
            msg_id="nick_msg_1",
            content="<@!bot> 你好",
            group_openid="grp_nick_1",
            member_openid="ABCDEF0123456789_user_m1",
            sender_name="爱吃拉面的团子",
            simulated=True,
        )
        await bridge.handle_incoming(incoming)
        await bridge.drain_all(timeout_seconds=15.0)
        sid1 = "qq_grp_grp_nick_1_ABCDEF0123456789_user_m1"
        meta = bridge.aliases.get_session_meta(sid1)
        assert meta and meta.get("sender_name") == "爱吃拉面的团子"

        # Empty sender_name on later event must NOT wipe known nickname.
        bridge.aliases.record_session_meta(
            sid1,
            channel_type="group",
            group_openid="grp_nick_1",
            actor_openid="ABCDEF0123456789_user_m1",
            sender_name="",
        )
        assert bridge.aliases.get_session_meta(sid1)["sender_name"] == "爱吃拉面的团子"  # type: ignore[index]

        # Trace backfill for sessions that predate sender_name persistence
        sid2 = "qq_grp_grp_nick_1_openid_member_bbbb"
        await store.create_session(
            bridge.assets.get_initial_state(bridge.config.default_character_id, sid2)
        )
        bridge.aliases.record_session_meta(
            sid2,
            channel_type="group",
            group_openid="grp_nick_1",
            actor_openid="openid_member_bbbb",
            sender_name="",
        )
        async for _ in bridge.orchestrator.run_turn_stream(
            session_id=sid2,
            user_input="阿珍路过",
            group_context=GroupContext(
                mode="group",
                group_name="测试群",
                speaker_id="openid_member_bbbb",
                speaker_name="群里的阿珍",
                mentioned_bot=True,
                force_reply=True,
            ),
        ):
            pass
        await bridge.orchestrator.async_queue.drain_session(sid2)

        grouped = await bridge.list_grouped_sessions()
        grp = next(g for g in grouped["groups"] if g["group_openid"] == "grp_nick_1")
        by_sid = {m["session_id"]: m for m in grp["members"]}
        assert by_sid[sid1]["sender_name"] == "爱吃拉面的团子"
        assert by_sid[sid1]["display_name"] == "爱吃拉面的团子"
        assert by_sid[sid1]["actor_openid"] == "ABCDEF0123456789_user_m1"
        assert by_sid[sid2]["sender_name"] == "群里的阿珍"
    finally:
        await bridge.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_group_memory_overview_broadcast_and_safe_batch_reset(tmp_path: Path) -> None:
    bridge, store, _, _ = await _make_env(tmp_path)
    try:
        ops = bridge.ops
        gid = "grp_gmem_001"
        s1 = f"qq_grp_{gid}_m111"
        s2 = f"qq_grp_{gid}_m222"
        so = f"qq_grp_{gid}_owner_openid_1"
        for s, actor in ((s1, "m111"), (s2, "m222"), (so, "owner_openid_1")):
            await store.create_session(
                bridge.assets.get_initial_state(bridge.config.default_character_id, s)
            )
            bridge.aliases.record_session_meta(
                s,
                channel_type="group",
                group_openid=gid,
                actor_openid=actor,
                sender_name="",
            )
        await bridge.add_member_episodic_memory(s1, content="m1的秘密拉面约定", speaker_id="m111")
        await bridge.add_member_episodic_memory(s2, content="m2的公演门票", speaker_id="m222")
        await bridge.add_member_episodic_memory(so, content="制作人的专属纪念日", speaker_id="owner_openid_1")

        ov = await ops.group_memory_overview(gid)
        assert ov["member_count"] == 3
        assert ov["total_matched"] == 3
        ov1 = await ops.group_memory_overview(gid, speaker_openid="m111")
        assert ov1["total_matched"] == 1 and ov1["items"][0]["content"] == "m1的秘密拉面约定"
        ovq = await ops.group_memory_overview(gid, query="门票")
        assert ovq["total_matched"] == 1 and ovq["items"][0]["member_label"].startswith("群友")

        # member_copy: visible only to that speaker, speaker_id bound per member
        bc = await ops.group_broadcast_memory(
            gid, content="全群一起去看了冬日Live", session_ids=[s1, s2]
        )
        assert bc["written_count"] == 2
        eps1 = await store.list_episodic_memories(bridge.config.default_character_id, s1)
        added = next(e for e in eps1 if e.content == "全群一起去看了冬日Live")
        assert added.speaker_id == "m111" and added.visible_to("m111") and not added.visible_to("m222")

        # character_global: single row, visible to any speaker
        gbc = await ops.group_broadcast_memory(
            gid, content="全群共享的应援口号", scope_mode="character_global"
        )
        assert gbc["written_count"] == 1 and gbc["rows"][0]["speaker_id"] == "*"
        glob_eps = await store.list_episodic_memories(bridge.config.default_character_id, s1)
        assert any(e.content == "全群共享的应援口号" for e in glob_eps)

        # Default batch reset skips Owner session; resets selected scopes only
        res = await ops.group_batch_reset(
            gid, ["episodic"], include_owner=False, backup_first=False
        )
        assert res["ok_count"] == 2 and so in res["skipped_owner_sessions"]
        s1_eps = await store.list_episodic_memories(bridge.config.default_character_id, s1)
        assert all(e.scope == "character_global" for e in s1_eps)  # session rows gone; global kept
        owner_eps_all = await store.list_episodic_memories(bridge.config.default_character_id, so)
        owner_eps = [e for e in owner_eps_all if e.scope != "character_global"]
        assert len(owner_eps) == 1 and owner_eps[0].content == "制作人的专属纪念日"

        # Foreign session cannot be injected into group reset list
        foreign = "qq_c2c_unrelated"
        await store.create_session(
            bridge.assets.get_initial_state(bridge.config.default_character_id, foreign)
        )
        with pytest.raises(ValueError):
            await ops.group_batch_reset(
                gid, ["profile"], session_ids=[foreign], backup_first=False
            )
    finally:
        await bridge.ops.close_sandbox()
        await bridge.shutdown()
        await store.close()
