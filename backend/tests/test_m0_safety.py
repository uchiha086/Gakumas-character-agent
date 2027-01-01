"""Safety stops before M4. Every test runs against temporary stores and scripted clients."""

from __future__ import annotations

import ast
import asyncio
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.console import create_qq_console_app
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.app.main import create_app
from backend.engine.layer4_post_gate.post_turn_analyzer import PostTurnAnalyzer
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.errors import SessionConflictError
from backend.engine.shared.models import (
    EpisodicMemory,
    ForgetProposal,
    GroupContext,
    GroupPublicMemory,
    MilestoneProposal,
    PostTurnAnalysisResult,
    SpeakerPolicy,
    StateProposal,
    UserProfileSlot,
)
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient

GROUP = "g_m0"
SID = f"qq_grp_{GROUP}"


@pytest.fixture(scope="module")
def assets() -> FileSystemAssetProvider:
    return FileSystemAssetProvider(REPO_ROOT)


@pytest_asyncio.fixture
async def room(assets: FileSystemAssetProvider, tmp_path: Path) -> AsyncIterator[QQBotBridge]:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    cfg = QQBotConfig(
        group_session_scope="shared_group", owner_openids=["author"], vision_enabled=False,
        aliases_file="", bindings_file="", runtime_settings_file="", sticker_dir=str(tmp_path / "shelf"),
    )
    orch = TurnOrchestrator(assets=assets, store=store, memory_store=store, llm_client=ScriptedLLMClient())
    bridge = QQBotBridge(
        config=cfg, assets=assets, store=store, memory_store=store, orchestrator=orch, sender=NoopReplySender(),
    )
    initial = assets.get_initial_state(bridge.resolve_character_id(SID), SID)
    initial.affection = 30
    initial.relationship_stage = "intimate"
    await store.create_session(initial)
    bridge.aliases.record_session_meta(
        SID, channel_type="group", group_openid=GROUP, actor_openid="guest",
    )
    try:
        yield bridge
    finally:
        await bridge.shutdown()
        await orch.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_console_restart_waits_on_parent_pipe_without_pid_signals(
    room: QQBotBridge, monkeypatch: pytest.MonkeyPatch,
) -> None:
    helper = Mock()
    helper.poll.return_value = None
    spawn = Mock(return_value=helper)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(sys, "argv", ["qq_bot.py", "--mock", "--open-browser", "--replace-console"])
    monkeypatch.setattr(room.ops, "_delayed_exit", AsyncMock())
    monkeypatch.setattr(room.ops, "audit", Mock())
    plan = await room.ops.restart_process(confirm=False)
    assert plan["command"] == [sys.executable, "-m", "backend.qq_bot", "--mock"]
    spawn.assert_not_called()
    await room.ops.restart_process(confirm=True)
    await asyncio.sleep(0)
    command = spawn.call_args.args[0]
    opts = spawn.call_args.kwargs
    assert opts["stdin"] == subprocess.PIPE and opts["close_fds"]
    assert command[3:] == plan["command"]
    ast.parse(command[2])
    assert "sys.stdin.buffer.read" in command[2] and "kill" not in command[2]
    if sys.platform == "win32":
        assert opts["creationflags"] & subprocess.CREATE_NO_WINDOW
        assert "CREATE_NO_WINDOW" in command[2]
    with pytest.raises(SessionConflictError):
        await room.ops.restart_process(confirm=True)
    spawn.assert_called_once()


@pytest.mark.asyncio
async def test_shared_room_rejects_slash_writes_and_keeps_read_commands(room: QQBotBridge) -> None:
    before = await room.store.get_state(SID)
    alternate = next(c.id for c in room.assets.list_characters() if c.id != before.character_id)
    for actor, cmd in (("guest", "/reset"), ("author", "/switch " + alternate)):
        await room.handle_incoming(QQIncomingMessage(
            channel_type="group", msg_id=actor, content=cmd,
            group_openid=GROUP, member_openid=actor, mentioned=True,
        ))
        assert await room.store.get_state(SID) == before
        assert not room.bindings.list_bindings()
        assert isinstance(room.sender, NoopReplySender)
        assert "共享" in room.sender.sent[-1][2]
    status = await room._execute_command(SID, "status", "")
    assert "角色" in status and "共享" in status and "intimate" not in status
    help_text = await room._execute_command(SID, "help", "")
    assert "/status" in help_text and "/reset" not in help_text
    room.config.group_session_scope = "per_user"
    with pytest.raises(SessionConflictError):
        await room.reset_session(SID)
    assert await room.store.get_state(SID) == before


@pytest.mark.asyncio
async def test_missing_group_route_or_an_underscore_collision_does_not_authorize_writes(room: QQBotBridge) -> None:
    # The shared group "g_m0" and member "m0" in group "g" serialize to the same legacy ID.
    room.config.group_session_scope = "per_user"
    before = await room.store.get_state(SID)
    incoming = QQIncomingMessage(
        channel_type="group", msg_id="collision", content="/reset", group_openid="g", member_openid="m0"
    )
    await room.handle_incoming(incoming)
    assert await room.store.get_state(SID) == before
    assert (room.aliases.get_session_meta(SID) or {}).get("group_openid") == GROUP
    room.aliases._session_meta.clear()
    with pytest.raises(SessionConflictError):
        await room.patch_member_state(SID, {"affection": 1}, force=True)
    await room.handle_incoming(incoming.model_copy(update={"msg_id": "missing-route"}))
    assert await room.store.get_state(SID) == before
    assert not room.aliases.get_session_meta(SID)


@pytest.mark.asyncio
async def test_overwritten_legacy_alias_cannot_unlock_a_room(room: QQBotBridge) -> None:
    await room.handle_incoming(QQIncomingMessage(
        channel_type="group", msg_id="original", group_openid=GROUP, member_openid="guest",
        content="今天说点什么呢？",
    ))
    await room.drain_all()
    await room.orchestrator.drain_session_jobs(SID)
    state = await room.store.get_state(SID)
    assert state.turn_count == 1
    # Simulate an old version overwriting metadata before parsing /status, leaving the old trace.
    room.aliases._session_meta[SID] = {"channel_type": "group", "group_openid": "g", "actor_openid": "m0"}
    room.config.group_session_scope = "per_user"
    assert room.is_shared_session(SID)
    with pytest.raises(SessionConflictError):
        await room.patch_member_state(SID, {"affection": 0}, force=True)
    await room.handle_incoming(QQIncomingMessage(
        channel_type="group", msg_id="wrong-group", group_openid="g", member_openid="m0", content="/reset",
    ))
    assert await room.store.get_state(SID) == state
    assert room.is_shared_session(SID)


@pytest.mark.asyncio
async def test_known_personal_route_can_be_recovered_from_saved_trace(room: QQBotBridge) -> None:
    room.config.group_session_scope = "per_user"
    sid = "qq_grp_name_with_spaces_user_4"
    event = QQIncomingMessage(
        channel_type="group", msg_id="one", content="最近喜欢吃什么？",
        group_openid="name_with_spaces", member_openid="user_4",
    )
    await room.handle_incoming(event)
    await room.drain_all()
    await room.orchestrator.drain_session_jobs(sid)
    assert (await room.store.get_state(sid)).turn_count == 1
    room.aliases._session_meta.pop(sid)
    assert room.is_shared_session(sid)
    await room.handle_incoming(event.model_copy(update={"msg_id": "two", "content": "/status"}))
    assert not room.is_shared_session(sid)
    assert (room.aliases.get_session_meta(sid) or {}).get("actor_openid") == "user_4"


@pytest.mark.asyncio
async def test_source_admin_requires_a_local_console_and_an_exact_group(room: QQBotBridge) -> None:
    room.config.group_session_scope = "per_user"
    ops = "/api/qq/ops/group-public-memory"
    cid = room.resolve_character_id(SID)
    body = {"group_openid": GROUP, "character_id": cid, "message_id": "source-test"}
    assert isinstance(room.store, SQLiteSessionStore)
    await room.store.upsert_group_public_memory(GroupPublicMemory(
        character_id=cid, group_scope=GROUP, content="测试群约定",
        source_message_ids=["source-test"], source_speaker_ids=["a"],
    ))
    app = create_qq_console_app(bridge=room, telemetry=room.telemetry)
    remote = httpx.ASGITransport(app=app, client=("192.0.2.1", 12345))
    async with httpx.AsyncClient(transport=remote, base_url="http://127.0.0.1:8088", headers={"X-QQ-Console": "ops"}) as client:
        assert (await client.post(ops + "/revoke-source", json=body)).status_code == 403
    local = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=local, base_url="http://127.0.0.1:8088", headers={"X-QQ-Console": "ops"}) as client:
        assert (await client.post(ops + "/revoke-source", json={**body, "admin": True})).status_code == 422
        status = await client.get(ops, params={"group_openid": GROUP, "character_id": cid})
        assert status.json()["items"][0]["sources"] == [{"message_id": "source-test", "speaker_id": "a"}]
        result = await client.post(ops + "/revoke-source", json=body)
        assert result.status_code == 200 and result.json()["affected"] == 1
        assert not await room.store.list_group_public_memories(cid, GROUP)


@pytest.mark.asyncio
async def test_shared_admin_writes_refused_even_if_forced(room: QQBotBridge) -> None:
    before = await room.store.get_state(SID)
    app = create_qq_console_app(bridge=room, telemetry=room.telemetry)
    session_url = "/api/qq/sessions/" + SID
    ops_url = "/api/qq/ops/sessions/" + SID
    cases: list[tuple[str, str, dict[str, Any]]] = [
        ("POST", session_url + "/reset", {}),
        ("POST", session_url + "/switch", {"character_id": before.character_id}),
        ("PATCH", session_url + "/state", {"updates": {"affection": 0}, "force": True}),
        ("DELETE", session_url + "/memories/profile/user.fruit", {}),
        ("POST", ops_url + "/anchor-flags", {"flag_key": "test", "flag_value": True}),
        ("POST", ops_url + "/selective-reset", {"scopes": ["state"]}),
        ("POST", ops_url + "/rollback", {}),
        ("POST", ops_url + "/import", {"bundle": {}, "mode": "replace"}),
        ("POST", "/api/qq/ops/group-public-memory/delete", {"group_openid": GROUP, "memory_id": "m1"}),
        ("POST", "/api/qq/ops/group-public-memory/revoke-source",
            {"group_openid": GROUP, "message_id": "m1", "character_id": before.character_id}),
        ("POST", "/api/qq/ops/group-public-memory/clear", {"group_openid": GROUP}),
        ("POST", "/api/qq/ops/group-memory/delete-global", {"data": {"memory_id": "m1"}}),
        ("POST", "/api/qq/ops/group-memory/broadcast", {"group_openid": GROUP, "content": "test"}),
        ("POST", "/api/qq/ops/group-memory/batch-reset",
            {"group_openid": GROUP, "scopes": ["state"], "backup_first": False, "include_owner": True}),
    ]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
        base_url="http://127.0.0.1:8088",
        headers={"X-QQ-Console": "console"},
    ) as client:
        for method, url, body in cases:
            panel = "ops" if url.startswith("/api/qq/ops/") else "console"
            response = await client.request(method, url, json=body, headers={"X-QQ-Console": panel})
            assert response.status_code == 409, (url, response.text)
            assert "共享" in response.json()["detail"]
            assert await room.store.get_state(SID) == before
        assert not room.bindings.list_bindings()
        detail = (await client.get(session_url + "/detail")).json()
        assert detail["shared_read_only"] and detail["relationship_locked"]
        assert "共享群会话" in (await client.get("/")).text


@pytest.mark.asyncio
@pytest.mark.parametrize("actor,lock", [("guest", True), ("author", True), ("guest", False)])
async def test_shared_relationship_never_capped_back_to_room_or_upgraded(
    room: QQBotBridge, actor: str, lock: bool,
) -> None:
    room.config.owner_lock_enabled = lock
    state = await room.store.get_state(SID)
    policy = room.ops.effective_speaker_policy(SID, room.build_speaker_policy(actor))
    assert policy is not None
    card = room.assets.get_character_card(state.character_id)
    analyzer = PostTurnAnalyzer(
        config=room.assets.get_config(), prompt_template=room.assets.get_prompt_template("post_turn_analyzer"),
        llm_client=ScriptedLLMClient(), session_store=room.store, memory_store=room.memory_store,  # type: ignore[arg-type]
    )
    result = await analyzer.apply_analysis(
        session_id=SID, card=card, lorebook=room.assets.get_lorebook(card.id),
        turn_index=1, speaker_policy=policy, speaker_id=actor,
        analysis=PostTurnAnalysisResult(
            new_milestones=[MilestoneProposal(title="测试约定", summary="下次见面")],
            state_proposal=StateProposal(affection_delta=1, flag_updates={"test": True}),
        ),
    )
    after = await room.store.get_state(SID)
    assert (after.affection, after.relationship_stage) == (30, "intimate")
    assert state.affection_gate_meta == after.affection_gate_meta
    assert state.custom_flags == after.custom_flags
    assert result["relationship_locked"] and not result["new_milestones"]
    assert result["state_gate"]["applied_affection_delta"] == 0
    assert result["state_gate"]["affection_after"] == 30
    if actor != "author":
        assert policy.max_affection == 20 and policy.max_stage == "close"
        assert policy.relationship_view(state.affection, state.relationship_stage) == (20, "close")
    revoked = await room.set_owner_openid("author", False, session_id=SID)
    assert revoked["clamped"] is False
    assert (await room.store.get_state(SID)).affection == 30


@pytest.mark.asyncio
@pytest.mark.parametrize("speaker_id", ["guest", "name:同名"])
async def test_shared_forget_only_affects_verified_speakers_own_memory(
    room: QQBotBridge, speaker_id: str,
) -> None:
    store = room.memory_store
    assert isinstance(store, SQLiteSessionStore)
    card = room.assets.get_character_card(room.resolve_character_id(SID))
    for actor in (speaker_id, "other"):
        await store.upsert_profile_slot(UserProfileSlot(
            character_id=card.id, session_id=SID, speaker_id=actor, key="user.drink", value="绿茶",
        ))
        await store.add_episodic_memory(EpisodicMemory(
            character_id=card.id, session_id=SID, speaker_id=actor, id=f"drink_{actor}", content="我喜欢绿茶",
        ), [0.1])
    analyzer = PostTurnAnalyzer(
        config=room.assets.get_config(), prompt_template=room.assets.get_prompt_template("post_turn_analyzer"),
        llm_client=ScriptedLLMClient(), session_store=room.store, memory_store=store,
    )
    await analyzer.apply_analysis(
        session_id=SID, card=card, lorebook=room.assets.get_lorebook(card.id),
        turn_index=1, speaker_id=speaker_id,
        speaker_policy=room.ops.effective_speaker_policy(SID, room.build_speaker_policy("guest")),
        analysis=PostTurnAnalysisResult(
            forget_profile_keys=[ForgetProposal(target="user.drink", evidence="忘掉绿茶")],
            forget_memories=[ForgetProposal(target="绿茶", evidence="忘掉绿茶")],
        ),
    )
    expected = {"other"} if speaker_id == "guest" else {"other", speaker_id}
    assert {p.speaker_id for p in await store.list_profile_slots(card.id, SID)} == expected
    assert {m.speaker_id for m in await store.list_episodic_memories(card.id, SID)} == expected


@pytest.mark.asyncio
async def test_shared_mode_keeps_real_chat_and_independent_dm(room: QQBotBridge) -> None:
    await room.handle_incoming(QQIncomingMessage(
        channel_type="group", group_openid=GROUP, member_openid="guest",
        msg_id="share-1", mentioned=True, content="最近你喜欢吃什么？",
    ))
    await room.drain_all()
    await room.orchestrator.drain_session_jobs(SID)
    trace = await room.store.get_trace_by_turn(SID, 1)
    assert trace and trace.speaker_policy and trace.speaker_policy.shared_relationship_read_only
    assert (await room.store.get_state(SID)).affection == 30
    dm = "qq_c2c_guest"
    await room.reset_session(dm)
    assert (await room.store.get_state(dm)).turn_count == 0
    assert (await room.store.get_state(SID)).turn_count == 1
    assert not room.ops.effective_speaker_policy(dm, room.build_speaker_policy("guest")).shared_relationship_read_only


@pytest.mark.asyncio
async def test_regenerate_cannot_drop_policy_group_or_media_before_rollback(
    room: QQBotBridge, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = room.orchestrator
    sid = "isolated-regenerate"
    await room.store.create_session(room.assets.get_initial_state(room.resolve_character_id(sid), sid))
    async for _ in engine.run_turn_stream(session_id=sid, user_input="上午好"):
        pass
    await engine.drain_session_jobs(sid)
    before = await room.store.get_state(sid)
    original = await room.store.get_trace_by_turn(sid, 1)
    assert original is not None
    async def no_rollback(*args: Any) -> None:
        pytest.fail("sensitive regeneration has already tried to roll back")
    monkeypatch.setattr(engine, "_rollback", no_rollback)
    for update in (
        {"speaker_policy": SpeakerPolicy(is_owner=False, max_affection=20, max_stage="close")},
        {"speaker_policy": SpeakerPolicy(is_owner=True)},
        {"group_context": GroupContext(mode="group", speaker_id="guest")},
        {"has_image": True}, {"has_quote": True}, {"image_ids": ["image-1"]},
        {"session_id": "another-session"}, {"character_id": "another-character"}, {"user_input": ""},
    ):
        monkeypatch.setattr(room.store, "get_trace_by_turn", AsyncMock(return_value=original.model_copy(update=update)))
        with pytest.raises(SessionConflictError):
            async for _ in engine.regenerate_last_turn(session_id=sid):
                pass
        assert await room.store.get_state(sid) == before


@pytest.mark.asyncio
async def test_regenerate_http_conflict_keeps_original_and_releases_session(tmp_path: Path) -> None:
    app = create_app(
        root=REPO_ROOT, db_path=tmp_path / "tmp.db", llm_client=ScriptedLLMClient(),
        embedding_provider=FakeEmbeddingProvider(), warmup_embeddings=False,
    )
    async with app.router.lifespan_context(app):
        store, engine = app.state.store, app.state.orchestrator
        sid = "policy-protected"
        await store.create_session(app.state.assets.get_initial_state("fujita_kotone", sid))
        async for _ in engine.run_turn_stream(
            session_id=sid, user_input="有人在吗",
            speaker_policy=SpeakerPolicy(is_owner=False, max_affection=20, max_stage="close"),
        ):
            pass
        await engine.drain_session_jobs(sid)
        saved = await store.get_messages(sid)
        async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
        base_url="http://127.0.0.1:8088",
        headers={"X-QQ-Console": "console"},
    ) as client:
            response = await client.post(f"/api/sessions/{sid}/regenerate")
            assert response.status_code == 409, response.text[:200]
            assert "重生成" in response.json()["detail"]
            assert await store.get_messages(sid) == saved
            with engine.reserve_session(sid):
                pass


@pytest.mark.asyncio
async def test_generic_debug_writes_cannot_bypass_qq_group_or_identity_guards(tmp_path: Path) -> None:
    app = create_app(
        root=REPO_ROOT, db_path=tmp_path / "tmp.db", llm_client=ScriptedLLMClient(),
        embedding_provider=FakeEmbeddingProvider(), warmup_embeddings=False,
    )
    async with app.router.lifespan_context(app):
        store = app.state.store
        await store.create_session(app.state.assets.get_initial_state("fujita_kotone", SID))
        before = await store.get_state(SID)
        base = "/api/sessions/" + SID
        cases: list[tuple[str, str, dict[str, Any]]] = [
            ("POST", "/api/sessions", {"session_id": SID, "character_id": before.character_id}),
            ("POST", "/api/chat/stream", {"session_id": SID, "user_input": "hello"}),
            ("PATCH", base + "/state", {"updates": {"affection": 1}}),
            ("POST", base + "/rollback", {"target_turn": 0}),
            ("POST", base + "/regenerate", {}),
            ("DELETE", base, {}),
        ]
        cases += [
            (method, url.replace(SID, "qq_c2c_guest"),
             {**body, "session_id": "qq_c2c_guest"} if "session_id" in body else body)
            for method, url, body in cases
        ]
        async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
        base_url="http://127.0.0.1:8088",
        headers={"X-QQ-Console": "console"},
    ) as client:
            for method, url, body in cases:
                response = await client.request(method, url, json=body)
                assert response.status_code == 409 and "QQ" in response.json()["detail"], (url, response.text)
                assert await store.get_state(SID) == before
