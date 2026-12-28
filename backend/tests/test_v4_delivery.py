"""QQ acceptance barrier exercised with the real generator, store and async queue."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.botpy_client import BotpyReplySender
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import GroupContext
from backend.tests.conftest import ScriptedLLMClient

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def assets() -> FileSystemAssetProvider:
    return FileSystemAssetProvider(ROOT)


@pytest.mark.asyncio
async def test_group_drops_seeded_summary_across_restart(tmp_path: Path, assets: FileSystemAssetProvider) -> None:
    db = tmp_path / "legacy.db"
    marker = "PRIVATE_LEGACY_SENTINEL"
    cid = assets.list_characters()[0].id
    for restart in (False, True):
        store = SQLiteSessionStore(db)
        await store.initialize()
        llm = ScriptedLLMClient()
        engine = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        try:
            for sid, user in [("member", "a"), ("room", "a"), ("room", "b"), ("empty", "a"), ("private", "")]:
                if not restart and not (sid == "room" and user == "b"):
                    state = assets.get_initial_state(cid, sid)
                    state.rolling_summary = marker if sid != "empty" else ""
                    await store.create_session(state)
                ctx = GroupContext(mode="group", speaker_id=user, mentioned_bot=True) if user else None
                events = [ev async for ev in engine.run_turn_stream(
                    session_id=sid, user_input="上次说的舞台怎么样了？", group_context=ctx)]
                await engine.drain_session_jobs(sid)
                assert sum(m["content"].count(marker) for m in llm.recorded_messages[-1]) == int(not user)
                assert ("group:legacy_summary" in events[-1].data["trimmed_items"]) == bool(user and sid != "empty")
                assert (await store.get_state(sid)).rolling_summary == (marker if sid != "empty" else "")
        finally:
            await engine.shutdown()
            await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["c2c", "group"])
@pytest.mark.parametrize("receipt", [None, {}, {"id": " "}, {"id": []}, {"id": True}, {"id": "ok", "code": 403}])
async def test_empty_and_error_are_never_receipts(channel: Any, receipt: object) -> None:
    api = AsyncMock()
    api.post_group_message.return_value = api.post_c2c_message.return_value = receipt
    msg = QQIncomingMessage(channel_type=channel, msg_id="m", content="hi", user_openid="u",
                            group_openid="g", member_openid="u")
    with pytest.raises(RuntimeError):
        await BotpyReplySender(api).send_reply(msg, "确认", 1)


@pytest.mark.asyncio
async def test_acceptance_before_commit_and_duplicate_replay(tmp_path: Path, assets: FileSystemAssetProvider) -> None:
    db = tmp_path / "agent.db"
    sid = "qq_c2c_alice"
    msg = QQIncomingMessage(channel_type="c2c", msg_id="test1", content="周末准备做什么？", user_openid="alice")
    llm = ScriptedLLMClient(responses=[["[expr:happy]我再想想。"], ["[expr:happy]去挑条裙子吧。"]])
    for restart in (False, True):
        store = SQLiteSessionStore(db)
        await store.initialize()
        engine = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        sender = NoopReplySender()
        bridge = QQBotBridge(config=QQBotConfig(bindings_file="", aliases_file="", sticker_dir=str(tmp_path)),
                             store=store, orchestrator=engine, assets=assets, sender=sender)
        try:
            calls: list[tuple[int, str]] = []

            async def send(message: QQIncomingMessage, text: str, seq: int, *,
                           calls: list[tuple[int, str]] = calls, store: SQLiteSessionStore = store) -> str | None:
                calls.append(((await store.get_state(sid)).turn_count, text))
                return None if message.msg_id == "test1" else f"accepted-{seq}"

            sender.send_reply = AsyncMock(side_effect=send)  # type: ignore[method-assign]
            await bridge.delivery.recover_all(bridge)
            await bridge.handle_incoming(msg)
            await bridge.drain_all()
            if not restart:
                assert calls and not await store.get_messages(sid)
                assert (await store.get_state(sid)).turn_count == 0
            await bridge.handle_incoming(msg.model_copy(update={"msg_id": "test2"}))
            await bridge.drain_all()
            await engine.drain_session_jobs(sid)
            assert all(n == 0 for n, _ in calls)
            assert bool(calls) != restart
            trace = await store.get_trace_by_turn(sid, 1)
            assert trace and trace.delivery_complete and trace.delivery_key
            assert trace.delivery_phases == ["finished"]
            assert not trace.output_bubbles
            assert len(llm.recorded_messages) == 2
            assert (await store.get_messages(sid))[-1].content.endswith(trace.final_output)
            assert "我再想想" not in str(llm.recorded_messages[-1])
            assert not bridge.delivery.db.execute("SELECT 1 FROM events WHERE payload IS NOT NULL").fetchall()
        finally:
            await bridge.shutdown()
            await engine.shutdown()
            bridge.delivery.close()
            await store.close()


@pytest.mark.asyncio
async def test_failed_regeneration_preserves_old_turn(assets: FileSystemAssetProvider) -> None:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    llm = ScriptedLLMClient()
    engine = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
    try:
        await store.create_session(assets.get_initial_state(assets.list_characters()[0].id, "local"))
        async for _ in engine.run_turn_stream(session_id="local", user_input="你好"):
            pass
        await engine.drain_session_jobs("local")
        before = await store.get_trace_by_turn("local", 1)
        signal = asyncio.Event()
        signal.set()
        async for _ in engine.regenerate_last_turn(session_id="local", disconnected=signal):
            pass
        assert before and await store.get_trace_by_turn("local", 1) == before
        assert len(await store.get_messages("local")) == 2
    finally:
        await engine.shutdown()
        await store.close()
