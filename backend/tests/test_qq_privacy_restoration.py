"""A route change must retire prompt material as well as durable state."""
from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def client(tmp_path: Path) -> AsyncIterator[tuple[QQBotBridge, ScriptedLLMClient]]:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    llm = ScriptedLLMClient()
    engine = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
    bridge = QQBotBridge(
        config=QQBotConfig(bindings_file="", aliases_file="", sticker_dir=str(tmp_path), owner_openids=["owner"]),
        store=store, orchestrator=engine, assets=assets, sender=NoopReplySender(),
    )
    try:
        yield bridge, llm
    finally:
        await bridge.shutdown()
        await engine.shutdown()
        bridge.delivery.close()
        await store.close()


async def send(b: QQBotBridge, mid: str, text: str, actor: str = "") -> None:
    await b.handle_incoming(QQIncomingMessage(
        channel_type="group" if actor else "c2c", msg_id=mid, content=text, member_openid=actor,
        group_openid="blue" if actor else "", user_openid="" if actor else "owner", mentioned=bool(actor),
    ))
    await b.drain_all()
    await b.orchestrator.drain_all_jobs(10)


@pytest.mark.parametrize("command", ["/reset", "/forget", "console", "switch"])
async def test_old_group_prompt_rows_do_not_come_back(
    client: tuple[QQBotBridge, ScriptedLLMClient], command: str,
) -> None:
    bridge, llm = client
    sid = "qq_grp_blue_a"
    await send(bridge, "a1", "我喜欢蓝色气球ABC", "a")
    await send(bridge, "b1", "我喜欢红气球", "b")
    if command == "console":
        await bridge.ops.selective_reset(sid, ["history"])
    elif command == "switch":
        old = bridge.resolve_character_id(sid)
        other = next(c.id for c in bridge.assets.list_characters() if c.id != old)
        await bridge.switch_session_character(sid, other)
        await bridge.switch_session_character(sid, old)
    else:
        await send(bridge, "a2", command, "a")
    history = bridge._group_history["blue"]
    assert any(row.message_id == "b1" for row in history)
    assert all(row.origin_id != "a1" for row in history)
    prev = len(llm.recorded_messages)
    await send(bridge, "a3", "我们刚才聊到哪啦", "a")
    assert len(llm.recorded_messages) > prev
    assert all("气球ABC" not in m["content"] for m in llm.recorded_messages[-1])


async def test_revoked_owner_cannot_restore_old_state_from_checkpoint(
    client: tuple[QQBotBridge, ScriptedLLMClient],
) -> None:
    b, _ = client
    sid = "qq_c2c_owner"
    await b._ensure_session_exists(sid, b.config.default_character_id)
    await b.store.update_state_columns(sid, {"affection": 30})
    await send(b, "m1", "今天心情如何")
    await b.store.update_state_columns(sid, {"next_turn_anchor": "old-owner", "next_turn_anchor_for_turn": 2})
    await b.store.save_state_checkpoint(sid, 1)
    await send(b, "m2", "明天见")
    await b.store.update_state_columns(sid, {"next_turn_anchor": "old-owner", "next_turn_anchor_for_turn": 3})
    await b.set_owner_openid("owner", False, session_id=sid)
    assert not (await b.store.get_state(sid)).next_turn_anchor
    result = await b.ops.rollback_session(sid)
    assert result["state"]["affection"] == 20 and result["state"]["turn_count"] == 1
    state = await b.store.get_state(sid)
    assert state.affection == 20 and not state.next_turn_anchor and state.next_turn_anchor_for_turn is None
