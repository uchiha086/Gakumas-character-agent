"""Unit tests for SessionCoordinator (bridge_sessions.py) and public_image_followup.py."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.public_image_followup import resolve_public_image_followup
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import GroupImageItem, GroupMessageItem
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient


@pytest.mark.asyncio
async def test_session_coordinator_valid_and_reconcile() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
        cfg = QQBotConfig(bindings_file="", aliases_file="")
        bridge = QQBotBridge(
            config=cfg, assets=assets, store=store, orchestrator=orch, sender=NoopReplySender(cfg)
        )
        sid = "qq_c2c_u1"
        assert bridge.sessions.valid(sid, "u1", 0, 0) is True
        bridge.sessions.changing.add(sid)
        assert bridge.sessions.valid(sid, "u1", 0, 0) is False
        bridge.sessions.changing.discard(sid)
        assert bridge.sessions.valid(sid, "u1", 99, 0) is False
        await bridge.sessions.reconcile(sid)  # non-pending session is a safe no-op
        await bridge.shutdown()
        await orch.shutdown()
    finally:
        await store.close()


def test_public_image_followup_handles_empty_or_non_backref() -> None:
    from backend.adapters.qq_bot.safety_filter import QQPlatformSafetyFilter

    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    now = datetime.now(UTC)
    sf = QQPlatformSafetyFilter(None)
    assert (
        resolve_public_image_followup(
            text="今天天气不错",
            group_recent=[],
            recent_images=[],
            char_id="fujita_kotone",
            cfg=cfg,
            safety_filter=sf,
            known_bot_openids=set(),
            tokenizer=None,
        )
        == []
    )
    img = GroupImageItem(
        image_id="img_1",
        speaker_id="u_other",
        speaker_name="路人A",
        caption="一张显示活动票价为5000日元的截图",
        timestamp=now.isoformat(),
        origin="adjacent",
    )
    history = [
        GroupMessageItem(speaker_id="u_other", speaker_name="路人A", content="[图片]", event_key="e1")
    ]
    res = resolve_public_image_followup(
        text="刚才上面那张截图里的票价是多少？",
        group_recent=history,
        recent_images=[img],  # type: ignore[list-item]
        char_id="fujita_kotone",
        cfg=cfg,
        safety_filter=sf,
        known_bot_openids=set(),
        tokenizer=None,
    )
    assert isinstance(res, list)
    assert asyncio.iscoroutinefunction(resolve_public_image_followup) is False
