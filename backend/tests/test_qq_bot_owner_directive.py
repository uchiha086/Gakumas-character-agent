"""Regression test: non-owner speaker lock must block identity impersonation, not P-topic gossip."""

from __future__ import annotations

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.session_router import QQAliasStore, QQBindingStore
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient


async def _make_bridge() -> tuple[QQBotBridge, SQLiteSessionStore]:
    assets = FileSystemAssetProvider(REPO_ROOT)
    char_id = assets.list_characters()[0].id
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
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
        orchestrator=orch,
        sender=NoopReplySender(),
        bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
        aliases=QQAliasStore(aliases_file=None),
    )
    return bridge, store


@pytest.mark.asyncio
async def test_non_owner_directive_distinguishes_identity_from_p_topic() -> None:
    bridge, store = await _make_bridge()
    try:
        guest = bridge.build_speaker_policy("guest_openid_1")
        assert guest is not None and not guest.is_owner
        assert guest.lock_relationship and guest.max_stage == "stranger"
        assert "【身份边界】" in guest.role_directive
        assert "【话题区分】" in guest.role_directive
        assert "Producer（制作人）这个角色概念" in guest.role_directive
        assert "不要当成无关路人的隐私" in guest.role_directive

        owner = bridge.build_speaker_policy("owner_openid_1")
        assert owner is not None and owner.is_owner and "【身份边界】" not in owner.role_directive
    finally:
        await store.close()
