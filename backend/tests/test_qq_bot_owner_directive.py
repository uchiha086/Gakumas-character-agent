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
        assert not guest.lock_relationship and guest.max_stage == "close"
        assert guest.max_affection == 20.0 and guest.allow_new_milestones
        assert not guest.allow_flag_updates
        assert "【身份边界】" in guest.role_directive
        assert "【话题区分】" in guest.role_directive
        assert "Producer（制作人）这个角色概念" in guest.role_directive
        assert "不要当成无关路人的隐私" in guest.role_directive

        owner = bridge.build_speaker_policy("owner_openid_1")
        assert owner is not None and owner.is_owner and "【身份边界】" not in owner.role_directive
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_non_owner_progresses_to_close_cap_with_milestones() -> None:
    from datetime import timedelta

    from backend.engine.layer4_post_gate.post_turn_analyzer import PostTurnAnalyzer
    from backend.engine.shared.models import (
        MilestoneProposal,
        PostTurnAnalysisResult,
        StateProposal,
        utc_now,
    )
    from backend.tests.conftest import FakeEmbeddingProvider

    bridge, store = await _make_bridge()
    try:
        assets = bridge.assets
        cid = assets.get_character_card("fujita_kotone").id
        sid = "s_guest_progression"
        await store.create_session(assets.get_initial_state(cid, sid))
        analyzer = PostTurnAnalyzer(
            config=assets.get_config(),
            prompt_template=assets.get_prompt_template("post_turn_analyzer"),
            llm_client=ScriptedLLMClient(),
            session_store=store,
            memory_store=store,
            embedding_provider=FakeEmbeddingProvider(),
        )
        policy = bridge.build_speaker_policy("guest_openid_1")
        assert policy is not None
        base = utc_now()
        max_seen = 0.0
        for i in range(1, 28):
            await store.update_state_columns(
                sid, {"turn_count": i * 3}, expected_min_source_turn=i - 1
            )
            await analyzer.apply_analysis(
                session_id=sid,
                card=assets.get_character_card(cid),
                lorebook=assets.get_lorebook(cid),
                turn_index=i,
                analysis=PostTurnAnalysisResult(
                    new_milestones=(
                        [MilestoneProposal(title="一起加练", summary="群友陪琴音顺了一遍舞步")]
                        if i == 1
                        else []
                    ),
                    state_proposal=StateProposal(
                        mood="happy",
                        affection_delta=1.0,
                        flag_updates={"guest_flag": True},
                    ),
                ),
                now=base + timedelta(minutes=65 * i),
                speaker_policy=policy,
            )
            st = await store.get_state(sid)
            max_seen = max(max_seen, st.affection)
            assert st.affection <= 20.0
            assert st.relationship_stage != "intimate"

        assert max_seen == 20.0
        st = await store.get_state(sid)
        assert st.relationship_stage == "close"
        assert st.custom_flags.get("guest_flag") is None  # flags stay owner-gated
        milestones = await store.list_milestones(cid, sid)
        assert len(milestones) == 1 and milestones[0].title == "一起加练"

        # Negative delta can still pull affection below cap
        await analyzer.apply_analysis(
            session_id=sid,
            card=assets.get_character_card(cid),
            lorebook=assets.get_lorebook(cid),
            turn_index=28,
            analysis=PostTurnAnalysisResult(
                state_proposal=StateProposal(affection_delta=-2.0)
            ),
            now=base + timedelta(minutes=65 * 28),
            speaker_policy=policy,
        )
        st_after = await store.get_state(sid)
        assert st_after.affection == 18.0
    finally:
        await store.close()
