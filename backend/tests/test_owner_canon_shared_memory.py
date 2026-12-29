"""Regression: locked Owner identity must drive canon recall and shared-producer-memory framing."""

from __future__ import annotations

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer2_context_rag.canon_retriever import is_producer_episode
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import (
    CanonEpisode,
    CanonEpisodesPack,
    GroupContext,
    SpeakerPolicy,
)
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient


def _assets() -> FileSystemAssetProvider:
    return FileSystemAssetProvider(REPO_ROOT)


class _ProducerEmbedder:
    """Axis 0 = date, Axis 1 = producer, Axis 2 = neutral fallback."""

    async def warmup(self) -> None:
        return None

    def _encode(self, text: str) -> list[float]:
        v = [0.0, 0.0, 0.0]
        if "约会" in text:
            v[0] = 1.0
        if "制作人" in text or "{user}" in text:
            v[1] = 1.0
        if not any(v):
            v[2] = 1.0
        return v

    async def embed_query(self, query: str) -> list[float]:
        return self._encode(query)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]


def _episodes() -> list[CanonEpisode]:
    return [
        CanonEpisode(
            id="ep_owner_date",
            story_id="adv_test_owner_date",
            story_category="dear",
            title="游乐园约会",
            summary="制作人（{user}）带琴音去游乐园约会，琴音说这是最开心的一次。",
            participants=["藤田ことね", "制作人"],
            entities=["游乐园", "约会"],
            keywords=["游乐园约会", "约会"],
            priority=90,
        ),
        CanonEpisode(
            id="ep_other_date",
            story_id="adv_test_other_date",
            story_category="event",
            title="星南的水族馆",
            summary="星南约琴音去水族馆，琴音开玩笑说像双人约会。",
            participants=["十王星南", "藤田琴音"],
            entities=["水族馆", "约会"],
            keywords=["水族馆", "约会"],
            priority=80,
        ),
    ]


def test_producer_episode_helper_and_bridge_role_title() -> None:
    from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
    from backend.adapters.qq_bot.config import QQBotConfig
    from backend.adapters.qq_bot.session_router import QQAliasStore, QQBindingStore

    assets = _assets()
    cfg = assets.get_config()
    terms = cfg.pipeline.context_budget.canon_story_rag.producer_episode_terms
    eps = _episodes()
    assert is_producer_episode(eps[0], terms) is True
    assert is_producer_episode(eps[1], terms) is False

    assert SpeakerPolicy(is_owner=True).role_title == "制作人"

    import asyncio

    async def _check_bridge() -> None:
        store = SQLiteSessionStore(":memory:")
        await store.initialize()
        try:
            orch = TurnOrchestrator(assets=assets, store=store, llm_client=ScriptedLLMClient())
            bcfg = QQBotConfig(
                default_character_id="fujita_kotone",
                group_session_scope="per_user",
                owner_openids=["owner_1"],
                owner_lock_enabled=True,
                owner_role_title="训练员",
                bindings_file="",
                aliases_file="",
            )
            bridge = QQBotBridge(
                config=bcfg,
                assets=assets,
                store=store,
                memory_store=store,
                orchestrator=orch,
                sender=NoopReplySender(),
                bindings=QQBindingStore(default_character_id="fujita_kotone", bindings_file=None),
                aliases=QQAliasStore(aliases_file=None),
            )
            pol = bridge.build_speaker_policy("owner_1")
            assert pol is not None and pol.is_owner and pol.role_title == "训练员"
        finally:
            await store.close()

    asyncio.run(_check_bridge())


def test_owner_ephemeral_tail_reconciles_identity_and_miss_guard() -> None:
    assets = _assets()
    cfg = assets.get_config()
    state = assets.get_initial_state("fujita_kotone", "s_owner_tail")
    card = assets.get_character_card("fujita_kotone")
    co = ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    pol = SpeakerPolicy(
        is_owner=True,
        role_label="唯一制作人（Owner）",
        role_directive="当前发言人是你唯一认定的专属制作人，可按角色设定自然称呼并正常发展羁绊与关系。",
    )
    gc = GroupContext(mode="group", speaker_name="人間の惡", speaker_id="owner_openid")
    tail = co.build_ephemeral_tail(
        user_input="你忘了你和我约会吗宝宝",
        state=state,
        time_delta_text="测试时段",
        execution_path="fast_path",
        lorebook_hits=[],
        episodic_hits=[],
        canon_hits=_episodes()[:1],
        deflect_in_character=False,
        next_turn_anchor="",
        group_context=gc,
        group_register_note=card.speech_style.group_register,
        speaker_policy=pol,
    )
    assert "{user}" not in tail
    assert "在群里你就是普通群友" not in tail
    assert "人間の惡" in tail and "你的" in tail and "制作人" in tail
    assert "就是你和当前这位" in tail

    miss_tail = co.build_ephemeral_tail(
        user_input="你忘了你和我约会吗宝宝",
        state=state,
        time_delta_text="测试时段",
        execution_path="fast_path",
        lorebook_hits=[],
        episodic_hits=[],
        deflect_in_character=False,
        next_turn_anchor="",
        group_context=gc,
        group_register_note=card.speech_style.group_register,
        speaker_policy=pol,
    )
    assert "身份边界" not in miss_tail

    # Static prompt + card must defer to SpeakerPolicy owner confirmation, not require literal self-claim.
    static_sys, _ = co.build_static_system_prompt(card)
    assert "对方没自称制作人，就默认称" not in static_sys
    assert "未确认为制作人" in static_sys


@pytest.mark.asyncio
async def test_owner_group_turn_uses_is_owner_not_nickname_for_canon() -> None:
    assets = _assets()
    embedder = _ProducerEmbedder()
    tok = PerCharacterJiebaTokenizer()
    sqlite_store = SQLiteSessionStore(":memory:", wal_mode=False, tokenizer=tok)
    await sqlite_store.initialize()

    canon_store = InMemoryCanonStore(assets=assets, embedding_provider=embedder, tokenizer=tok)
    canon_store.reload_character(
        "fujita_kotone",
        CanonEpisodesPack(character_id="fujita_kotone", split_policy="train_only", episodes=_episodes()),
    )
    llm = ScriptedLLMClient(
        responses=[["[expr:shy]诶……游乐园那次吗？我确实记得和你一起去过啦……"]]
    )
    orch = TurnOrchestrator(
        assets=assets,
        store=sqlite_store,
        llm_client=llm,
        memory_store=sqlite_store,
        embedding_provider=embedder,
        canon_store=canon_store,
    )
    sid = "s_owner_group"
    state = assets.get_initial_state("fujita_kotone", sid)
    state.last_interaction_at = None
    await sqlite_store.create_session(state)
    owner_pol = SpeakerPolicy(
        is_owner=True,
        role_label="唯一制作人（Owner）",
        role_directive="当前发言人是你唯一认定的专属制作人，可按角色设定自然称呼并正常发展羁绊与关系。",
    )
    try:
        evs = [
            ev
            async for ev in orch.run_turn_stream(
                session_id=sid,
                user_input="你忘了你和我约会吗宝宝",
                group_context=GroupContext(
                    mode="group",
                    speaker_id="owner_openid",
                    speaker_name="人間の惡",
                    force_reply=True,
                ),
                speaker_policy=owner_pol,
            )
        ]
        await orch.async_queue.drain_session(sid)
        traces = [e.data for e in evs if e.event == "trace_complete"]
        assert traces
        tr = traces[0]
        assert tr["router_decision"]["intent"] == "memory_recall"
        canon_ids = [h["episode_id"] for h in tr["rag_retrieval"]["canon_story_hits"]]
        assert "ep_owner_date" in canon_ids
        tail = tr["ephemeral_tail"]
        assert "{user}" not in tail
        assert "在群里你就是普通群友" not in tail
        assert "你的专属制作人" in tail or "你的制作人" in tail
    finally:
        await orch.shutdown()
        await sqlite_store.close()
