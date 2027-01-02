"""Offline regressions for hybrid lorebook fallback, grounded public anchor, and DM naturalness."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.embedding_provider import FastEmbedProvider
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.lorebook import (
    LorebookRetriever,
    compute_lore_vector_scores,
)
from backend.engine.layer2_context_rag.public_anchor import resolve_public_anchor
from backend.engine.layer4_post_gate.evidence_gate import build_evidence_ledger, evidence_note
from backend.engine.shared.models import (
    FactDecision,
    GroupContext,
    GroupMessageItem,
    LorebookEntry,
    RetrievalPlan,
    TimeDeltaInfo,
)
from backend.engine.shared.turn_budget import TurnDeadline
from backend.engine.turn_research import ResearchTurn
from backend.tests.conftest import REPO_ROOT

ASSETS = FileSystemAssetProvider(REPO_ROOT)
CFG = ASSETS.get_config()
CARD = ASSETS.get_character_card("fujita_kotone")
NOW = datetime(2026, 12, 29, 0, 50, tzinfo=UTC)


@pytest.mark.asyncio
async def test_hybrid_lorebook_semantic_fallback_recalls_colloquial_queries_without_regex() -> None:
    lore_cfg = CFG.pipeline.context_budget.lorebook
    assert lore_cfg.vector_fallback_enabled is True
    retriever = LorebookRetriever(lore_cfg)
    lorebook = ASSETS.get_lorebook("fujita_kotone")
    state = ASSETS.get_initial_state("fujita_kotone", "qq_c2c_demo")
    embed = FastEmbedProvider(CFG.pipeline.embeddings)
    entries = [e for e in lorebook.entries if e.enabled]
    texts = [f"{e.title}。{'、'.join(e.triggers[:12])}。{e.content[:160]}" for e in entries]
    vecs = await embed.embed_documents(texts)
    entry_vectors = {e.id: v for e, v in zip(entries, vecs, strict=True)}

    async def _hits(q: str) -> list[LorebookEntry]:
        qv = await embed.embed_query(q)
        scores = compute_lore_vector_scores(query_vector=qv, entry_vectors=entry_vectors)
        return retriever.retrieve(
            lorebook=lorebook,
            state=state,
            query=q,
            vector_scores=scores,
            self_terms=[CARD.name],
        )

    first_song = await _hits("你的第一首歌是什么")
    assert any(
        e.id in {"lore_solo_song_overview", "lore_song_sekaiichi_self_solo"} for e in first_song
    )
    siblings = await _hits("家里几个弟弟妹妹")
    assert any(e.id == "lore_family_parttime" for e in siblings)
    finance = await _hits("你家经济条件怎么样")
    assert any(e.id == "lore_family_parttime" for e in finance)

    for chatter in ("晚上吃什么好", "早安起床了吗", "明天天气怎么样"):
        assert await _hits(chatter) == [], chatter


def _rt(
    typed: str,
    *,
    plan: RetrievalPlan | None = None,
    linked_texts: list[str] | None = None,
    group_context: GroupContext | None = None,
    lore: list[LorebookEntry] | None = None,
) -> tuple[ResearchTurn, str]:
    rt = ResearchTurn(
        cfg=CFG,
        provider=None,
        external=None,
        today=NOW.date(),
        deadline=TurnDeadline(10.0, 2.0),
        decision=FactDecision(),
        typed=typed,
        question=typed,
        hint="",
        safety_text=typed,
        phatic=False,
        deflected=False,
        sampled=False,
        image=False,
        projected=False,
        action="",
        evidence_route="semantic",
        knowledge_gap=bool(plan and plan.knowledge_gap),
        character_name="藤田琴音",
        understanding_plan=plan,
        linked_texts=linked_texts or [],
        group_context=group_context,
    )
    q = rt._after_local(lore or [], None, [], local_event=False, correction=False, semantic="")  # type: ignore[arg-type]
    return rt, q


def test_grounded_public_anchor_handles_non_lyric_and_unbracketed_followups() -> None:
    plan = RetrievalPlan(
        intent="followup",
        confidence="medium",
        knowledge_gap=True,
        terms=["初星学园祭"],
        links=[0],
    )
    for followup in ("什么时候出的", "多少钱"):
        rt, q = _rt(
            followup,
            plan=plan,
            linked_texts=["昨天提到的初星学园祭活动"],
        )
        assert rt.reason == "knowledge_gap"
        assert q == f"初星学园祭 {followup}"


def test_singing_followup_anchors_without_hardcoded_lyrics_regex() -> None:
    lore = LorebookEntry(
        id="lore_song_demo",
        title="1st个人曲《世界一可愛い私》",
        triggers=["世界一可愛い私"],
        content="演唱：藤田ことね，作词作曲：HoneyWorks。",
    )
    for followup in ("你能唱两句吗", "再唱两句呢"):
        rt, q = _rt(
            followup,
            plan=RetrievalPlan(
                intent="followup",
                confidence="medium",
                knowledge_gap=True,
                terms=["世界一可愛い私"],
            ),
            lore=[lore],
        )
        assert rt.reason == "knowledge_gap"
        assert q == f"藤田琴音 世界一可愛い私 {followup} 歌詞"


def test_public_anchor_zero_trust_blocks_hallucinated_peer_and_private_terms() -> None:
    group = GroupContext(
        mode="group",
        speaker_id="u1",
        speaker_name="小明",
        recent_messages=[
            GroupMessageItem(speaker_id="u2", speaker_name="阿强", content="你好"),
        ],
    )
    # 1. Ungrounded LLM hallucination -> rejected.
    a1 = resolve_public_anchor(
        typed_question="什么时候出的",
        plan=RetrievalPlan(intent="followup", confidence="high", terms=["不存在的作品"]),
        decision=FactDecision(),
        lore_hits=[],
        world_selection=None,
        canon_hits=[],
        linked_texts=["昨天聊了别的事情"],
        quote_text="",
        group_context=group,
        cfg=CFG,
    )
    assert a1.subject == ""

    # 2. Peer nickname even if present in linked_texts -> rejected.
    a2 = resolve_public_anchor(
        typed_question="他多大了",
        plan=RetrievalPlan(intent="followup", confidence="high", terms=["阿强"]),
        decision=FactDecision(),
        lore_hits=[],
        world_selection=None,
        canon_hits=[],
        linked_texts=["阿强刚才说话了"],
        quote_text="",
        group_context=group,
        cfg=CFG,
    )
    assert a2.subject == ""

    # 3. Sensitive/private term -> rejected.
    a3 = resolve_public_anchor(
        typed_question="这是啥",
        plan=RetrievalPlan(intent="followup", confidence="high", terms=["我的手机号"]),
        decision=FactDecision(),
        lore_hits=[],
        world_selection=None,
        canon_hits=[],
        linked_texts=["我的手机号是保密的"],
        quote_text="",
        group_context=group,
        cfg=CFG,
    )
    assert a3.subject == ""

    # 4. Casual filler "真的吗" never triggers web lookup even with a grounded prior song.
    rt, q = _rt(
        "真的吗",
        plan=RetrievalPlan(
            intent="followup",
            confidence="medium",
            knowledge_gap=False,
            terms=["世界一可愛い私"],
        ),
        linked_texts=["当然是《世界一可愛い私》嘛！"],
    )
    assert rt.reason == "too_vague"
    assert q == ""


def test_live_qq_dm_skips_opener_nag_and_uses_compact_evidence_ledger() -> None:
    orch = ContextOrchestrator(
        budget_config=CFG.pipeline.context_budget,
        dialogue_template=ASSETS.get_prompt_template("dialogue_generator"),
        eviction_template=ASSETS.get_prompt_template("block_eviction_summarizer"),
        never_say_hard_exclude=CFG.gates.post_gate.never_say_hard_exclude,
    )
    state = ASSETS.get_initial_state("fujita_kotone", "qq_c2c_demo")
    assembled = orch.assemble(
        card=CARD,
        state=state,
        history=[],
        user_input="你的第一首歌是什么",
        time_delta=TimeDeltaInfo(elapsed_seconds=0, gap_bucket="continuous", local_time_of_day="late_night"),
        time_delta_text="深夜",
        execution_path="fast_path",
        lorebook_hits=[],
        episodic_hits=[],
        deflect_in_character=False,
        next_turn_anchor="",
        evidence_note=evidence_note(build_evidence_ledger("你的第一首歌是什么")),
        opener_avoid=["这张"],
        opener_streak="第一",
        now=NOW,
    )
    note = assembled.ephemeral_tail.split("<author_note>")[1].split("</author_note>")[0]
    assert "口癖频率纠偏" not in note
    assert "开场变化" not in note
    assert "<evidence_ledger>" not in assembled.ephemeral_tail


def test_sampling_temperature_and_max_tokens_lowered() -> None:
    dg = CFG.pipeline.sampling.dialogue_generator
    assert dg.temperature == 1.0
    assert dg.max_tokens == 512
    assert CARD.sampling_overrides is not None
    assert CARD.sampling_overrides.temperature == 0.95
