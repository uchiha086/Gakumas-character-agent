"""Offline regressions for multi-turn quote chains, lyric/verbatim lookup, shopping gate, and no-bluff cue."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer1_perception.group_thread import select_group_thread
from backend.engine.layer1_perception.understanding import select_topic
from backend.engine.layer2_context_rag.public_anchor import resolve_public_anchor
from backend.engine.layer2_context_rag.web_retriever import (
    EXACT_VERBATIM_RE,
    is_kb_covered,
    should_auto_knowledge_lookup,
)
from backend.engine.shared.models import (
    CanonEpisode,
    FactDecision,
    GroupContext,
    GroupMessageItem,
    LorebookEntry,
)
from backend.engine.shared.turn_budget import TurnDeadline
from backend.engine.turn_research import ResearchTurn
from backend.tests.conftest import REPO_ROOT

ASSETS = FileSystemAssetProvider(REPO_ROOT)
CFG = ASSETS.get_config()
NOW = datetime(2026, 12, 29, 0, 12, 32, tzinfo=UTC)


def _msg(
    idx_sec_ago: int,
    speaker_id: str,
    speaker_name: str,
    content: str,
    *,
    message_id: str = "",
    msg_idx: str = "",
    reply_to_message_id: str = "",
    is_bot: bool = False,
    authored_by_self: bool = False,
) -> GroupMessageItem:
    return GroupMessageItem(
        speaker_id=speaker_id,
        speaker_name=speaker_name,
        content=content,
        timestamp=(NOW - timedelta(seconds=idx_sec_ago)).isoformat(),
        message_id=message_id,
        msg_idx=msg_idx,
        reply_to_message_id=reply_to_message_id,
        is_bot=is_bot,
        authored_by_self=authored_by_self,
    )


def test_multiturn_quote_chain_keeps_original_song_and_inline_quote_anchor() -> None:
    rows = [
        _msg(160, "u_owner", "甲", "你最喜欢你自己的哪首歌", message_id="m_24", msg_idx="idx_24"),
        _msg(
            157, "bot_self", "藤田琴音",
            "《世界一可愛い私》！唱这首的时候我最敢大声讲自己可爱。",
            message_id="m_25", reply_to_message_id="m_24", is_bot=True, authored_by_self=True,
        ),
        _msg(49, "u_peer", "乙", "我最喜欢神かわいい", message_id="m_37", msg_idx="idx_37"),
        _msg(
            46, "bot_self", "藤田琴音",
            "诶，乙也喜欢这首呀？唱到「神かわいい」那句我自己都忍不住笑。",
            message_id="m_38", reply_to_message_id="m_37", is_bot=True, authored_by_self=True,
        ),
        _msg(
            36, "u_sion", "丙",
            "这首歌的第一句歌词知道吗 （引用：[@甲] 《世界一可愛い私》！唱这首的时候我最敢大声讲自己可爱。）",
            message_id="m_41", msg_idx="idx_41", reply_to_message_id="REFIDX_UNMAPPED",
        ),
        _msg(
            33, "bot_self", "藤田琴音",
            "第一句呀……当然知道，不过先考考你，看你记得几分。",
            message_id="m_43", reply_to_message_id="m_41", is_bot=True, authored_by_self=True,
        ),
    ]
    group = GroupContext(
        mode="group",
        speaker_id="u_sion",
        speaker_name="丙",
        reply_to_message_id="REFIDX_UNMAPPED_43",
        reply_to_excerpt="[@丙] 第一句呀……当然知道，不过先考考你，看你记得几分。",
        reply_to_is_bot=True,
        recent_messages=rows,
    )
    thread = select_group_thread("我记得，你要是回答出来我给你奖学金", group, NOW, CFG, preferred=[])
    # Chain recovers [5] (m_43) -> [4] (m_41) -> [1] (m_25 《世界一可愛い私》).
    assert 5 in thread.anchors
    assert 4 in thread.anchors
    assert 1 in thread.anchors
    assert 1 in thread.indices

    topic_ctx = select_topic("我记得，你要是回答出来我给你奖学金", group, NOW, CFG)
    joined = "\n".join(topic_ctx.history)
    assert "世界一可愛い私" in joined


def test_understanding_history_preserves_inline_quote_when_parent_unlinked() -> None:
    rows = [
        _msg(
            20, "u_sion", "丙",
            "这首歌的第一句歌词知道吗 （引用：[@甲] 《世界一可愛い私》！唱这首的时候我最敢大声讲自己可爱。）",
            message_id="m_41", reply_to_message_id="missing_id",
        ),
    ]
    group = GroupContext(mode="group", speaker_id="u_sion", speaker_name="丙", recent_messages=rows)
    ctx = select_topic("你确定吗", group, NOW, CFG)
    assert len(ctx.history) == 1
    assert "引用：" in ctx.history[0]
    assert "世界一可愛い私" in ctx.history[0]


def test_verbatim_lyric_question_bypasses_no_intent_and_negative_kb_disclaimer() -> None:
    lore = LorebookEntry(
        id="lore_song_demo",
        title="1st个人曲《世界一可愛い私》",
        triggers=["世界一可愛い私", "世界第一可爱"],
        content="演唱：示例角色，作词作曲：示例作者。不要编造或默写未提供的歌词。",
    )
    canon = CanonEpisode(
        id="ep_demo",
        story_id="s_demo",
        story_category="idol",
        title="收到专属独唱曲",
        summary="示例角色第一次收到专属单曲《世界一可愛い私》并感到开心。",
        keywords=["世界一可愛い私", "独唱曲"],
    )
    assert not is_kb_covered(
        "世界一可愛い私的第一句歌词知道吗", [lore], None, min_shared_bigrams=2, canon_hits=[canon]
    )
    reason, q, _ = should_auto_knowledge_lookup(
        "这首歌的第一句歌词知道吗", CFG, [lore], None, canon_hits=[canon]
    )
    assert reason == "knowledge_gap"
    assert "这首歌的第一句歌词知道吗" in q

    # Understanding knowledge_gap=True also unlocks lookup without a question mark.
    reason2, q2, _ = should_auto_knowledge_lookup(
        "想听那首曲子的开头词", CFG, [lore], None, canon_hits=[canon], knowledge_gap=True
    )
    assert reason2 == "knowledge_gap"
    assert q2

    # Negative disclaimer does NOT block when query asks for exact lyrics.
    assert EXACT_VERBATIM_RE.search("《世界一可愛い私》的第一句歌词是什么")


def test_research_turn_extracts_quoted_public_title_without_leaking_nicknames() -> None:
    quote = "[@Sion] 《世界一可愛い私》！唱这首的时候我最敢大声讲自己可爱。"
    anchor = resolve_public_anchor(
        typed_question="这首歌的第一句歌词知道吗",
        plan=None,
        decision=FactDecision(),
        lore_hits=[],
        world_selection=None,
        canon_hits=[],
        linked_texts=[],
        quote_text=quote,
        group_context=None,
        cfg=CFG,
    )
    assert anchor.subject == "世界一可愛い私"
    rt = ResearchTurn(
        cfg=CFG,
        provider=None,
        external=None,
        today=NOW.date(),
        deadline=TurnDeadline(10.0, 2.0),
        decision=FactDecision(),
        typed="这首歌的第一句歌词知道吗",
        question="这首歌的第一句歌词知道吗",
        hint="",
        safety_text="这首歌的第一句歌词知道吗",
        phatic=False,
        deflected=False,
        sampled=False,
        image=False,
        projected=False,
        action="",
        evidence_route="semantic",
        knowledge_gap=True,
        quote_text=quote,
    )
    q = rt._after_local([], None, [], local_event=False, correction=False, semantic="")  # type: ignore[arg-type]
    assert q
    assert rt._resolved_entity == "世界一可愛い私"
    assert "世界一可愛い私" in q
    assert "Sion" not in q


def test_scholarship_followup_does_not_suppress_lore_or_canon() -> None:
    import re

    from backend.engine.shared.models import ConversationState

    # Simulate conversation.shopping=True triggered by "奖学金" during a quote followup.
    conv = ConversationState(intent="followup", shopping=True)
    quote_context = "[@Sion] 第一句呀……当然知道，不过先考考你，看你记得几分。"
    topic_inherited = True
    understanding_topic = "《世界一可愛い私》第一句歌词 《世界一可愛い私》第一句歌词是什么"
    shopping_only = (
        conv.shopping
        and not quote_context
        and conv.intent != "followup"
        and not topic_inherited
        and (not understanding_topic or bool(re.search(CFG.gates.price_context, understanding_topic)))
    )
    assert shopping_only is False


def test_understanding_search_keywords_grounding_and_assistant_hallucination_block() -> None:
    from backend.engine.layer1_perception.understanding import select_topic
    from backend.engine.layer2_context_rag.public_anchor import (
        resolve_search_keywords,
        select_linked_public_texts,
    )
    from backend.engine.layer2_context_rag.turn_planning import public_question
    from backend.engine.layer2_context_rag.web_retriever import definition_subject
    from backend.engine.shared.models import RetrievalPlan, TopicContext

    world_pack = ASSETS.get_world_canon()

    # Scenario A (#11): canon-labeled lyric query must NOT be blocked as local_event.
    q11 = "那个……ことね，「究極レベル！世界一じゃ足りない？」接下来是什么呀？"
    plan11 = RetrievalPlan(
        intent="canon",
        knowledge_gap=True,
        search_kind="lyrics",
        search_keywords=["学園アイドルマスター", "藤田ことね", "究極レベル 世界一じゃ足りない", "歌詞"],
        confidence="medium",
    )
    planned_q, hint = public_question(q11, TopicContext(), plan11, None, CFG)
    assert hint == "public_info"
    assert planned_q
    rt11 = ResearchTurn(
        cfg=CFG,
        provider=None,
        external=None,
        today=NOW.date(),
        deadline=TurnDeadline(10.0, 2.0),
        decision=FactDecision(),
        typed=q11,
        question=planned_q,
        hint=hint,
        safety_text=q11,
        phatic=False,
        deflected=False,
        sampled=False,
        image=False,
        projected=False,
        action="",
        evidence_route="semantic",
        knowledge_gap=True,
        character_name="藤田琴音",
        understanding_plan=plan11,
    )
    out_q = rt11._after_local([], None, [], local_event=False, correction=False, semantic="", pack=world_pack)  # type: ignore[arg-type]
    assert "藤田ことね" in out_q
    assert "究極レベル 世界一じゃ足りない" in out_q
    assert "歌詞" in out_q
    assert len(out_q) <= CFG.pipeline.web_search.external_query_max_chars

    # Scenario B (#13): "下一句是什么" must never become definition_subject / term_lookup,
    # and assistant's hallucinated title from prior turn must not enter linked_texts or keywords.
    assert definition_subject("下一句是什么", CFG) == ""
    rows = [
        _msg(20, "u_sion", "Sion", "世界一じゃ足りない？髪かわいい！", message_id="m1"),
        _msg(
            10, "bot_self", "藤田琴音",
            "诶，《究極レベル！世界一じゃ足りない？》？……这首歌我还真没听过呢。",
            message_id="m2", is_bot=True, authored_by_self=True,
        ),
    ]
    grp = GroupContext(mode="group", speaker_id="u_sion", speaker_name="Sion", recent_messages=rows)
    tctx = select_topic("下一句是什么", grp, NOW, CFG)
    plan13 = RetrievalPlan(
        intent="followup",
        knowledge_gap=True,
        search_kind="lyrics",
        search_keywords=["Sion", "俺だけレベルMAX", "秘密密码", "世界一じゃ足りない", "歌詞"],
        links=[0, 1],
        confidence="medium",
    )
    linked = select_linked_public_texts(
        understanding_plan=plan13, topic_history=tctx.history, history=[], is_group=True
    )
    assert any("世界一じゃ足りない" in line for line in linked)
    assert not any("這首歌" in line or "这首歌我还真没听过" in line for line in linked)
    kw_q, _ = resolve_search_keywords(
        typed_question="下一句是什么",
        plan=plan13,
        pack=world_pack,
        character_name="藤田琴音",
        lore_hits=[],
        world_selection=None,
        canon_hits=[],
        linked_texts=linked,
        quote_text="",
        group_context=grp,
        cfg=CFG,
        search_kind="lyrics",
    )
    assert "Sion" not in kw_q
    assert "俺だけレベルMAX" not in kw_q
    assert "秘密密码" not in kw_q
    assert "世界一じゃ足りない" in kw_q
    assert "歌詞" in kw_q

    # Scenario C (#8): "你能唱两句吗" with pack-grounded song title.
    lore_song = LorebookEntry(
        id="lore_song_sekaiichi",
        title="1st个人曲《世界一可愛い私》",
        triggers=["世界一可愛い私"],
        content="演唱：藤田ことね。",
    )
    plan8 = RetrievalPlan(
        intent="followup",
        knowledge_gap=True,
        search_kind="lyrics",
        search_keywords=["藤田ことね", "世界一可愛い私", "歌詞"],
        confidence="high",
    )
    kw_q8, primary8 = resolve_search_keywords(
        typed_question="你能唱两句吗",
        plan=plan8,
        pack=world_pack,
        character_name="藤田琴音",
        lore_hits=[lore_song],
        world_selection=None,
        canon_hits=[],
        linked_texts=[],
        quote_text="",
        group_context=None,
        cfg=CFG,
        search_kind="lyrics",
    )
    assert kw_q8 == "藤田ことね 世界一可愛い私 歌詞"
    assert primary8 == "世界一可愛い私"


@pytest.mark.asyncio
async def test_lyrics_research_rejects_discography_only_and_retries_with_lyrics_keyword() -> None:
    from backend.engine.layer2_context_rag.research import research_public
    from backend.engine.shared.models import ResearchBrief, SearchHit

    class _FakeResearchClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        async def research_text(self, query: str, *, context: str = "") -> ResearchBrief:
            self.calls.append((query, context))
            if len(self.calls) == 1:
                return ResearchBrief(
                    searched=True,
                    summary="DISCOGRAPHY 世界一可愛い私 2024.05.16 収録内容",
                    sources=[
                        SearchHit(
                            title="世界一可愛い私 | 学園アイドルマスター",
                            url="https://gakuen-label.idolmaster-official.jp/discography/2zxpauv9qp",
                            snippet="2024.05.16",
                        )
                    ],
                )
            return ResearchBrief(
                searched=True,
                summary="《神かわいい》是藤田ことね的个人曲，开头歌词「究極レベル！世界一じゃ足りない？神かわいい！」",
                sources=[
                    SearchHit(
                        title="神かわいい 歌詞",
                        url="https://example.jp/lyrics/kamikawaii",
                        snippet="究極レベル！世界一じゃ足りない？神かわいい！",
                    )
                ],
            )

    client = _FakeResearchClient()
    outcome = await research_public(
        client,  # type: ignore[arg-type]
        CFG,
        "藤田ことね 究極レベル 世界一じゃ足りない",
        NOW.date(),
        ASSETS.get_world_canon(),
        FactDecision(),
        search_kind="lyrics",
    )
    assert len(client.calls) == 2
    assert outcome.rounds[0]["quality"] == "incomplete"
    assert "歌詞" in client.calls[1][0]
    assert "歌词" in client.calls[1][1] or "歌詞" in client.calls[1][1]
    assert outcome.status == "researched"
    assert "神かわいい" in outcome.brief.summary


@pytest.mark.asyncio
async def test_weather_word_in_lyric_followup_does_not_trip_no_trigger() -> None:
    import time

    from backend.engine.shared.models import (
        ResearchBrief,
        RetrievalPlan,
        SearchHit,
        WorldCanonSelection,
    )

    class _FakeResearchClient:
        def __init__(self) -> None:
            self.queries: list[str] = []

        async def research_text(self, query: str, *, context: str = "") -> ResearchBrief:
            self.queries.append(query)
            return ResearchBrief(
                searched=True,
                summary="《Yellow Big Bang！》相关歌词「窓の外の天気」接下一句。",
                sources=[
                    SearchHit(
                        title="Yellow Big Bang！ 歌詞",
                        url="https://example.jp/lyrics/ybb",
                        snippet="窓の外の天気",
                    )
                ],
            )

    ext = _FakeResearchClient()
    rt = ResearchTurn(
        cfg=CFG,
        provider=None,
        external=ext,  # type: ignore[arg-type]
        today=NOW.date(),
        deadline=TurnDeadline(time.monotonic() + 10.0, 2.0),
        decision=FactDecision(),
        typed="窗外的天气下一句是什么",
        question="窗外的天气下一句是什么",
        hint="public_info",
        safety_text="窗外的天气下一句是什么",
        phatic=False,
        deflected=False,
        sampled=False,
        image=False,
        projected=False,
        action="",
        evidence_route="semantic",
        knowledge_gap=True,
        character_name="藤田琴音",
        understanding_plan=RetrievalPlan(
            intent="followup",
            knowledge_gap=True,
            search_kind="lyrics",
            search_keywords=["藤田ことね", "Yellow Big Bang！", "窗外的天气", "歌詞"],
            confidence="medium",
        ),
    )
    p_status, _ = await rt.parallel()
    assert p_status == "not_requested"
    assert rt.reason == ""  # Must NOT be poisoned to "no_trigger"

    c_status, c_sources = await rt.complete(
        p_status, [], ASSETS.get_world_canon(), [], WorldCanonSelection(), [],
        local_event=False, correction=False, semantic="",
    )
    assert c_status == "researched"
    assert c_sources
    assert ext.queries


def test_metadata_only_song_lore_never_blocks_lyrics_or_singing_lookup() -> None:
    from backend.engine.shared.models import RetrievalPlan

    lore_ybb = LorebookEntry(
        id="lore_song_ybb",
        title="2nd个人曲《Yellow Big Bang！》",
        triggers=["Yellow Big Bang！", "第二首个人曲"],
        content="演唱：藤田ことね，作词：某作词，作曲：某作曲。",  # No disclaimer text, no lyrics.
    )
    # #5: "Yellow Big Bang！的第一句是什么" must NOT be marked kb_covered.
    assert not is_kb_covered("Yellow Big Bang！的第一句是什么", [lore_ybb], None, min_shared_bigrams=2)
    reason, q, _ = should_auto_knowledge_lookup(
        "Yellow Big Bang！的第一句是什么",
        CFG,
        [lore_ybb],
        None,
        knowledge_gap=True,
        search_kind="lyrics",
    )
    assert reason == "knowledge_gap" and q

    # A social performance request with no factual gap does not authorize a web lookup.
    world_pack = ASSETS.get_world_canon()
    for text in ("能给我唱两句吗", "唱两句"):
        rt = ResearchTurn(
            cfg=CFG,
            provider=None,
            external=None,
            today=NOW.date(),
            deadline=TurnDeadline(10.0, 2.0),
            decision=FactDecision(),
            typed=text,
            question=text,
            hint="",
            safety_text=text,
            phatic=False,
            deflected=False,
            sampled=False,
            image=False,
            projected=False,
            action="",
            evidence_route="semantic",
            knowledge_gap=False,
            character_name="藤田琴音",
            understanding_plan=RetrievalPlan(
                intent="chat",
                knowledge_gap=False,
                confidence="medium",
            ),
        )
        out_q = rt._after_local(
            [lore_ybb], None, [], local_event=False, correction=False, semantic="", pack=world_pack,  # type: ignore[arg-type]
        )
        assert rt.reason == "performance", text
        assert out_q == ""
