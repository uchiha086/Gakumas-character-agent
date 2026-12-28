"""R5 public lookup planning, minimal disclosure and original-language fidelity."""
from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock

import pytest
from backend.engine.layer2_context_rag.research import research_public
from backend.engine.layer2_context_rag.turn_planning import public_question
from backend.engine.shared.models import (
    FactDecision,
    ResearchBrief,
    RetrievalPlan,
    SearchHit,
    TopicContext,
)
from backend.tests.test_group_reactions import cfg, line, pack, room
from backend.tests.test_r5_integration import start
from backend.tests.test_research_followup import run, setup_case

term = "如何看待声优见面会使用本命作为to签名字的行为"
price = "你会花1760rmb去看两场星河乐团见面会并获得两张to签吗"
mixed = price + "，官方真包含两张签名票吗？"
gap = RetrievalPlan(intent="chat", confidence="medium", knowledge_gap=True)


def route(question, plan=gap, group=None):
    return public_question(question, TopicContext(), plan, group or room(), cfg)


def test_typed_event_facets_only() -> None:
    query, reason = route(term)
    assert reason == "public_info" and "本命" in query and "本名" not in query
    assert "to签" in query.lower() and "如何看待" not in query
    assert "to签" in route("签名会用本命当To签的名字，你怎么看？")[0].lower()
    assert route(price, None)[0] == ""
    for q, plan in [(price, gap), (mixed, None), ("你会去星河乐团见面会吗？票价多少？", None)]:
        query, reason = route(q, plan)
        assert reason == "public_info" and "星河乐团" in query
        assert not any(s in query for s in ("你", "1760", "两张", "会花"))
    assert not route("你会花一千买两张签名票吗？", None)[0]
    assert route("你会去这场见面会吗？官方签名权益确认了吗")[1] == "needs_entity"


@pytest.mark.parametrize("text", [
    "我朋友买了你如何评价", "你会去群友小白的见面会吗？票价是多少？",
    "你会去小青见面会吗？官方票价多少？", "别查，星河乐团见面会票价是多少",
    "你会去见面会吗？我手机号保密", "你会花钱去看我同学的见面会吗",
    "我觉得星河乐团不错，这次私聊地址是某地", "你会花1760去看两场星河乐团见面会吗？不用搜",
])
def test_no_sensitive_or_private_projection(text) -> None:
    group = room(line("昨天说的秘密", "小青"))
    assert not route(text, group=group)[0]


@pytest.mark.asyncio
async def test_retry_preserves_typed_term_rejects_homophone() -> None:
    q, _ = route(term)
    provider = AsyncMock()
    hit = SearchHit(title="活动规则", url="https://example.org/", snippet="签名规则")
    provider.research_text.side_effect = [
        ResearchBrief(summary="见面会的本名签名要求是填写真实姓名。", searched=True, sources=[hit]),
        ResearchBrief(summary="本命指最喜爱的对象，to签的署名要求按活动而定。", searched=True, sources=[hit]),
    ]
    outcome = await research_public(provider, cfg, q, date.today(), pack, FactDecision())
    queries = [call.args[0] for call in provider.research_text.call_args_list]
    assert len(set(queries)) == 2 and all("本命" in v and "本名" not in v for v in queries)
    assert [r["query"] for r in outcome.rounds] == queries
    assert "off_topic" not in provider.research_text.call_args.kwargs["context"]
    assert outcome.rounds[0]["quality"] == "off_topic" and outcome.status == "researched"


@pytest.mark.asyncio
async def test_block_mutated_literal_and_unverified_entitlement() -> None:
    app, provider = setup_case("写本名就是为了让她记住自己吧。", "你说的是本命，还是本名呀？",
                               "我肯定会去，官方已经确认两张签名票都包含在票价里了。")
    async with app.router.lifespan_context(app):
        await start(app)
        for i, question in enumerate((term, term, mixed)):
            t = await run(app, question)
            calls = [c.args[0] for c in provider.research_text.call_args_list]
            assert len(set(calls)) == 2 and len(calls) == 2
            provider.reset_mock()
            body = t["final_output"]
            if i == 0:
                assert "本命" in body and "本名就是" not in body
            if i == 1:
                assert not t["post_gate"]["evidence_gate_triggered"] and "还是本名" in body
            if i == 2:
                assert "已经确认" not in body and "我" in body
            assert t["post_gate"]["evidence_gate_triggered"] == (i != 1)


def test_semantic_hints_cannot_invent_a_group_report() -> None:
    from backend.engine.layer1_perception.group_reactions import group_reaction

    def classify(text, group, hint="report"):
        return group_reaction(text, group, cfg.gates, cfg.pipeline.conversation, hint)

    assert classify("他见到偶像一时语塞了", room()) == "reported_reaction"
    assert not classify("他怎么会紧张？", room())
    assert not classify("他手抖需要看医生吗", room())
    assert not classify("她明天参加演出", room())
    assert not classify("我刚才有点……", room(line("别人那句是，我刚才有点……", "b")), "echo")
    assert not classify("好吧……", room(line("那就这样，好吧……")), "echo")
    assert not classify("那确实有点……", room(line("可是，那确实有点……"), line("换话题了", "x")), "echo")
    assert not classify("ok真名解放", room(line("见面会用本命写to签", "other"), line("写本名吗？")), "continue")
    assert classify("那确实有点……", room(line("要是后者，那确实有点……")), "") == "finish_echo"
    assert classify("我朋友买了你如何评价", room(reply_to_is_bot=True, reply_to_excerpt="我会去一场。")) != "quote_review"


@pytest.mark.asyncio
async def test_public_rights_never_assumed_covered_by_story_overlap() -> None:
    app, provider = setup_case("换我会先看价格。", "我会先问问能写什么。")
    async with app.router.lifespan_context(app):
        await start(app)
        for q in ["你会花900元去两场晴空团演唱会吗？签名票官方真的包含合影吗？",
                  "签名会用本命当To签的名字，你怎么看？"]:
            t = await run(app, q, room(mentioned_bot=True, speaker_name="甲", force_reply=True))
            assert t["search_reason"] == "knowledge_gap"
            assert t["rag_retrieval"]["retrieval_status"]["conversation"]["story_suppressed"]
            assert not t["injected_canon_ids"]
            assert len({c.args[0] for c in provider.research_text.call_args_list}) == 2
            provider.reset_mock()


def test_preserve_event_spelling_and_distinguish_explicit_clarification() -> None:
    from backend.engine.layer2_context_rag.public_facets import public_facets
    from backend.engine.layer4_post_gate.answer_review import AnswerReview
    from backend.engine.shared.models import EvidenceLedger

    q = "你会花900元去两场林晴香音见面会吗？"
    review = AnswerReview(q, public_facets(q, cfg), "", cfg.gates)
    assert review.issue("林青香奈的见面会我会去。", EvidenceLedger(), "") == "review:subject"
    assert not review.issue("你是说林晴香音，还是林青香奈呀？", EvidenceLedger(), "")
    assert not review.issue("换我会先挑一场。", EvidenceLedger(), "")


def test_projected_amenities_and_typed_prices_are_not_interchangeable() -> None:
    from backend.engine.layer2_context_rag.public_facets import public_facets, retry_query
    from backend.engine.layer4_post_gate.answer_review import AnswerReview
    from backend.engine.shared.models import EvidenceLedger

    q = "你会花900元去两场晴空团演唱会吗？签名票官方真的包含合影吗？"
    first, reason = route(q)
    second = retry_query(first, cfg)
    for sent in [first, second]:
        assert "合影" in sent and "晴空团" in sent and "900" not in sent
    assert first != second and reason == "public_info"
    ledger = EvidenceLedger(has_web_research=True, web_state="delivered", web_quality="official_source")
    review = AnswerReview(q, public_facets(q, cfg), "", cfg.gates)
    claim = "官方已经确认签名票包含合影。"
    assert review.issue(claim, ledger, "主办方公告：签名票包含手写签名。")
    assert review.issue(claim, ledger, "官方公告：签名票不包含合影，合影另购。")
    assert not review.issue(claim, ledger, "官方公告：签名票包含合影。")
    assert not review.issue("要是签名票真包含合影，我就考虑一下。", ledger, "")
    assert review.issue("签名票确实包含合影。", EvidenceLedger(), "")
    assert not review.issue("官方还没有确认签名票包含合影。", EvidenceLedger(), "")


def test_routing_preserves_unrelated_explicit_details() -> None:
    q = "请问星河乐团演唱会什么时候开始，几点能入场？"
    assert route(q)[0] == q
    assert "入场" in route("星河乐团演唱会官方规定几点能入场？")[0]
    assert not route("你会花九百元去看我朋友的演唱会吗")[0]
    assert route("你会去星河乐团见面会吗", RetrievalPlan(
        intent="chat", confidence="high", knowledge_gap=False, speech_act="opinion")) == ("", "opinion")


@pytest.mark.asyncio
async def test_only_pass_the_benefits_covered_by_a_relevant_source() -> None:
    provider = AsyncMock()
    hit = SearchHit(title="星河乐团活动", url="https://example.org/", snippet="")
    provider.research_text.side_effect = [
        ResearchBrief(summary="星河乐团将在演唱会上演唱三首曲目。", searched=True, sources=[hit]),
        ResearchBrief(summary="星河乐团签名票包含合影。", searched=True, sources=[hit]),
    ]
    q, _ = route("你会去星河乐团演唱会吗？签名票包含合影吗？")
    outcome = await research_public(provider, cfg, q, date.today(), pack, FactDecision())
    assert [r["quality"] for r in outcome.rounds] == ["incomplete", "sourced"]


def test_report_does_not_invent_time_or_change_the_narrator() -> None:
    from backend.engine.layer2_context_rag.public_facets import PublicFacets
    from backend.engine.layer4_post_gate.answer_review import AnswerReview
    from backend.engine.shared.models import EvidenceLedger

    report = AnswerReview("她见到舞者紧张了", PublicFacets(), "reported_reaction", cfg.gates)
    assert report.issue("原来昨天又有人这样啊。", EvidenceLedger(), "") == "review:invented_reaction"
    assert not report.issue("换我上台也会紧张。", EvidenceLedger(), "")
    dated = AnswerReview("昨天她看演出激动了", PublicFacets(), "reported_reaction", cfg.gates)
    assert not dated.issue("昨天这么激动呀。", EvidenceLedger(), "")
    echo = AnswerReview("这个还真有些……", PublicFacets(), "finish_echo", cfg.gates)
    assert echo.issue("你说话怎么只说一半？然后呢？", EvidenceLedger(), "")
    assert not echo.issue("我刚才是不是故意说一半？你猜！", EvidenceLedger(), "")


@pytest.mark.parametrize("draft", [
    "900元两场……有点心动，但得看是什么日子。签名票包不包含合影，官方没白纸黑字写清楚的话我可不先替你认定哦。",
    "签名票到底包不包含合影？", "门票里有没有合照得看官方公告。", "如果买票能合影我会考虑，但我还没确认。",
    "听你这么说我有点好奇，签名票包含合影吗？",
])
def test_questions_about_perks_are_not_assertions(draft) -> None:
    from backend.engine.layer2_context_rag.public_facets import public_facets
    from backend.engine.layer4_post_gate.answer_review import AnswerReview
    from backend.engine.shared.models import EvidenceLedger

    review = AnswerReview(mixed, public_facets(mixed, cfg), "", cfg.gates)
    assert not review.issue(draft, EvidenceLedger(), "")


def test_ellipsis_does_not_authorize_out_of_context_sensory_details() -> None:
    from backend.engine.layer2_context_rag.public_facets import PublicFacets
    from backend.engine.layer4_post_gate.answer_review import AnswerReview
    from backend.engine.shared.models import EvidenceLedger

    review = AnswerReview("这个还真有些……", PublicFacets(), "finish_echo", cfg.gates)
    assert review.issue("前半段我还跟上节奏了，后半段那些台词一下子就绕进去了。", EvidenceLedger(), "")
    assert review.issue("开头的笑声我记住了！", EvidenceLedger(), "")
    assert not review.issue("我故意省了后半句，你还真接呀。", EvidenceLedger(), "")
    linked = AnswerReview("这也太有些……", PublicFacets(), "finish_echo", cfg.gates, "刚才开头的笑声，这也太有些……")
    assert not linked.issue("开头的笑声我记住了！", EvidenceLedger(), "")
