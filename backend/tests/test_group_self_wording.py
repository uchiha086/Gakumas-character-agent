"""Keep questions about the speaker's own wording scoped to the quoted sentence."""
from unittest.mock import AsyncMock, patch

import pytest
from backend.engine.layer2_context_rag.turn_planning import public_question
from backend.engine.layer3_agent_loop.reply_plan import followup_cues
from backend.engine.shared.models import ConversationUnderstanding, RetrievalPlan, TopicContext
from backend.tests.test_group_reactions import cfg, classify, line, room
from backend.tests.test_research_followup import assets, run, setup_case

statement = "刚在想老师傅们怎么拍得这么顺手，才没顾上说话嘛。"
question = "老师傅是什么意思"
quoted = room(
    line(statement, mid="delivered"), line("老师傅都来了", "other"),
    force_reply=True, mentioned_bot=True, reply_to_message_id="REFIDX_quote",
    reply_to_excerpt="[@群友] " + statement, reply_to_is_bot=True,
)
gap = RetrievalPlan(intent="clarify", speech_act="clarify", knowledge_gap=True,
                    query=question, confidence="medium", participation="engage")


@pytest.mark.asyncio
async def test_quoted_own_wording_overrides_spurious_gap_without_replacing_reply() -> None:
    draft = "我说的老师傅，就是夸他们拍得熟练呀。"
    app, provider = setup_case(draft)
    hint = ConversationUnderstanding(status="ok", plan=gap)
    message = question + "\n\n[被引用的原消息内容（以下是之前别人或你说过的话，当前发言人只是引用它）]\n- " + quoted.reply_to_excerpt
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        with patch("backend.engine.orchestrator.interpret", AsyncMock(return_value=hint)):
            trace = await run(app, message, quoted)
    provider.research_text.assert_not_awaited()
    assert trace["rag_retrieval"]["retrieval_status"]["research"]["followup"] == "self_wording"
    assert followup_cues("self_wording")[0] in trace["ephemeral_tail"]
    assert draft in trace["final_output"]
    assert "followup:term_unknown" not in trace["post_gate"]["evidence_violations"]


@pytest.mark.parametrize("text", [question, "你刚才说的「老师傅」是啥意思呀？", "这里的顺手指什么"])
def test_local_meaning_requires_the_quoted_word(text: str) -> None:
    assert classify(text, quoted) == "self_wording"
    assert public_question(text, TopicContext(), gap, quoted, cfg) == ("", "private")


@pytest.mark.parametrize("text,changes", [
    (question, {"reply_to_is_bot": False}),
    (question, {"reply_to_excerpt": ""}),
    (question, {"reply_to_excerpt": "[@老师傅] 你拍得真顺手。"}),
    (question, {"reply_to_excerpt": "刚才 [@老师傅] 拍得真顺手。"}),
    (question, {"reply_to_message_id": "x", "recent_messages": [line(statement, "external", "x")]}),
    (question, {"reply_to_message_id": "x", "recent_messages": [line("拍得真顺手", mid="x")]}),
    (question, {"fact_check_mode": True}),
    (question, {"group_scope": ""}),
    ("手艺人是什么意思", {}),
    ("AI是什么意思", {"reply_to_excerpt": "这上面写的是TRAIN哦。"}),
    ("查一下老师傅是什么意思", {}),
    ("什么是老师傅", {}),
    ("老师傅是什么梗", {}),
])
def test_no_exemption_for_third_party_quotes_or_external_questions(text, changes) -> None:
    group = quoted.model_copy(update=changes)
    assert classify(text, group) != "self_wording"
    assert public_question(text, TopicContext(), gap, group, cfg)[1] in {"public_info", "explicit"}


@pytest.mark.asyncio
async def test_unverified_quote_still_requires_evidence_for_a_definition() -> None:
    draft = "我说的老师傅，就是夸他们拍得熟练呀。"
    app, provider = setup_case(draft)
    hint = ConversationUnderstanding(status="ok", plan=gap)
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        with patch("backend.engine.orchestrator.interpret", AsyncMock(return_value=hint)):
            trace = await run(app, question, quoted.model_copy(update={"reply_to_is_bot": False}))
    assert provider.research_text.await_count
    assert trace["rag_retrieval"]["retrieval_status"]["research"]["followup"] == "term_lookup"
    assert "followup:term_unknown" in trace["post_gate"]["evidence_violations"]
    assert draft not in trace["final_output"]
