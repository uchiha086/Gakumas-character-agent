"""Regression cases for review decisions, presentation and stored history."""
import pytest
from backend.engine.layer1_perception.group_focus import GroupFocus
from backend.engine.layer2_context_rag.public_facets import PublicFacets
from backend.engine.layer4_post_gate.answer_review import AnswerReview
from backend.engine.layer4_post_gate.evidence_gate import build_evidence_ledger
from backend.engine.layer4_post_gate.reply_review import ReplyReview
from backend.engine.shared.models import ConversationState, ImageEvidence, PostGateMetrics
from backend.tests.test_research_followup import assets, room, setup_case


def _review(question: str = "找不到她了", action: str = "") -> ReplyReview:
    cfg = assets.get_config()
    return ReplyReview(
        cfg, build_evidence_ledger(question, attachments=[]), ConversationState(),
        AnswerReview(question, PublicFacets(), action, cfg.gates), GroupFocus(), [],
    )


def test_plain_group_text_has_no_image_fallback() -> None:
    review = _review()
    assert not review.check_stream
    answer = "她可能看到了，只是一时不知道怎么回。"
    assert review.finish(answer) == answer
    assert review.decision == "pass"
    assert "看不到图" not in _review().finish("我看见这张图了。")
    assert "看不到图" in _review("图里有什么？").finish("我看见这张图了。")


def test_legacy_replacement_is_not_labeled_as_a_pass() -> None:
    assert PostGateMetrics.model_validate({"used_fallback": True}).decision == "legacy"


@pytest.mark.parametrize("draft", ["图里是什么来着？", "图里说的是什么呀？", "你刚才有发图吗？"])
def test_asking_for_clarification_is_not_claiming_vision(draft: str) -> None:
    review = _review()
    assert review.finish(draft) == draft
    assert "image" in _review()._facts(draft + "我看到了你发的图片。", final=True)


@pytest.mark.parametrize("draft", ["这不一定是她呀。", "这张不确定是哪位。", "这就是你刚提到的那个人吗？"])
def test_negation_is_not_an_identity_assertion(draft: str) -> None:
    review = _review()
    review.ledger = build_evidence_ledger("这是谁", attachments=[ImageEvidence(visual="粉发，蓝眸")])
    review.ledger.decision.identity_question = True
    review.ledger.decision.identity = "unresolved"
    assert review.finish(draft) == draft
    assert "identity:uncertain" in review._facts(draft + "这肯定是她。", final=True)


@pytest.mark.parametrize("action,draft", [
    ("wish", "愿你一出场就把全场镇住！"),
    ("congratulate", "给你撒花！"),
    ("finish_echo", "你说话怎么只说一半？然后呢？"),
])
def test_quality_signals_do_not_outvote_facts(action: str, draft: str) -> None:
    review = _review(action=action)
    review.state.repeated = [draft[:3]]
    assert not review.withhold(draft)
    assert review.finish(draft) == draft
    assert review.decision == "observe" and not review.hits
    assert len(review.observations) == 2


@pytest.mark.parametrize("action,draft", [
    ("failed_format", "这个格式我打不开，换成截图行吗？"),
    ("previous_not_searched", "我刚才没去查，你想知道哪一项？"),
    ("term_lookup", "这个说法我不确定，能再说说吗？"),
])
def test_correct_status_is_not_replaced(action: str, draft: str) -> None:
    review = _review(action=action)
    assert review.finish(draft) == draft
    assert review.decision == "pass"


def test_repair_does_not_leave_an_unsupported_result() -> None:
    review = _review()
    assert review.finish("先别急呀。我刚查了官网。明天八点开场。") == "先别急呀。"
    assert review.decision == "repair" and review.hits == ["web"]
    other = _review()
    assert "八点" not in other.finish("我刚查了官网。明天八点开场。")
    assert other.decision == "replace"
    assert "八点" not in _review().finish("明天八点开场。我刚刚查了官网。")


@pytest.mark.asyncio
async def test_repaired_bubbles_match_trace_and_storage() -> None:
    app, _ = setup_case("给她一点时间吧。我看到你发的图片了。别急着连发消息啦。")
    expected = "给她一点时间吧。别急着连发消息啦。"
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        engine = app.state.orchestrator
        events = [e async for e in engine.run_turn_stream(
            session_id="case", user_input="找她半天也不回我", group_context=room, attachments=[])]
        await engine.async_queue.drain_session("case")
        trace = next(e.data for e in events if e.event == "trace_complete")
        assert trace["post_gate"]["decision"] == "repair"
        assert not trace["post_gate"]["used_fallback"]
        assert trace["final_output"] == expected
        assert [e.data["final_text"] for e in events if e.event == "message_replace"][-1] == expected
        bubbles = next(e.data["bubbles"] for e in events if e.event == "bubbles")
        assert "".join(b["text"] for b in bubbles) == expected
        messages = await app.state.store.get_messages("case", from_turn=0)
        assert messages[-1].content.endswith(expected)


@pytest.mark.asyncio
async def test_conversational_hedge_is_not_retried() -> None:
    draft = "这个还真不好说，等她自己开口再听听她是怎么想的吧。"
    app, _ = setup_case(draft)
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        engine = app.state.orchestrator
        events = [e async for e in engine.run_turn_stream(
            session_id="case", user_input="你觉得她还会来找我吗", group_context=room)]
        await engine.async_queue.drain_session("case")
        trace = next(e.data for e in events if e.event == "trace_complete")
        assert trace["final_output"] == draft
        assert "quality:empty_evasion" in trace["post_gate"]["observations"]
        assert not any(e.event in {"message_replace", "gate_retry"} for e in events)


@pytest.mark.asyncio
async def test_private_single_title_repair_respects_experiment_and_history():
    draft = ("标题啊，那得来点自嘲的。\n「一整首歌憋到最后只炸了一秒」？还是「这段走调是从第二段开始的」"
             "——搞得像个认真的作品解说，哈哈哈。\n你觉得哪个更像你那一秒的感觉？")
    expected = "「一整首歌憋到最后只炸了一秒」"
    app, _ = setup_case(draft)
    async with app.router.lifespan_context(app):
        cfg = app.state.assets.get_config().pipeline.context_budget.voice_anchor_rag
        cfg.private_library, cfg.private_selective, cfg.private_rhythm = "reviewed", True, True
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        engine = app.state.orchestrator
        events = [e async for e in engine.run_turn_stream(
            session_id="case", user_input="那我想给这段经历起个搞笑的标题，帮我想一个，别提我朋友。")]
        await engine.async_queue.drain_session("case")
        trace = next(e.data for e in events if e.event == "trace_complete")
        assert trace["final_output"] == expected
        assert trace["post_gate"]["decision"] == "repair"
        assert not trace["post_gate"]["used_fallback"]
        assert not trace["post_gate"]["evidence_violations"]
        assert [e.data["final_text"] for e in events if e.event == "message_replace"][-1] == expected
        bubbles = next(e.data["bubbles"] for e in events if e.event == "bubbles")
        assert "".join(b["text"] for b in bubbles) == expected
        messages = await app.state.store.get_messages("case", from_turn=0)
        assert messages[-1].content.endswith(expected)


@pytest.mark.parametrize(("question", "draft"), [
    ("帮我想两个标题", "「小星星」还是「大星星」？"),
    ("想一个标题，解释为什么", "「小星星」还是「大星星」？"),
    ("想一个标题", "你是问「小星星」还是「大星星」这两首歌？"),
    ("想一个标题", "「小星星」和「大星星」的故事"),
    ("想一个标题", "「小星星」还是「大星星」？我选后者。"),
    ("想一个标题", "普通标题，没有引号"),
    ("想一个标题，别提朋友", "「朋友来了」还是「大星星」？"),
    ("想一个标题", "「小星星」还是「大星星」还是「第三颗星」？"),
])
def test_unclear_title_is_not_trimmed(question, draft):
    review = _review(question)
    review.private_deliverable = True
    assert review.finish(draft) == draft
    assert not review.hits


def test_title_repair_requires_explicit_opt_in():
    raw = "「第一句」还是「第二句」？"
    assert _review("想一个标题").finish(raw) == raw
