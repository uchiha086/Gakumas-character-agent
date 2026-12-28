"""End-to-end high-risk answer checks using an in-memory store and scripted output."""
from __future__ import annotations

import pytest
from backend.engine.shared.models import GroupMessageItem, ImageEvidence
from backend.tests.test_group_reactions import line, room
from backend.tests.test_r5_evidence import bad, screen
from backend.tests.test_research_followup import assets, run, setup_case


async def start(app):
    await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))


@pytest.mark.asyncio
async def test_disputed_name_never_streamed_or_stored() -> None:
    app, provider = setup_case("哦我知道！是《灰姑娘女孩》的小青，头上那只小兔子是标志。不过图太小了我也不确定。")
    async with app.router.lifespan_context(app):
        await start(app)
        im = ImageEvidence(visual=screen, research=bad, research_status="searched")
        events = [e async for e in app.state.orchestrator.run_turn_stream(
            session_id="case", user_input="这个是谁", group_context=room(force_reply=True), attachments=[im])]
        await app.state.orchestrator.async_queue.drain_session("case")
        trace = next(e.data for e in events if e.event == "trace_complete")
        assert not provider.research_text.called
        assert trace["image_research_drop_reason"] == "conflict"
        assert "月村手毬" not in trace["ephemeral_tail"]
        assert "粉色" in trace["final_output"] and "小青" not in trace["final_output"]
        for ev in events:
            if ev.event in {"token", "message_replace", "bubbles"}:
                assert "小青" not in str(ev.data)
        assert all("小青" not in row.content for row in await app.state.store.get_messages("case", from_turn=0))


def statements(**kwargs):
    return room(
        GroupMessageItem(speaker_id="p", speaker_name="同名", content="腿硬了 （引用：那个广告）"),
        GroupMessageItem(speaker_id="p", speaker_name="旧名", content="这个好甜"),
        GroupMessageItem(speaker_id="q", speaker_name="同名", content="如何评价广告"),
        line("刚才在说什么呢。"), line("今晚去露营", "r"),
        mentioned_names=["同名"], force_reply=True, **kwargs)


@pytest.mark.asyncio
async def test_mention_limits_native_history_and_corrects_foreign_claim() -> None:
    app, provider = setup_case("腿硬了真是的，不过那句广告我没看懂。", "他好像提到了露营。", "那句腿硬了还挺逗。")
    async with app.router.lifespan_context(app):
        await start(app)
        for i, gr in enumerate([statements(), statements(mentioned_ids=["p"]), statements(mentioned_ids=["p"])]):
            t = await run(app, "如何评价<@!p> 最近的发言", gr)
            audit = t["rag_retrieval"]["retrieval_status"]["group_focus"]
            assert audit["speaker_scope"] == "id" and audit["source_indices"] == [0, 1]
            assert "广告" not in t["final_output"] and "露营" not in t["final_output"]
            assert ("这个好甜" if i == 1 else "腿硬了") in t["final_output"]
            assert t["post_gate"]["evidence_gate_triggered"] == (i < 2)
        assert not provider.research_text.called


@pytest.mark.asyncio
async def test_missing_or_ambiguous_member_does_not_borrow_another_voice() -> None:
    app, provider = setup_case("他说要露营。", "他说要露营。")
    async with app.router.lifespan_context(app):
        await start(app)
        for gr in (statements(), statements(mentioned_ids=["absent"])):
            t = await run(app, "如何评价最近的发言", gr)
            audit = t["rag_retrieval"]["retrieval_status"]["group_focus"]
            assert not audit["delivered"] and "露营" not in t["final_output"]
        assert not provider.research_text.called


@pytest.mark.asyncio
async def test_report_callback_correction_and_peer_quote() -> None:
    app, provider = setup_case(
        "要么是紧张要么是犯迷糊。", "腿真的软下来了，那场面还挺好笑的吧。",
        "紧张得手心都出汗了吧。", "哈哈，自己先招了呀。",
    )
    first = "他见女声优腿软了"
    group = room(line("他做什么了？"), reply_to_is_bot=True, reply_to_excerpt="他做什么了？")
    cases = [
        (first, group, "reported_reaction"),
        ("那确实有点……", room(line(first, "b"), line("要是后者，那确实有点……")), "finish_echo"),
        ("ok真名解放", room(line("见面会用本命作为to签名字", "b"), line("写本名吗？")), "term_followup"),
        ("如何评价", room(reply_to_is_bot=False, reply_to_excerpt="我再也不嘴硬自己不看演出了"), "quote_review"),
    ]
    async with app.router.lifespan_context(app):
        await start(app)
        for i, (q, gr, expected) in enumerate(cases):
            t = await run(app, q, gr.model_copy(update={"force_reply": True}))
            assert t["rag_retrieval"]["retrieval_status"]["research"]["followup"] == expected
            assert t["post_gate"]["evidence_gate_triggered"] == (i < 3)
            assert "followup:" not in t["final_output"] and "review:" not in t["final_output"]
            assert not any(s in t["final_output"] for s in ["犯迷糊", "场面还挺好笑", "手心都出汗"])
        assert not provider.research_text.called


@pytest.mark.asyncio
async def test_screenshot_review_requires_real_quotation_and_never_searches_filler() -> None:
    from unittest.mock import AsyncMock, patch

    from backend.engine.shared.models import ConversationUnderstanding, RetrievalPlan

    app, provider = setup_case("最后那句自认流云真有意思。", "这人准备了好久的话，见面一下就全忘了，也太有画面感了。")
    screen = ImageEvidence(origin="quote", visual="截图，有活动立牌和卡片。\n正文：见到她，准备好的话全忘了。好紧张。")
    hint = ConversationUnderstanding(status="ok", plan=RetrievalPlan(intent="chat", knowledge_gap=True))
    async with app.router.lifespan_context(app):
        await start(app)
        with patch("backend.engine.orchestrator.interpret", AsyncMock(return_value=hint)):
            for i in range(2):
                t = await run(app, "如何评价", room(force_reply=True), [screen])
                assert not provider.research_text.called
                assert "流云" not in t["final_output"] and "忘" in t["final_output"]
                assert t["post_gate"]["evidence_gate_triggered"] == (i == 0)


def test_paraphrased_foreign_subject_is_not_attributed_to_target() -> None:
    from backend.engine.layer1_perception.group_focus import group_focus
    from backend.engine.layer1_perception.speaker_scope import speaker_scope
    from backend.engine.layer4_post_gate.evidence_gate import group_violations

    cfg = assets.get_config()
    question = "评价最近的发言"
    for last in ("雨伞像风帆一样", "演出票没退"):
        gr = room(line(last, "p"), line("我退了演出票", "q"), mentioned_names=["小禾"], mentioned_ids=["p"])
        scope = speaker_scope(question, question, gr, cfg)
        focus = group_focus(question, scope.view(gr), cfg, scope)
        assert not group_violations("雨伞像风帆一样，还挺形象。", focus, [0], cfg.gates)
        draft = "这句我记得。可是演出票到底为什么要退？"
        assert bool(group_violations(draft, focus, [0], cfg.gates)) == ("演出票" not in last)
