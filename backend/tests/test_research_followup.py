"""Conversation-level regression probes for the public search and encouragement paths."""
import re
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.message_content import ImageRef, ParsedQQMessage, attachment_evidence
from backend.adapters.qq_bot.vision_caption import VisionCaptioner
from backend.app.main import create_app
from backend.engine.layer1_perception.research_followup import image_statuses
from backend.engine.layer4_post_gate.research_followup import followup_issue
from backend.engine.shared.models import (
    EvidenceLedger,
    GroupContext,
    ImageEvidence,
    ResearchBrief,
    SearchHit,
)
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient

assets = FileSystemAssetProvider(REPO_ROOT)
now = datetime.now(UTC)
room = GroupContext(mode="group", group_scope="room", speaker_id="a", speaker_name="群员甲", force_reply=True)
subject = "测试乐团"
title = subject + "マカオファンミーティング"


async def run(app, question, group=room, attachments=None, when=now):
    events = [e async for e in app.state.orchestrator.run_turn_stream(
        session_id="case", user_input=question, group_context=group, attachments=attachments, now=when)]
    await app.state.orchestrator.async_queue.drain_session("case")
    return next(e.data for e in events if e.event == "trace_complete")


def setup_case(*answers):
    provider = AsyncMock()
    provider.research_text.return_value = ResearchBrief(
        searched=True, summary="无法核实", sources=[SearchHit(title="节目", url="https://example.org/", snippet="")])
    llm = ScriptedLLMClient(responses=[["[expr:neutral]" + s] for s in answers])
    return create_app(db_path=":memory:", llm_client=llm, embedding_provider=FakeEmbeddingProvider(),
                      external_research=provider), provider


@pytest.mark.asyncio
async def test_followup_research_and_denial() -> None:
    app, provider = setup_case("我也没去查活动安排。", "那是粉丝见面会。")
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        first = await run(app, "今天测试乐团有什么活动吗")
        assert provider.research_text.call_count == 2
        assert "没去查" not in first["final_output"]
        provider.reset_mock()
        second = await run(app, title)
        assert 0 < provider.research_text.call_count <= 2
        assert second["search_mode"] == "public_followup"
        assert all(call.args[0] == title for call in provider.research_text.call_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("changes,delay,caption", [
    ({"speaker_id":"b"}, 0, title), ({"group_scope":"other"}, 0, title),
    ({}, 3600, title), ({}, 0, "另一个人マカオファンミーティング"),
    ({}, 0, "不要联网，" + title), ({}, 0, "群员甲" + title),
])
async def test_no_cross_scope_retry(changes, delay, caption) -> None:
    app, provider = setup_case("没核实到。", "好呀。")
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        await run(app, "今天测试乐团有什么活动吗")
        provider.reset_mock()
        await run(app, caption, room.model_copy(update=changes), when=now + timedelta(seconds=delay))
        provider.research_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_photo_and_challenge() -> None:
    cap = VisionCaptioner(api_key="test", web_research_enabled=True)
    try:
        with patch.object(cap, "_stage1", AsyncMock(return_value=("照片", {"类型":"照片"}, "data"))):
            values = await cap.describe_many_with_status([("图", "image")])
            assert values == [("照片", "skipped_photo")]
    finally:
        await cap.aclose()
    images = attachment_evidence(ParsedQQMessage(images=[ImageRef("", "quote")]), ["照片"], ["skipped_photo"])
    app, provider = setup_case("不确定。", "我看到这张图了。")
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        await run(app, "这是谁", attachments=images)
        second = await run(app, "感觉根本没去搜啊")
        assert "上张" in second["final_output"] and "没有" in second["final_output"]
        assert not second["has_image"] and not second["has_web_research"]
        provider.research_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_encouragement_is_not_a_claim_about_attendees() -> None:
    app, provider = setup_case("加油呀！不过时间地点都没弄清楚就出发，真没问题吗？")
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        tr = await run(app, "群里两个人今天要去这个，你能给他们打打气吗")
        assert "加油" in tr["final_output"] and "没弄清楚" not in tr["final_output"]
        provider.research_text.assert_not_awaited()


def test_status_is_not_derived_from_untrusted_image_text() -> None:
    ledger = EvidenceLedger(images=[
        ImageEvidence(research_status="skipped_photo", research="已经搜索"),
        ImageEvidence(research_status="searched", research="未查到可靠来源"),
        ImageEvidence(research_status="searched", research="像一只小熊"),
        ImageEvidence(research_status="cached"),
        ImageEvidence(origin="recent", research_status="searched"),
    ])
    assert image_statuses(ledger, assets.get_config()) == ["skipped_photo", "inconclusive", "searched", "cached"]


def test_denial_is_different_from_no_answer() -> None:
    ledger = EvidenceLedger(web_searched=True)
    for text in ("我没查到确切的安排。", "我查了两次，但没查出什么。", "我没查清楚。"):
        assert not followup_issue(text, "", ledger, assets.get_config().gates)
    assert followup_issue("我没去查活动安排。", "", ledger, assets.get_config().gates) == "followup:denial"
    ledger.web_searched = False
    assert not followup_issue("我没去查。", "", ledger, assets.get_config().gates)


def test_search_request_is_not_a_status_challenge() -> None:
    challenge = assets.get_config().gates.followup_challenge
    for text in ("你帮我搜", "你再查", "你去搜吧", "这个你帮我查一下", "你能帮我查吗"):
        assert not re.search(challenge, text)
    for text in ("感觉根本没去搜啊", "你有搜过吗", "你刚才查了吗", "搜过没", "你真的去查了？"):
        assert re.search(challenge, text)


@pytest.mark.asyncio
@pytest.mark.parametrize("question,draft,expected", [
    ("评价一下花岩香奈", "前辈们的名字我倒是记得牢。舞台上我光看着就紧张。", "作品"),
    ("评价一下测试歌手", "我之前看过她的演出。", "作品"),
    ("恭喜一下我", "签了卖身契还要我恭喜？行吧，我就陪你高兴一下。", "恭喜你"),
    ("宝宝能不能祝我今天近战你同学成功", "先把名字报上来，我再决定要不要给你加把劲。", "顺利"),
    ("别这么真实呗", "真是的，你自己先说的卖身契，现在倒嫌我说得真实。", "收回"),
    ("安慰我一下", "你自己活该。", "辛苦"),
    ("恭喜一下我", "恭喜啦！我就知道你能行！", "我就知道"),
    ("她祝我考试成功", "那就收下这份心意吧。", "心意"),
    ("别祝我成功", "好，听你的。", "听你的"),
    ("不用恭喜我", "嗯，听你的。", "听你的"),
    ("评价一下测试歌手", "听说她的唱功很好。", "唱功"),
])
async def test_social_turn(question, draft, expected) -> None:
    app, provider = setup_case(draft)
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        tr = await run(app, question)
        assert expected in tr["final_output"]
        provider.research_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_quote_is_not_an_unrelated_chat_topic() -> None:
    app, _ = setup_case("图我没刷出来，你说的是哪张？空窗期那张、还是227那张？", "看不到图。")
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        tr = await run(app, "评价一下这张图的行为", attachments=[
            ImageEvidence(origin="quote", research_status="unreadable:http_403")])
        assert "227" not in tr["final_output"] and "重新" in tr["final_output"]
        assert tr["rag_retrieval"]["retrieval_status"]["research"]["image_statuses"] == ["unreadable:http_403"]
        next_turn = await run(app, "搜过没")
        assert "没能读清楚" in next_turn["final_output"]
