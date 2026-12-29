"""Conversation-level regression probes for the public search and encouragement paths."""
import re
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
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
