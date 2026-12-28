"""R1c public lookup and group attribution. All providers are offline doubles."""
from datetime import date
from unittest.mock import AsyncMock

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.app.main import create_app
from backend.engine.layer1_perception.group_focus import GroupFocus
from backend.engine.layer2_context_rag.research import ResearchOutcome, prepare_web, research_public
from backend.engine.layer2_context_rag.turn_planning import public_question
from backend.engine.layer4_post_gate.evidence_gate import (
    build_evidence_ledger,
    delivery_notes,
    detect_unsupported_claims,
    web_violations,
)
from backend.engine.shared.models import (
    FactDecision,
    GroupContext,
    GroupMessageItem,
    ResearchBrief,
    SearchHit,
    TopicContext,
)
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient

assets = FileSystemAssetProvider(REPO_ROOT)
cfg = assets.get_config()
hit = SearchHit(title="活动安排", url="https://example.org/event", snippet="重置时间待定")


def test_no_false_positive_or_mixed_claim_bypass() -> None:
    ledger = build_evidence_ledger("")
    assert not detect_unsupported_claims("我没查到可靠消息。", ledger)
    assert detect_unsupported_claims("没查到公告，但我查到是八点。", ledger) == ["web"]
    assert detect_unsupported_claims("我查了一下，还没查到。", ledger) == ["web"]
    ledger.web_searched = True
    assert not detect_unsupported_claims("我查了一下，还没查到。", ledger)
    assert detect_unsupported_claims("我查到是八点，没查到地点。", ledger) == ["web"]


def test_missing_entity_private_question_and_opt_out() -> None:
    room = GroupContext(mode="group", speaker_name="群名甲", speaker_id="a")
    for q in ("你上网搜搜", "帮我搜一下"):
        assert public_question(q, TopicContext(), None, room, cfg) == ("", "needs_entity")
    for q in ("我什么时候骗过你", "查查群名甲是谁", "查查群友的活动"):
        assert public_question(q, TopicContext(), None, room, cfg) == ("", "private")


def test_no_claim_when_clipped_or_conflicting() -> None:
    ledger = build_evidence_ledger("", search_status="researched", web_research_used=True)
    result = ResearchOutcome(status="researched", quality="sourced", rounds=[{"searched": True}])
    web = prepare_web(ledger, result, [hit], "有资料")
    assert web.state(False) == "not_delivered" and web.state(True) == "delivered"
    notes = delivery_notes(ledger, "researched")
    assert "has_web_research=false" in notes[False, False] and "not_delivered" in notes[False, False]
    assert "has_web_research=true" in notes[True, False]
    ledger.decision.conflicts = ["web:work"]
    rejected = prepare_web(ledger, result, [hit], "矛盾的资料")
    assert not rejected.observation and rejected.state(False) == "inconclusive"


@pytest.mark.asyncio
async def test_schedule_needs_relevant_evidence() -> None:
    provider = AsyncMock()
    provider.research_text.return_value = ResearchBrief(
        summary="产品最近推出了很多新功能。", sources=[hit], searched=True)
    result = await research_public(provider, cfg, "帮我搜一下产品近期的重置计划", date.today(),
                                   assets.get_world_canon(), FactDecision())
    assert result.quality == "incomplete" and result.status == "empty"
    assert provider.research_text.call_count <= cfg.pipeline.web_search.research_max_rounds


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["没有查到可靠的消息。", "官方已确认今天九点重置。"])
async def test_inconclusive_preserves_attribution(answer: str) -> None:
    provider = AsyncMock()
    provider.research_text.return_value = ResearchBrief(
        summary="无法核实。", sources=[hit], searched=True)
    llm = ScriptedLLMClient(responses=[["[expr:neutral]" + answer]])
    app = create_app(db_path=":memory:", llm_client=llm, embedding_provider=FakeEmbeddingProvider(),
                     external_research=provider)
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "room"))
        group = GroupContext(mode="group", group_scope="g", speaker_id="u", speaker_name="群名甲",
                             force_reply=True, recent_messages=[
            GroupMessageItem(content="明天早上八点第二次reset，仅群内的句子", speaker_name="群名乙", speaker_id="b")])
        events = [e async for e in app.state.orchestrator.run_turn_stream(
            session_id="room", user_input="帮我搜一下产品近期的重置计划", group_context=group)]
        await app.state.orchestrator.async_queue.drain_session("room")
        tr = next(e.data for e in events if e.event == "trace_complete")
        audit = tr["rag_retrieval"]["retrieval_status"]["research"]
        assert audit["state"] == "inconclusive" and audit["searched"] and not tr["has_web_research"]
        assert "群里" in tr["final_output"] and "八点" in tr["final_output"] and "九点" not in tr["final_output"]
        assert "仅群内" not in str(provider.research_text.call_args_list)
        assert "群名" not in str(provider.research_text.call_args_list)
        assert "无法核实。" not in tr["ephemeral_tail"]


def test_unsupported_schedule_and_negative_official_phrasing() -> None:
    ledger = build_evidence_ledger("", search_entity="重置计划")
    ledger.web_state = "inconclusive"
    kept: list[int] = []
    args = (ledger, GroupFocus(), kept, cfg.gates, "")
    assert web_violations("确定下午两点。", *args)
    assert not web_violations("这个词没官方说法啦。", *args)
    assert not web_violations("我没查到官方确认的公告。", *args)
    ledger.web_state = "delivered"
    ledger.has_web_research = True
    assert web_violations("今晚九点重置。", ledger, GroupFocus(), [], cfg.gates, "今晚八点重置")
    assert not web_violations("今晚八点重置。", ledger, GroupFocus(), [], cfg.gates, "今晚八点重置")


def test_cached_result_is_not_fresh_search() -> None:
    ledger = build_evidence_ledger("", search_status="researched", web_research_used=True)
    outcome = ResearchOutcome(status="researched", quality="sourced", rounds=[{"searched": True, "cache": True}])
    web = prepare_web(ledger, outcome, [hit], "公开资料")
    ledger.web_state = web.state(True)
    assert not web.searched and ledger.web_state == "delivered"
    assert detect_unsupported_claims("我刚查到了。", ledger) == ["web"]
    assert not detect_unsupported_claims("公开资料是这么说的。", ledger)


def test_disabled_planner_still_keeps_names_local() -> None:
    settings = cfg.model_copy(deep=True)
    settings.pipeline.understanding.web_planning = False
    room = GroupContext(mode="group", speaker_name="TestUser", speaker_id="a")
    assert public_question("搜索一下testuser的消息", TopicContext(), None, room, settings) == ("", "private")
    assert public_question("查一下天文新闻", TopicContext(), None, room, settings)[0] == "查一下天文新闻"


def test_not_attempted_and_timeout_do_not_imply_a_search() -> None:
    for status in ("not_requested", "skipped", "disabled", "needs_entity", "timeout"):
        ledger = build_evidence_ledger("", search_status=status)
        web = prepare_web(ledger, ResearchOutcome(status=status), [], "")
        assert not web.searched and not web.observation
        assert web.state(False) == ("inconclusive" if status == "timeout" else "not_requested")
