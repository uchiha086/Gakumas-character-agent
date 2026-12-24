"""V5.1 offline group and search regressions, no external calls."""
from __future__ import annotations

import asyncio
from datetime import date

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.vision_caption import VisionCaptioner
from backend.app.main import create_app
from backend.engine.layer1_perception.reply_willingness import ReplyWillingnessGate
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.research import research_public
from backend.engine.layer2_context_rag.web_retriever import should_auto_knowledge_lookup
from backend.engine.layer4_post_gate.evidence_gate import enrich_query_with_entity
from backend.engine.shared.models import (
    FactDecision,
    GroupContext,
    GroupMessageItem,
    ResearchBrief,
    SearchHit,
    TimeDeltaInfo,
)
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient


def test_other_bot_is_never_my_voice() -> None:
    recent = [
        GroupMessageItem(speaker_name="同学", speaker_id="third", is_bot=True, content="刚才是我在道歉"),
        GroupMessageItem(speaker_name="自己", speaker_id="bot:active", is_bot=True, content="好啦"),
    ]
    prompt = ContextOrchestrator.build_group_native_messages(recent)
    assert prompt == [{"role": "user", "content": "【同学】：刚才是我在道歉"},
                      {"role": "assistant", "content": "好啦"}]


def test_relevance_and_personal_filters() -> None:
    cfg = FileSystemAssetProvider(REPO_ROOT).get_config()
    for question in ("今晚生放都有谁", "今天公布了什么的阵容", "现在学马仕出了什么新卡", "给我讲讲765AS"):
        assert should_auto_knowledge_lookup(question, cfg, [], None)[0] == "knowledge_gap"
    for question in ("你是不是喜欢千奈", "为什么又不让我叫你宝宝了", "不要联网，今晚生放都有谁"):
        assert should_auto_knowledge_lookup(question, cfg, [], None)[0] == "excluded"
    assert enrich_query_with_entity("快速排序是什么", "分贝如何计算") == "快速排序是什么"


class Research:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def research_text(self, question: str, *, context: str = "") -> ResearchBrief:
        self.calls.append((question, context))
        return ResearchBrief(summary="测试公告：有两位嘉宾", searched=True,
                             sources=[SearchHit(title="官方公告", url="https://example.org/news", snippet="嘉宾名单")])


@pytest.mark.asyncio
async def test_group_budget_preserves_research_and_latest_message() -> None:
    research = Research()
    app = create_app(db_path=":memory:", llm_client=ScriptedLLMClient(),
                     embedding_provider=FakeEmbeddingProvider(), external_research=research)
    async with app.router.lifespan_context(app):
        engine = app.state.orchestrator
        await app.state.store.create_session(app.state.assets.get_initial_state("fujita_kotone", "v51"))
        history = [GroupMessageItem(speaker_name="群友", speaker_id="u2", content="无关的旧消息" * 80)
                   for _ in range(19)]
        history.append(GroupMessageItem(speaker_name="路人", speaker_id="u3", content="上一个话题：分贝"))
        group = GroupContext(mode="group", group_scope="r", speaker_id="u", speaker_name="甲",
                             mentioned_bot=True, recent_messages=history)
        events = [e async for e in engine.run_turn_stream(
            session_id="v51", user_input="今晚生放都有谁", group_context=group)]
        trace = next(e.data for e in events if e.event == "trace_complete")
        assert len(research.calls) == 1 and "分贝" not in str(research.calls)
        assert trace["has_web_research"] and "测试公告" in trace["ephemeral_tail"]
        assert trace["latency_ms"]["prompt_token_breakdown"]["history"] > 0
        assert trace["rag_retrieval"]["retrieval_status"]["research"]["delivered"]
        await engine.async_queue.drain_session("v51")


@pytest.fixture(scope="module")
def assets() -> FileSystemAssetProvider:
    return FileSystemAssetProvider(REPO_ROOT)


def test_sampled_messages_do_not_force_a_reply(assets: FileSystemAssetProvider) -> None:
    card = assets.get_character_card("fujita_kotone")
    gate = ReplyWillingnessGate(assets.get_config().pipeline.group_chat)
    group = GroupContext(mode="group", sampled=True, speaker_id="u", speaker_name="甲")
    assert not gate.evaluate(card=card, text="老宋用过我的功能了吗", group_context=group).should_reply
    group.recent_messages = [GroupMessageItem(speaker_name="乙", speaker_id="b", is_bot=True, content="对不起")]
    result = gate.evaluate(card=card, text="不用道歉", group_context=group, lorebook_hit_count=3)
    assert result.participation == "silent"
    group.recent_messages[0].authored_by_self = True
    assert gate.evaluate(card=card, text="那你呢？", group_context=group).participation == "react"
    group.mentioned_bot = True
    assert gate.evaluate(card=card, text="你怎么看", group_context=group).participation == "engage"


@pytest.mark.asyncio
async def test_recheck_is_bounded_and_bilingual(assets: FileSystemAssetProvider) -> None:
    cfg = assets.get_config()
    client = Research()
    first = client.research_text

    async def respond(question: str, *, context: str = "") -> ResearchBrief:
        brief = await first(question, context=context)
        if len(client.calls) == 1:
            return ResearchBrief(summary="猜测", searched=False)
        return brief

    class Retry:
        research_text = staticmethod(respond)

    outcome = await research_public(Retry(), cfg, "学马仕新卡", date.today(), assets.get_world_canon(),
                                    FactDecision())
    assert outcome.status == "researched" and len(client.calls) == 2
    assert "ガシャ" in client.calls[0][1] and "学園" in client.calls[0][1]
    assert client.calls[0] != client.calls[1] and "猜测" not in client.calls[1][1]

    class Conflict:
        async def research_text(self, question: str, *, context: str = "") -> ResearchBrief:
            response = await first(question, context=context)
            response.summary = "千奈来自闪耀色彩"
            return response

    conflict = await research_public(
        Conflict(), cfg, "仓本千奈 玩偶", date.today(), assets.get_world_canon(),
        FactDecision(member_aliases=["千奈"], other_works=["闪耀色彩"]), image_check=True,
    )
    assert conflict.quality == "conflict" and len(conflict.rounds) == 2 and conflict.status == "empty"
    assert "不可断言图片身份" in client.calls[-1][1]


@pytest.mark.asyncio
async def test_timeout_and_opt_out(assets: FileSystemAssetProvider) -> None:
    class Slow:
        async def research_text(self, question: str, *, context: str = "") -> ResearchBrief:
            await asyncio.sleep(1)
            raise AssertionError("deadline exceeded")

    cfg = assets.get_config().model_copy(deep=True)
    cfg.pipeline.web_search.research_timeout_seconds = 0.01
    outcome = await research_public(Slow(), cfg, "生放时间", date.today(), assets.get_world_canon(), FactDecision())
    assert outcome.status == "timeout" and len(outcome.rounds) == 1
    for question in ("不要联网，今晚生放", "查查密码123", "搜索 <@111>"):
        result = await research_public(Slow(), cfg, question, date.today(), assets.get_world_canon(), FactDecision())
        assert result.status == "skipped" and not result.rounds
    captioner = VisionCaptioner(api_key="test", web_research_enabled=True,
                                research_block_patterns=(cfg.gates.web_search_exclude, cfg.gates.web_search_sensitive))
    try:
        assert not captioner._should_web_research({"不确定": "是"}, "不要联网查这是谁")
        assert not captioner._should_web_research({"不确定": "是"}, "搜一下我的手机号")
    finally:
        await captioner.aclose()


def test_budget_drops_capability_with_evidence(assets: FileSystemAssetProvider) -> None:
    cfg = assets.get_config()
    ctx = ContextOrchestrator(budget_config=cfg.pipeline.context_budget,
                              dialogue_template=assets.get_prompt_template("dialogue_generator"),
                              eviction_template=assets.get_prompt_template("block_eviction_summarizer"))
    cid = "fujita_kotone"
    assembled = ctx.assemble(
        card=assets.get_character_card(cid), state=assets.get_initial_state(cid, "tiny"), history=[],
        time_delta=TimeDeltaInfo(local_time_of_day="afternoon"), time_delta_text="", execution_path="fast_path",
        lorebook_hits=[], episodic_hits=[], deflect_in_character=False, next_turn_anchor="", user_input="消息呢",
        web_observation="不可见的摘要" * 3000, web_evidence_note="has_web_research=true",
        evidence_note="has_web_research=false",
    )
    assert "research:budget" in assembled.trimmed_items and not assembled.web_delivered
    assert "has_web_research=false" in assembled.ephemeral_tail
    assert "不可见的摘要" not in assembled.ephemeral_tail and not assembled.exceeds_budget
