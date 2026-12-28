"""Offline group grounding probes. No external API, identifiers or stored conversations."""
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.app.main import create_app
from backend.engine.layer1_perception.group_focus import group_focus
from backend.engine.layer2_context_rag.context_orchestrator import _prepare_group_window
from backend.engine.layer2_context_rag.group_public_memory import GroupPublicMemoryRetriever
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.layer4_post_gate.evidence_gate import group_replacement, group_violations
from backend.engine.layer4_post_gate.group_memory_extractor import GroupMemoryExtractor
from backend.engine.shared.models import (
    GroupContext,
    GroupMessageItem,
    GroupPublicMemory,
    ReplyPlan,
)
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient

assets = FileSystemAssetProvider(REPO_ROOT)
cfg = assets.get_config()
now = datetime(2026, 1, 2, 1, tzinfo=UTC)


def room(*lines: str) -> GroupContext:
    return GroupContext(mode="group", group_scope="g", speaker_id="a", speaker_name="甲",
                        recent_messages=[
                            GroupMessageItem(speaker_name="乙", speaker_id="b", message_id=str(i),
                                             timestamp="2026-01-01T15:58:00+00:00", content=s)
                            for i, s in enumerate(lines)])


def test_priority_within_fixed_window() -> None:
    group = room("reset了", "下午两点重置说是", "明天早上八点第二次reset", "凌晨三点吃饭",
                 "没有人提过重置时间", *(["闲聊"] * 55))
    group.recent_messages[4].is_bot = True
    focus = group_focus("帮我总结群友聊的重置时间", group, cfg)
    assert set(focus.indices) == {0, 1, 2}
    cur, _ = _prepare_group_window(group_context=group, reply_plan=ReplyPlan(preferred_history=focus.indices),
                                   window_limit=24)
    assert cur and len(cur.recent_messages) == 24 and cur.recent_messages[0].message_id == "0"
    assert not group_focus("今晚吃什么", group, cfg).indices


def test_followup_and_other_topics() -> None:
    group = room("明天八点重置", "刚才谁问的重置", "今天五点看电影")
    assert group_focus("今天5点 明天8点", group, cfg).ambiguous_time
    assert not group_focus("今天五点看电影", group, cfg).indices
    assert not group_focus("帮我总结群友聊的演出时间", group, cfg).indices
    assert group_focus("群里说演出几点？", room("演出今晚八点", "九点聚餐"), cfg).indices == [0]


def test_current_lore_beats_quote() -> None:
    cid = "fujita_kotone"
    hits = LorebookRetriever(cfg.pipeline.context_budget.lorebook).retrieve(
        lorebook=assets.get_lorebook(cid), state=assets.get_initial_state(cid, "s"),
        query="如何评价饭田光 引用：打工兼职", direct_text="如何评价饭田光")
    assert hits[0].title == "声优"


@pytest.mark.asyncio
async def test_memory_subject_and_duplicates() -> None:
    store = AsyncMock()
    store.list_group_public_memories.return_value = [
        GroupPublicMemory(content=text, keywords=[key], source_message_ids=ids)
        for text, key, ids in [("乙提过茶杯", "茶杯", ["x"]), ("乙说过茶杯", "茶杯", ["x"]),
                               ("甲谈过电影", "电影", ["y"])]]
    found = await GroupPublicMemoryRetriever(store, cfg.pipeline.group_memory).retrieve(
        character_id="c", group_scope="g", query_text="茶杯", focused=True)
    assert len(found) == 1 and "茶杯" in found[0].content


@pytest.mark.asyncio
async def test_source_binding() -> None:
    group = room("周六一起去看电影")
    group.trigger_message_id = "new"
    llm, store = AsyncMock(), AsyncMock()
    llm.complete_json.return_value = (
        '{"memories":[{"content":"乙提议一起看电影","source_message_ids":["0"],"source_speaker_ids":["wrong"]},'
        '{"content":"错的来源","source_message_ids":["ghost"]}]}')
    store.upsert_group_public_memory.side_effect = lambda item: item
    saved = await GroupMemoryExtractor(llm_client=llm, memory_store=store, get_config=lambda: cfg,
                                       prompt_template="test").extract_and_store(
        card=assets.get_character_card("fujita_kotone"), group_context=group, user_input="好啊")
    assert len(saved) == 1 and saved[0].source_speaker_ids == ["b"]


def test_local_midnight_and_delivery_guard() -> None:
    group = room("明天上午八点重置", "下午三点重置吗？", "不是下午四点重置")
    focus = group_focus("群里说重置几点？", group, cfg)
    assert focus.indices == [0]
    notes = focus.annotations(group, "Asia/Shanghai")
    assert "2026-01-01 23:58" in notes[0] and "明天指2026-01-02" in notes[0]
    assert group_violations("没人提过时间。", focus, [0], cfg.gates) == ["group:denial"]
    assert not group_violations("没人提过时间。", focus, [], cfg.gates)
    assert not group_violations("没人提过地点。", focus, [0], cfg.gates)
    assert "2026-01-02 上午八点" in group_replacement(focus, [0], cfg.gates)
    assert "发言于" not in group.recent_messages[0].content


def test_numeric_scopes_and_bounds() -> None:
    group = room("开局第一轮33秒低于2kw就过", "大于2.5kw加时")
    focus = group_focus("每天300s没希望就过了", group, cfg)
    assert focus.numeric and focus.daily == "300" and focus.round_seconds == {0: "33"}
    assert group_violations("每天只能留33秒", focus, [0], cfg.gates) == ["group:duration"]
    assert not group_violations("每天300秒，第一轮33秒", focus, [0], cfg.gates)
    assert not group_violations("每天只能留33秒", focus, [1], cfg.gates)
    assert group_violations("刚好2.5kw就可以加时", focus, [1], cfg.gates) == ["group:limit"]
    assert not group_violations("刚好2.5kw就可以加时吗？", focus, [1], cfg.gates)


def test_supplement_and_mention_isolation() -> None:
    group = room("明早八点重置", "没人提过时间。")
    group.recent_messages[1].is_bot = True
    f = group_focus("今天5点 明天8点", group, cfg)
    assert f.indices == [0] and group_violations("已经过了一个多小时", f, [0], cfg.gates)
    assert not group_focus("今天17点", group, cfg).ambiguous_time
    assert not group_focus("今天下午5点", group, cfg).ambiguous_time
    group.mentioned_names = ["乙"]
    assert group_focus("如何评价", group, cfg).target == "乙"
    assert not group_focus("如何评价", None, cfg).focused
    assert not group_focus("你再想想", group, cfg).correction
    assert group_focus("你再想想，我指的是另一位", group, cfg).correction


def test_identity_answer_preserves_subject() -> None:
    focus = group_focus("画师是谁", room(), cfg)
    assert group_violations("画师是乙。他刚才说画得好，这夸奖我就收下了", focus, [], cfg.gates)
    assert not group_violations("画师是乙。你刚才说她画得好，我也这么觉得", focus, [], cfg.gates)


@pytest.mark.asyncio
async def test_repetition_is_not_an_independent_opinion() -> None:
    group = room("她很有活力", "她很有活力", "听说她很有活力")
    group.recent_messages[0].is_bot = True
    llm, store = AsyncMock(), AsyncMock()
    llm.complete_json.return_value = (
        '{"memories":[{"content":"乙很喜欢她","source_message_ids":["1"]},'
        '{"content":"乙认为她很有活力","source_message_ids":["2"]}]}')
    await GroupMemoryExtractor(llm_client=llm, memory_store=store, get_config=lambda: cfg,
                               prompt_template="test").extract_and_store(
        card=assets.get_character_card("fujita_kotone"), group_context=group, user_input="好啊")
    store.upsert_group_public_memory.assert_not_awaited()


def test_only_direct_summary_terms_can_retrieve_missing_history() -> None:
    focus = group_focus("群里说演出几点？", room("明天聚餐"), cfg)
    assert focus.memory_query == "演出" and not focus.indices
    assert not group_focus("群里说演出几点？", room("演出明天八点"), cfg).memory_query
    assert not group_focus("我哭了", room("之前的问题"), cfg).memory_query


@pytest.mark.asyncio
async def test_summary_trace_and_replacement() -> None:
    llm = ScriptedLLMClient(responses=[["[expr:neutral]没人提过时间。"]])
    app = create_app(db_path=":memory:", llm_client=llm, embedding_provider=FakeEmbeddingProvider())
    group = room("下午两点重置", "明天早上八点第二次reset", *(["闲聊"] * 58))
    group.force_reply = True
    async with app.router.lifespan_context(app):
        engine = app.state.orchestrator
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "summary"))
        events = [e async for e in engine.run_turn_stream(
            session_id="summary", user_input="帮我总结群友说的重置时间", group_context=group, now=now)]
        await engine.async_queue.drain_session("summary")
        tr = next(e.data for e in events if e.event == "trace_complete")
        telemetry = tr["rag_retrieval"]["retrieval_status"]
        assert telemetry["research"]["group_messages_kept"] == cfg.pipeline.group_chat.native_history_max_messages == 60
        assert telemetry["context_window"]["tier"] == "long"
        assert set(telemetry["group_focus"]["delivered"]) == {0, 1}
        assert "下午两点" in tr["final_output"] and "2026-01-02 早上八点" in tr["final_output"]
        assert any(e.event == "message_replace" for e in events)
        assert "发言于" not in group.recent_messages[0].content
