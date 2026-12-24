"""Offline replay of QQ failures. No network model or live user data."""
from __future__ import annotations

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.app.main import create_app
from backend.engine.layer1_perception.conversation import perceive
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.event_retriever import retrieve_event
from backend.engine.layer3_agent_loop.reply_plan import plan_reply
from backend.engine.layer4_post_gate.conversation import fold_replies
from backend.engine.shared.models import (
    ConversationProfile,
    ConversationState,
    GroupContext,
    GroupMessageItem,
    TurnMessage,
)
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient

CID = "fujita_kotone"
RESULT = "ep_adv_unit_01-01_09"
PREP = "ep_adv_unit_01-01_07"


@pytest.mark.asyncio
@pytest.mark.parametrize("in_group", [False, True])
async def test_v4_multiturn_replay(in_group: bool) -> None:
    llm = ScriptedLLMClient(responses=[
        ["[expr:neutral]真是的，我输得很惨。"],
        ["[expr:neutral]真是的，是我赢了。"],
        ["[expr:neutral]我休息了。"],
        ["[expr:neutral]太贵了吧。"],
    ])
    app = create_app(db_path=":memory:", llm_client=llm, embedding_provider=FakeEmbeddingProvider())
    async with app.router.lifespan_context(app):
        store, engine = app.state.store, app.state.orchestrator
        await store.create_session(app.state.assets.get_initial_state(CID, "v4"))
        group = GroupContext(
            mode="group", speaker_id="u", speaker_name="测试", group_scope="room", force_reply=True,
        ) if in_group else None
        for q in ("你是怎么打败saki的", "你再想想呢", "那为什么能赢？", "今天花了800块买你的手办"):
            async for _ in engine.run_turn_stream(session_id="v4", user_input=q, group_context=group):
                pass
            await engine.async_queue.drain_session("v4")
        traces = sorted(await store.get_traces("v4", limit=4), key=lambda t: t.turn_index)
        assert len(traces) == 4
        for trace in traces[:3]:
            assert trace.injected_canon_ids[:2] == [RESULT, PREP]
            assert "咲季认输" in trace.ephemeral_tail and "过劳" in trace.ephemeral_tail
        assert "重新核对" in traces[1].ephemeral_tail
        assert "刚用过" in traces[2].ephemeral_tail
        assert "花钱" in traces[3].ephemeral_tail.split("<author_note>")[1]
        assert RESULT not in traces[3].injected_canon_ids
        assert len({t.system_prompt_hash for t in traces}) == 1
        app.state.assets.get_config().pipeline.conversation.enabled = False
        async for _ in engine.run_turn_stream(session_id="v4", user_input="下雨了", group_context=group):
            pass
        await engine.async_queue.drain_session("v4")
        assert "日常接话优先" not in llm.recorded_messages[-1][-1]["content"]


@pytest.fixture(scope="module")
def assets() -> FileSystemAssetProvider:
    return FileSystemAssetProvider(REPO_ROOT)


def test_scoped_qq_followup_and_quote(assets: FileSystemAssetProvider) -> None:
    cfg = assets.get_config()
    conversation = cfg.pipeline.conversation
    group = GroupContext(mode="group", speaker_id="u", recent_messages=[
        GroupMessageItem(speaker_id="u", speaker_name="a", content="和咲季比舞[联网检索参考]杂音"),
        GroupMessageItem(speaker_id="v", speaker_name="b", content="另一个话题", message_id="other"),
        GroupMessageItem(speaker_id="bot", speaker_name="bot", is_bot=True, content="猜的结论"),
        GroupMessageItem(speaker_id="u", speaker_name="a", content="你再想想呢"),
    ])
    focus = perceive("然后呢", [], group, conversation, cfg.gates)
    assert focus.topic == "和咲季比舞"
    assert not perceive("你喜欢吃饭吗", [], group, conversation, cfg.gates).topic
    assert not perceive("为什么今天下雨", [], group, conversation, cfg.gates).topic
    group.recent_messages.append(GroupMessageItem(
        speaker_id="u", speaker_name="a", content="这个是谁[图片内容识别]玩偶",
    ))
    assert "比舞" not in perceive("你再想想呢", [], group, conversation, cfg.gates).topic
    group.reply_to_message_id = "other"
    assert not perceive("她呢", [], group, conversation, cfg.gates).topic
    assert not perceive("你再想想呢", [], None, conversation.model_copy(update={"followups": False}),
                        cfg.gates).correction


def test_rhythm_uses_only_committed_replies(assets: FileSystemAssetProvider) -> None:
    cfg = assets.get_config()
    state = ConversationState()
    row = TurnMessage(turn_index=1, role="assistant", content="真是的？")
    history = [row, row.model_copy(update={"aborted": True}), row.model_copy(update={"speaker_id": "x"})]
    fold_replies(state, history, "default", ["真是的"], cfg.pipeline.conversation)
    assert not state.repeated and not state.repeated_question
    fold_replies(state, history + [row], "default", ["真是的"], cfg.pipeline.conversation)
    assert state.repeated == ["真是的"] and state.repeated_question
    plan = plan_reply("下雨了", state, ConversationProfile(character_id="other"), None,
                      cfg.pipeline.conversation, cfg.gates)
    assert plan.mode == "brief" and "一句" in "".join(plan.cues)


def test_event_isolation_and_missing_sources(assets: FileSystemAssetProvider) -> None:
    cfg = assets.get_config()
    budget = cfg.pipeline.context_budget
    state = assets.get_initial_state(CID, "test")
    profile = assets.get_conversation_profile(CID)
    episodes = assets.get_canon_episodes(CID).episodes
    restricted = [
        ep.model_copy(update={"required_flags": ["locked"]}) if ep.id == RESULT
        else ep.model_copy(update={"split": "blind"}) if ep.id == PREP else ep
        for ep in episodes
    ]
    match = retrieve_event(profile, "咲季和你谁赢了", "", restricted, state, budget.canon_story_rag,
                           {"ep_adv_unit_01-01_08"}, False)
    assert match is not None and not match.episodes
    assert retrieve_event(profile, "咲季和佑芽谁赢了", "", episodes, state,
                          budget.canon_story_rag, set(), False) is None
    chapter = retrieve_event(profile, "你亲爱度剧情33话莉波前辈说过什么", "", episodes, state,
                             budget.canon_story_rag, set(), False)
    assert chapter and "应援团" in chapter.episodes[0].summary
    trio = retrieve_event(profile, "怎么邀请手毬加入组合", "", episodes, state,
                          budget.canon_story_rag, set(), False)
    assert trio and trio.key == "trio_formation" and len(trio.episodes) == 3
    plan = plan_reply("谁赢了", ConversationState(), profile, match, cfg.pipeline.conversation, cfg.gates)
    context = ContextOrchestrator(
        budget_config=budget, dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    tail = context.build_ephemeral_tail(
        user_input="谁赢了", state=state, time_delta_text="", execution_path="fast_path",
        lorebook_hits=[], episodic_hits=[], deflect_in_character=False, next_turn_anchor="",
        reply_plan=plan, canon_hits=[ep for ep in episodes if ep.id == RESULT],
    )
    assert "依据不完整" in tail and "禁止练习和打工" not in tail


def test_behavior_is_pack_specific_and_switchable(assets: FileSystemAssetProvider) -> None:
    cfg = assets.get_config()
    profile = assets.get_conversation_profile(CID)
    question = "我今天花了800块买你的手办"
    state = ConversationState()
    for pack, enabled, expected in (
        (profile, True, True), (profile, False, False),
        (ConversationProfile(character_id="other"), True, False),
    ):
        options = cfg.pipeline.conversation.model_copy(update={"behavior": enabled})
        result = plan_reply(question, state, pack, None, options, cfg.gates)
        assert ("心疼钱" in "".join(result.cues)) == expected
