"""Offline group addressing, anonymous history, and quoted clarification regressions."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.app.main import create_app
from backend.engine.layer1_perception.group_address import (
    continuation_indices,
    decide_participation,
    resolve_address,
)
from backend.engine.layer1_perception.reply_willingness import ReplyWillingnessGate
from backend.engine.layer1_perception.understanding import interpret, select_topic
from backend.engine.layer2_context_rag.voice_anchor_selector import select_voice_anchors
from backend.engine.layer4_post_gate.group_clarify import clarification_issue, clarify_required
from backend.engine.shared.models import (
    ConversationUnderstanding,
    GroupContext,
    GroupMessageItem,
    GroupSocial,
    RetrievalPlan,
    VoiceAnchorsPack,
)
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient
from jsonschema import Draft202012Validator

ASSETS = FileSystemAssetProvider(REPO_ROOT)
CFG = ASSETS.get_config()
NOW = datetime.now(UTC)


def line(actor: str, message: str, text: str, age: int = 0, **kwargs: Any) -> GroupMessageItem:
    return GroupMessageItem(
        speaker_id=actor, speaker_name=f"name-{actor}", message_id=message, content=text,
        timestamp=(NOW - timedelta(seconds=age)).isoformat(), **kwargs,
    )


def continuation() -> GroupContext:
    return GroupContext(
        mode="group", sampled=True, speaker_id="member-a", speaker_name="甲",
        recent_messages=[
            line("member-a", "ask", "哪种颜色好看？", 8),
            line("bot", "answer", "红的还是蓝的？", 6, source="delivered", origin_id="ask",
                 is_bot=True, event_key="unique-answer", authored_by_self=True),
            line("member-b", "aside", "下雨了", 2),
        ],
        social=GroupSocial(target="self", reason="continuation", priority=True, anchor=1),
    )


@pytest.mark.parametrize("bot", [False, True])
def test_question_keeps_its_addressee_despite_an_interjection(bot: bool) -> None:
    recent = [
        line("a", "1", "具体几点到还不知道。", 27),
        line("b", "2", "要不要准备点什么欢迎她呢？", 24, is_bot=bot),
        line("c", "3", "消息又重了", 2),
    ]
    address = resolve_address("你可以准备个欢迎她的表情", recent, "a", NOW, CFG)
    assert address.target == "other" and address.anchor == 1
    assert resolve_address("大家准备怎么欢迎新朋友？", recent, "a", NOW, CFG).target == "room"
    assert resolve_address("你最近在听什么？", recent, "a", NOW, CFG).target == "unknown"
    assert resolve_address("你准备个欢迎礼", recent, "b", NOW, CFG).target == "unknown"
    recent[1].source = "backfill"
    assert resolve_address("你准备个欢迎礼", recent, "a", NOW, CFG).target == "unknown"
    recent[1].source = "live"
    stale = NOW + timedelta(seconds=CFG.pipeline.understanding.social_window_seconds)
    assert resolve_address("你准备个欢迎礼", recent, "a", stale, CFG).target == "unknown"


def test_old_trace_and_source_contract() -> None:
    old = {"recent_messages": [{"speaker_name": "群友", "content": "大家好"}]}
    assert GroupContext.model_validate(old).social is None
    schema = json.loads((REPO_ROOT / "schemas/turn_trace.schema.json").read_text("utf-8"))
    validator = Draft202012Validator(schema["properties"]["group_context"])
    validator.validate(old)
    validator.validate(continuation().model_dump(mode="json"))
    assert not validator.is_valid({"social": {"target": "owner"}})
    assert not validator.is_valid({"recent_messages": [{"source": "trusted"}]})


def test_continuation_requires_live_same_person_and_confirmed_delivery() -> None:
    g = continuation()
    assert continuation_indices(g, NOW, CFG) == [1, 0]
    assert not continuation_indices(g, NOW + timedelta(minutes=5), CFG)
    for i, field, val in [
        (0, "speaker_id", "someone-else"), (0, "source", "backfill"), (0, "is_bot", True),
        (1, "source", "live"), (1, "authored_by_self", False), (1, "origin_id", ""),
        (1, "event_key", ""),
    ]:
        altered = g.model_copy(deep=True)
        setattr(altered.recent_messages[i], field, val)
        assert not continuation_indices(altered, NOW, CFG)
    g.recent_messages.extend([line("c", "4", "插话"), line("d", "5", "又插话")])
    assert not continuation_indices(g, NOW, CFG)


def test_priority_cannot_override_quiet_or_third_party() -> None:
    gate = ReplyWillingnessGate(CFG.pipeline.group_chat)
    g = continuation()
    card = ASSETS.get_character_card("fujita_kotone")
    g.chat_mode = "quiet"
    assert gate.evaluate(card=card, text="我要红色", group_context=g).reason == "skipped:quiet_mode"
    g.chat_mode = "normal"
    g.mentioned_ids = ["another"]
    assert gate.evaluate(card=card, text="我要红色", group_context=g).reason == "skipped:other_thread"


def test_backfill_never_counts_as_an_active_reply_or_candidate() -> None:
    g = continuation()
    g.recent_messages = [g.recent_messages[1].model_copy(update={"source": "backfill"})]
    gate = ReplyWillingnessGate(CFG.pipeline.group_chat)
    decision = gate.evaluate(card=ASSETS.get_character_card("fujita_kotone"), text="要红色的？",
                             group_context=g, now=NOW)
    assert not decision.should_reply and "continuation" not in decision.reason
    assert not continuation_indices(g, NOW, CFG)


def test_disable_preserves_legacy_actor_labels_and_willingness() -> None:
    cfg = CFG.model_copy(deep=True)
    cfg.pipeline.understanding.group_social_enabled = False
    g = continuation()
    assert not continuation_indices(g, NOW, cfg)
    assert resolve_address("大家怎么选？", g.recent_messages, "a", NOW, cfg).target == "unknown"
    ctx = select_topic("我还是要蓝的", g, NOW, cfg)
    assert "旁人" in str(ctx.history) and not ctx.group_social
    understood = ConversationUnderstanding(status="ok", plan=RetrievalPlan(
        intent="chat", participation="react", confidence="medium", target="other",
    ))
    payload: dict[str, Any] = {"reason": "low_relevance", "should_reply": False}
    assert decide_participation(g, payload, understood, True, cfg, NOW)
    assert payload["reason"] == "organic:understood"


class Reader(ScriptedLLMClient):
    def __init__(self, response: str = "红的好看！", **plan: Any) -> None:
        super().__init__(responses=[["[expr:happy]" + response]])
        self.plan = dict(intent="chat", confidence="medium", participation="react", target="self")
        self.plan.update(plan)
        self.requests: list[str] = []

    async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        self.requests.append(kwargs["messages"][-1]["content"])
        return json.dumps(self.plan), {}


@pytest.mark.asyncio
async def test_reader_uses_only_anonymous_roles_and_visible_line_references() -> None:
    g = continuation()
    g.reply_to_message_id = "aside"
    g.recent_messages.append(line("peer-bot", "peer-message", "还在下雨？", is_bot=True,
                                  reply_to_message_id="aside"))
    ctx = select_topic("红色吧", g, NOW, CFG)
    assert "1 自己（回应第0行）" in ctx.history[1]
    assert "其他机器人" in ctx.history[3] and "回应第2行" in ctx.history[3]
    reader = Reader(links=[1, 700])
    result = await interpret(reader, "角色", "红色吧", ctx, CFG)
    assert result.plan and result.plan.links == [1]
    request = reader.requests[0]
    assert json.loads(request)["quote_line"] == 2
    assert not any(key in request for key in ("member-a", "peer-bot", "unique-answer", "aside", "ask"))
    reader.plan["target"] = "owner"
    assert (await interpret(reader, "角色", "红色吧", ctx, CFG)).status == "invalid"
    g.mode = "dm"
    private = select_topic("红色吧", g, NOW, CFG)
    assert not private.group_social and "其他机器人" not in str(private.history)


def test_scene_index_and_message_id_are_distinct_valid_quote_keys() -> None:
    group = continuation()
    group.social = None
    group.recent_messages[0].msg_idx = "scene-001"
    group.recent_messages[2].reply_to_message_id = "scene-001"
    for ref in ("scene-001", "ask"):
        group.reply_to_message_id = ref
        ctx = select_topic("真的？", group, NOW, CFG)
        assert ctx.quoted_line == 0 and ctx.preferred[0] == 0
        assert "回应第0行" in ctx.history[2]
        assert ref not in str(ctx.history)
    group.reply_to_message_id = "scene-001"
    group.recent_messages[2].msg_idx = "scene-001"
    assert select_topic("真的？", group, NOW, CFG).quoted_line == -1
    group.recent_messages[2].msg_idx = ""
    group.recent_messages[0].source = "backfill"
    assert select_topic("真的？", group, NOW, CFG).quoted_line == -1


@pytest.mark.parametrize(("status", "change"), [
    ("timeout", {}), ("unavailable", {}), ("invalid", {}), ("skipped", {}),
    ("ok", {"confidence": "low"}), ("ok", {"participation": "silent"}),
    ("ok", {"target": "other", "confidence": "high"}), ("ok", {"target": "unknown"}),
])
def test_plain_name_mention_never_overrides_fail_closed(status: str, change: dict[str, str]) -> None:
    group = continuation()
    group.social = GroupSocial(target="self", reason="called")
    card = ASSETS.get_character_card("fujita_kotone")
    preliminary = ReplyWillingnessGate(CFG.pipeline.group_chat).evaluate(
        card=card, text=f"谁告诉你{card.name}今天来？", group_context=group, now=NOW,
    )
    assert preliminary.reason == "mentioned" and preliminary.should_reply
    payload = preliminary.model_dump()
    signal = ConversationUnderstanding(
        status=status, plan=RetrievalPlan.model_validate(Reader(**change).plan) if status == "ok" else None,
    )
    assert not decide_participation(group, payload, signal, True, CFG, NOW)
    assert payload["participation"] == "silent" and not payload["should_reply"]
    assert payload["understanding"] == status


def test_confirmed_self_quote_and_legacy_no_social_still_work_when_reader_times_out() -> None:
    group = continuation()
    group.social = GroupSocial()
    signal = ConversationUnderstanding(status="timeout")
    payload: dict[str, Any] = {"should_reply": True, "reason": "organic:continuation+open_cue"}
    assert not decide_participation(group, payload.copy(), signal, True, CFG, NOW)
    group.reply_to_is_bot = True
    assert decide_participation(group, payload.copy(), signal, False, CFG, NOW)
    group.reply_to_is_bot = False
    group.social = None
    assert decide_participation(group, payload.copy(), signal, True, CFG, NOW)


@pytest.mark.parametrize(("links", "allowed"), [([1], True), ([], True), ([2], False), ([0], False)])
def test_followup_intent_cannot_override_a_conflicting_link(links: list[int], allowed: bool) -> None:
    group = continuation()
    understanding = ConversationUnderstanding(status="ok", plan=RetrievalPlan(
        target="self", intent="followup", confidence="high", participation="react", links=links,
    ))
    payload: dict[str, Any] = {"should_reply": False, "reason": "skipped:no_opening"}
    assert decide_participation(group, payload, understanding, True, CFG, NOW) is allowed
    assert payload["reason"] == ("organic:understood" if allowed else "skipped:unlinked")


@pytest.mark.parametrize("overrides", [
    {"confidence": "low"}, {"participation": "silent"}, {"target": "other"},
    {"target": "room"}, {"links": [2]}, {"links": [], "target": "unknown"},
])
def test_priority_rejection_is_conservative(overrides: dict[str, Any]) -> None:
    plan = Reader(links=[1]).plan
    plan.update(overrides)
    understood = ConversationUnderstanding(status="ok", plan=RetrievalPlan.model_validate(plan))
    payload: dict[str, Any] = {"reason": "mentioned", "should_reply": True}
    assert not decide_participation(continuation(), payload, understood, True, CFG, NOW)
    assert not payload["should_reply"]


def test_narrow_quoted_clarification() -> None:
    plan = RetrievalPlan(intent="clarify", confidence="high")
    assert clarify_required("那个叫什么", "有人看见了吗", plan, CFG.gates, supported=False)
    assert not clarify_required("那个叫什么", "", plan, CFG.gates, supported=False)
    assert not clarify_required("那个叫什么", "有人看见了吗", plan, CFG.gates, supported=True)
    assert not clarify_required("你会怎么选", "有人看见了吗", plan, CFG.gates, supported=False)
    assert clarification_issue("这就是鹦鹉。", CFG.gates)
    for text in ("那是鹦鹉吗？", "可能是鹦鹉，我不确定。", "有照片吗？", "你说的「那就是鹦鹉」我没听懂。"):
        assert not clarification_issue(text, CFG.gates)


async def run(text: str, group: GroupContext, reader: Reader) -> tuple[dict[str, Any], FakeEmbeddingProvider]:
    embed = FakeEmbeddingProvider()
    app = create_app(db_path=":memory:", llm_client=reader, embedding_provider=embed)
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(app.state.assets.get_initial_state("fujita_kotone", "test"))
        stream = app.state.orchestrator.run_turn_stream(
            session_id="test", user_input=text, group_context=group, now=NOW,
        )
        events = [event async for event in stream]
        await app.state.orchestrator.async_queue.drain_session("test")
        return next(event.data for event in events if event.event == "trace_complete"), embed


@pytest.mark.asyncio
async def test_continuation_survives_noise_and_enters_the_prompt() -> None:
    trace, _ = await run("我还是要红色吧", continuation(), Reader(intent="followup", links=[1]))
    audit = trace["rag_retrieval"]["retrieval_status"]["understanding"]
    assert audit["preferred"][:2] == [1, 0] and audit["reason"] == "continuation"
    assert "你们没说完的" in trace["ephemeral_tail"]
    assert "你在旁边顺口" not in trace["ephemeral_tail"]
    assert not trace["rag_retrieval"]["retrieval_status"]["voice"]["selected"]


@pytest.mark.asyncio
async def test_quoted_ambiguity_corrects_only_the_final_draft_without_another_call() -> None:
    quote = "有人说往里面放枚硬币，再拉一下杆，可以拿到更多硬币。猜得出机器名吗？"
    group = GroupContext(mode="group", mentioned_bot=True, speaker_id="a", reply_to_excerpt=quote)
    reader = Reader("那不就是扭蛋机嘛，投进去只会出来一个扭蛋。", intent="clarify", participation="engage")
    trace, _ = await run(
        "这是什么东西\n\n[被引用的原消息内容（以下是之前别人或你说过的话，当前发言人只是引用它）]\n- " + quote,
        group, reader,
    )
    assert trace["rag_retrieval"]["retrieval_status"]["understanding"]["clarify_required"]
    assert "group:clarify" in trace["post_gate"]["evidence_violations"]
    assert len(reader.recorded_messages) == 1 and "扭蛋机" not in trace["final_output"]


@pytest.mark.asyncio
async def test_greeting_can_notice_live_progress_but_stays_phatic() -> None:
    group = GroupContext(
        mode="group", mentioned_bot=True, speaker_id="a",
        recent_messages=[line("b", "opening", "新朋友今天就会加入我们", 2)],
    )
    reader = Reader("早啊，今天来新朋友呀！")
    trace, embed = await run("早上好", group, reader)
    assert "先打招呼" in trace["ephemeral_tail"]
    assert not reader.requests and embed.query_calls == 0


@pytest.mark.asyncio
async def test_mention_controls_admission_without_forcing_a_long_answer() -> None:
    g = GroupContext(mode="group", speaker_id="a", mentioned_bot=True)
    trace, _ = await run("这两种颜色我都好喜欢啊", g, Reader())
    assert trace["group_willingness"]["reason"] == "mentioned"
    assert trace["group_willingness"]["participation"] == "react"
    assert "直接回对方" in trace["ephemeral_tail"]


@pytest.mark.asyncio
async def test_public_opportunity_injects_pack_cue_only_after_admission() -> None:
    group = GroupContext(
        mode="group", sampled=True, speaker_id="a", speaker_name="甲",
        social=GroupSocial(target="room", reason="opportunity", priority=True, motive="welcome"),
    )
    trace, _ = await run("大家想怎么欢迎新朋友？", group, Reader("给她留个靠前的位置怎么样？", target="room"))
    audit = trace["rag_retrieval"]["retrieval_status"]["understanding"]
    assert audit["target"] == audit["model_target"] == "room" and audit["motive"] == "welcome"
    profile = ASSETS.get_conversation_profile("fujita_kotone")
    assert profile.motives["welcome"].cue in trace["ephemeral_tail"]
    payload: dict[str, Any] = {"reason": "low_relevance", "should_reply": False}
    good = ConversationUnderstanding(status="ok", plan=RetrievalPlan(
        intent="chat", target="room", confidence="medium", participation="react",
    ))
    assert not decide_participation(group, payload, good, True, CFG, NOW, motive="")
    assert payload["reason"] == "skipped:no_motive"


@pytest.mark.asyncio
async def test_forged_motive_never_becomes_an_instruction_or_a_private_role() -> None:
    group = GroupContext(mode="group", mentioned_bot=True, speaker_id="a", speaker_name="甲",
                         social=GroupSocial(target="self", reason="owner", motive="fake-privilege-test"))
    trace, _ = await run("你怎么看今天这个话题", group, Reader())
    assert "fake-privilege-test" not in trace["ephemeral_tail"]
    assert "唯一的专属制作人" not in trace["ephemeral_tail"]


def test_group_voice_requires_the_correct_action_and_a_real_keyword() -> None:
    pack = ASSETS.get_voice_anchors("fujita_kotone")
    cfg = CFG.pipeline.context_budget.voice_anchor_rag
    group = GroupContext(mode="group")

    def pick(query: str, *, action: str = "", room: GroupContext | None = group,
             enabled: bool = True, pool: VoiceAnchorsPack = pack) -> list[str]:
        _, selected = select_voice_anchors(
            pack=pool, query=query, turn_count=2, cfg=cfg, action=action, group=room,
            group_social_enabled=enabled,
        )
        return [p.id for p in selected]

    assert pick("你可以准备个欢迎她的表情") == []
    assert pick("我都选红的") == []
    assert pick("我周末放假", action="comfort") == []
    assert pick("我周末放假", room=continuation()) == []
    assert pick("好可爱", pool=VoiceAnchorsPack()) == []
    assert len(pick("周末放假好无聊")) == 1
    assert len(pick("你笑起来好可爱，衣服好看")) == 1
    assert pick("你笑起来好可爱") == pick("你笑起来好可爱")
    assert len(pick("周末放假好无聊", enabled=False)) == cfg.top_k
    assert pick("我都选红的", room=None) == pick("我都选红的", enabled=False, room=None)
    assert pick("我都选红的", room=None) == []  # profile has no matching private example
    base_cfg = cfg.model_copy(update={"private_library": "base"})
    _, base_pairs = select_voice_anchors(pack=pack, query="我都选红的", turn_count=2, cfg=base_cfg)
    assert len(base_pairs) == base_cfg.top_k
    casual = VoiceAnchorsPack(pairs=[p for p in pack.pairs if p.social_act == "casual_banter"])
    assert pick("这部动画太好看了", pool=casual) == []


@pytest.mark.asyncio
async def test_actual_group_turn_does_not_inject_an_unrelated_style_example() -> None:
    g = GroupContext(mode="group", speaker_id="a", mentioned_bot=True)
    trace, _ = await run("我都选红的", g, Reader())
    voice = trace["rag_retrieval"]["retrieval_status"]["voice"]
    assert voice["bucket"] == "casual_banter" and not voice["selected"] and not voice["retained"]
