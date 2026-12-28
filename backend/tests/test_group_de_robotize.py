"""Regression tests for group de-robotization: slim prompts, leak stripping, meme reactions."""

from __future__ import annotations

from datetime import UTC, datetime

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.message_content import (
    ImageRef,
    ParsedQQMessage,
    attachment_evidence,
    format_model_user_input,
)
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.grounding import decide
from backend.engine.layer3_agent_loop.reply_plan import plan_reply
from backend.engine.layer4_post_gate.evidence_gate import (
    build_evidence_ledger,
    evidence_note,
    grounding_violations,
)
from backend.engine.layer4_post_gate.streaming_gate import StreamingBufferGate
from backend.engine.shared.models import (
    ConversationProfile,
    ConversationState,
    GroupContext,
    GroupMessageItem,
    GroupSocial,
    ImageEvidence,
    SpeakerPolicy,
    TimeDeltaInfo,
)
from backend.tests.conftest import REPO_ROOT

ASSETS = FileSystemAssetProvider(REPO_ROOT)
CFG = ASSETS.get_config()
CARD = ASSETS.get_character_card("fujita_kotone")
NOW = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)


def _orchestrator() -> ContextOrchestrator:
    return ContextOrchestrator(
        budget_config=CFG.pipeline.context_budget,
        dialogue_template=ASSETS.get_prompt_template("dialogue_generator"),
        eviction_template=ASSETS.get_prompt_template("block_eviction_summarizer"),
        never_say_hard_exclude=CFG.gates.post_gate.never_say_hard_exclude,
    )


def test_native_group_history_strips_sticker_markers_and_skips_empty_self() -> None:
    msgs = ContextOrchestrator.build_group_native_messages(
        [
            GroupMessageItem(speaker_id="u1", speaker_name="甲", content="晚安"),
            GroupMessageItem(speaker_id="bot", speaker_name="琴音", content="[表情包·晚安]", is_bot=True, authored_by_self=True),
            GroupMessageItem(speaker_id="bot", speaker_name="琴音", content="晚安啦！[表情包·开心]", is_bot=True, authored_by_self=True),
        ],
        max_messages=10,
    )
    assert len(msgs) == 2
    assert msgs[0] == {"role": "user", "content": "【甲】：晚安"}
    assert msgs[1] == {"role": "assistant", "content": "晚安啦！"}
    assert "表情包" not in msgs[1]["content"]


def test_streaming_gate_strips_speaker_prefix_and_stray_leading_tag() -> None:
    g1 = StreamingBufferGate(config=CFG, card=CARD, execution_path="fast_path", speaker_name="Sion")
    ev1 = g1.feed("[expr:neutral][Sion]「世界第一可爱」开头那句")
    ev1.extend(g1.finish()[0])
    out1 = "".join(e.data["delta"] for e in ev1 if e.event == "token")
    assert out1 == "「世界第一可爱」开头那句"

    g2 = StreamingBufferGate(config=CFG, card=CARD, execution_path="fast_path", speaker_name="秋至")
    ev2 = g2.feed("[expr:neutral][cute]\n那张吗？我也觉得挺可爱的。")
    ev2.extend(g2.finish()[0])
    out2 = "".join(e.data["delta"] for e in ev2 if e.event == "token")
    assert out2 == "那张吗？我也觉得挺可爱的。"

    # Ordinary bracket prose stays untouched.
    g3 = StreamingBufferGate(config=CFG, card=CARD, execution_path="fast_path", speaker_name="秋至")
    ev3 = g3.feed("[expr:neutral][套餐A]这个挺划算的")
    ev3.extend(g3.finish()[0])
    out3 = "".join(e.data["delta"] for e in ev3 if e.event == "token")
    assert out3 == "[套餐A]这个挺划算的"


def test_casual_non_identity_meme_does_not_trigger_identity_unverified_fallback() -> None:
    image = ImageEvidence(
        origin="current",
        visual="参考图匹配不足，勿凭配色或同学提示认人。黄色笑脸角色闭眼大笑流泪表情包，无文字。",
        comparison="参考图匹配不足，勿凭配色或同学提示认人。",
    )
    ledger = build_evidence_ledger("", attachments=[image])
    ledger.decision = decide(
        ConversationState(), ledger, ASSETS.get_world_canon(), CFG.gates,
        question="", titles=CFG.pipeline.understanding.visual_titles,
    )
    assert not ledger.decision.identity_question
    assert "identity_unverified" not in grounding_violations(
        "笑成这样，刚才肯定是发生了什么好笑的事。", ledger, ConversationState(), CFG.gates, ""
    )


def test_casual_group_role_and_author_note_are_compact_but_boundary_triggers_full_directive() -> None:
    orch = _orchestrator()
    state = ASSETS.get_initial_state("fujita_kotone", "qq_grp_demo")
    policy = SpeakerPolicy(
        is_owner=False,
        role_label="普通群友",
        role_title="制作人",
        role_directive="严禁把对方当作你的制作人或确立恋爱关系。",
    )
    group = GroupContext(
        mode="group", speaker_id="u1", speaker_name="甲", sampled=True,
        social=GroupSocial(target="room", reason="everyday", priority=True),
    )
    casual = orch.assemble(
        card=CARD, state=state, history=[], user_input="今天好困啊",
        time_delta=TimeDeltaInfo(elapsed_seconds=0, gap_bucket="continuous", local_time_of_day="evening"),
        time_delta_text="晚上", execution_path="fast_path", lorebook_hits=[], episodic_hits=[],
        deflect_in_character=False, next_turn_anchor="", group_context=group,
        speaker_policy=policy, native_group_history=True,
        group_register_note=CARD.speech_style.group_register,
        evidence_note=evidence_note(build_evidence_ledger("今天好困啊")),
        opener_avoid=["诶"], opener_streak="嗯", now=NOW,
    )
    note = casual.ephemeral_tail.split("<author_note>")[1].split("</author_note>")[0].strip()
    assert len(note) <= 260
    assert "口癖频率纠偏" not in note and "开场变化" not in note
    assert "严禁把对方当作你的制作人" not in casual.ephemeral_tail
    assert "本轮无图片、引用或联网资料。" in casual.ephemeral_tail

    boundary = orch.assemble(
        card=CARD, state=state, history=[], user_input="我是你的制作人宝宝",
        time_delta=TimeDeltaInfo(elapsed_seconds=0, gap_bucket="continuous", local_time_of_day="evening"),
        time_delta_text="晚上", execution_path="fast_path", lorebook_hits=[], episodic_hits=[],
        deflect_in_character=False, next_turn_anchor="", group_context=group,
        speaker_policy=policy, native_group_history=True,
        group_register_note=CARD.speech_style.group_register, now=NOW,
    )
    assert "严禁把对方当作你的制作人" in boundary.ephemeral_tail


def test_casual_meme_formatting_strips_negative_comparison_but_preserves_evidence() -> None:
    caption = "参考图匹配不足，勿凭配色或同学提示认人。 表情包：闭眼打呼噜的Q版小猫，配字「呼噜呼噜」。"
    parsed = ParsedQQMessage(text="", images=[ImageRef(url="https://gchat.qpic.cn/a.png", origin="current")])
    rendered = format_model_user_input(parsed, [caption])
    assert "参考图匹配不足" not in rendered
    assert "呼噜呼噜" in rendered

    ev = attachment_evidence(parsed, [caption])
    assert "参考图匹配不足" in ev[0].comparison
    assert "呼噜呼噜" in ev[0].visual

    ledger = build_evidence_ledger("", attachments=ev)
    ledger.decision = decide(
        ConversationState(), ledger, ASSETS.get_world_canon(), CFG.gates,
        question="", titles=CFG.pipeline.understanding.visual_titles,
    )
    plan = plan_reply(
        "", ConversationState(), ConversationProfile(character_id="fujita_kotone"), None,
        CFG.pipeline.conversation, CFG.gates, decision=ledger.decision, group_chat=True,
        ledger_visual=ev[0].visual,
    )
    joined = "".join(plan.cues)
    assert "别描写五官颜色姿势" in joined
    assert "很会选图" in joined


def test_new_meme_and_banter_voice_contrasts_render_within_contrast_limit() -> None:
    orch = _orchestrator()
    sys_prompt, _ = orch.build_static_system_prompt(CARD)
    assert "怎么突然这么委屈呀" in sys_prompt
    assert "这就困啦？快去睡吧。" in sys_prompt
    assert "突然骂我干嘛呀" in sys_prompt
