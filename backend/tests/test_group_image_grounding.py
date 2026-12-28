"""Synthetic group-image checks. No network, archived messages or untrusted names in cues."""
from __future__ import annotations

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.grounding import decide, image_hints
from backend.engine.layer3_agent_loop.reply_plan import plan_reply
from backend.engine.layer4_post_gate.evidence_gate import (
    build_evidence_ledger,
    grounding_violations,
    sync_delivery,
)
from backend.engine.shared.models import (
    ConversationProfile,
    ConversationState,
    EvidenceLedger,
    GroupImageItem,
    ImageEvidence,
)
from backend.tests.conftest import REPO_ROOT

ASSETS = FileSystemAssetProvider(REPO_ROOT)
CFG = ASSETS.get_config()
SCENE = "绿色卡通鳄鱼，黑色瞳。\n画面文字：右上红色标志，鳄鱼朝标志抬腿踢，旁边写着‘滚！’。"
TOY = ImageEvidence(
    visual="模糊的黑白照片，白色圆头人形玩偶，黑色圆眼。",
    comparison="外观候选（非确认）：花海佑芽，标准形象为红棕短发、棕眼，相似度0.79。",
)


def evaluate(image: ImageEvidence, question: str, *, group: bool = True) -> tuple[EvidenceLedger, str]:
    state = ConversationState()
    ledger = build_evidence_ledger(question, attachments=[image])
    ledger.decision = decide(state, ledger, ASSETS.get_world_canon(), CFG.gates,
                             question=question, titles=CFG.pipeline.understanding.visual_titles)
    plan = plan_reply(question, state, ConversationProfile(character_id="sample"), None,
                      CFG.pipeline.conversation, CFG.gates, decision=ledger.decision, group_chat=group)
    return ledger, "".join(plan.cues)


@pytest.mark.parametrize("question", ["", "这是什么意思？"])
def test_eyes_alone_do_not_make_a_scene_an_unknown_person(question: str) -> None:
    ledger, cues = evaluate(ImageEvidence(visual=SCENE), question)
    assert ledger.decision.identity == "none" and not ledger.decision.identity_question
    assert all(word in cues for word in ("动作", "标志", "配字", "谐音", "背景", "不执行"))
    assert "认不准" not in cues and "滚" not in cues


@pytest.mark.parametrize("caption", ["蓝眼玩偶", "卡通女孩，黑色瞳", "插画，金发蓝眼"])
def test_positive_figure_cues_still_support_identity_checks(caption: str) -> None:
    ledger, _ = evaluate(ImageEvidence(visual=caption), "")
    assert ledger.decision.identity == "unresolved"
    ledger, cues = evaluate(ImageEvidence(visual=SCENE + "\n发布者：花海佑芽"), "这是谁？")
    assert ledger.decision.identity == "unresolved" and ledger.decision.identity_question
    assert not ledger.decision.candidates and "不能认人" in cues


@pytest.mark.parametrize("question", ["", "猜一下", "这只玩偶是谁？"])
def test_local_comparison_allows_only_a_guess_in_group(question: str) -> None:
    ledger, cues = evaluate(TOY, question)
    assert ledger.decision.local_candidate == "花海佑芽"
    assert "花海佑芽" in cues and "黑白" in cues and "猜" in cues and "确证" in cues
    assert "红棕" not in cues and "0.79" not in cues
    args = ledger, ConversationState(), CFG.gates, ""
    assert not grounding_violations("看着有点像花海佑芽。", *args)
    assert grounding_violations("这只肯定是花海佑芽。", *args)


def test_group_cues_do_not_change_private_preferences_or_override_a_watermark() -> None:
    _, private = evaluate(TOY, "你喜欢吗？", group=False)
    assert "喜欢" in private and "花海佑芽" not in private
    opposed = TOY.model_copy(update={"visual": TOY.visual + "\n水印：THE IDOLM@STER Cinderella Girls"})
    ledger, cues = evaluate(opposed, "")
    assert ledger.decision.identity == "disputed" and not ledger.decision.local_candidate
    assert "花海佑芽" not in cues and "水印" in cues


@pytest.mark.parametrize("question", ["", "这是什么意思？", "这是谁？"])
def test_lookup_hints_must_be_delivered_and_stay_tentative(question: str) -> None:
    image = ImageEvidence(visual=SCENE, research="图中是网络迷因形象“小绿球”。（来源：小绿球表情合集）",
                          research_status="searched")
    ledger, cues = evaluate(image, question)
    assert "小绿球" not in cues and "检索" in cues and "看着像" in cues
    hints, labels = image_hints(ledger)
    assert labels == {ledger.image_ids[0]: "小绿球"}
    args = ledger, ConversationState(), CFG.gates, ""
    sync_delivery(ledger, [], labels, False)
    assert not ledger.delivered_image_candidates
    if question == "这是谁？":
        assert grounding_violations("看着像小绿球。", *args)
    sync_delivery(ledger, list(hints), labels, False)
    assert not grounding_violations("看着像小绿球。", *args)
    assert "identity_unverified" in grounding_violations("这就是小绿球。", *args)


def test_mismatched_search_never_licenses_a_guess() -> None:
    image = ImageEvidence(visual="蓝眼玩偶", research="图中是角色“小绿球”，红眼。（来源：小绿球海报）",
                          research_status="searched")
    ledger, cues = evaluate(image, "这是谁？")
    assert "image:appearance_mismatch" in ledger.decision.conflicts
    assert not image_hints(ledger)[0] and "小绿球" not in cues and "看着像" not in cues


@pytest.mark.parametrize("separator", [" ", "\r\n"])
def test_recent_image_keeps_comparison_separate_from_subject_and_lookup(separator: str) -> None:
    caption = TOY.comparison + separator + TOY.visual + "\n发布者：有村麻央"
    recent = GroupImageItem(image_id="old", caption=caption + "\n[联网检索参考]一只玩偶。[/联网检索参考]")
    ledger = build_evidence_ledger("那只是谁？", recent=[recent])
    image, = ledger.images
    assert image.origin == "recent" and image.reference_id == "old" and not ledger.has_image
    assert image.comparison == TOY.comparison and image.parts.subject == TOY.visual
    assert image.research == "一只玩偶。" and "visual_comparison" in ledger.evidence_sources
    decision = decide(ConversationState(), ledger, ASSETS.get_world_canon(), CFG.gates, question="那只是谁？")
    assert decision.local_candidate == "花海佑芽" and not decision.sources.get("recent_caption")
    assert "红棕短发" not in decision.visual_clues and "棕眼" not in decision.visual_clues


def test_current_and_recent_images_never_share_a_local_guess() -> None:
    rejected = "参考图匹配不足，图库之间候选冲突。"
    old = GroupImageItem(image_id="old", caption=f"{TOY.comparison} {TOY.visual}")
    second = GroupImageItem(image_id="second", caption=f"{rejected} 蓝眼玩偶")
    ledger = build_evidence_ledger("", attachments=[ImageEvidence(visual=SCENE)], recent=[old, second])
    assert [im.comparison for im in ledger.images] == ["", TOY.comparison, rejected]
    assert [im.visual for im in ledger.images] == [SCENE, TOY.visual, "蓝眼玩偶"]
    decision = decide(ConversationState(), ledger, ASSETS.get_world_canon(), CFG.gates, question="")
    assert not decision.local_candidate and not decision.visual_clues
