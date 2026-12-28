"""R5: structured image evidence is scoped to the pictured subject."""
from __future__ import annotations

import pytest
from backend.adapters.qq_bot.message_content import ImageRef, ParsedQQMessage, attachment_evidence
from backend.engine.layer1_perception.conversation import person_names
from backend.engine.layer2_context_rag.grounding import decide, image_hints
from backend.engine.layer4_post_gate.evidence_gate import (
    build_evidence_ledger,
    grounded_replacement,
    grounding_violations,
)
from backend.engine.shared.models import ConversationState, GroupImageItem, ImageEvidence
from backend.tests.test_research_followup import assets

cfg = assets.get_config()
pack = assets.get_world_canon()
screen = ("手机截图，插画角色粉色短发、蓝瞳、无发饰。\n可辨文字：\n"
          "- 发布者 @mao_example · 8小时\n- 早上好\n- 底部水印：THE IDOLM@STER☆Cinderella Girls ©Studio")
bad = "图中是《学园偶像大师》的角色月村手毬。（来源：听音乐、跑步日记）"


def evaluate(*images, question="这个是谁", recent=None):
    ledger = build_evidence_ledger("", attachments=list(images), recent=recent)
    ledger.decision = decide(ConversationState(), ledger, pack, cfg.gates, question=question,
                             titles=cfg.pipeline.understanding.visual_titles)
    return ledger


def test_account_and_source_title_are_not_subjects() -> None:
    parsed = ParsedQQMessage(images=[ImageRef("", "quote")])
    image, = attachment_evidence(parsed, [screen + "\n[联网检索参考]" + bad + "[/联网检索参考]"], ["searched"])
    parts = image.parts
    assert "粉色" in parts.subject and "早上好" in parts.body and "mao" in parts.publisher
    assert "Cinderella Girls" in parts.watermark and "mao" not in parts.public
    assert not person_names("@mao_example", pack.entities) and person_names("Mao", pack.entities)
    result = evaluate(image).decision
    assert not result.sources.get("visual")
    assert result.candidates == ["月村手毬"]
    assert "image:work_mismatch" in result.conflicts and "image:off_topic" in result.conflicts
    assert result.identity == "disputed"
    recent = GroupImageItem(image_id="r", caption=screen + "[联网检索参考]一幅插画（来源：有村麻央）[/联网检索参考]")
    assert not evaluate(recent=[recent]).decision.candidates


@pytest.mark.parametrize("answer", [
    "哦这个我知道！是《偶像大师 灰姑娘女孩》的輿水幸子，头上那只小兔子是她的标志。不过我不敢说百分百就是她。",
    "蓝色的短头发，红眼睛，没戴发饰……看着像莉亚，但画风不太像官方，我也不敢打包票。",
    "粉色短发、蓝眼睛，看着像小青，我也不敢打包票。", "我猜有点像小玲。", "瞧着像小晴。",
    "是小青呀，不过我也不确定。", "她戴着兔耳发饰。", "角色叫小青。", "像是《新作》的小青。",
    "八成是有村麻央吧。", "小青！", "小青吧？不确定。", "最像的是小青吧。", "我觉得图里的是小青。", "粉色短发，蓝瞳，头上那只小兔子是她的标志。",
])
def test_disputed_subject_cannot_be_replaced_by_a_new_guess(answer) -> None:
    ledger = evaluate(ImageEvidence(visual=screen, research=bad, research_status="searched"))
    assert image_hints(ledger) == ({}, {})
    hits = grounding_violations(answer, ledger, ConversationState(), cfg.gates, "")
    assert hits
    safe = grounded_replacement(hits, ledger, ConversationState())
    assert "灰姑娘女孩" in safe and "粉" in safe and "手毬" not in safe and "mao" not in safe
    assert not grounding_violations(safe, ledger, ConversationState(), cfg.gates, "")


@pytest.mark.parametrize("body", ["图里是粉发蓝眼的女孩子，没法确认名字。", "水印上写着 Cinderella Girls。",
                                   "看着像是个蓝眼睛的女孩子。", "有点像个玩偶，具体我不清楚。",
                                   "像是《灰姑娘女孩》的角色。", "看不清，还是得看原图。", "我不知道呀。",
                                   "角色我不太认得，你有原图吗？", "我只看得出这是张插画。"])
def test_supported_observations_survive(body) -> None:
    ledger = evaluate(ImageEvidence(visual=screen, research=bad, research_status="searched"))
    assert not grounding_violations(body, ledger, ConversationState(), cfg.gates, "")


def test_title_relevance_and_visual_consistency_are_independent() -> None:
    name = "图中是《学园偶像大师》的月村手毬"
    good = ImageEvidence(visual="截图，蓝色长发。", research_status="searched",
                         research=name + "，蓝色长发。（来源：月村手毬介绍）")
    ledger = evaluate(good)
    assert not ledger.decision.conflicts and image_hints(ledger)[0]
    for changes in ({"visual": "粉色短发"}, {"research_status": "unverified"},
                    {"research": name + "。（来源：早餐食谱）"}):
        assert not image_hints(evaluate(good.model_copy(update=changes)))[0]
    pair = evaluate(good, good.model_copy(update={"visual": "粉色短发"}))
    assert list(image_hints(pair)[0]) == pair.image_ids[:1]
    location = evaluate(ImageEvidence(visual="照片，澳门街道", research_status="skipped_photo"),
                        question="这是哪里")
    assert not grounding_violations("这是澳门呀。", location, ConversationState(), cfg.gates, "")


def test_rejected_image_lookup_reports_search_without_confirming_identity() -> None:
    from backend.engine.layer1_perception.research_followup import image_statuses

    ledger = evaluate(ImageEvidence(visual=screen, research=bad, research_status="searched"))
    assert image_statuses(ledger, cfg) == ["inconclusive"]
    answer = grounded_replacement(["identity:unsupported"], ledger, ConversationState())
    assert "水印" in answer and "图搜" in answer and "手毬" not in answer
    assert not grounding_violations(answer, ledger, ConversationState(), cfg.gates, "")


def test_single_line_publisher_does_not_hide_the_actual_ocr_body() -> None:
    im = ImageEvidence(visual="主体：插画。作者：小青 @mao_sketch 正文：先说好，别忘了。水印：Cinderella Girls")
    assert im.parts.subject == "插画。"
    assert im.parts.body.startswith("先说好")
    assert "小青" not in im.parts.public and "Cinderella Girls" in im.parts.public


def test_pack_origin_correction_and_low_quality_identity_are_separate() -> None:
    image = ImageEvidence(visual="玩偶", research="《闪耀色彩》的仓本千奈")
    before = evaluate(image)
    after = evaluate(image.model_copy(update={"research_status": "searched",
                                              "research": image.research + "（来源：跑步日记）"}))
    for draft, ledger, expected in [
        ("这只玩偶有点像千奈。", before, False),
        ("这只玩偶看着像小青。", before, True),
        ("这只玩偶有点像千奈。", after, True),
        ("这就是千奈。", before, True),
    ]:
        assert bool(grounding_violations(draft, ledger, ConversationState(), cfg.gates, "")) == expected
