"""Synthetic private-channel contrasts. No archived dialogues or real images."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock

import httpx
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.message_content import ImageRef, ParsedQQMessage, attachment_evidence
from backend.adapters.qq_bot.vision_caption import VisionCaptioner
from backend.adapters.qq_bot.visual_clues import appearance_candidate, enrich_comparison
from backend.engine.layer1_perception.conversation import perceive
from backend.engine.layer2_context_rag.grounding import decide, private_image_memory
from backend.engine.layer4_post_gate.evidence_gate import (
    build_evidence_ledger,
    detect_unsupported_claims,
    evidence_note,
    grounded_replacement,
    grounding_violations,
)
from backend.engine.shared.models import ConversationState, ImageEvidence
from backend.tests.conftest import REPO_ROOT
from backend.tests.test_qq_message_vision import _tiny_png

ASSETS = FileSystemAssetProvider(REPO_ROOT)
CFG = ASSETS.get_config()
SCREEN = "游戏插画，淡粉紫色波波头短发、蓝紫色眼瞳。"
ART = "动漫Q版表情包，金发双低麻花辫，白色发夹，带着一只黄鸭。"


@pytest.mark.parametrize(("visual", "expected"), [
    (ART, "藤田琴音"),
    ("手绘卡通插画，金发，两侧低辫，露出虎牙。", "藤田琴音"),
    (SCREEN, "有村麻央"),
    ("插画，白发短发，粉色外套蓝色纽扣。", ""),
    ("动漫插画，金发。", ""),
    ("自拍照片，穿着卡通卫衣的真人，金发双麻花辫。", ""),
    ("插画，两位女孩，金发双麻花辫和红棕短发。", ""),
    ("漫画，头发看不清。画面文字：金发双辫。", ""),
    ("卡通玩偶。发布者：金发双辫。", ""),
    ("插画，粉色短发，绿色瞳孔。", ""),
    ("卡通插画，金发，双马尾。", ""),
    ("玩偶，金棕色短发。", ""),
])
def test_independent_features_only(visual: str, expected: str) -> None:
    assert appearance_candidate(REPO_ROOT, visual) == expected


def test_weak_candidate_does_not_override_a_conflict() -> None:
    assert "外观候选" not in enrich_comparison(REPO_ROOT, ART, "参考图匹配不足，图库之间候选冲突。")
    assert "冲突" in enrich_comparison(REPO_ROOT, ART, "外观候选（非确认）：有村麻央。")


def ledger_for(visual: str):
    compare = enrich_comparison(REPO_ROOT, visual, "")
    prior = ImageEvidence(origin="recent", reference_id="turn:1", visual=visual, comparison=compare,
                          research="旧图检索结果", research_status="searched")
    ledger = build_evidence_ledger("这个是谁", attachments=[], private_reference=prior)
    ledger.decision = decide(ConversationState(), ledger, ASSETS.get_world_canon(), CFG.gates,
                             question="这个是谁", titles=CFG.pipeline.understanding.visual_titles)
    return ledger


def test_previous_image_licenses_recollection_only() -> None:
    ledger = ledger_for(SCREEN)
    assert not ledger.has_image and not ledger.image_ids and not ledger.image_research_used
    assert not ledger.images[0].research
    assert "can_see_image=false" in evidence_note(ledger)
    assert ledger.decision.candidates == ["有村麻央"]
    answer = "你问刚才那张图里的人呀？看着有点像麻央前辈。"
    assert not detect_unsupported_claims(answer, ledger)
    assert detect_unsupported_claims(answer, build_evidence_ledger("这个是谁", attachments=[])) == ["image"]
    for false_claim in ("我刚又打开原图看了。", "我现在看见这张图了。", "我刚放大了那张照片。", "我又看了一眼呢。"):
        assert detect_unsupported_claims(false_claim, ledger) == ["image"]
    assert "web" in detect_unsupported_claims("我刚才查了一下。", ledger)
    assert "看不到图" not in grounded_replacement(["image"], ledger, ConversationState())


def test_private_question_matches_with_a_vocative() -> None:
    for question in ("宝贝，这个是谁呀？", "这个是谁呀？"):
        assert perceive(question, [], None, CFG.pipeline.conversation, CFG.gates).intent == "followup"


@pytest.mark.parametrize("origin", ["recent", "current", "quote"])
def test_self_guess_survives_hedging_and_fallback(origin: str) -> None:
    ledger = ledger_for(ART)
    if origin != "recent":
        decided = ledger.decision
        image = ledger.images[0].model_copy(update={"origin": origin})
        ledger = build_evidence_ledger("这个是谁", attachments=[image])
        ledger.decision = decided
    ledger.decision.is_self_candidate = True
    args = (ledger, ConversationState(), CFG.gates, "")
    for guess in ("看着像是Q版的我。", "看起来像迷你版的我。", "这不会就是我吧？"):
        assert not grounding_violations(guess, *args)
    assert grounding_violations("这就是我本人。", *args)
    for tag in ("identity:unsupported", "identity:uncertain"):
        reply = grounded_replacement([tag], ledger, ConversationState())
        assert "像我" in reply and "金发" in reply and "白发" not in reply
        assert not grounding_violations(reply, *args)
        assert not detect_unsupported_claims(reply, ledger)
    ledger.decision.conflicts.append("identity_challenged")
    assert "像我" not in grounded_replacement(["identity:unsupported"], ledger, ConversationState())


def test_do_not_take_credit_for_a_different_character() -> None:
    ledger = ledger_for(SCREEN)
    for guess in ("我猜是我自己吧。", "看着像我。", "看起来像Q版的我呀。"):
        assert grounding_violations(guess, ledger, ConversationState(), CFG.gates, "")
    assert ledger.decision.local_candidate in grounded_replacement(["identity:unsupported"], ledger, ConversationState())


def test_unidentified_plush_does_not_default_to_the_speaker() -> None:
    ledger = ledger_for("白绒帽子下面是一只玩偶，头发被遮住。")
    args = (ledger, ConversationState(), CFG.gates, "")
    assert grounding_violations("这只看着像我。", *args) == ["identity:unsupported"]
    assert not grounding_violations("不太像我吧，我还真认不出来。", *args)


def test_candidate_is_a_guess_and_cannot_outrank_a_conflicting_watermark() -> None:
    ledger = ledger_for(SCREEN)
    args = (ledger, ConversationState(), CFG.gates, "")
    assert not grounding_violations("那张图里看起来像麻央前辈。", *args)
    assert grounding_violations("她肯定是有村麻央。", *args)
    assert grounding_violations("我猜是小青。", *args)
    disputed = ledger_for(SCREEN + "\n水印：THE IDOLM@STER Cinderella Girls")
    assert disputed.decision.identity == "disputed"
    assert "image:work_mismatch" in disputed.decision.conflicts


@pytest.mark.parametrize("sep", [" ", "\n"])
def test_store_only_authorized_public_subject_and_comparison(sep: str) -> None:
    compare = enrich_comparison(REPO_ROOT, ART, "")
    parsed = ParsedQQMessage(images=[ImageRef("", "current")])
    image, = attachment_evidence(parsed, [compare + sep + ART + "\n发布者：作者甲\n[联网检索参考]旧搜索[/联网检索参考]"])
    assert private_image_memory([image], None, 7) == {"source_turn": 7, "visual": ART, "comparison": compare}
    assert not private_image_memory([image, image], None, 8)
    assert not private_image_memory([], None, 8)
    assert not private_image_memory([ImageEvidence(visual="https://example.org")], None, 8)


@pytest.mark.asyncio
async def test_vision_cache_tracks_the_question_and_never_sends_private_context() -> None:
    prompts: list[str] = []
    research = AsyncMock()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, content=_tiny_png())
        prompts.append(json.loads(req.content)["messages"][0]["content"][0]["text"])
        caption = ART + "[TAGS]类型=表情包;候选名=无;不确定=是[/TAGS]"
        return httpx.Response(200, json={"choices": [{"message": {"content": caption}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        cap = VisionCaptioner(api_key="fake", client=client, visual_root=REPO_ROOT,
                              web_research=research, web_research_enabled=True)
        link = "https://gchat.qpic.cn/same.png"
        for hint in ("用户本轮说的话：<@999>这个是谁\n前文：保密", "用户本轮说的话：写了什么",
                     "[近期在辨认虚构角色]\n用户本轮说的话：", "用户本轮说的话：写了什么"):
            result = await cap.describe(link, context_hint=hint)
            assert "藤田琴音" in result
        assert len(prompts) == 3
        assert "这个是谁" in prompts[0] and "保密" not in prompts[0] and "999" not in prompts[0]
        assert "写了什么" in prompts[1] and "近期在辨认" in prompts[2]
        research.research_image.assert_not_awaited()
