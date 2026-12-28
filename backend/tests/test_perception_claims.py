"""Contrasts for first-person perception, recall and web attribution."""
from __future__ import annotations

import pytest
from backend.engine.layer4_post_gate.evidence_gate import (
    build_evidence_ledger,
    detect_unsupported_claims,
)
from backend.engine.shared.models import ImageEvidence


@pytest.mark.parametrize("answer", [
    "她可能看到了，等她有空再回吧。", "你看到这张图了吗？", "小林刚看过那张照片。",
    "她说“我刚看到了照片，图里有一只小狗”。", "我刚看了一眼群消息。",
    "我看见你发的文字啦。", "我没看到你发的图。", "图片我没看清。", "我看到了群里的新闻。",
    "我刚看了一眼图书馆的开放时间。", "你可以再打开原图看看。", "我刚才看了群里的图片说明文字。",
])
def test_other_people_and_unrelated_objects_are_not_image_claims(answer: str) -> None:
    for question in ("她收到消息了吗", "有看到我的截图吗"):
        assert not detect_unsupported_claims(answer, build_evidence_ledger(question))


@pytest.mark.parametrize("answer", ["看到了呀。", "我刚才看见了，怎么啦？", "我又看了一眼呢。"])
def test_elliptical_answer_needs_image_context(answer: str) -> None:
    assert not detect_unsupported_claims(answer, build_evidence_ledger("刚发的群消息看到没"))
    assert not detect_unsupported_claims(answer, build_evidence_ledger("去图书馆吗"))
    assert detect_unsupported_claims(answer, build_evidence_ledger("刚发的图看到了吗")) == ["image"]
    assert detect_unsupported_claims(answer, build_evidence_ledger("", attachments=[ImageEvidence()])) == ["image"]


@pytest.mark.parametrize("answer", [
    "我刚看到你发的图啦。", "看见那张照片了！", "我刚刚又打开原图看了一遍。", "我刚看到原图。", "我看了你发的这张图。",
    "我放大了你的截图。", "我现在能看见图片了。", "你发的图我又看了一遍。",
])
def test_direct_claims_require_current_pixels(answer: str) -> None:
    assert detect_unsupported_claims(answer, build_evidence_ledger("")) == ["image"]
    prior = ImageEvidence(visual="一只小狗", origin="recent")
    recalled = build_evidence_ledger("当时呢", private_reference=prior)
    assert detect_unsupported_claims(answer, recalled) == ["image"]
    assert not detect_unsupported_claims("我记得那张图里有只小狗。", recalled)
    current = build_evidence_ledger("", attachments=[ImageEvidence(visual="一只小狗")])
    assert not detect_unsupported_claims(answer, current)


@pytest.mark.parametrize("answer", [
    "我查了一下聊天记录。", "我查过自己的课表了。", "我检查了一下作业。", "我找到了你的消息。", "我查了本地资料。",
    "可以去官网查查。", "你上网查过这条消息吗？", "她查了新闻。", "同学说她刚在网上搜过。", "我按你的要求查了聊天记录。",
    "他说：「我查了，搜到明天的价格了。」", "我还没有查过官网。", "要不我再查查？",
])
def test_only_affirmative_external_lookup_by_speaker_is_a_web_claim(answer: str) -> None:
    assert not detect_unsupported_claims(answer, build_evidence_ledger(""))


@pytest.mark.parametrize("answer", [
    "刚刚上网查了。", "我刚才查了一下。", "我搜到了明天的天气。", "联网搜索过了。",
    "我在网上找到了最新价格。", "她没查到，但我查到是八点。", "我刚帮你搜了一下呢。",
    "我在网上刷到官方消息。", "我刚搜到明晚八点开场。",
])
def test_explicit_search_claim_is_still_gated(answer: str) -> None:
    assert detect_unsupported_claims(answer, build_evidence_ledger("")) == ["web"]


def test_no_claim_hides_an_unrelated_one() -> None:
    answer = "她也许看到了，但我刚才看了你发的截图。我没搜到新闻，不过刚查到八点开售。"
    assert detect_unsupported_claims(answer, build_evidence_ledger("")) == ["image", "web"]
