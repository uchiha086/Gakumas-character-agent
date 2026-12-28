"""Unresolved image identity should prompt for evidence appropriate to the visual medium."""

from __future__ import annotations

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer4_post_gate.evidence_gate import (
    build_evidence_ledger,
    grounded_replacement,
    grounding_violations,
)
from backend.engine.shared.models import ConversationState, ImageEvidence
from backend.tests.conftest import REPO_ROOT

rules = FileSystemAssetProvider(REPO_ROOT).get_config().gates


@pytest.mark.parametrize(("visual", "prompt"), [
    ("低清晰度黑白表情包，圆头角色大张着嘴。", "原图"),
    ("手机截图，中央是圆头角色。", "完整"),
    ("漫画书页，画面里有一个圆头角色。", "那一页"),
    ("主体：黑白插画。图中文字：先翻到漫画书页。", "线索"),
    ("", "线索"),
])
def test_unknown_character_fallback_respects_visual_medium(visual: str, prompt: str) -> None:
    state = ConversationState()
    image = ImageEvidence(origin="quote", visual=visual, research="有帖子猜测是漫画书页里的小青")
    ledger = build_evidence_ledger("", attachments=[image])
    ledger.decision.identity_question = True
    ledger.decision.identity = "unresolved"
    hits = grounding_violations("角色叫小青。", ledger, state, rules, "")
    assert "identity:unsupported" in hits
    answer = grounded_replacement(hits, ledger, state)
    assert prompt in answer and "小青" not in answer
    assert ("那一页" in answer) == (prompt == "那一页")
    assert not grounding_violations(answer, ledger, state, rules, "")


def test_unresolved_identity_does_not_borrow_medium_from_a_different_image() -> None:
    ledger = build_evidence_ledger("", attachments=[
        ImageEvidence(visual="漫画书页"), ImageEvidence(visual="手机截图"),
    ])
    ledger.decision.identity_question = True
    ledger.decision.identity = "disputed"
    result = grounded_replacement(["identity:unsupported"], ledger, ConversationState())
    assert "线索" in result and "书页" not in result and "截图" not in result
