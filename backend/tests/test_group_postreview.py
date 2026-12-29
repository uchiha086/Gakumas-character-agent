"""Post-review regressions for group silence diagnostics and reviewed config pairs."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.group_social import Decision
from backend.engine.layer1_perception.group_address import SILENCE_REASONS, decide_participation
from backend.engine.shared.models import (
    ConversationUnderstanding,
    GroupContext,
    GroupSocial,
    RetrievalPlan,
)
from backend.tests.conftest import REPO_ROOT
from evals import v4_c2c_cases as cases

ASSETS = FileSystemAssetProvider(REPO_ROOT)
CFG = ASSETS.get_config()
NOW = datetime(2026, 12, 28, 10, 0, tzinfo=UTC)


def test_explicit_silence_reason_is_not_overridden_by_social_hold() -> None:
    generic = Decision().skip_summary()
    decision = Decision()
    decision.declined(
        {
            "reason": "skipped:social",
            "silence_reason": "target_unclear",
            "understanding": "ok",
            "model_target": "unknown",
            "model_participation": "react",
            "model_confidence": "medium",
            "social_hold": "closed",
        }
    )
    assert decision.silence_reason == "target_unclear"
    summary = decision.skip_summary()
    assert summary == "无法确认这句话在对谁说"
    assert summary != "话题已收尾"
    assert summary != generic


def test_every_silence_reason_has_a_distinct_specific_summary() -> None:
    generic = Decision().skip_summary()
    summaries: dict[str, str] = {}
    for reason in sorted(SILENCE_REASONS):
        summary = Decision(silence_reason=reason).skip_summary()
        assert summary, reason
        assert summary != generic, reason
        summaries[reason] = summary
    assert len(summaries) == len(SILENCE_REASONS)
    assert len(set(summaries.values())) == len(SILENCE_REASONS)


def test_secondary_fields_never_override_explicit_main_reason() -> None:
    generic = Decision().skip_summary()
    for reason in sorted(SILENCE_REASONS):
        clean = Decision(silence_reason=reason).skip_summary()
        decision = Decision(
            status="skipped",
            detail="skipped:social",
            model_target="unknown",
            model_participation="silent",
            model_confidence="low",
            social_hold="closed",
            understanding="ok",
            verdict="skipped:social",
            participation="silent",
            silence_reason=reason,
        )
        summary = decision.skip_summary()
        assert summary and summary != generic, reason
        if reason == "model_hold":
            assert summary == "话题已收尾"
        else:
            assert summary == clean, f"{reason} was overridden: {summary}"


def test_decide_participation_reports_target_unclear_as_main_reason_over_closed_hold() -> None:
    group = GroupContext(
        mode="group",
        sampled=True,
        speaker_id="u1",
        speaker_name="甲",
        social=GroupSocial(target="room", reason="everyday", priority=True, motive="reading"),
    )
    understood = ConversationUnderstanding(
        status="ok",
        plan=RetrievalPlan(
            intent="chat",
            target="unknown",
            participation="react",
            confidence="medium",
            social_hold="closed",
        ),
    )
    payload: dict[str, Any] = {"reason": "skipped:no_opening", "should_reply": False}
    allowed = decide_participation(
        group,
        payload,
        understood,
        True,
        CFG,
        NOW,
        motive="想聊聊看书的感觉。",
    )
    assert not allowed
    assert payload["reason"] == "skipped:social"
    assert payload["silence_reason"] == "target_unclear"
    decision = Decision()
    decision.declined(payload)
    assert decision.silence_reason == "target_unclear"
    assert decision.skip_summary() == "无法确认这句话在对谁说"
    assert "收尾" not in decision.skip_summary()


def _mock_pair(monkeypatch: pytest.MonkeyPatch, pipeline: str, gates: str) -> None:
    original = cases.file_digest
    replacements = {cases.ROOT / cases.PIPELINE_CONFIG: pipeline, cases.ROOT / cases.GATE_RULES: gates}
    monkeypatch.setattr(cases, "file_digest", lambda p: replacements[p] if p in replacements else original(p))


def test_workspace_config_pair_matches_exact_context_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    pair = cases.reviewed_config_pair()
    assert pair == (cases.V44_PIPELINE, cases.V44_GATES)
    assert cases.CONFIG_REVISIONS[pair] == "v44-expressive"
    assert cases.GATE_REVISIONS[pair[1]] == "v44-interaction"
    assert cases.file_digest(cases.ROOT / cases.PIPELINE_CONFIG) == cases.V44_PIPELINE
    assert cases.file_digest(cases.ROOT / cases.GATE_RULES) == cases.V44_GATES
    _mock_pair(monkeypatch, cases.V44_PIPELINE, cases.V43_GATES)
    with pytest.raises(ValueError, match="Frozen experiment"):
        cases.reviewed_config_pair()
    _mock_pair(monkeypatch, cases.V43_PIPELINE, cases.V43_GATES)
    pair = cases.reviewed_config_pair()
    assert pair == (cases.V43_PIPELINE, cases.V43_GATES)
    assert cases.CONFIG_REVISIONS[pair] == "v43-bilingual"
    assert cases.GATE_REVISIONS[pair[1]] == "v43-work-dialogue"
    assert cases.file_digest(cases.ROOT / cases.PIPELINE_CONFIG) == cases.V43_PIPELINE
    assert cases.file_digest(cases.ROOT / cases.GATE_RULES) == cases.V43_GATES
    _mock_pair(monkeypatch, cases.V42_PIPELINE, cases.V42_GATES)
    assert cases.CONFIG_REVISIONS[cases.reviewed_config_pair()] == "v42-bilingual"
    assert cases.GATE_REVISIONS[cases.V42_GATES] == "v42-work-dialogue"
    _mock_pair(monkeypatch, cases.HYBRID_LORE_PIPELINE, cases.ROOM_CONTEXT_GATES)
    assert cases.CONFIG_REVISIONS[cases.reviewed_config_pair()] == "qq-hybrid-lore-v1"

    _mock_pair(monkeypatch, cases.DM_NATURAL_PIPELINE, cases.ROOM_CONTEXT_GATES)
    prev_dm = cases.reviewed_config_pair()
    assert prev_dm == (cases.DM_NATURAL_PIPELINE, cases.ROOM_CONTEXT_GATES)
    assert cases.CONFIG_REVISIONS[prev_dm] == "qq-dm-natural-v1"

    _mock_pair(monkeypatch, cases.GROUP_NATURAL_PIPELINE, cases.ROOM_CONTEXT_GATES)
    prev_group = cases.reviewed_config_pair()
    assert prev_group == (cases.GROUP_NATURAL_PIPELINE, cases.ROOM_CONTEXT_GATES)
    assert cases.CONFIG_REVISIONS[prev_group] == "qq-group-natural-v1"

    _mock_pair(monkeypatch, cases.ROOM_CONTEXT_PIPELINE, cases.ROOM_CONTEXT_GATES)
    prev_pair = cases.reviewed_config_pair()
    assert prev_pair == (cases.ROOM_CONTEXT_PIPELINE, cases.ROOM_CONTEXT_GATES)
    assert cases.CONFIG_REVISIONS[prev_pair] == "qq-room-context-v1"


def test_reviewed_pair_accepts_exact_group_experience_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pair(monkeypatch, cases.GROUP_VISUAL_PIPELINE, cases.GROUP_EXPERIENCE_GATES)
    pair = cases.reviewed_config_pair()
    assert pair == (cases.GROUP_VISUAL_PIPELINE, cases.GROUP_EXPERIENCE_GATES)
    assert cases.CONFIG_REVISIONS[pair] == "qq-group-experience-v1"
    assert cases.GATE_REVISIONS[pair[1]] == "qq-group-experience-v1"


def test_previous_group_visual_pair_keeps_its_old_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_pair(monkeypatch, cases.GROUP_VISUAL_PIPELINE, cases.GROUP_VISUAL_GATES)
    pair = cases.reviewed_config_pair()
    assert pair == (cases.GROUP_VISUAL_PIPELINE, cases.GROUP_VISUAL_GATES)
    assert cases.CONFIG_REVISIONS[pair] == "v4-group-visual-fields-v1"
    assert cases.GATE_REVISIONS[pair[1]] == "v4-group-visual-fields-v1"


@pytest.mark.parametrize(
    ("pipeline", "gates"),
    [
        ("unknown", cases.GROUP_EXPERIENCE_GATES),
        (cases.ROOM_CONTEXT_PIPELINE, cases.GROUP_EXPERIENCE_GATES),
        (cases.GROUP_VISUAL_PIPELINE, cases.ROOM_CONTEXT_GATES),
        (cases.GROUP_VISUAL_PIPELINE, "unknown"),
        (cases.M0_PIPELINE, cases.GROUP_EXPERIENCE_GATES),
        (cases.G3_IMAGE_PIPELINE, cases.GROUP_EXPERIENCE_GATES),
        (cases.SHORT_COOLDOWN_PIPELINE, cases.GROUP_EXPERIENCE_GATES),
        (cases.BANTER_PIPELINE, cases.GROUP_EXPERIENCE_GATES),
        (cases.GROUP_IMAGE_PIPELINE, cases.GROUP_EXPERIENCE_GATES),
        (cases.V4_PIPELINE, cases.GROUP_EXPERIENCE_GATES),
        (cases.V4_TRANSFER_PIPELINE, cases.GROUP_EXPERIENCE_GATES),
        (cases.GROUP_VISUAL_PIPELINE, cases.V4_GATES),
        (cases.GROUP_VISUAL_PIPELINE, cases.V4_EXPERIENCE_GATES),
        (cases.GROUP_VISUAL_PIPELINE, cases.V4_EXPERIENCE_REVIEW),
        (cases.GROUP_VISUAL_PIPELINE, cases.V4_TRANSFER_GATES),
        (cases.GROUP_VISUAL_PIPELINE, cases.V4_POLISH_GATES),
        (cases.GROUP_VISUAL_PIPELINE, cases.V4_FROZEN_GATES),
        (cases.GROUP_VISUAL_PIPELINE, cases.V4_AFTER_TRANSFER_GATES),
        (cases.GROUP_VISUAL_PIPELINE, cases.V4_GROUP_TRANSFER_GATES),
        (cases.GROUP_VISUAL_PIPELINE, cases.EVERYDAY_GATES),
        (cases.GROUP_VISUAL_PIPELINE, cases.BANTER_GATES),
        (cases.GROUP_VISUAL_PIPELINE, cases.STICKER_CONTEXT_GATES),
        (cases.GROUP_VISUAL_PIPELINE, cases.G3_IMAGE_GATES),
        (cases.GROUP_VISUAL_PIPELINE, cases.M0_GATES),
        (cases.GROUP_VISUAL_PIPELINE, cases.TEXT_ONLY_GATES),
        (cases.V4_PIPELINE, cases.V4_GROUP_TRANSFER_GATES),
        (cases.V4_TRANSFER_PIPELINE, cases.V4_EXPERIENCE_GATES),
        (cases.GROUP_IMAGE_PIPELINE, cases.GROUP_VISUAL_GATES),
        (cases.M0_PIPELINE, cases.V4_GATES),
    ],
)
def test_reject_old_or_mixed_group_experience_pairs(
    monkeypatch: pytest.MonkeyPatch, pipeline: str, gates: str
) -> None:
    _mock_pair(monkeypatch, pipeline, gates)
    with pytest.raises(ValueError, match=r"pipeline\.config\.yaml.*gates\.rules\.yaml"):
        cases.reviewed_config_pair()
