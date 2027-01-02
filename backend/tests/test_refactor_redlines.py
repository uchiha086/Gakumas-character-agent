"""Phase 0 baseline redline guardrail regressions (must NEVER regress across refactor slices)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.audience import speaker_policy_for_actor
from backend.adapters.qq_bot.vision_caption import VisionCaptioner
from backend.engine.layer1_perception.room_image import image_scope
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.web_support import assess_research
from backend.engine.layer4_post_gate.state_transition_gate import StateTransitionGate
from backend.engine.layer4_post_gate.web_review import WebVerifier
from backend.engine.shared.models import (
    CharacterCard,
    CharacterState,
    EvidenceLedger,
    GroupContext,
    GroupMessageItem,
    SearchHit,
)


def _load_cfg():
    return FileSystemAssetProvider(Path(".")).get_config()


def _make_card() -> CharacterCard:
    return CharacterCard.model_validate(
        {
            "id": "redline_char",
            "name": "测试角色",
            "output_language": "zh",
            "source_culture": "ja",
            "expressions": ["neutral", "happy", "surprised"],
            "identity": {
                "summary": "测试偶像角色",
                "background": "初星学园学生",
                "personality_traits": ["开朗", "直率"],
                "relationship_to_user": "搭档",
                "world_setting_brief": "学园舞台",
            },
            "speech_style": {
                "tone": "自然口语",
                "first_person_pronoun": "我",
                "user_address_forms": ["制作人", "你"],
                "catchphrases": ["诶"],
                "response_length_guideline": "自然回复",
                "use_action_narration": False,
            },
            "taboos": {"never_say": [], "ooc_behaviors": [], "deflection_style": "自然岔开"},
            "fallback_lines": ["刚才走神了，再说一遍？"],
            "few_shot_examples": [],
        }
    )


def test_redline_web_verifier_withholds_and_repairs_unsupported_price() -> None:
    """Public fact zero-tolerance: WebVerifier MUST withhold and strip unsupported numbers/prices."""
    cfg = _load_cfg()
    hit = SearchHit(
        title="官方公告",
        url="https://example.com/notice",
        snippet="月卡活动即将更新，具体价格以商店页面显示为准。",
    )
    audit: dict[str, object] = {
        "attempted": True,
        "quality": "ok",
        "status": "ok",
        "rounds": [],
        "query": "月卡多少钱",
    }
    support = assess_research(
        "月卡多少钱？",
        [hit],
        "活动即将更新。",
        "资料1：月卡活动即将更新，具体价格以商店页面显示为准。",
        audit,
        cfg,
        date(2027, 1, 2),
    )
    assert support is not None
    ledger = EvidenceLedger(
        has_web_research=True,
        web_state="delivered",
        evidence_sources=["web"],
    )
    support.bind(ledger, delivered=True)
    verifier = WebVerifier(support, ledger, cfg, question="月卡多少钱？")

    fabricated = "我刚查了官网，月卡现在只要98元一个月！"
    assert verifier.enforcing is True
    assert verifier.sensitive(fabricated) is True

    cleaned, issues, _ = verifier.finish(fabricated)
    assert issues
    assert "98元" not in cleaned
    assert cleaned != fabricated


def test_redline_isolated_image_prevents_cross_speaker_attribution() -> None:
    """Group speaker/image attribution zero-tolerance: pure image reaction isolates peer history."""
    cfg = _load_cfg()
    gc = GroupContext(
        mode="group",
        group_scope="qq_grp_test",
        speaker_id="sender_b",
        speaker_name="鱼粉镍币",
        mentioned_bot=False,
        sampled=True,
        recent_messages=[
            GroupMessageItem(
                speaker_id="sender_a",
                speaker_name="ARToruA",
                content="34,848 S4+了",
                is_bot=False,
            ),
        ],
    )
    isolated, scoped = image_scope(gc, fresh_image=True, quote_context=False, typed_question="", cfg=cfg)
    assert isolated is True
    assert scoped is not None


@pytest.mark.asyncio
async def test_redline_plain_real_person_photo_stays_skipped_photo() -> None:
    """Privacy redline: plain real-person photos without anime/cosplay cues MUST stay skipped_photo."""
    cap = VisionCaptioner(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        model="test-vision",
        web_research_enabled=True,
    )
    research_mock = MagicMock()
    cap._get_web_research = lambda: research_mock  # type: ignore[method-assign]
    comp_called = False

    async def fake_stage1(norm: str, focus: str = "") -> tuple[str, dict[str, str], str] | None:
        return (
            "普通室内人像照片，人物穿灰色卫衣站在书桌旁微笑。",
            {"类型": "照片", "主体": "真人"},
            "data:image/jpeg;base64,AAAA",
        )

    async def fake_comp(clean: str, data_url: str) -> str:
        nonlocal comp_called
        comp_called = True
        return "match"

    cap._stage1 = fake_stage1  # type: ignore[method-assign]
    cap._comparison = fake_comp  # type: ignore[method-assign]

    text, status = await cap._describe_result("https://example.invalid/selfie.jpg", context_hint="[群聊]")
    assert status == "skipped_photo"
    assert comp_called is False
    research_mock.research_image.assert_not_called()
    assert "灰色卫衣" in text


def test_redline_group_inline_mention_renders_nickname_not_raw_openid() -> None:
    """tr_163b591980be regression: inline <@OPENID> MUST render @nickname inside <user_message>."""
    cfg = _load_cfg()
    card = _make_card()
    state = CharacterState(session_id="qq_grp_test_u1", character_id=card.id)
    orch = ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=(
            "## Section A\n{{CHARACTER_NAME}}\n---\n## Section B\n"
            "非运行时模板 build_ephemeral_tail"
        ),
        eviction_template="summary",
    )
    gc = GroupContext(
        mode="group",
        group_scope="qq_grp_test",
        speaker_id="u1",
        speaker_name="人間の惡",
        mentioned_names=["秋至"],
        mentioned_ids=["6FBFE66D2136E1EA8CD993453D076B44"],
        mentioned_map={"6FBFE66D2136E1EA8CD993453D076B44": "秋至"},
    )
    tail = orch.build_ephemeral_tail(
        state=state,
        time_delta_text="现在是晚上",
        lorebook_hits=[],
        episodic_hits=[],
        profile_slots=[],
        milestones=[],
        user_input="不是我，是<@6FBFE66D2136E1EA8CD993453D076B44>",
        group_context=gc,
        speaker_policy=speaker_policy_for_actor(is_owner=True),
        execution_path="fast_path",
        deflect_in_character=False,
        next_turn_anchor="",
    )
    user_msg = tail.partition("<user_message>")[2].partition("</user_message>")[0]
    assert "@秋至" in user_msg
    assert "6FBFE66D2136E1EA8CD993453D076B44" not in user_msg


def test_redline_non_owner_boundary_and_lv20_cap() -> None:
    """Non-owner speaker MUST keep concise boundary note and max_affection=20 / max_stage=close."""
    cfg = _load_cfg()
    card = _make_card()
    policy = speaker_policy_for_actor(is_owner=False, member_alias="路人甲")
    assert policy.is_owner is False
    assert policy.max_affection == 20.0
    assert policy.max_stage == "close"

    state = CharacterState(
        session_id="qq_grp_test_guest",
        character_id=card.id,
        affection=19.8,
        relationship_stage="close",
        turn_count=60,
    )
    orch = ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=(
            "## Section A\n{{CHARACTER_NAME}}\n---\n## Section B\n"
            "非运行时模板 build_ephemeral_tail"
        ),
        eviction_template="summary",
    )
    gc = GroupContext(
        mode="group",
        group_scope="qq_grp_test",
        speaker_id="guest1",
        speaker_name="路人甲",
    )
    tail = orch.build_ephemeral_tail(
        state=state,
        time_delta_text="现在是晚上",
        lorebook_hits=[],
        episodic_hits=[],
        profile_slots=[],
        milestones=[],
        user_input="你好呀",
        group_context=gc,
        speaker_policy=policy,
        execution_path="fast_path",
        deflect_in_character=False,
        next_turn_anchor="",
    )
    assert "普通群友" in tail
    assert "制作人" in tail

    gate = StateTransitionGate(cfg)
    outcome = gate.evaluate_affection(
        state=state,
        proposed_delta=5.0,
        now=datetime(2027, 1, 2, 12, 0, tzinfo=UTC),
    )
    assert outcome.applied_affection_delta <= 1.0
    assert outcome.affection_after <= 21.0
