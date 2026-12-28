"""Controlled group asides. No messaging transport, database, or remote service."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer1_perception.group_address import decide_participation, group_notes
from backend.engine.layer1_perception.group_motives import verified_motive
from backend.engine.layer1_perception.reply_willingness import ReplyWillingnessGate
from backend.engine.layer1_perception.understanding import (
    GROUP_TARGET,
    SYSTEM,
    interpret,
    select_topic,
)
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    ConversationProfile,
    ConversationUnderstanding,
    GroupContext,
    GroupMessageItem,
    GroupSocial,
    RetrievalPlan,
)
from backend.tests.conftest import REPO_ROOT

ASSETS = FileSystemAssetProvider(REPO_ROOT)
CONFIG = ASSETS.get_config()
NOW = datetime.now(UTC)
TEXT = "本想早点睡，结果小说又多看了两章"
MOTIVE = "想说说看到悬念时舍不得合上书的感觉。"


def room() -> GroupContext:
    return GroupContext(
        mode="group", sampled=True, speaker_id="speaker", speaker_name="群友",
        social=GroupSocial(target="room", reason="everyday", priority=True, motive="reading"),
    )


def vote(**changes: Any) -> dict[str, Any]:
    return dict({
        "intent": "chat", "confidence": "medium", "participation": "silent",
        "target": "room", "speech_act": "other", "social_hold": "no_invite",
    }, **changes)


def judge(
    raw: dict[str, Any] | None, *, status: str = "ok", cfg: RuntimeConfig = CONFIG,
    group: GroupContext | None = None, motive: str = MOTIVE,
) -> dict[str, Any]:
    understood = ConversationUnderstanding(status=status, plan=RetrievalPlan(**raw) if raw else None)
    payload: dict[str, Any] = {"reason": "skipped:no_opening", "should_reply": False}
    allowed = decide_participation(group or room(), payload, understood, True, cfg, NOW, motive=motive)
    assert payload["should_reply"] is allowed
    return payload


@pytest.mark.parametrize("choice", ["engage", "react", "silent"])
def test_auditable_single_aside_keeps_the_original_vote(choice: str) -> None:
    hold = "no_invite" if choice == "silent" else ""
    result = judge(vote(participation=choice, social_hold=hold))
    assert result["should_reply"] and result["participation"] == "react"
    assert result["reason"] == ("organic:everyday_react" if choice == "silent" else "organic:everyday")
    assert result["model_target"] == "room" and result["model_confidence"] == "medium"
    assert result["model_participation"] == choice and result["social_hold"] == hold
    assert result["understanding"] == "ok"


def test_reader_omissions_are_not_equivalent_to_an_explicit_vote() -> None:
    legacy = vote(speech_act="opinion", confidence="high")
    del legacy["social_hold"]
    assert judge(legacy)["reason"] == "organic:everyday_react"
    assert not judge(vote(social_hold=""))["should_reply"]
    del legacy["participation"]
    omitted = judge(legacy)
    assert not omitted["should_reply"] and omitted["model_participation"] == ""


@pytest.mark.parametrize("change", [
    {"intent": "public"}, {"intent": "clarify"}, {"intent": "followup"},
    {"intent": "memory"}, {"knowledge_gap": True}, {"links": [0]},
    {"speech_act": "mixed"}, {"speech_act": "echo"}, {"speech_act": "review"},
    {"speech_act": "report"}, {"speech_act": "continue"},
    {"confidence": "low"}, {"target": "self"}, {"target": "other"}, {"target": "unknown"},
])
def test_no_invitation_override_requires_a_self_contained_open_remark(change: dict[str, Any]) -> None:
    result = judge(vote(**change))
    assert not result["should_reply"] and result["participation"] == "silent"


@pytest.mark.parametrize("hold", ["directed", "sensitive", "closed", "repeat", "no_value", "uncertain"])
@pytest.mark.parametrize("choice", ["silent", "react"])
def test_specific_hold_vetoes_even_an_inconsistent_positive_vote(hold: str, choice: str) -> None:
    result = judge(vote(social_hold=hold, participation=choice))
    assert not result["should_reply"] and result["social_hold"] == hold


@pytest.mark.parametrize("status", ["invalid", "timeout", "unavailable", "skipped"])
def test_unavailable_reader_cannot_fall_back_to_a_local_invitation(status: str) -> None:
    result = judge(None, status=status)
    assert not result["should_reply"] and result["understanding"] == status
    assert result["model_target"] == "unknown" and not result["model_participation"]


def test_require_a_validated_pack_motive_and_explicit_local_priority() -> None:
    assert not judge(vote(), motive="")["should_reply"]
    for updates in ({"priority": False}, {"motive": ""}, {"target": "unknown"}, {"reason": "opportunity"}):
        group = room()
        assert group.social
        group.social = group.social.model_copy(update=updates)
        assert not judge(vote(), group=group)["should_reply"]
    group = room()
    group.reply_to_excerpt = "别人的提议"
    assert not judge(vote(), group=group)["should_reply"]
    gate = ReplyWillingnessGate(CONFIG.pipeline.group_chat)
    card = ASSETS.get_character_card("fujita_kotone")
    assert gate.evaluate(card=card, text=TEXT, group_context=group).reason == "skipped:other_thread"
    group = room()
    group.chat_mode = "quiet"
    assert gate.evaluate(card=card, text=TEXT, group_context=group).reason == "skipped:quiet_mode"
    group.chat_mode = "normal"
    group.recent_messages.append(GroupMessageItem(
        speaker_name="bot", speaker_id="peer", content="还有呢？", is_bot=True, authored_by_self=False,
    ))
    assert gate.evaluate(card=card, text=TEXT, group_context=group).reason == "skipped:other_thread"


def test_validated_everyday_uses_the_room_window_for_previous_robots() -> None:
    gate = ReplyWillingnessGate(CONFIG.pipeline.group_chat)
    card = ASSETS.get_character_card("fujita_kotone")
    profile = ASSETS.get_conversation_profile(card.id)
    text = "想吃刚出炉的苹果派"
    group = room()
    assert group.social
    group.social.motive = "wish_list"
    peer = GroupMessageItem(
        speaker_name="bot", speaker_id="peer", content="还有呢？", is_bot=True, authored_by_self=False,
    )
    group.recent_messages = [peer]
    for timestamp in ("", "invalid", (NOW + timedelta(days=1)).isoformat()):
        peer.timestamp = timestamp
        decision = gate.evaluate(card=card, text=text, group_context=group, now=NOW)
        assert decision.reason == "skipped:other_thread"
    for age, allowed in [(CONFIG.pipeline.understanding.social_window_seconds, False), (18000, True)]:
        peer.timestamp = (NOW - timedelta(seconds=age)).isoformat()
        decision = gate.evaluate(card=card, text=text, group_context=group, now=NOW)
        assert decision.reason != "skipped:other_thread"
        cue = verified_motive(group, text, profile, CONFIG, NOW, blocked=False)
        assert judge(vote(), group=group, motive=cue)["should_reply"] is allowed


class _Reader:
    def __init__(self, **changes: Any) -> None:
        self.raw = vote(**changes)
        self.system = ""
        self.input: dict[str, Any] = {}

    async def complete_json(self, **kwargs: Any) -> str:
        system, user = kwargs["messages"]
        self.system = system["content"]
        self.input = json.loads(user["content"])
        return json.dumps(self.raw)


@pytest.mark.asyncio
async def test_reader_gets_only_the_bounded_flag_and_generation_keeps_the_real_cue() -> None:
    reader, group = _Reader(), room()
    topic = select_topic(TEXT, group, NOW, CONFIG)
    result = await interpret(reader, "角色", TEXT, topic, CONFIG)
    assert reader.input["everyday"] is True and "no_invite" in reader.system
    assert "reading" not in str(reader.input) and MOTIVE not in str(reader.input)
    assert result.status == "ok" and result.plan and result.plan.social_hold == "no_invite"
    notes = group_notes(
        group, TEXT, ConversationProfile(character_id="sample"), CONFIG, NOW, topic, motive=MOTIVE, phatic=False,
    )
    assert MOTIVE in notes and "不替人回答" in "".join(notes) and TEXT not in "".join(notes)


@pytest.mark.asyncio
async def test_disabled_and_private_reader_keep_old_prompts() -> None:
    off = CONFIG.model_copy(deep=True)
    off.pipeline.understanding.group_everyday_enabled = False
    assert not judge(vote(), cfg=off)["should_reply"]
    regular = room()
    assert regular.social
    regular.social.reason = "opportunity"
    assert judge(vote(participation="engage", social_hold="no_value"), group=regular, cfg=off)["should_reply"]
    for context, cfg, expected in [(room(), off, SYSTEM + GROUP_TARGET), (None, CONFIG, SYSTEM)]:
        reader = _Reader()
        topic = select_topic(TEXT, context, NOW, cfg)
        await interpret(reader, "角色", TEXT, topic, cfg)
        assert not topic.everyday and "everyday" not in reader.input
        assert reader.system == expected


@pytest.mark.asyncio
async def test_bad_evidence_cannot_turn_into_a_link_free_override() -> None:
    topic = select_topic(TEXT, room(), NOW, CONFIG)
    for reader in (_Reader(links=[12]), _Reader(social_hold="misleading")):
        result = await interpret(reader, "角色", TEXT, topic, CONFIG)
        assert result.status == "invalid" and not result.plan


@pytest.mark.asyncio
@pytest.mark.parametrize("line", ["先不说这个", "别回了", "他说还想看两章", "我发的是密码", "你下次试试"])
async def test_direction_privacy_or_repetition_can_end_before_reader(line: str) -> None:
    reader = _Reader()
    result = await interpret(reader, "角色", line, select_topic(line, room(), NOW, CONFIG), CONFIG)
    assert result.status == "skipped" and not reader.input
