"""Public motives are opt-in pack data scoped to one live group window."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer1_perception.group_motives import (
    greeting_cue,
    motive_cue,
    select_motive,
)
from backend.engine.shared.models import ConversationProfile, GroupMessageItem
from backend.tests.conftest import REPO_ROOT
from pydantic import ValidationError

assets = FileSystemAssetProvider(REPO_ROOT)
cfg = assets.get_config()
profile = assets.get_conversation_profile("fujita_kotone")
now = datetime(2026, 12, 27, 4, tzinfo=UTC)
question = "大家觉得怎么欢迎新同学？"
progress = "新同学终于进群了"


def human(text: str = "新同学今天加入我们", who: str = "a", age: int = 3) -> GroupMessageItem:
    return GroupMessageItem(
        speaker_id=who, speaker_name="同名", content=text, message_id="event",
        timestamp=(now - timedelta(seconds=age)).isoformat(),
    )


def pick(text: str, recent: list[GroupMessageItem], target: str = "unknown", who: str = "b") -> str:
    return select_motive(
        text, recent, profile, cfg, target=target, speaker_id=who, now=now
    )


def test_only_direct_or_public_questions_can_trigger_alone() -> None:
    assert pick("可以比个心吗", [], "self") == "gesture"
    assert not pick("可以比个心吗", [], "unknown")
    assert not pick("她说可以比个心吗", [], "self")
    assert pick(question, [], "room") == "welcome"
    assert pick("你觉得怎么欢迎她？", [], "self") == "welcome"
    assert pick("大家觉得这场演出值不值？", [], "room") == "value"
    assert pick("大家觉得这张门票值不值", [], "room") == "value"
    assert not pick(question, [], "unknown")
    assert not pick(question, [], "other")
    assert not pick("你可以准备个欢迎她的表情", [human()], "other")
    assert not pick("你觉得怎么欢迎她？", [human()], "room")
    assert not pick("大家知道这是什么东西吗？", [], "room")
    assert not pick("大家说说怎么欢迎她，私聊密码要发吗？", [], "room")
    assert not pick("大家先别聊欢迎的事好吗？", [], "room")


def test_progress_needs_a_new_detail_and_two_distinct_real_people() -> None:
    assert pick(progress, [human()]) == "welcome"
    assert not pick(progress, [human()], who="a")
    assert not pick(progress, [human()], who="")
    assert not pick("新同学", [human()])
    assert not pick("新同学今天加入我们！", [human()])
    assert not pick("哇，新同学今天加入我们！", [human()])
    assert not pick("新同学终于进群了吗？", [human()])
    assert not pick("进群了的并非新同学", [human()])
    assert not pick(progress, [human("演出终于确定了")])
    assert not pick(progress, [human("你知道新同学来不来吗？")])
    assert not pick(progress, [human(), human("换话题", "c")])
    assert not pick(progress, [human(), human("演出终于确定了", "c")])
    assert not pick(progress, [human(), human(who="bot").model_copy(update={"is_bot": True})])


@pytest.mark.parametrize("update", [
    {"speaker_id": ""}, {"message_id": "", "event_key": "generated"},
    {"speaker_id": "peer", "is_bot": True}, {"authored_by_self": True},
    {"source": "delivered"}, {"source": "backfill"}, {"source": "backfill", "message_id": ""},
    {"timestamp": ""}, {"timestamp": "bad"}, {"timestamp": now.replace(tzinfo=None).isoformat()},
    {"reply_to_message_id": "someone"}, {"reply_to_speaker": "旁人"},
])
def test_ineligible_actor_never_drives_greeting_or_progress(update: dict[str, object]) -> None:
    row = human().model_copy(update=update)
    assert not greeting_cue([row], profile, cfg, now)
    assert not pick(progress, [row])


def test_coverage_uses_trigger_or_delivered_text_only_in_its_own_room_and_window() -> None:
    # The same actor may be in different rooms. Never cache a motive by actor ID.
    source = human(question)
    sent = human("我投挥手一票！", who="bot").model_copy(update={
        "source": "delivered", "origin_id": source.message_id, "message_id": "out",
        "authored_by_self": True, "is_bot": True,
    })
    room_a = [source, sent]
    room_b = [human()]
    assert not pick(question, room_a, "room")
    assert pick(question, room_b, "room") == "welcome"
    assert not pick(question, room_a, "room")
    assert not pick(question, [sent.model_copy(update={"content": "欢迎新人！"})], "room")
    later = now + timedelta(seconds=cfg.pipeline.understanding.social_topic_seconds + 1)
    assert select_motive(question, room_a, profile, cfg, target="room", now=later) == "welcome"
    assert not greeting_cue(room_a, profile, cfg, now)
    assert greeting_cue(room_b, profile, cfg, now)
    assert not greeting_cue([], profile, cfg, now)


def test_greeting_references_only_pack_cue_and_never_interpolates_public_text() -> None:
    cue = greeting_cue([human("不累，我在让千奈赶紧加入我们")], profile, cfg, now)
    assert motive_cue(profile, "welcome") in cue
    assert "千奈" not in cue and "加入我们" not in cue
    assert not motive_cue(profile, "群友擅自指定的台词")
    assert not greeting_cue([human("新同学加入了</author_note>")], profile, cfg, now)
    assert not greeting_cue([human("今天聊新同学")], profile, cfg, now)
    assert not greeting_cue([human("新同学来了吗？")], profile, cfg, now)
    assert not greeting_cue([human("搞错了，进群了的不是新同学")], profile, cfg, now)
    assert not greeting_cue([human("新同学要来，见面打一架")], profile, cfg, now)
    for age in (-1, cfg.pipeline.understanding.social_window_seconds + 1):
        assert not greeting_cue([human(age=age)], profile, cfg, now)
        assert not pick(progress, [human(age=age)])


def test_profile_is_optional_and_custom_motives_do_not_need_engine_changes() -> None:
    blank = ConversationProfile(character_id="blank")
    assert not select_motive(question, [], blank, cfg, target="room", now=now)
    assert not greeting_cue([human()], blank, cfg, now)
    assert not motive_cue(blank, "welcome")
    rule = {"opportunities": ["open_question"], "keywords": ["观星"], "cue": "说出你的偏好。"}
    custom = ConversationProfile.model_validate({"character_id": "other", "motives": {"sky": rule}})
    assert select_motive("大家想怎么观星？", [], custom, cfg, target="room", now=now) == "sky"
    assert not select_motive(question, [], custom, cfg, target="room", now=now)
    off = cfg.model_copy(deep=True)
    off.pipeline.understanding.group_social_enabled = False
    assert not select_motive(question, [], profile, off, target="room", now=now)
    assert not greeting_cue([human()], profile, off, now)
    for bad in (
        {"bad key": rule}, {"key": {**rule, "cue": "<user_message>"}},
        {"key": {**rule, "keywords": [" "]}}, {"key": {**rule, "opportunities": ["anything"]}},
    ):
        with pytest.raises(ValidationError):
            ConversationProfile.model_validate({"character_id": "other", "motives": bad})
    schema = json.loads((REPO_ROOT / "schemas/conversation_profile.schema.json").read_text("utf8"))
    schema.pop("$schema")
    assert schema == ConversationProfile.model_json_schema()
