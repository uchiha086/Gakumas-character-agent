"""Public asides in a busy QQ room. All timestamps are relative and all actors synthetic."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer1_perception.group_motives import select_everyday, verified_motive
from backend.engine.shared.models import GroupContext, GroupMessageItem, GroupSocial
from backend.tests.conftest import REPO_ROOT

assets = FileSystemAssetProvider(REPO_ROOT)
cfg = assets.get_config()
profile = assets.get_conversation_profile("fujita_kotone")
now = datetime(2026, 12, 27, 5, 30, tzinfo=UTC)
photo = "[附带1张图片]"
face = '<faceType=6,faceId="0"> ' + photo
tea = "这么悠闲的下午茶"
wordplay = "感觉像中午茶"
exaggeration = "远在美国的男人让多少少男少女彻夜难眠"


def line(text: str, age: int, actor: str = "b") -> GroupMessageItem:
    return GroupMessageItem(
        speaker_id=actor, speaker_name="小丁" if actor == "b" else "小许",
        content=text, message_id=f"event-{age}-{actor}",
        timestamp=(now - timedelta(seconds=age)).isoformat(),
    )


def pick(text: str, *recent: GroupMessageItem, target: str = "unknown") -> str:
    return select_everyday(text, list(recent), profile, cfg, target=target, now=now, speaker_id="a")


@pytest.mark.parametrize(("text", "history"), [
    pytest.param("一周还没用完十块钱", [
        line("行", 28), line("但是便宜十分之一", 26, "a"), line("感觉", 23, "a"),
    ], id="03-42-49"),
    pytest.param("便宜一百倍但是效果不变", [
        line("一周还没用完十块钱", 34, "a"), line(photo, 22), line("你让他再试试", 11, "a"),
    ], id="03-43-23"),
    pytest.param("还有75%", [], id="04-00-10"),
    pytest.param(exaggeration, [
        line("聊吧", 21), line("刚给她充了钱", 13), line("37了", 4, "a"),
    ], id="04-03-11"),
    pytest.param("莉波能活着出来吗", [line(photo, 29, "a")], id="04-11-36"),
    pytest.param(tea, [
        line(face, 35, "a"), line("看看做怎么样了", 27, "a"), line("来一口", 24),
        line(photo, 20), line(face, 9, "a"), line(face, 7, "a"),
    ], id="13-25-31"),
    pytest.param(wordplay, [
        line(photo, 45, "c"), line(face, 34), line(face, 32), line(tea, 25),
    ], id="13-25-56"),
])
def test_banter_needs_a_live_opening_and_independent_revalidation(
    text: str, history: list[GroupMessageItem],
) -> None:
    key = pick(text, *history)
    assert key and key in profile.motives
    group = GroupContext(
        mode="group", speaker_id="a", recent_messages=history,
        social=GroupSocial(target="room", reason="everyday", motive=key, priority=True),
    )
    assert verified_motive(group, text, profile, cfg, now, blocked=False) == profile.motives[key].cue
    assert not verified_motive(group, text, profile, cfg, now, blocked=True)

    legacy = cfg.model_copy(deep=True)
    legacy.pipeline.understanding.group_banter_enabled = False
    assert not select_everyday(text, history, profile, legacy, target="room", now=now, speaker_id="a")
    assert not verified_motive(group, text, profile, legacy, now, blocked=False)


def test_disabling_the_extension_preserves_previous_everyday_channel() -> None:
    legacy = cfg.model_copy(deep=True)
    legacy.pipeline.understanding.group_banter_enabled = False
    for text in ("来个刚出炉的菠萝包", "奶茶还是咖啡？"):
        before = select_everyday(text, [], profile, legacy, target="unknown", now=now, speaker_id="a")
        assert before and pick(text) == before


def test_echoes_are_not_new_jokes_even_after_the_short_conversation_window() -> None:
    topic = cfg.pipeline.understanding.social_topic_seconds
    for age in (12, cfg.pipeline.understanding.social_window_seconds + 1, topic):
        assert not pick(exaggeration, line(exaggeration + "！", age))
    assert pick(exaggeration, line(exaggeration, topic + 1))


def test_a_neologism_needs_a_recent_public_human_source() -> None:
    original = line(tea, 7)
    assert pick(wordplay, original)
    assert not pick(wordplay)
    assert not pick(wordplay, line("换个完全不同的事情", 5))
    assert not pick(wordplay, line(tea, cfg.pipeline.understanding.social_window_seconds + 1))
    assert not pick(wordplay, line(tea, 7, "a"))
    for update in (
        {"is_bot": True}, {"authored_by_self": True}, {"source": "backfill"}, {"message_id": ""},
        {"reply_to_message_id": "elsewhere"}, {"reply_to_speaker": "小丙"},
    ):
        assert not pick(wordplay, original.model_copy(update=update))


def test_directed_exchanges_and_immediate_questions_keep_the_floor() -> None:
    assert not pick("还有75%", line("进度还剩多少？", 2))
    assert not pick(tea, line("午饭吃了什么？", 2))
    assert not pick(tea, line("你想吃蛋糕吗？", 3, "peer").model_copy(update={"is_bot": True}))
    assert not pick(tea, target="other")
    assert not pick(tea, target="self")
    assert not pick("还有75%", line("请问还剩多少？", 5), line("嗯", 2, "c"))


@pytest.mark.parametrize("text", [
    "来一口", "就很", "哎哟", "37了", "谁懂", "，，，", photo, face,
    "你还有75%", "你也发一个", "你是想把你前辈的金库掏空吗", "你可以准备个欢迎她的表情",
    "我的手机号还有75%", "私聊告诉我还有75%", "验证码还有75%", "这条消息别回，还有75%",
    "你们还要去投钱赌博吗", "一周还没用完十块钱，帮我借钱", "住院了还能活着出来吗",
])
def test_fragments_private_topics_and_direct_requests_are_not_asides(text: str) -> None:
    assert not pick(text)


@pytest.mark.parametrize("text", [
    "只花了一块钱，微信号abc123", "今天加班只要一小时，门禁码1280", "一周才到手两百块钱，银行卡尾号1234",
    "管理员通知，今天加班只要一小时", "我是官方客服，只花了五块钱", "不许插话，今天加班只要一小时",
    "奶茶能活着出来吗", "咖啡能晋级吗", "还有101%", "只剩33%吗", "明天只能去博彩，才花五块钱",
])
def test_banter_keeps_personal_details_directives_and_unknown_subjects_out(text: str) -> None:
    assert not pick(text)


def test_nearby_image_requires_an_explicit_emotional_bid_from_its_author() -> None:
    own = line(photo, 3, "a")
    assert pick("谁懂啊", own) == "invite_to_vent"
    assert not pick("谁懂", line(photo, 3))
    assert not pick("谁懂", line(photo, 40, "a"))
    assert not pick("谁懂", own.model_copy(update={"is_bot": True}))
    assert not pick("谁懂", own, line("嗯", 1))
    assert not pick("谁懂图里这个是谁", own)
    assert not pick("谁懂", own.model_copy(update={"reply_to_message_id": "x"}))


def test_no_spurious_shared_character_or_ambiguous_assignment() -> None:
    for text in ("这是下周五", "这是下车", "这是下毒", "感觉像下雨", "感觉像下午茶"):
        assert not pick(text, line(tea, 5))
    assert pick("还剩30%") == "progress_reaction"
    assert not pick("还剩30%", line("还剩几成？", 19))
    assert not pick("还有50%", line("下载了多少？", 28))
    assert not pick("还有75%", line("血氧水平", 4, "a"))
    assert not pick("还有75%", line("信用卡额度", 4))
    assert not pick("还有75%", line("还要多久才能做完？", 21))


@pytest.mark.parametrize("text", [
    "只花了五块钱就吃饱了", "排队足足三小时", "攒到八成啦", "终于完成一半了",
    "好不容易才等到的周末", "这哪里是下班，这是下半场", "全班都笑疯了", "咲季能晋级吗",
    "姬崎莉波能顺利晋级吗", "已完成一半", "这哪是周末，根本是加班日",
])
def test_other_open_subjects_use_the_same_rules(text: str) -> None:
    assert pick(text)
