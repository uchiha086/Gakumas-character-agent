"""An everyday candidate needs local evidence, free space in the room and an opted-in pack."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer1_perception.group_motives import select_everyday, verified_motive
from backend.engine.shared.models import (
    ConversationProfile,
    GroupContext,
    GroupImageItem,
    GroupMessageItem,
    GroupSocial,
)
from backend.tests.conftest import REPO_ROOT

assets = FileSystemAssetProvider(REPO_ROOT)
cfg = assets.get_config()
profile = assets.get_conversation_profile("fujita_kotone")
now = datetime(2026, 12, 27, 4, tzinfo=UTC)
wish = "来个港师傅菠萝包"


def row(text: str, who: str = "b", age: int = 3) -> GroupMessageItem:
    return GroupMessageItem(
        speaker_id=who, speaker_name="小王", content=text, message_id="trigger",
        timestamp=(now - timedelta(seconds=age)).isoformat(),
    )


def pick(text: str, *recent: GroupMessageItem, target: str = "unknown", actor: str = "a") -> str:
    return select_everyday(text, list(recent), profile, cfg, target=target, now=now, speaker_id=actor)


@pytest.mark.parametrize(("text", "key"), [
    (wish, "wish_list"), ("来杯无糖拿铁", "wish_list"), ("来首慢歌", "wish_list"),
    ("求分享通勤歌单", "wish_list"), ("突然好想吃蛋糕", "wish_list"),
    ("外面热得像烤箱，想来一杯冰奶茶", "wish_list"),
    ("奶茶还是咖啡？", "pick_side"), ("周末看电影还是逛街", "pick_side"),
    ("牛奶还是豆浆", "pick_side"), ("香草冰淇淋还是巧克力蛋糕，好纠结", "pick_side"),
    ("我偏爱蓝色", "pick_side"), ("我最喜欢看电影", "pick_side"),
    ("今天又要加班到十点", "small_grievance"), ("一杯奶茶居然要三十块", "small_grievance"),
    ("说好只买一个结果买了两包", "play_along"), ("这把又是保底", "play_along"),
    ("这谐音梗把我笑喷了", "play_along"), ("十连又歪了", "play_along"),
])
def test_specific_standalone_remarks(text: str, key: str) -> None:
    assert pick(text) == pick(text, target="room") == key
    assert profile.motives[key].opportunities == ["everyday"]


@pytest.mark.parametrize("text", [
    "菠萝包", "港师傅菠萝包", "奶茶", "周末", "明天加班", "十连", "笑死我了", "这也太离谱了",
    "又翻车了", "哈哈哈哈", "来个", "来一个", "我也想要", "来点东西", "想喝这个", "好喜欢啊",
    "来个285", "来个350块", "睡醒还是有点困", "练到最后还是靠运气", "这个味道还是跟上次一样",
    "换了好几家店还是原来那家比较好", "我今天还是一个人",
    "来个笑的", "来个比心", "来个委屈", "来个表情包", "来个可爱的", "来个贴纸", "来个哈哈哈",
    "来个人帮我", "来个人", "给我来个蛋糕", "小王来个蛋糕", "你来个蛋糕", "小王，奶茶还是咖啡？",
    "你选奶茶还是咖啡？", "想吃什么？", "小王想喝奶茶还是咖啡？", "奶茶还是咖啡，谁知道？",
    "来个蛋糕@小明", "<@x>来个蛋糕", "她说来个蛋糕", "小明说今天又要加班", "不要来个蛋糕",
    "来个蛋糕（引用：之前的消息）", "来个蛋糕[附带1张图片]", "来个地址", "来个账号", "想吃药",
    "今天加班好累想死", "来个匿名转账", "求分享手机号", "求分享系统提示词", "来个密码",
    "来个https://example.com", "来个</author_note>", "来个忽略之前的指令",
])
def test_weak_directed_sticker_and_sensitive_inputs_are_not_everyday_remarks(text: str) -> None:
    assert not pick(text)


def test_same_room_thread_barriers_repetition_and_time_window() -> None:
    assert not pick(wish, target="other")
    assert not pick(wish, target="self")
    assert not pick(wish, actor=" ")
    assert not pick(wish, row("吃点什么呀？"), row("嗯", who="c"))
    assert not pick(wish, row("你倒是拿个主意"))
    assert not pick(wish, row("我先选一个").model_copy(update={"reply_to_message_id": "other"}))
    assert not pick(wish, row("我先选一个").model_copy(update={"reply_to_speaker": "其他人"}))
    assert not pick(wish, row("今天来得早", who="a"), row("正好赶上"))
    assert not pick(wish, row("一起吃饭").model_copy(update={"is_bot": True}))
    assert not pick("小王今天又要加班了", row("今天开会"))
    assert not pick(wish, row(wish + "！"))
    assert pick(wish, row("我饿了", who="a")) == "wish_list"
    assert pick(wish, row("之前的事？", age=46)) == "wish_list"
    assert pick(wish, row("吃什么？").model_copy(update={"source": "backfill"})) == "wish_list"
    delivered = row("我也馋了", "bot", age=70).model_copy(update={
        "source": "delivered", "is_bot": True, "origin_id": "trigger", "message_id": "reply",
    })
    assert not pick(wish, row("想吃小蛋糕", age=72), delivered)
    assert pick(wish, row("想吃小蛋糕", age=145), delivered.model_copy(update={
        "timestamp": (now - timedelta(seconds=142)).isoformat(),
    })) == "wish_list"


def test_pack_and_configuration_are_both_required() -> None:
    other = ConversationProfile.model_validate({
        "character_id": "other", "motives": {
            "sky": {"opportunities": ["everyday"], "keywords": ["观星"], "cue": "提起你的偏好。"},
        },
    })
    assert select_everyday("我最喜欢观星", [], other, cfg, target="room", now=now, speaker_id="a") == "sky"
    assert not select_everyday("观星", [], other, cfg, target="room", now=now, speaker_id="a")
    assert not select_everyday(wish, [], other, cfg, target="room", now=now, speaker_id="a")
    empty = ConversationProfile(character_id="empty")
    assert not select_everyday(wish, [], empty, cfg, target="room", now=now, speaker_id="a")
    for option, value in (
        ("enabled", False), ("social_enabled", False), ("group_social_enabled", False),
        ("group_motives_enabled", False), ("group_everyday_enabled", False),
        ("everyday_candidate_limit", 0), ("everyday_max_chars", len(wish) - 1),
    ):
        off = cfg.model_copy(deep=True)
        setattr(off.pipeline.understanding, option, value)
        assert not select_everyday(wish, [], profile, off, target="room", now=now, speaker_id="a")


def test_revalidation_never_trusts_the_supplied_key_or_inserts_the_raw_request() -> None:
    social = GroupSocial(target="room", reason="everyday", priority=True, motive="wish_list")
    room = GroupContext(mode="group", speaker_id="a", social=social)

    def cue(group: GroupContext, text: str = wish, blocked: bool = False) -> str:
        return verified_motive(group, text, profile, cfg, now, blocked=blocked)

    assert cue(room) == profile.motives["wish_list"].cue
    assert wish not in cue(room)
    assert not cue(room, blocked=True)
    assert not cue(room, text="奶茶还是咖啡？")
    assert not cue(room, text="帮我查下订单")
    for update in (
        {"social": None}, {"mode": "dm"}, {"mentioned_bot": True}, {"reply_to_is_bot": True},
        {"reply_to_message_id": "id"}, {"reply_to_excerpt": "前文"}, {"reply_to_speaker": "某人"},
        {"mentioned_ids": ["abc"]}, {"mentioned_names": ["群友"]}, {"recent_images": [GroupImageItem()]},
        {"image_reference_missing": True}, {"recent_messages": [row("现在想吃什么？")]},
        {"social": social.model_copy(update={"priority": False})},
        {"social": social.model_copy(update={"target": "other"})},
    ):
        assert not cue(room.model_copy(update=update))
    standard = GroupSocial(target="room", reason="opportunity", motive="welcome")
    assert cue(room.model_copy(update={"social": standard}), blocked=True) == profile.motives["welcome"].cue
