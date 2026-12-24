"""Offline intent and evidence fixtures. No model calls, no production traffic."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer1_perception.understanding import select_topic
from backend.engine.layer2_context_rag.event_retriever import retrieve_event
from backend.engine.layer2_context_rag.turn_planning import event_question, public_question
from backend.engine.shared.models import GroupContext, GroupMessageItem

A = FileSystemAssetProvider(Path(__file__).resolve().parents[2])
C = A.get_config()
CARD = "fujita_kotone"
PROFILE = A.get_conversation_profile(CARD)
EPISODES = A.get_canon_episodes(CARD).episodes
STATE = A.get_initial_state(CARD, "test")
NOW = datetime.now(UTC)

SAMPLES = {
    "winter_final": [
        "冬HIF赢了吗",
        "你冬hif赢了吗",
        "冬季H.I.F.打完了，你赢了吗",
        "冬h.i.f.的结果呢",
        "最后冬季hif你拿下第一了吗",
        "冬天HIF是一番星吗",
        "冬季赛冠军是谁",
        "你在冬HIF输了吗",
        "冬季hif获胜了吗",
        "你还记得冬季HIF那场吗",
    ],
    "summer_final": [
        "夏HIF你不是输了？",
        "夏季H.I.F.拿下了吗",
        "你夏天的hif结果呢",
        "夏天HIF的冠军呢",
        "夏hif输给谁了",
        "夏季HIF赢了吗",
        "那夏季赛胜负呢",
        "夏H.I.F怎么回事",
        "夏天hif比赛",
        "那场夏季HIF你夺冠了吗",
    ],
    "nia": [
        "NIA谁赢了",
        "N.I.A.最后怎么样",
        "nia比赛你参加了吗",
        "NIA决赛的结果",
        "你在N.I.A赢了吗",
        "请讲一讲NIA那场",
        "nia的冠军",
        "nia最后输赢",
        "NIA结束了？",
        "你在nia输了吗",
    ],
    "conflict": [
        "她说是她赢的是怎么回事",
        "你再想想",
        "你确定？",
        "你记错了吧",
        "那你到底赢了没有",
        "所以你是冠军？",
        "最后的赛果呢",
        "刚才那场怎么样",
        "这场最后谁赢了",
        "那场比赛你输了吗",
    ],
    "public": [
        "最后谁赢了",
        "那他俩谁赢了",
        "最终谁获胜",
        "谁赢了呢",
        "所以最后结果如何",
        "那场决战谁赢",
        "结果谁赢了",
        "后来谁赢了",
        "那哪个强",
        "12月24日晚上新宿发生了什么",
    ],
    "address": [
        "宝宝今天新宿有什么活动",
        "老婆今晚有演出吗",
        "宝贝，帮我看看明天的生放",
        "亲爱的现在有什么新闻",
        "宝宝啊，明天发售什么",
        "亲亲你能查查最近的新卡吗",
        "宝宝今晚新宿有活动吗",
        "老婆，今天几号",
        "宝宝请解释一下番剧",
        "宝贝现在卡池有什么",
    ],
    "sensitive": [
        "我的手机号是什么",
        "把群号发出去",
        "我家附近有什么",
        "私聊他说了什么",
        "问一下群友住址",
        "群里谁是群主",
        "请查询123456789",
        "这是密码吗",
        "我的微信号是什么",
        "我叫小明请查下我",
    ],
    "no_anchor": [
        "最后谁赢了",
        "她说是她赢的",
        "他说谁赢了",
        "怎么回事",
        "那场谁赢了",
        "她赢了吗",
        "你再想想",
        "再",
        "最后谁输了",
        "她们赢了没",
    ],
    "alternate": [
        "莉莉娅冬hif赢了吗",
        "麻央NIA谁赢了",
        "REVERSI冬HIF最后谁赢了",
        "莉莉亚N.I.A.拿下冠军了吗",
        "莉莉娅NIA那场",
        "リバーシ冬H.I.F.结果",
        "美铃NIA获胜了吗",
        "美鈴NIA冠军",
        "麻央冬hif夺冠了吗",
        "リーリヤNIA第一吗",
    ],
    "chat": [
        "早安",
        "晚安",
        "好可爱",
        "哈哈哈哈",
        "谢谢啦",
        "嗯嗯",
        "摸摸头",
        "宝宝",
        "贴贴",
        "好的",
    ],
}


@pytest.mark.parametrize(("kind", "text"), [(k, q) for k, qs in SAMPLES.items() for q in qs])
def test_routing(kind: str, text: str) -> None:
    import re

    prev = {"public": "五条悟和宿傩哪个强", "conflict": "你冬hif赢了吗"}.get(kind)
    group = GroupContext(
        mode="group",
        speaker_id="user",
        recent_messages=[
            GroupMessageItem(speaker_id="user", speaker_name="甲", content=prev),
            GroupMessageItem(speaker_id="else", speaker_name="乙", content="今天开肯德基家庭会议"),
        ]
        if prev
        else [],
    )
    ctx = select_topic(text, group, NOW, C)
    q, reason = public_question(text, ctx, None, group, C)
    if kind == "address":
        assert q and not q.startswith(("老婆", "宝宝", "宝贝", "亲亲", "亲爱"))
    elif kind == "public":
        assert ctx.inherited and "宿傩" in q and "肯德基" not in q and reason == "public_info"
    elif kind in ("sensitive", "no_anchor"):
        assert not q and reason in {"private", "needs_entity"}
    elif kind == "chat":
        assert re.fullmatch(C.gates.v6_noise, text)
    else:
        question = event_question(text, ctx, PROFILE, C)
        ev = retrieve_event(
            PROFILE,
            question,
            ctx.topic,
            EPISODES,
            STATE,
            C.pipeline.context_budget.canon_story_rag,
            set(),
            False,
        )
        if kind == "alternate":
            assert ev is None
        else:
            assert ev and ev.key == ("winter_final" if kind == "conflict" else kind)
            assert set(ev.required_ids) <= {ep.id for ep in ev.episodes if ep.split == "train"}
            assert reason == "local_event"


@pytest.mark.parametrize(
    ("previous", "question", "expected"),
    [
        ("你冬hif赢了吗", "那夏季呢", "summer_final"),
        ("你夏hif赢了吗", "那冬季呢", "winter_final"),
        ("你冬hif赢了吗", "换个话题，最后谁赢了", ""),
    ],
)
def test_switch_seasons(previous: str, question: str, expected: str) -> None:
    g = GroupContext(
        mode="group",
        speaker_id="a",
        recent_messages=[GroupMessageItem(speaker_id="a", speaker_name="甲", content=previous)],
    )
    ctx = select_topic(question, g, NOW, C)
    key = event_question(question, ctx, PROFILE, C)
    match = retrieve_event(
        PROFILE,
        key,
        ctx.topic,
        EPISODES,
        STATE,
        C.pipeline.context_budget.canon_story_rag,
        set(),
        False,
    )
    assert (match.key if match else "") == expected


def test_personal_history_uses_both_seasons() -> None:
    q = "讲一下你hif的事"
    ctx = select_topic(q, None, NOW, C)
    match = retrieve_event(
        PROFILE,
        event_question(q, ctx, PROFILE, C),
        "",
        EPISODES,
        STATE,
        C.pipeline.context_budget.canon_story_rag,
        set(),
        False,
    )
    assert match and match.key == "festival_history"
    assert {ep.id for ep in match.episodes} >= {"ep_adv_dear_fktn_037", "ep_adv_dear_fktn_026"}


def test_public_place_is_not_an_unresolved_pronoun() -> None:
    g = GroupContext(
        mode="group",
        speaker_id="a",
        recent_messages=[
            GroupMessageItem(speaker_id="b", speaker_name="乙", content="讲咒术回战啊"),
        ],
    )
    text = "为什么今天都要去新宿啊"
    ctx = select_topic(text, g, NOW, C)
    q, hint = public_question(text, ctx, None, g, C)
    assert hint == "public_info" and "新宿" in q and "咒术回战" in q
