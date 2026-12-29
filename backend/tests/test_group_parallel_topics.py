"""Public-room reader and generation should agree on who is talking to whom."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer1_perception.group_address import decide_participation
from backend.engine.layer1_perception.group_focus import group_focus
from backend.engine.layer1_perception.understanding import interpret, select_topic
from backend.engine.layer2_context_rag.prompt_window import project_window
from backend.engine.shared.models import (
    GroupContext,
    GroupMessageItem,
    GroupSocial,
    ReplyPlan,
    RetrievalPlan,
)
from backend.tests.conftest import REPO_ROOT
from backend.tests.test_group_address import Reader

CFG = FileSystemAssetProvider(REPO_ROOT).get_config()
NOW = datetime(2026, 12, 29, 10, 0, tzinfo=UTC)


def line(speaker: str, content: str, age: int, **kwargs: Any) -> GroupMessageItem:
    return GroupMessageItem(
        speaker_id=speaker, speaker_name=f"昵称{speaker}", content=content, message_id=f"m{age}",
        timestamp=(NOW - timedelta(seconds=age)).isoformat(), **kwargs,
    )


def room(*rows: GroupMessageItem, **kwargs: Any) -> GroupContext:
    return GroupContext(mode="group", speaker_id="a", speaker_name="甲", sampled=True,
                        social=GroupSocial(), recent_messages=list(rows)).model_copy(update=kwargs)


def parallel() -> GroupContext:
    return room(
        line("b", "发一下原链接", 38),
        line("b", "看到链接了，我下下来看看", 29),
        line("a", "速速算起来", 28),
        line("a", "我好急", 23),
        line("d", "用起来了吗", 21),
        line("d", "这么快", 19),
        line("a", "没", 18),
        line("a", "还在修", 16),
        line("b", "链接跳到登录页了，没下到 GIF", 13),
        line("c", "重发一份 （引用：链接跳到登录页了，没下到 GIF）", 2),
    )


def project(question: str, group: GroupContext, links: list[int]) -> list[int]:
    return project_window(
        CFG, question, group, NOW, plan=ReplyPlan(), focus=group_focus(question, group, CFG),
        reader=RetrievalPlan(intent="chat", links=links), override=None, long_form=False,
        image_count=0, deep_private=False,
    ).source


@pytest.mark.parametrize("route", ["inline", "reference", "mention"])
def test_bystander_exchange_is_not_a_topic_for_the_speaker(route: str) -> None:
    group = parallel()
    if route != "inline":
        reply = group.recent_messages[-1]
        reply.content = "重发一份"
        if route == "reference":
            reply.reply_to_message_id = "m13"
        else:
            reply.addressed_ids = ("b",)
    question = "你知道的，工具虽然快，但没这么快"
    original = group.model_copy(deep=True)
    topic = select_topic(question, group, NOW, CFG)
    assert all(word not in str(topic.history) for word in ("链接", "GIF", "重发"))
    assert topic.visible_indices == [2, 3, 4, 5, 6, 7]
    assert project(question, group, [6, 7, 8]) == topic.visible_indices
    assert group == original


def test_public_link_filler_and_qq_face_payload_are_not_shared_subjects() -> None:
    group = parallel()
    group.recent_messages[3].content = '<faceType=6,ext="opaque"> [附带1张图片]'
    group.recent_messages[8].content += "，改成知道链接的人可以查看"
    group.recent_messages[9].content = "https://example.invalid/opaque"
    group.recent_messages[9].reply_to_message_id = "m13"
    text = "你知道的，工具虽然快，但没这么快"
    topic = select_topic(text, group, NOW, CFG)
    assert 8 not in topic.visible_indices
    assert project(text, group, [6, 7, 8]) == [2, 3, 4, 5, 6, 7]


def test_older_lines_from_the_same_side_thread_do_not_resurface_in_reader() -> None:
    group = parallel()
    group.recent_messages[:0] = [
        line("b", "另一个办法是调整缓存区", 114),
        line("b", "发个能直接下载的 GIF 链接试试", 108),
        line("b", "缓存区调好了吗", 97),
    ]
    text = "你知道的，工具虽然快，但没这么快"
    topic = select_topic(text, group, NOW, CFG)
    assert "GIF" not in str(topic.history)
    assert {0, 2} <= set(topic.visible_indices)
    assert 1 not in project(text, group, [1, 11])


def test_interjection_before_the_first_own_remark_does_not_erase_the_joke() -> None:
    group = room(
        line("b", "这是隔壁的卷子", 21),
        line("c", "怎么抄答案还抄隔壁的", 17, reply_to_message_id="m21"),
        line("a", "问题不大", 4),
    )
    assert project("能调整", group, []) == [0, 1, 2]


@pytest.mark.parametrize("case", ["related", "quote", "target", "summary", "caller", "prior_reply", "unrelated_only"])
def test_public_evidence_still_available_when_needed(case: str) -> None:
    group = parallel()
    question = "这下怎么办啊"
    if case == "related":
        question = "这个链接怎么打不开"
    elif case == "quote":
        group.reply_to_message_id = "m13"
    elif case == "target":
        group.mentioned_ids = ["b"]
    elif case == "summary":
        question = "总结一下群里讨论的内容"
    elif case == "caller":
        group.recent_messages[8].speaker_id = "a"
    elif case == "prior_reply":
        group.recent_messages[8].addressed_ids = ("a",)
    else:
        group.speaker_id = "new"
    assert 8 in select_topic(question, group, NOW, CFG).visible_indices
    assert 8 in project(question, group, [])


@pytest.mark.asyncio
@pytest.mark.parametrize("fragment", ["那个", "没", "确实", "那啥……", "你这是什么东西"])
async def test_weak_uninvited_fragment_cannot_claim_somebody_elses_turn(fragment: str) -> None:
    group = room(line("b", "她还在那个呢", 14), line("c", "说话", 6, addressed_self=True))
    reader = Reader(links=[1], confidence="high")
    topic = select_topic(fragment, group, NOW, CFG)
    understood = await interpret(reader, "角色", fragment, topic, CFG)
    assert not reader.requests
    payload: dict[str, Any] = {"reason": "organic", "should_reply": True}
    assert not decide_participation(group, payload, understood, True, CFG, NOW)
    assert payload["participation"] == "silent"


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["mentioned", "quote", "continued", "image", "shared_joke"])
async def test_direct_or_supported_exchange_still_works(case: str) -> None:
    group = room(
        line("a", "下午买点火锅食材", 20),
        line("bot", "想要这个吗？", 18, is_bot=True, source="delivered", origin_id="m20", event_key="confirmed"),
        line("b", "民宿不大创造神话", 3),
    )
    text = "那个"
    reader = Reader(links=[1], intent="followup")
    visual = ""
    if case == "mentioned":
        group.mentioned_bot = True
    elif case == "quote":
        group.reply_to_is_bot = True
        group.reply_to_message_id = "m18"
    elif case == "continued":
        group.social = GroupSocial(reason="continuation", target="self", anchor=1, priority=True)
    elif case == "image":
        group.recent_messages = []
        group.social = GroupSocial(reason="image_share", target="room", priority=True)
        reader = Reader(intent="image", target="room")
        visual = "白底圆脸猫咪笑得直不起腰"
    else:
        text = "晚上涮个火锅打桌游或者麻酱"
        reader = Reader(target="room", links=[0, 2])
        assert project(text, group, [0, 2]) == [0, 1, 2]
    topic = select_topic(text, group, NOW, CFG)
    understood = await interpret(reader, "角色", text, topic, CFG, visual=visual)
    assert len(reader.requests) == 1
    payload: dict[str, Any] = {"reason": "organic", "should_reply": True}
    assert decide_participation(group, payload, understood, case not in {"mentioned", "quote"}, CFG, NOW)
