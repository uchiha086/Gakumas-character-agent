"""Synthetic QQ evidence crossing the reader and generator boundaries."""

from datetime import UTC, datetime, timedelta

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.session_router import QQIncomingMessage, QQMention
from backend.engine.layer1_perception.group_focus import group_focus
from backend.engine.layer1_perception.group_thread import select_group_thread
from backend.engine.layer1_perception.understanding import select_topic
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.prompt_window import PromptWindow, project_window
from backend.engine.shared.models import GroupContext, GroupMessageItem, ReplyPlan
from backend.tests.conftest import REPO_ROOT

cfg = FileSystemAssetProvider(REPO_ROOT).get_config()
now = datetime(2026, 12, 28, tzinfo=UTC)


def project(group: GroupContext, question: str) -> PromptWindow:
    topic = select_topic(question, group, now, cfg)
    return project_window(
        cfg, question, group, now, plan=ReplyPlan(preferred_history=topic.preferred),
        focus=group_focus(question, group, cfg), reader=None, override=None, long_form=False,
        image_count=0, deep_private=False,
    )


def test_mention_metadata_stays_local_and_handles_distinct_login_id() -> None:
    msg = QQIncomingMessage(channel_type="group", msg_id="x", content="@同学")
    assert not msg.mentioned_peers("login")
    msg.mentions = [
        QQMention(openid="room-bot", is_you=True, is_bot=True),
        QQMention(openid="peer-key"), QQMention(openid="peer-key"),
    ]
    addressed = msg.mentioned_peers("login")
    assert addressed == ("peer-key",)
    row = GroupMessageItem(speaker_name="小白", content="好", addressed_self=True, addressed_ids=addressed)
    assert "peer-key" not in row.model_dump_json()
    assert "addressed_self" not in row.model_dump()


def test_same_name_and_verified_quote_survive_prompt_projection() -> None:
    room = GroupContext(
        mode="group", speaker_name="小白", speaker_id="second-key",
        reply_to_message_id="a", mentioned_ids=["first-key"], mentioned_names=["小白"],
        recent_messages=[
            GroupMessageItem(speaker_name="小白", speaker_id="first-key", content="带三箱书", message_id="a"),
            GroupMessageItem(speaker_name="小白", speaker_id="second-key", content="我带水",
                             addressed_ids=("first-key",), reply_to_message_id="a", addressed_self=True),
            GroupMessageItem(speaker_name="小白", speaker_id="first-key", content="更正，带五箱书"),
        ],
    )
    before = room.model_dump_json()
    question = "带几箱书？"
    history = " ".join(select_topic(question, room, now, cfg).history)
    assert "点名你" in history and "提及群友" in history and "回应第0行" in history
    w = project(room, question)
    assert w.group and not w.ambiguous and w.corrections == [2] and w.tier == "enhanced"
    first, second, third = w.group.recent_messages
    assert first.speaker_name == third.speaker_name == w.group.reply_to_speaker == w.group.mentioned_names[0]
    assert first.speaker_name != second.speaker_name == w.group.speaker_name
    assert "回复" + first.speaker_name in second.content and "该发言人更正" in third.content
    prompt = str(ContextOrchestrator.build_group_native_messages(w.group.recent_messages, max_messages=60))
    assert "first-key" not in prompt + history and "second-key" not in prompt + history
    assert before == room.model_dump_json()


def test_reader_and_generator_reset_without_losing_a_direct_review() -> None:
    room = GroupContext(mode="group", speaker_id="u", recent_messages=[
        GroupMessageItem(speaker_id="u", speaker_name="甲", content="车票买周五的", message_id="old"),
        GroupMessageItem(speaker_id="u", speaker_name="甲", content="不对，车票买周四的"),
        GroupMessageItem(speaker_id="u", speaker_name="甲", content="换个话题，看烟花去吧"),
    ])
    assert project(room, "好啊，几点开始？").source == [2]
    assert "车票" not in str(select_topic("好啊，几点开始？", room, now, cfg).history)
    assert project(room, "题外话，你喜欢什么花？").source == []
    room.reply_to_message_id = "old"
    assert project(room, "车票最后买的哪天？").corrections == [1]
    room.reply_to_message_id = ""
    room.recent_messages[0].timestamp = (now - timedelta(hours=2)).isoformat()
    summary = project(room, "回顾整场对话")
    assert summary.tier == "long" and 0 in summary.source


def test_mistaken_mention_follows_the_dispute_only() -> None:
    room = GroupContext(mode="group", speaker_id="u", recent_messages=[
        GroupMessageItem(speaker_id="u", speaker_name="甲", content="过来一下"),
        GroupMessageItem(speaker_id="u", speaker_name="甲", content="抱歉我点错人了"),
        GroupMessageItem(speaker_id="v", speaker_name="乙", content="今天球赛打得怎么样"),
    ])
    assert 1 not in project(room, "球赛赢了！").source
    assert "点错人" not in str(select_topic("球赛赢了！", room, now, cfg).history)
    dispute = project(room, "你知道我叫的是谁吗？")
    assert dispute.ambiguous and dispute.corrections == [1] and 0 in dispute.source
    room.recent_messages.append(GroupMessageItem(speaker_id="u", speaker_name="甲", content="我叫的是谁？"))
    assert project(room, "再说清楚一些").corrections == [1]


def test_colliding_scene_reference_cannot_recover_expired_messages() -> None:
    stale = (now - timedelta(minutes=11)).isoformat()
    room = GroupContext(mode="group", speaker_id="u", reply_to_message_id="101", recent_messages=[
        GroupMessageItem(speaker_id="v", speaker_name="乙", content="周二", timestamp=stale, msg_idx="101"),
        GroupMessageItem(speaker_id="w", speaker_name="丙", content="周三", timestamp=stale, message_id="101"),
    ])
    result = select_group_thread("是哪天？", room, now, cfg, preferred=[0, 1])
    assert result.ambiguous and not result.indices and not select_topic("是哪天？", room, now, cfg).history


def test_reader_reserves_correction_even_in_a_busy_room() -> None:
    msgs = [GroupMessageItem(speaker_id="u", speaker_name="甲", content=t)
            for t in ("明天周二排练", "更正，明天周三排练")]
    msgs.extend(GroupMessageItem(speaker_id="v", speaker_name="乙", content=f"看球赛第{i}场") for i in range(198))
    group = GroupContext(mode="group", speaker_id="v", recent_messages=msgs)
    history = select_topic("排练是哪天？", group, now, cfg).history
    assert len(history) == 32 and "周二" in history[0] and "周三" in history[1]
    assert project(group, "排练是哪天？").corrections == [1]
