"""Offline QQ parsing, addressee resolution and outbound mention regressions."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.botpy_client import (
    BotpyReplySender,
    extract_botpy_mentions,
    group_content_mentions_bot,
)
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.bridge_delivery import send_final_text
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.formatter import group_reply_text
from backend.adapters.qq_bot.session_router import QQIncomingMessage, QQMention
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.tests.conftest import REPO_ROOT
from backend.tests.test_qq_group_rhythm import _FakeOrchestrator, _group_msg
from backend.tests.test_qq_sticker_transport import CaptureAPI, private

_Room = tuple[QQBotBridge, _FakeOrchestrator, NoopReplySender]


def test_group_markdown_only_trusts_the_incoming_sender() -> None:
    config = QQBotConfig(avoid_group_at_reply=False)
    text = '<qqbot-at-user id="other" /> 你好 <qqbot-at-everyone />\n![图片](url) <qqbot-cmd-input />'
    assert group_reply_text(text, "member", config) == (
        '<qqbot-at-user id="member" /> 你好\n'
        r'!\[图片\](url) &lt;qqbot-cmd-input /&gt;'
    )
    with pytest.raises(ValueError):
        group_reply_text("你好", 'member" /><qqbot-at-everyone /', config)


@pytest_asyncio.fixture
async def room(tmp_path: Path) -> AsyncIterator[_Room]:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    orch, sender = _FakeOrchestrator(), NoopReplySender()
    bridge = QQBotBridge(
        config=QQBotConfig(
            default_character_id=assets.list_characters()[0].id,
            bindings_file="",
            aliases_file="",
            runtime_settings_file=str(tmp_path / "settings.json"),
            sticker_dir=str(tmp_path),
            vision_enabled=False,
            owner_openids=["u1"],  # Several independent cases share the fixture's speaker.
        ),
        assets=assets,
        store=store,
        orchestrator=orch,  # type: ignore[arg-type]
        sender=sender,
    )
    bridge.set_bot_identity(bot_id="bot", bot_name="机器人")
    try:
        yield bridge, orch, sender
    finally:
        await bridge.shutdown()
        await store.close()


def _reply(text: str) -> QQIncomingMessage:
    msg = _group_msg("reply", f"<@!bot> {text}")
    msg.message_type = 103
    msg.ref_msg_idx = "earlier"
    msg.msg_elements = [
        {
            "content": "莉莉娅",
            "msg_idx": "earlier",
            "author": {"member_openid": "quoted", "member_nickname": "小岚"},
        }
    ]
    return msg


@pytest.mark.asyncio
async def test_group_search_story_keeps_real_quote(room: _Room) -> None:
    bridge, orch, sender = room
    text = "找遍整个群聊都没找到啊，@她也不回我"
    await bridge.handle_incoming(_reply(text))
    await bridge.drain_all()
    call = orch.calls[-1]
    ctx = call["group_context"]
    assert text in call["user_input"]
    assert ctx.reply_to_speaker == "小岚"
    assert ctx.reply_to_excerpt == "莉莉娅"
    assert ctx.reply_to_message_id == "earlier"
    assert ctx.mentioned_names == ctx.mentioned_ids == []
    assert sender.sent and not sender.sent[-1][2].startswith("<@!")


@pytest.mark.asyncio
async def test_interaction_needs_local_member_and_direct_request(room: _Room) -> None:
    bridge, orch, sender = room
    await bridge.handle_incoming(
        _group_msg(
            "seen",
            "早",
            mentioned=False,
            member_openid="rain",
            sender_name="小雨",
        )
    )
    remote = _group_msg("other", "早", mentioned=False, member_openid="wind", sender_name="小风")
    remote.group_openid = "other_room"
    await bridge.handle_incoming(remote)
    for i, text in enumerate(
        (
            "找遍整个群聊都没找到啊，@她也不回我",
            "找了一晚上聊天记录",
            "你和小雨聊过吗？",
            "昨天听你和小雨聊了很久",
            "你和小风聊两句",
            "你和小夜聊两句",
            "你和机器人聊两句",
        )
    ):
        await bridge.handle_incoming(_group_msg(f"story{i}", f"<@!bot> {text}"))
        await bridge.drain_all()
        assert sender.sent[-1][0] == f"story{i}"
        ctx = orch.calls[-1]["group_context"]
        assert not ctx.reply_to_speaker and not ctx.mentioned_names, text
        assert not ctx.reply_to_excerpt, text
        assert not sender.sent[-1][2].startswith("<@!"), text


@pytest.mark.asyncio
async def test_preserve_direct_requests_and_explicit_targets(room: _Room) -> None:
    bridge, orch, sender = room
    await bridge.handle_incoming(
        _group_msg(
            "seen",
            "我在看书",
            mentioned=False,
            member_openid="rain",
            sender_name="小雨",
        )
    )
    for i, text in enumerate(("你和小雨聊两句", "帮我找小雨打个招呼", "让小雨来跟你聊聊")):
        await bridge.handle_incoming(_group_msg(f"ask{i}", f"<@!bot> {text}"))
        await bridge.drain_all()
        assert sender.sent[-1][0] == f"ask{i}"
        ctx = orch.calls[-1]["group_context"]
        assert ctx.reply_to_speaker == "小雨"
        assert ctx.mentioned_names == ["小雨"]
        assert ctx.reply_to_excerpt == "我在看书"
        assert sender.sent[-1][2] == "收到"

    msg = _group_msg("explicit", "<@!bot> <@!snow> 找遍整个群聊也没有")
    msg.mentions = [QQMention(openid="bot", name="机器人"), QQMention(openid="snow", name="小雪")]
    await bridge.handle_incoming(msg)
    await bridge.drain_all()
    assert sender.sent[-1][0] == "explicit"
    ctx = orch.calls[-1]["group_context"]
    assert ctx.reply_to_speaker == "小雪"
    assert ctx.mentioned_names == ["小雪"]
    assert ctx.mentioned_ids == ["snow"]
    assert not sender.sent[-1][2].startswith("<@!")

    # A known name in plain text cannot relabel a quote from someone else.
    await bridge.handle_incoming(_reply("你跟小雨聊两句"))
    await bridge.drain_all()
    ctx = orch.calls[-1]["group_context"]
    assert ctx.reply_to_speaker == "小岚"
    assert ctx.reply_to_excerpt == "莉莉娅"
    assert not ctx.mentioned_names
    assert not sender.sent[-1][2].startswith("<@!")


@pytest.mark.asyncio
async def test_group_route_preserves_member_alias_after_history_eviction(room: _Room) -> None:
    bridge, orch, sender = room
    await bridge.handle_incoming(
        _group_msg(
            "seen",
            "我在看书",
            mentioned=False,
            member_openid="rain",
            sender_name="小雨",
        )
    )
    bridge.aliases.set_alias("member", "rain", "阿雨")
    bridge._group_history.clear()
    await bridge.handle_incoming(_group_msg("ask", "<@!bot> 机器人，你帮我找阿雨聊两句"))
    await bridge.drain_all()
    ctx = orch.calls[-1]["group_context"]
    assert ctx.reply_to_speaker == "阿雨"
    assert not ctx.reply_to_excerpt
    assert sender.sent[-1][2] == "收到"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_text",
    ("你和<@other> 聊两句", "和<@other> 打个招呼", "给<@!other> 打个招呼", "向<@other>问好"),
)
async def test_runtime_at_switch_mentions_requested_member(room: _Room, request_text: str) -> None:
    bridge, orch, sender = room
    msg = _group_msg("on", f"<@bot> {request_text}")
    msg.mentions = [
        QQMention(openid="bot", name="机器人", is_bot=True),
        QQMention(openid="other", name="小雨", is_bot=True),
    ]
    bridge.update_runtime_settings({"avoid_group_at_reply": False})
    await bridge.handle_incoming(msg)
    await bridge.drain_all()
    ctx = orch.calls[-1]["group_context"]
    assert ctx.interaction_target == ctx.reply_to_speaker == "小雨"
    assert ctx.speaker_id == ctx.memory_owner == msg.actor_openid == "u1"
    assert "小雨" in orch.calls[-1]["user_input"] and "<@" not in orch.calls[-1]["user_input"]
    assert sender.sent == [("on", 1, '<qqbot-at-user id="other" /> 收到')]

    bridge.update_runtime_settings({"avoid_group_at_reply": True})
    await bridge.handle_incoming(msg.model_copy(update={"msg_id": "off"}))
    await bridge.drain_all()
    assert sender.sent[-1] == ("off", 1, "收到")
    assert orch.calls[-1]["group_context"].interaction_target == "小雨"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_text",
    (
        "<@peer> 你和<@room_self> 聊聊",
        "<@!peer> 你能和<@!room_self> 聊一聊吗",
        "<@room_self> 宝宝你和<@peer> 打个招呼",
        "<@room_self> 宝宝，和<@peer> 聊两句",
    ),
)
async def test_two_verified_room_mentions_in_either_order(room: _Room, request_text: str) -> None:
    bridge, orch, sender = room
    msg = _group_msg("invite", request_text)
    msg.raw_mentions = [
        {"id": "room_self", "username": "群内显示名", "bot": True, "is_you": True},
        {"id": "peer", "username": "小雨", "bot": True, "is_you": False},
    ]
    msg.mentions = extract_botpy_mentions(None, {"mentions": msg.raw_mentions})
    assert group_content_mentions_bot(msg.content, "bot", "机器人", msg.mentions)
    for enabled in (True, False):
        bridge.update_runtime_settings({"avoid_group_at_reply": not enabled})
        msg_id = f"invite-{enabled}"
        await bridge.handle_incoming(msg.model_copy(update={"msg_id": msg_id}))
        await bridge.drain_all()
        ctx = orch.calls[-1]["group_context"]
        assert ctx.interaction_target == ctx.reply_to_speaker == "小雨"
        assert ctx.mentioned_names == ["小雨"] and ctx.mentioned_ids == ["peer"]
        assert ctx.speaker_id == ctx.memory_owner == msg.actor_openid == "u1"
        assert "和小雨" in orch.calls[-1]["user_input"] and "<@" not in orch.calls[-1]["user_input"]
        assert sender.sent[-1] == (msg_id, 1, ('<qqbot-at-user id="peer" /> ' if enabled else "") + "收到")


@pytest.mark.asyncio
async def test_reversed_invitation_quoting_own_room_id(room: _Room) -> None:
    bridge, orch, sender = room
    msg = _reply("你和<@room_self> 聊聊")
    msg.content = "<@peer> 你和<@room_self> 聊聊"
    msg.msg_elements[0].update(
        content="刚才打过招呼啦",
        author={"member_openid": "room_self", "member_nickname": "机器人", "bot": True},
    )
    msg.raw_mentions = [
        {"id": "room_self", "username": "机器人", "bot": True, "is_you": True},
        {"id": "peer", "username": "小雨", "bot": True, "is_you": False},
    ]
    msg.mentions = extract_botpy_mentions(None, {"mentions": msg.raw_mentions})
    bridge.update_runtime_settings({"avoid_group_at_reply": False})
    await bridge.handle_incoming(msg)
    await bridge.drain_all()
    ctx = orch.calls[-1]["group_context"]
    assert ctx.reply_to_is_bot and ctx.interaction_target == "小雨"
    assert ctx.reply_to_excerpt == "刚才打过招呼啦"
    assert sender.sent == [(msg.msg_id, 1, '<qqbot-at-user id="peer" /> 收到')]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "change"),
    (
        ("<@peer> 你和<@room_self> 聊过吗？", ""),
        ("<@peer> 你能和<@room_self> 聊天记录里说了什么？", ""),
        ("<@peer> 你和<@room_self> 聊聊", "wrong_bot"),
        ("<@peer> 你和<@room_self> 聊聊", "invalid_flag"),
        ("<@peer> 你和<@room_self> 聊聊", "not_bot"),
        ("<@peer> 你和<@room_self> 聊聊", "quoted_other"),
        ("<@peer> 你和<@room_self> 聊聊", "multiple"),
        ("<@peer> 你和<@forged> 聊聊", ""),
        ("<@forged> 你和<@room_self> 聊聊", ""),
        ("<@room_self> 你和<@room_self> 聊聊", ""),
        ("你和<@room_self> 聊聊", ""),
        ("<@peer> 你和<@room_self> 聊聊<@forged>", ""),
    ),
)
async def test_reversed_mention_needs_a_verified_pair(room: _Room, text: str, change: str) -> None:
    bridge, orch, sender = room
    msg = _reply("你和<@room_self> 聊聊") if change == "quoted_other" else _group_msg("check", text)
    msg.content = text
    msg.raw_mentions = [
        {"id": "peer", "username": "小雨", "bot": True, "is_you": False},
        {"id": "room_self", "username": "机器人", "bot": True, "is_you": True},
    ]
    if change == "wrong_bot":
        msg.raw_mentions[1]["is_you"] = False
    if change == "invalid_flag":
        msg.raw_mentions[1]["is_you"] = "true"
    if change == "not_bot":
        msg.raw_mentions[1]["bot"] = False
    if change == "multiple":
        msg.raw_mentions.append({"id": "extra", "username": "小风"})
    msg.mentions = extract_botpy_mentions(None, {"mentions": msg.raw_mentions})
    bridge.update_runtime_settings({"avoid_group_at_reply": False})
    await bridge.handle_incoming(msg)
    await bridge.drain_all()
    assert not orch.calls[-1]["group_context"].interaction_target
    assert sender.sent == [(msg.msg_id, 1, '<qqbot-at-user id="u1" /> 收到')]


@pytest.mark.asyncio
async def test_retry_greeting_keeps_quoted_self_separate_from_target(room: _Room) -> None:
    bridge, orch, _ = room
    api = CaptureAPI()
    bridge.sender = BotpyReplySender(api, config=bridge.config)
    bridge.update_runtime_settings({"avoid_group_at_reply": False})
    await bridge.handle_incoming(_group_msg("first", "<@bot> 在吗"))
    await bridge.drain_all()
    msg = _group_msg("redo", "<@bot> 重新和<@!other> 打个招呼")
    msg.mentions = [QQMention(openid="other", name="小雨", is_bot=True)]
    msg.message_type = 103
    msg.ref_msg_idx = "REFIDX_unseen"
    msg.msg_elements = [{"content": "[@小夜] 收到", "msg_idx": msg.ref_msg_idx}]
    await bridge.handle_incoming(msg)
    await bridge.drain_all()
    ctx = orch.calls[-1]["group_context"]
    assert ctx.interaction_target == "小雨" and ctx.reply_to_is_bot
    assert "收到" in ctx.reply_to_excerpt and ctx.reply_to_message_id == msg.ref_msg_idx
    assert ctx.speaker_id == msg.actor_openid == "u1"
    assert api.calls[-1]["msg_id"] == "redo"
    assert api.calls[-1]["markdown"]["content"] == '<qqbot-at-user id="other" /> 收到'
    assert api.calls[0]["markdown"]["content"] == '<qqbot-at-user id="u1" /> 收到'


@pytest.mark.asyncio
async def test_other_bots_quoted_greeting_is_not_our_own(room: _Room) -> None:
    bridge, orch, sender = room
    bridge.update_runtime_settings({"avoid_group_at_reply": False})
    msg = _reply("和<@other> 打个招呼")
    msg.mentions = [QQMention(openid="other", name="小雨", is_bot=True)]
    msg.msg_elements[0].update(
        content="大家好！",
        author={"member_openid": "other", "member_nickname": "小雨", "bot": True},
    )
    await bridge.handle_incoming(msg)
    await bridge.drain_all()
    call = orch.calls[-1]
    assert "小雨：大家好！" in call["user_input"] and "你（小雨）" not in call["user_input"]
    assert not call["group_context"].reply_to_is_bot
    assert sender.sent[-1][2] == '<qqbot-at-user id="other" /> 收到'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "targets"),
    [
        ("你觉得<@other>怎么样？", ["other"]),
        ("你和<@other>聊过吗？", ["other"]),
        ("你和<@other>聊天记录里说了什么？", ["other"]),
        ("你和<@other>说话了吗？", ["other"]),
        ("和<@forged>打个招呼", ["other"]),
        ("和<@other>打个招呼", []),
        ("和<@other>打个招呼", ["other", "second"]),
        ("和<@bot>打个招呼", ["bot"]),
        ("重新和<@u1>打个招呼", ["u1"]),
        ("你和<@other>说了什么？", ["other"]),
    ],
)
async def test_mention_alone_cannot_redirect_reply(room: _Room, text: str, targets: list[str]) -> None:
    bridge, orch, sender = room
    bridge.update_runtime_settings({"avoid_group_at_reply": False})
    msg = _group_msg("plain", f"<@bot> {text}")
    msg.mentions = [QQMention(openid=oid, name="小雨") for oid in targets]
    await bridge.handle_incoming(msg)
    await bridge.drain_all()
    assert not orch.calls[-1]["group_context"].interaction_target
    assert sender.sent == [("plain", 1, '<qqbot-at-user id="u1" /> 收到')]


@pytest.mark.asyncio
async def test_every_bubble_and_segment_uses_current_at_setting(room: _Room) -> None:
    bridge, _, _ = room
    api = CaptureAPI()
    bridge.sender = BotpyReplySender(api, config=bridge.config)
    bridge.config.max_segment_chars = 40
    msg = _group_msg("split", "说说看", mentioned=False)
    bridge.update_runtime_settings({"avoid_group_at_reply": False})
    bubbles = [{"text": "第一句"}, {"text": "哈" * 41}]
    assert await send_final_text(bridge, msg, "", bubbles) == (3, False, True)
    assert [call["msg_seq"] for call in api.calls] == [1, 2, 3]
    for call, text in zip(api.calls, ["第一句", "哈" * 40, "哈"], strict=True):
        assert call["msg_type"] == 2 and call["msg_id"] == "split"
        assert call["markdown"] == {"content": f'<qqbot-at-user id="u1" /> {text}'}
        assert not call.get("content")
    assert await bridge._safe_send(private(), "私聊", 1)
    assert api.calls[-1]["content"] == "私聊" and "markdown" not in api.calls[-1]
    bridge.update_runtime_settings({"avoid_group_at_reply": True})
    assert await bridge._safe_send(msg, "普通回复", 4)
    assert api.calls[-1]["content"] == "普通回复" and "markdown" not in api.calls[-1]


@pytest.mark.asyncio
async def test_ambiguous_names_never_ping_or_borrow_one_persons_text(room: _Room) -> None:
    bridge, orch, sender = room
    for member in ("one", "two"):
        await bridge.handle_incoming(
            _group_msg(
                member,
                "各自的发言",
                mentioned=False,
                member_openid=member,
                sender_name="小雨",
            )
        )
    await bridge.handle_incoming(_group_msg("ask", "<@!bot> 你和小雨聊两句"))
    await bridge.drain_all()
    ctx = orch.calls[-1]["group_context"]
    assert not ctx.reply_to_excerpt
    assert not sender.sent[-1][2].startswith("<@!")
