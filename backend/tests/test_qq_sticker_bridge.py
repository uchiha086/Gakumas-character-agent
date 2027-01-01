"""In-process QQ event → moderation queue → delivery. No bot token or real messages."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.session_router import QQIncomingMessage, QQMention
from backend.adapters.qq_bot.sticker_policy import scope_key
from backend.adapters.qq_bot.sticker_transport import QQStickerTransport
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.shared.models import StreamEvent
from backend.tests.conftest import REPO_ROOT
from backend.tests.test_qq_group_rhythm import _FakeOrchestrator, _group_msg
from backend.tests.test_qq_sticker_transport import CaptureAPI
from backend.tests.test_qq_stickers import sample


class Sender:
    def __init__(self) -> None:
        self.api = CaptureAPI()
        self.stickers = QQStickerTransport(self.api)
        self.stickers._file = AsyncMock(return_value="file")  # type: ignore[method-assign]
        self.sent: list[str] = []

    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> str:
        self.sent.append(text)
        return f"sim-{msg.msg_id}-{msg_seq}"


def test_explicit_requests_do_not_consume_parallel_images_or_quoted_text(chat: Any) -> None:
    bridge, _, _ = chat
    msg = _group_msg("mixed", "来张嫌弃的表情包")
    assert bridge.stickers.explicit(msg, msg.content) == "嫌弃"
    msg.message_type = 101
    msg.msg_elements = [{"attachments": [{"url": "https://gchat.qpic.cn/s.png"}]}]
    assert not bridge.stickers.explicit(msg, msg.content)
    msg.message_type = 103
    msg.msg_elements = [{"content": "引用的内容"}]
    assert not bridge.stickers.explicit(msg, msg.content)


@pytest_asyncio.fixture
async def chat(tmp_path: Path) -> AsyncIterator[tuple[QQBotBridge, Sender, _FakeOrchestrator]]:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    sender = Sender()
    orch = _FakeOrchestrator()
    cfg = QQBotConfig(
        sticker_dir=str(tmp_path / "shelf"),
        bindings_file="",
        aliases_file="",
        random_reply_enabled=True,
        group_session_scope="shared_group",
        sticker_admin_openids=["admin"],
        vision_enabled=False,
    )
    bridge = QQBotBridge(
        config=cfg,
        assets=assets,
        store=store,
        sender=sender,
        orchestrator=orch,  # type: ignore[arg-type]
        rng=lambda: 0.9999,
    )
    bridge.stickers.roll = lambda: 0
    try:
        yield bridge, sender, orch
    finally:
        await bridge.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_marked_qq_sticker_is_a_short_lived_lead_and_only_admin_may_approve(
    chat: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge, sender, orch = chat
    url = "https://gchat.qpic.cn/a.png?rkey=secret"
    attach = [{"url": url, "content_type": "image/png", "sub_type": 1}]
    raw = _group_msg("m1", "", mentioned=False, attachments=attach)
    raw.msg_idx = "REFIDX_1"
    monkeypatch.setattr("backend.adapters.qq_bot.sticker_sources.fetch", lambda *args: sample())
    await bridge.handle_incoming(raw)
    shelf = bridge.stickers.library
    assert len(bridge.stickers.index.marked()) == 1 and not shelf.root.exists()
    quote = _group_msg("m2", "/收藏表情 大笑", member_openid="admin")
    quote.ref_msg_idx = "REFIDX_1"
    await bridge.handle_incoming(quote)
    pending = [v for v in shelf.items() if v.state == "pending"]
    assert len(pending) == 1 and pending[0].room == scope_key(raw.group_openid)
    assert "secret" not in (shelf.root / "catalog.json").read_text(encoding="utf8")
    cmd = "/通过表情 " + pending[0].id
    await bridge.handle_incoming(_group_msg("m3", cmd))
    assert shelf.find(pending[0].id).state == "pending"
    await bridge.handle_incoming(_group_msg("m4", cmd, member_openid="admin"))
    assert shelf.find(pending[0].id).state == "approved"
    assert not orch.calls and not sender.api.calls


@pytest.mark.asyncio
async def test_light_reply_has_no_llm_or_text_and_never_targets_other_users(chat: Any) -> None:
    bridge, sender, orch = chat
    bridge.stickers.library.configure({"reaction_mode": "quote"})
    for i in range(2):
        msg = _group_msg(str(i), "哈哈哈", mentioned=False)
        msg.msg_idx = "REFIDX_" + str(i)
        if not i:
            msg.mentions = [QQMention(openid="other", name="someone")]
        await bridge.handle_incoming(msg)
        await bridge.drain_all()
    assert len(sender.api.calls) == 1
    assert sender.api.calls[0]["message_reference"] == {"message_id": "REFIDX_1"}
    assert not orch.calls and not sender.sent


@pytest.mark.asyncio
async def test_solo_only_on_plain_phatic_sample_and_failure_yields_text(chat: Any) -> None:
    bridge, sender, orch = chat
    bridge._rng = lambda: 0.0
    sender.stickers._file.side_effect = ValueError("refused")
    await bridge.handle_incoming(_group_msg("m1", "哈哈哈", mentioned=False))
    await bridge.drain_all()
    assert sender.sent == ["收到"] and len(orch.calls) == 1 and not sender.api.calls
    assert sender.stickers._file.call_count == 1
    sender.stickers._file.side_effect = None
    other = _group_msg("m2", "哈哈哈", mentioned=False)
    other.group_openid = "another"
    await bridge.handle_incoming(other)
    await bridge.drain_all()
    assert len(orch.calls) == 1 and len(sender.api.calls) == 1
    assert sender.api.calls[0]["msg_seq"] == 1


@pytest.mark.asyncio
async def test_outbound_media_follows_only_the_final_complete_text(chat: Any) -> None:
    bridge, sender, orch = chat

    async def stream(**kwargs: Any) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(event="token", data={"delta": "草稿"})
        yield StreamEvent(event="expression", data={"expression": "happy"})
        yield StreamEvent(event="message_replace", data={"final_text": "哈哈哈！"})

    orch.run_turn_stream = stream
    await bridge.handle_incoming(_group_msg("a", "哈哈哈"))
    await bridge.drain_all()
    assert sender.sent == ["哈哈哈！"] and len(sender.api.calls) == 1
    assert sender.api.calls[0]["msg_seq"] == 2
    await bridge.handle_incoming(_group_msg("b", "哈哈哈"))
    await bridge.drain_all()
    assert len(sender.api.calls) == 1 and len(sender.sent) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_text,tag",
    [
        ("/发表情 嫌弃", "嫌弃"),
        ("来张悲伤的表情包", "悲伤"),
        ("给我发一个无语表情", "无语"),
        ("来个委屈脸表情包", "委屈"),
        ("来一张生气的贴纸", "生气"),
    ],
)
async def test_explicit_emotion_request_is_fifo_and_obeys_review_and_cooldown(
    chat: Any,
    request_text: str,
    tag: str,
) -> None:
    bridge, sender, orch = chat
    bridge.config.random_reply_enabled = False
    bridge.stickers.roll = lambda: 0.999
    lib = bridge.stickers.library
    st = lib.stage(
        sample(),
        character=bridge.config.default_character_id,
        tag=tag,
        room="g_rhythm",
        source="group",
    )
    await bridge.handle_incoming(_group_msg("r1", request_text))
    await bridge.drain_all()
    assert len(sender.api.calls) == 1 and not orch.calls and not sender.sent
    event = bridge.stickers.events[0]
    assert event["tag"] == tag and event["id"] != st.id and event["mode"] == "request"
    await bridge.handle_incoming(_group_msg("r2", request_text))
    await bridge.drain_all()
    assert len(sender.api.calls) == 1
    assert bridge.stickers.events[0]["reason"] == "group_cooldown"


@pytest.mark.asyncio
async def test_never_relay_another_speakers_submission_or_bot_or_simulated_message(
    chat: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge, sender, orch = chat

    def denied(*args: Any) -> bytes:
        pytest.fail("no network")

    monkeypatch.setattr("backend.adapters.qq_bot.sticker_sources.fetch", denied)
    image = {"url": "https://gchat.qpic.cn/a.png", "content_type": "image/png", "sub_type": 1}
    msg = _group_msg("one", "", mentioned=False, attachments=[image])
    msg.msg_idx = "REFIDX_1"
    await bridge.handle_incoming(msg)
    other = _group_msg("other", "/投稿表情 无语", member_openid="u2")
    other.ref_msg_idx = "REFIDX_1"
    await bridge.handle_incoming(other)
    assert "无权" in sender.sent[-1]
    another = _group_msg("another", "/收藏表情 无语", member_openid="admin")
    another.ref_msg_idx = "REFIDX_1"
    another.group_openid = "other_room"
    await bridge.handle_incoming(another)
    assert "引用无效" in sender.sent[-1]
    for simulated, is_bot in [(False, True), (True, False)]:
        bad = _group_msg("test", "/投稿表情 生气", attachments=[image])
        bad.simulated = simulated
        bad.author_is_bot = is_bot
        await bridge.handle_incoming(bad)
    assert not sender.api.calls and not orch.calls
    assert not bridge.stickers.library.root.exists()


@pytest.mark.asyncio
async def test_admin_disable_during_upload_prevents_final_send(chat: Any) -> None:
    bridge, sender, orch = chat
    lib = bridge.stickers.library
    item = lib.stage(
        sample(),
        source="group",
        room="g_rhythm",
        character=bridge.config.default_character_id,
        tag="悲伤",
    )
    lib.review(item.id, "approve")

    async def disable(*args: Any) -> str:
        lib.review(item.id, "disable")
        return "fake"

    sender.stickers._file.side_effect = disable
    await bridge.handle_incoming(_group_msg("r1", "来个伤心表情包"))
    await bridge.drain_all()
    assert not sender.api.calls and not orch.calls
    assert lib.find(item.id).state == "disabled"
    assert bridge.stickers.events[0]["id"] == item.id
    assert bridge.stickers.events[0]["reason"] == "skipped"


@pytest.mark.asyncio
async def test_deleted_builtin_during_upload_is_skipped_without_a_failure_reply(chat: Any) -> None:
    bridge, sender, orch = chat
    lib = bridge.stickers.library
    item = lib.candidates("g_rhythm", bridge.config.default_character_id, "悲伤")[0]
    assert item.source == "builtin"

    async def remove(*args: Any) -> str:
        lib.review(item.id, "delete")
        return "fake"

    sender.stickers._file.side_effect = remove
    await bridge.handle_incoming(_group_msg("r1", "来个伤心表情包"))
    await bridge.drain_all()
    assert bridge.stickers.events[0]["id"] == item.id
    assert bridge.stickers.events[0]["reason"] == "skipped"
    assert not sender.api.calls and not sender.sent and not orch.calls


@pytest.mark.asyncio
async def test_failed_text_or_partial_bubbles_never_append_media(chat: Any) -> None:
    bridge, sender, orch = chat

    async def stream(**kwargs: Any) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(event="expression", data={"expression": "happy"})
        yield StreamEvent(event="bubbles", data={"bubbles": [{"text": "哈哈"}, {"text": "好好笑"}]})

    orch.run_turn_stream = stream
    sender.send_reply = AsyncMock(side_effect=["first-segment", TimeoutError("not confirmed")])
    await bridge.handle_incoming(_group_msg("r1", "哈哈哈"))
    await bridge.drain_all()
    assert sender.send_reply.call_count == 2 and not sender.api.calls
    sender.send_reply = AsyncMock(side_effect=TimeoutError("first failed"))
    await bridge.handle_incoming(_group_msg("r2", "哈哈哈"))
    await bridge.drain_all()
    assert sender.send_reply.call_count == 1 and not sender.api.calls


@pytest.mark.asyncio
async def test_plain_request_sends_one_real_picture_and_explains_cooldown(chat: Any) -> None:
    bridge, sender, orch = chat
    bridge.stickers.roll = lambda: 0.999
    await bridge.handle_incoming(_group_msg("ask", "发个表情"))
    await bridge.drain_all()
    assert not orch.calls and not sender.sent
    assert len(sender.api.calls) == 1 and sender.api.calls[0]["msg_type"] == 7
    assert bridge._group_history["g_rhythm"][-1].content.startswith("[表情包·")
    await bridge.handle_incoming(_group_msg("more", "来个笑的"))
    await bridge.drain_all()
    assert len(sender.api.calls) == 1 and not orch.calls
    assert "冷却" in sender.sent[-1]
    assert bridge.stickers.events[0]["tag"] == "大笑"
    await bridge.handle_incoming(_group_msg("more", "来个笑的"))
    await bridge.drain_all()
    assert len(sender.sent) == 1 and len(sender.api.calls) == 1


@pytest.mark.asyncio
async def test_cleanup_prepared_sticker_releases_quota_pending_on_failure(chat: Any) -> None:
    import asyncio
    from types import SimpleNamespace

    from backend.adapters.qq_bot.bridge_delivery import TextDelivery

    bridge, _sender, _orch = chat
    msg = _group_msg("q_deadlock", "哈哈哈")
    room = bridge.stickers.scope(msg)
    bridge.stickers.quotas.pending.add(room)
    item = SimpleNamespace(session_id="s_q", generation=0, msg=msg, auth_version=0)
    delivery = TextDelivery(bridge, item, "fujita_kotone", asyncio.Event())  # type: ignore[arg-type]

    async def _done_prepare() -> Any:
        return SimpleNamespace(reserved_room=room)

    delivery.prepared_sticker = asyncio.create_task(_done_prepare())
    await delivery.prepared_sticker  # already completed before bubble 2 fails
    await delivery.cleanup_prepared_sticker()
    assert delivery.prepared_sticker is None
    assert room not in bridge.stickers.quotas.pending


@pytest.mark.asyncio
async def test_contextual_fallback_for_another_bots_reaction(chat: Any) -> None:
    bridge, sender, orch = chat
    prior = _group_msg(
        "prior", "今天这个惊讶的表情出场好多次呢。", mentioned=False, member_openid="other"
    )
    prior.author_is_bot = True
    bridge.config.random_reply_enabled = False
    await bridge.handle_incoming(prior)
    await bridge.handle_incoming(_group_msg("ask", "你也发一个"))
    await bridge.drain_all()
    assert not sender.sent and not orch.calls and len(sender.api.calls) == 1
    assert bridge.stickers.events[0]["tag"] == "震惊"


@pytest.mark.asyncio
async def test_choose_laugh_by_quoting_own_sticker_offer(chat: Any) -> None:
    bridge, sender, orch = chat
    bridge.set_bot_identity("mybot", "自己")
    original = "我这边的存货可不少——\n想看我笑还是害羞？挑一个，我现场给你发。"
    bridge._observe_group(_group_msg("first", "发个表情"), original, is_bot=True)
    msg = _group_msg("next", "来个笑的")
    msg.message_type = 103
    msg.ref_msg_idx = "REFIDX_prev"
    msg.msg_elements = [{"author": {"id": "mybot"}, "content": original}]
    await bridge.handle_incoming(msg)
    await bridge.drain_all()
    assert not orch.calls and not sender.sent
    assert len(sender.api.calls) == 1 and sender.api.calls[0]["msg_id"] == "next"
    assert bridge.stickers.events[0]["tag"] == "大笑"


@pytest.mark.asyncio
async def test_fake_delivery_claim_does_not_escape_bubbles(chat: Any) -> None:
    bridge, sender, orch = chat
    bridge.config.send_bubbles_separately = True

    async def stream(**kwargs: Any) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(
            event="bubbles",
            data={"bubbles": [{"text": "刚刚那张表情包我已经发了呀！"}, {"text": "快看！"}]},
        )

    orch.run_turn_stream = stream
    await bridge.handle_incoming(_group_msg("verify", "你到底发了吗"))
    await bridge.drain_all()
    assert sender.sent and "已经发了" not in "".join(sender.sent)
    assert not sender.api.calls
    assert "已经发了" not in bridge._group_history["g_rhythm"][-1].content


@pytest.mark.asyncio
async def test_public_topic_selects_from_current_shelf_and_never_executes_model_text(
    chat: Any,
) -> None:
    bridge, sender, orch = chat
    llm = bridge.stickers.llm = AsyncMock()
    llm.complete_json.return_value = '{"tag":"庆祝"}'
    bridge.config.random_reply_enabled = False
    await bridge.handle_incoming(
        _group_msg("context", "决赛拿下了冠军！来张表情包", mentioned=False)
    )
    await bridge.handle_incoming(_group_msg("one", "你也发一个吧"))
    await bridge.drain_all()
    llm.complete_json.assert_awaited_once()
    assert len(sender.api.calls) == 1 and not sender.sent and not orch.calls
    assert bridge._group_history["g_rhythm"][-1].content == "[表情包·庆祝]"
    assert bridge.stickers.events[0]["tag"] == "庆祝"
    await bridge.handle_incoming(_group_msg("two", "发个表情包"))
    await bridge.drain_all()
    llm.complete_json.assert_awaited_once()
    assert len(sender.api.calls) == 1 and "冷却" in sender.sent[-1]


@pytest.mark.asyncio
async def test_quote_followup_requires_current_self_and_plain_unambiguous_text(chat: Any) -> None:
    bridge, sender, orch = chat
    bridge.set_bot_identity("self", "琴音")
    prior = "要哪个表情包？"
    bridge._observe_group(_group_msg("first", "发个表情"), prior, is_bot=True)
    history = list(bridge._group_history["g_rhythm"])
    msg = _group_msg("follow", "来个笑的")
    msg.ref_msg_idx = "REFIDX"
    msg.msg_elements = [{"author": {"id": "other", "bot": True}, "content": prior}]
    assert not bridge.stickers.explicit(msg, msg.content, history)
    msg.msg_elements[0]["author"] = {"id": "self"}
    assert bridge.stickers.explicit(msg, msg.content, history) == "大笑"
    assert not bridge.stickers.explicit(msg, msg.content, [])
    assert not bridge.stickers.explicit(msg, msg.content, history * 2)
    msg.msg_elements[0]["attachments"] = [{"content_type": "image/png"}]
    assert not bridge.stickers.explicit(msg, msg.content, history)
    msg = _group_msg("more", "发个表情")
    msg.mentions = [QQMention(openid="other", name="琴音")]
    assert not bridge.stickers.explicit(msg, msg.content)
    assert not sender.api.calls and not orch.calls


@pytest.mark.asyncio
async def test_ellipses_do_not_cross_topics_and_negation_is_not_a_request(chat: Any) -> None:
    bridge, sender, _ = chat
    for text in ("别发表情包", "今天练习表情管理", "发个笑话", "表情包是什么"):
        msg = _group_msg(text, text)
        assert not bridge.stickers.explicit(msg, text, [])
    for text in ("今天练习表情管理", "不要发表情包", "周末讲个笑话"):
        bridge._observe_group(_group_msg("p", "p"), text)
        msg = _group_msg("next", "你也发一个")
        assert not bridge.stickers.explicit(
            msg, msg.content, list(bridge._group_history["g_rhythm"])
        )
    bridge._observe_group(_group_msg("r", "r"), "发个表情包")
    bridge._observe_group(_group_msg("q", "q"), "周末讲个笑话")
    assert not bridge.stickers.explicit(msg, msg.content, list(bridge._group_history["g_rhythm"]))
    assert not sender.api.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("result", ["no_match", "repeat", "upload_failed", "uncertain"])
async def test_request_failures_report_without_an_unrelated_image_or_a_false_receipt(
    chat: Any,
    result: str,
) -> None:
    bridge, sender, orch = chat
    if result == "no_match":
        for st in bridge.stickers.library.candidates(
            "g_rhythm", bridge.config.default_character_id, "大笑"
        ):
            bridge.stickers.library.review(st.id, "disable")
    elif result == "repeat":
        for st in bridge.stickers.library.candidates(
            "g_rhythm", bridge.config.default_character_id, "大笑"
        ):
            bridge.stickers.quotas.delivered("g_rhythm", "u1", st.id, bridge.stickers.library.opt)
        bridge.stickers.quotas.clock = lambda: (
            1000 + bridge.stickers.quotas.recent["g_rhythm"][-1].at
        )
    elif result == "upload_failed":
        sender.stickers._file.side_effect = TimeoutError()
    else:
        sender.api.fail = True
    for _ in range(2):
        await bridge.handle_incoming(_group_msg("request", "发个笑的表情包"))
        await bridge.drain_all()
    assert bridge.stickers.events[0]["reason"] == "duplicate"
    assert bridge.stickers.events[1]["reason"] == result
    assert len(sender.sent) == 1 and not orch.calls
    assert len(sender.api.calls) == (1 if result == "uncertain" else 0)
    assert all("[表情包·" not in m.content for m in bridge._group_history["g_rhythm"])


@pytest.mark.asyncio
@pytest.mark.parametrize("roll,expected", [(0.999, 0), (0.0, 1)])
async def test_ambient_continuation_needs_participation_then_sampling_and_confirmation(
    chat: Any,
    roll: float,
    expected: int,
) -> None:
    bridge, sender, orch = chat

    async def stream(**kwargs: Any) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(event="expression", data={"expression": "happy"})
        yield StreamEvent(event="token", data={"delta": "太好了！"})

    orch.run_turn_stream = stream
    bridge.stickers.roll = lambda: roll
    bridge.config.random_reply_enabled = False
    await bridge.handle_incoming(_group_msg("win", "我们这回赢了", mentioned=False))
    assert not sender.sent and not sender.api.calls
    bridge.config.random_reply_enabled = True
    bridge._rng = lambda: 0
    await bridge.handle_incoming(_group_msg("agree", "真的耶", mentioned=False))
    await bridge.drain_all()
    assert sender.sent == ["太好了！"] and len(sender.api.calls) == expected
    if expected:
        assert [m.content for m in list(bridge._group_history["g_rhythm"])[-2:]] == [
            "太好了！",
            "[表情包·庆祝]",
        ]


@pytest.mark.asyncio
async def test_v49_submission_is_not_a_send_receipt(chat: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    bridge, sender, orch = chat
    attach = [{"url": "https://gchat.qpic.cn/first.png", "content_type": "image/png", "sub_type": 1}]
    monkeypatch.setattr("backend.adapters.qq_bot.sticker_sources.fetch", lambda *args: sample())
    submit = _group_msg("submit", "/投稿表情 大笑", attachments=attach)
    await bridge.handle_incoming(submit)
    svc = bridge.stickers
    char = bridge.config.default_character_id
    original = svc.submission(submit, char)
    assert original and original.state == "pending"
    assert svc.submission_status(submit, char)[0] == "pending"
    assert not svc.submission(_group_msg("new", "", member_openid="u2"), char)
    assert not svc.submission(submit, "different")
    other = _group_msg("elsewhere", "")
    other.group_openid = "elsewhere"
    assert not svc.submission(other, char)
    await bridge.handle_incoming(_group_msg("check", "我刚才投稿的那张通过了吗"))
    await bridge.drain_all()
    assert not orch.calls and not sender.api.calls
    svc.library.review(original.id, "approve")
    assert svc.submission_status(submit, char)[0] == "approved"
    await bridge.handle_incoming(_group_msg("resend", "把我刚才投稿的那张发回来"))
    await bridge.drain_all()
    assert len(sender.api.calls) == 1 and not orch.calls
    assert svc.events[0]["id"] == original.id
    svc.invalidate(submit.group_openid, submit.actor_openid)
    assert svc.submission_status(submit, char)[0] == "missing"
