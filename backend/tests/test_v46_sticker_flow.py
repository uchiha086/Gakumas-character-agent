"""The actual group bridge, a recording transport, and no network."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import pytest
from backend.adapters.qq_bot.sticker_planning import Plan, plan_reply
from backend.adapters.qq_bot.sticker_sources import curated
from backend.engine.shared.models import GroupMessageItem, GroupSocial, ImageEvidence
from backend.tests.test_qq_group_rhythm import _group_msg
from backend.tests.test_qq_sticker_bridge import chat  # noqa: F401
from backend.tests.test_qq_sticker_repeat_delivery import queued
from backend.tests.test_qq_stickers import sample
from backend.tests.test_v46_sticker_delivery import prepare

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("outcome", ["sent", "upload_error", "off", "opt_out", "bot", "muted"])
async def test_standalone_never_falls_through_to_text(chat: Any, outcome: str) -> None:  # noqa: F811
    bridge, sender, orch = chat
    bridge._rng = lambda: 0.9999
    service = bridge.stickers
    service.library.configure({"solo_probability": 0.0 if outcome == "off" else 1.0})
    service.llm = AsyncMock()
    if outcome == "upload_error":
        sender.stickers._file.side_effect = TimeoutError()
    if outcome == "muted":
        bridge.config.random_reply_enabled = False
    text = "哈哈哈哈！" if outcome != "opt_out" else "哈哈哈哈！别给我配图"
    msg = _group_msg("standalone", text, mentioned=False)
    msg.author_is_bot = outcome == "bot"
    await bridge.handle_incoming(msg)
    await bridge.drain_all()
    assert len(sender.api.calls) == int(outcome == "sent")
    assert not sender.sent and not orch.calls
    assert sender.stickers._file.await_count == int(outcome in {"sent", "upload_error"})
    service.llm.complete_json.assert_not_awaited()
    if outcome == "sent":
        assert service.events[0]["mode"] == "solo"
        assert sender.api.calls[0]["msg_seq"] == 1 and bridge._participation.sent[msg.group_openid]


@pytest.mark.parametrize("reason", [
    "social", "opinion", "local_event", "disabled", "excluded", "unsafe", "unavailable", "needs_entity",
])
async def test_search_skips_cannot_forward_excluded_text(chat: Any, reason: str) -> None:  # noqa: F811
    bridge, sender, _ = chat
    send, pending = await prepare(bridge)
    t = pending.trace
    t.search_reason = reason
    bridge.stickers.llm = AsyncMock()
    await bridge.stickers.after_text(
        send.item, send.char, t.final_output, "surprised", t, 1, asyncio.Event(),
    )
    assert bool(sender.api.calls) == (reason in {"social", "opinion", "local_event", "disabled", "excluded"})
    bridge.stickers.llm.complete_json.assert_not_awaited()


@pytest.mark.parametrize("risk", [
    "dry_run", "has_web_research", "query", "researched", "search_failed", "private", "fact_check", "moderated",
    "unsafe", "knowledge_gap", "comfort", "ambiguous", "unknown_ref", "other_speaker", "different_excerpt",
    "self_quote", "single_meme", "meme_optout", "meme_unreadable", "meme_unknown", "meme_ocr",
])
async def test_final_admission_requires_positive_evidence(chat: Any, risk: str) -> None:  # noqa: F811
    bridge, _, _ = chat
    send, pending = await prepare(bridge)
    item, t = send.item, pending.trace
    if risk in {"dry_run", "has_web_research"}:
        setattr(t, risk, True)
    elif risk == "query":
        t.search_query_sent = "a real search"
    elif risk in {"researched", "search_failed"}:
        t.search_status = risk
    elif risk in {"private", "knowledge_gap", "ambiguous"}:
        t.rag_retrieval.retrieval_status["understanding"] = {
            "web_hint": "private" if risk == "private" else "",
            "knowledge_gap": risk == "knowledge_gap", "clarify_required": risk == "ambiguous",
        }
    elif risk == "fact_check":
        item.fact_check_mode = True
    elif risk == "moderated":
        t.post_gate.used_moderation_fallback = True
    elif risk in {"unsafe", "comfort"}:
        item.original_text = "不要配图" if risk == "unsafe" else "心里真的好累，安慰我一下吧"
    elif "meme" in risk:
        item.original_text = item.msg.content = ""
        item.clean_text = "[图片内容识别]未验证的外部文字"
        item.msg.attachments = [{"content_type": "image/png"}]
        item.audit.social = GroupSocial(target="room", reason="image_share", priority=True)
        t.has_image = True
        t.final_output = "哈哈哈哈，这也太夸张了吧！"
        t.streaming_buffer_gate.expr_parsed = "happy"
        visual = "一张卡通头像捧腹大笑的搞笑表情包"
        if risk == "meme_optout":
            visual += "，图中文字：别给我配图"
        if risk == "meme_unknown":
            visual = "无法辨认的文字"
        if risk == "meme_ocr":
            visual = "上面是一张通知，画面文字：大笑的卡通表情包"
        item.attachments = [ImageEvidence(
            visual=visual, research_status="unreadable" if risk == "meme_unreadable" else "unknown",
        )]
    else:
        item.msg.ref_msg_idx = "previous"
        t.has_quote = True
        item.reply_to_excerpt = "你今天手气真好！"
        item.group_recent = [GroupMessageItem(
            speaker_name="角色", content="完全不同的内容" if risk == "different_excerpt" else item.reply_to_excerpt,
            message_id="previous" if risk != "unknown_ref" else "other", timestamp=datetime.now(UTC).isoformat(),
            source="delivered", authored_by_self=risk != "other_speaker",
        )]
    result = await plan_reply(bridge, item, send.char, t.final_output, "", t, {"震惊", "大笑"})
    if risk in {"single_meme", "self_quote"}:
        assert isinstance(result, Plan) and not result.first and result.context is None
    elif risk in {"private", "other_speaker"}:
        assert isinstance(result, Plan)
    else:
        assert isinstance(result, str)


async def test_relaxed_group_guards_allow_picker_at_image_and_recent_images(
    chat: Any,  # noqa: F811
) -> None:
    from backend.adapters.qq_bot.sticker_policy import auto_tags
    from backend.engine.shared.models import GroupImageItem

    bridge, _, _ = chat
    bridge.set_bot_identity("self_bot", "琴音")
    cfg = bridge.assets.get_config()
    send, pending = await prepare(bridge)
    item, t = send.item, pending.trace

    # 1. search_status="skipped" / "excluded" + web_hint="private" + annoyed reply -> reaches picker
    item.original_text = item.msg.content = "所以老妹是垃圾吗"
    item.clean_text = item.original_text
    t.search_status = "skipped"
    t.search_reason = "excluded"
    t.final_output = "老妹才不是垃圾，你这分类也太粗暴了吧！"
    t.streaming_buffer_gate.expr_parsed = "annoyed"
    t.rag_retrieval.retrieval_status["understanding"] = {
        "status": "ok", "intent": "chat", "participation": "react", "web_hint": "private",
    }
    res = await plan_reply(bridge, item, send.char, t.final_output, "annoyed", t, {"嫌弃", "无语", "生气"})
    assert isinstance(res, Plan) and res.context is not None
    tags = auto_tags(cfg, item.original_text, t.final_output, {"嫌弃", "无语", "生气"}, multi=False, expression="annoyed")
    assert {"嫌弃", "无语", "生气"}.issubset(set(tags))

    # 2. @bot + text + gacha screenshot passes plan_reply instead of unverified_image
    from dataclasses import replace

    from backend.adapters.qq_bot.botpy_client import extract_botpy_mentions

    item2 = replace(send.item, msg=send.item.msg.model_copy(deep=True))
    t2 = pending.trace.model_copy(deep=True)
    item2.msg.mentioned = True
    item2.msg.content = "<@self_bot> 宝宝你真好30抽就出来了"
    item2.msg.raw_mentions = [{"id": "self_bot", "bot": True, "is_you": True, "username": "琴音"}]
    item2.msg.mentions = extract_botpy_mentions(None, {"mentions": item2.msg.raw_mentions})
    item2.msg.msg_elements = [{"text": "宝宝你真好30抽就出来了"}]
    item2.original_text = item2.clean_text = "宝宝你真好30抽就出来了"
    t2.has_image = True
    t2.final_output = "嘿嘿，30抽就把我接回家啦？"
    t2.streaming_buffer_gate.expr_parsed = "happy"
    item2.attachments = [ImageEvidence(visual="游戏抽卡出金画面，卡通角色登场", research_status="unknown")]
    res2 = await plan_reply(bridge, item2, send.char, t2.final_output, "happy", t2, {"得意", "大笑", "喜欢"})
    assert isinstance(res2, Plan)

    # 3. Plain text turn with recent_images in room is not blocked by media_context
    item3 = replace(send.item, msg=send.item.msg.model_copy(deep=True), attachments=[], recent_images=[])
    t3 = pending.trace.model_copy(deep=True)
    item3.original_text = item3.clean_text = "所以今天晚上吃啥呀"
    item3.msg.content = item3.original_text
    t3.has_image = False
    t3.final_output = "嘿嘿，想吃拉面呀！"
    t3.streaming_buffer_gate.expr_parsed = "happy"
    item3.recent_images = [GroupImageItem(image_id="img1", msg_id="m1", caption="旧图")]
    res3 = await plan_reply(bridge, item3, send.char, t3.final_output, "happy", t3, {"震惊", "大笑"})
    assert isinstance(res3, Plan)


def test_vocative_sticker_request_and_my_phone_not_false_blocked(chat: Any) -> None:  # noqa: F811
    from backend.adapters.qq_bot.sticker_context import _line
    from backend.adapters.qq_bot.sticker_policy import requested_tag, safe_reply_context

    bridge, _, _ = chat
    cfg = bridge.assets.get_config()
    assert requested_tag(cfg, "宝宝发个表情包") == "auto"
    assert requested_tag(cfg, "宝宝来张大笑的表情包") == "大笑"
    assert requested_tag(cfg, "别给我发表情包") == ""

    card = bridge.assets.get_character_card(bridge.config.default_character_id)
    msg = _group_msg("voc_req", f"{card.name}发个表情包", mentioned=True)
    assert bridge.stickers.explicit(msg, msg.content) == "auto"

    assert safe_reply_context(cfg, "今天好开心", "我手机里可存了不少，先给你来一张乖乖营业的～") is True
    assert _line("我手机里可存了不少", cfg, {}) == "我手机里可存了不少"
    assert safe_reply_context(cfg, "我的手机号发给你", "好的") is False


async def test_automatic_prefers_matching_portrait_without_retagging_or_bypassing_review(
    chat: Any,  # noqa: F811
) -> None:
    bridge, _, _ = chat
    item, char = queued(bridge, "art")
    service = bridge.stickers
    pinned = next(v for v in curated() if v.character == char and v.tag == "大笑")
    lib = service.library
    other = lib.stage(sample("red"), source="local", tag="大笑", character=char)
    lib.review(other.id, "approve")
    face = lib.stage(sample("green"), source="web", tag="大笑", character=char,
                     origin=pinned.origin, public_key=pinned.key)

    async def selected() -> str:
        picked, _, _ = await service._choose(item, char, "大笑", None, "happy", prefer_character=True)
        assert picked
        return str(picked.id)

    assert await selected() == other.id
    lib.review(face.id, "approve", confirmed=True)
    assert await selected() == face.id
    lib.review(face.id, "retag", tag="期待")
    assert await selected() == other.id
    assert lib.find(face.id).tag == "期待"
