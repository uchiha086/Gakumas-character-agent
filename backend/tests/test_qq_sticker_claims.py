"""Text and bubbles cannot assert delivery of media the adapter has not sent."""

from typing import Any

import pytest
from backend.adapters.qq_bot.bridge_delivery import guard_reply
from backend.tests.test_qq_stickers import settings


@pytest.mark.parametrize(
    "user_text,quote,reply",
    [
        ("发个表情", "", "我现场给你发。"),
        ("来个笑的", "挑一个，我现场给你发。", "来啦来啦——笑一个！\n喏，这个够不够有诚意♪"),
        ("你也发一个", "", "那个……那我也发一张。"),
        ("你发了吗？", "", "我刚刚发了呀。你没看到吗？"),
        ("你是不是没发", "", "发了呀。"),
        ("早", "", "我给你发个表情包看看！"),
        ("早", "", "给你发了个表情包，查收一下！"),
        ("你到底发了吗", "", "刚刚那张表情包我已经发了呀！\n快看！"),
        ("发了吗", "", "已经发过啦，你没收到吗？"),
        ("发了吗", "", "发了发了！"),
        ("给我看看", "我要给你发个表情包", "已经发过去了。"),
        ("来个笑的", "", "给你发一张大笑的！"),
        ("早", "", "图片已发送。"),
        ("早", "", "刚刚那张图是我发的。"),
        ("早", "", "表情包来啦！"),
        ("早", "", "我要给你发张图片。"),
        ("有什么好玩的", "", "图已经发到群里了，收到了吗？"),
        ("早", "", "我马上给你发个早安表情包！"),
        ("好耶", "", "我把图片发给你了。"),
        ("嗯", "", "刚发了一张图！"),
        ("哈哈", "", "[表情包·大笑]"),
        ("嗨", "", "【发了一张图片】"),
        ("哈", "", "[附带 1 张图片]"),
        ("来个表情包", "", "[CQ:image,file=smile.png]"),
        ("嗨", "", "![大笑](https://example.invalid/emoji.png)"),
        ("嗨", "", "我刚刚\n发了一张\n表情包哦。"),
        ("嗨", "", "[表情\n包·大笑]"),
    ],
)
def test_no_fictitious_attachments(user_text: str, quote: str, reply: str) -> None:
    bubbles = [{"text": part} for part in reply.splitlines()]
    text, outgoing, blocked = guard_reply(
        settings(), reply, bubbles, user_text=user_text, quote=quote
    )
    assert blocked and not outgoing
    assert text == "这条只回文字，没附图哦。"


@pytest.mark.parametrize(
    "user_text,reply",
    [
        ("你发了吗？", "我没发啊。刚才是她发的。"),
        ("你发了吗？", "这张图我还没发出去。"),
        ("你发了吗？", "没发。图是她发的。"),
        ("来张图", "我发不了图片。"),
        ("发个表情", "我发不出表情包。"),
        ("你发了吗？", "我刚才发的是文字消息呀。"),
        ("你发了吗？", "我发了条消息让她发图。"),
        ("你发了吗？", "她已经发了张图，你没看到吗？"),
        ("你发了吗？", "你也发一张给我看看吧。"),
        ("发个表情", "我不发表情包。"),
        ("发个表情", "要不你先发张图？"),
        ("早上好", "刚发了工资，我可开心了！"),
        ("工资发了吗？", "我刚刚发了呀。"),
        ("发消息了吗？", "我刚刚发了呀。"),
        ("你发了吗？", "我给你发了一条消息。"),
        ("是她发的吗", "那张图不是我发的哦。"),
        ("图呢", "你能给我发一张图片吗？"),
        ("在吗", "来啦来啦——笑一个！喏，这个够不够有诚意♪"),
        ("来个笑话", "笑一个！"),
        ("你的表情好可爱", "笑一个！"),
        ("这张图片是笑话吗", "这个怎么样？"),
        ("你发了吗", "你说的「我已经发了张图」是她的原话吧？"),
        ("图片好看吗", "这张图片很好笑呀！"),
        ("哈哈", "哈哈，是啊😆"),
    ],
)
def test_other_messages_keep_original_bubbles(user_text: str, reply: str) -> None:
    bubbles: list[dict[str, Any]] = [{"text": reply, "delay_ms": 100}]
    text, outgoing, blocked = guard_reply(settings(), reply, bubbles, user_text=user_text)
    assert text == reply and outgoing is bubbles and not blocked


def test_independent_text_survives_without_replaying_unsafe_bubbles() -> None:
    reply = "晚安啦！我给你发了张图。\n好好休息哦。"
    bubbles = [{"text": "晚安啦！我给你"}, {"text": "发了张图。\n好好休息哦。"}]
    text, outgoing, blocked = guard_reply(settings(), reply, bubbles, user_text="晚安")
    assert blocked and not outgoing
    assert "晚安啦！" in text and "好好休息哦。" in text and "发了" not in text


def test_stale_bubbles_cannot_replace_the_safe_final_answer() -> None:
    bubbles = [{"text": "我这就给你"}, {"text": "发一张图片！"}]
    assert guard_reply(settings(), "我喜欢这只猫。", bubbles, user_text="你觉得呢") == (
        "我喜欢这只猫。",
        [],
        True,
    )


@pytest.mark.asyncio
async def test_group_claim_is_replaced_before_trace_bubbles_and_history_commit() -> None:
    from backend.tests.test_research_followup import assets, room, setup_case

    app, _ = setup_case("我刚才已经发了一张表情包！")
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        events = [
            event
            async for event in app.state.orchestrator.run_turn_stream(
                session_id="case", user_input="你发了吗", group_context=room
            )
        ]
        await app.state.orchestrator.async_queue.drain_session("case")
        trace = next(e.data for e in events if e.event == "trace_complete")
        assert "sticker:unconfirmed" in trace["post_gate"]["evidence_violations"]
        replacement = [e.data["final_text"] for e in events if e.event == "message_replace"][-1]
        assert replacement == trace["final_output"] == "这条只回文字，没附图哦。"
        assert "已经发" not in str(trace["output_bubbles"])
        rows = await app.state.store.get_messages("case", from_turn=0)
        assert rows[-1].content.endswith(replacement) and "已经发" not in rows[-1].content
