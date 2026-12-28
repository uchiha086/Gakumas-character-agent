"""Tests for QQ quote (msg_elements) + image attachment extraction and vision-to-text pre-pass."""

from __future__ import annotations

import asyncio
import base64
import io
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.message_content import format_model_user_input, parse_qq_message
from backend.adapters.qq_bot.session_router import QQAliasStore, QQBindingStore, QQIncomingMessage
from backend.adapters.qq_bot.vision_caption import VisionCaptioner, _image_to_jpeg_b64_data_url
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient
from PIL import Image


def _tiny_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (220, 120, 140)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize("mode", ["RGBA", "RGB"])
def test_vision_jpeg_conversion_preserves_size_and_rgb(mode: str) -> None:
    raw = io.BytesIO()
    Image.new(mode, (10, 12)).save(raw, format="PNG")
    uri = _image_to_jpeg_b64_data_url(raw.getvalue())
    prefix, encoded = uri.split(",", 1)
    assert prefix == "data:image/jpeg;base64"
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as jpeg:
        assert jpeg.format == "JPEG" and jpeg.size == (10, 12) and jpeg.mode == "RGB"
        assert jpeg.getpixel((0, 0)) == ((255, 255, 255) if mode == "RGBA" else (0, 0, 0))


class _FakeCaptioner:
    def __init__(self, captions: list[str]) -> None:
        self.captions = captions
        self.calls: list[list[tuple[str, str]]] = []

    async def describe_many(
        self, items: list[tuple[str, str]], *, max_images: int = 3
    ) -> list[str]:
        self.calls.append(list(items))
        n = min(len(items), max_images)
        out, self.captions = self.captions[:n], self.captions[n:]
        return out


def test_parse_quote_msg_elements_and_image_attachments() -> None:
    raw_d_like = QQIncomingMessage(
        channel_type="group",
        msg_id="m_quote_1",
        content="<@BOT_ID> 这是你吗",
        group_openid="g1",
        member_openid="u1",
        message_type=103,
        sender_name="法尧",
        attachments=[],
        msg_elements=[
            {
                "msg_idx": "REFIDX_1",
                "message_type": 0,
                "content": "",
                "author": {"member_openid": "u2", "member_nickname": "小夜"},
                "attachments": [
                    {
                        "content_type": "image/jpeg",
                        "filename": "a.jpg",
                        "size": 120000,
                        "url": "//multimedia.nt.qq.com.cn/download?fileid=abc",
                    }
                ],
            }
        ],
        ref_msg_idx="REFIDX_1",
    )
    parsed = parse_qq_message(raw_d_like)
    assert parsed.text == "这是你吗"
    assert len(parsed.images) == 1
    assert parsed.images[0].origin == "quote"
    assert parsed.images[0].url.startswith("https://multimedia.nt.qq.com.cn/")
    assert parsed.quote_excerpt or parsed.quote_author_name == "小夜"
    assert parsed.quote_author_name == "小夜"
    assert parsed.has_any_content

    model_text = format_model_user_input(parsed, ["夜晚舞台场馆外的霓虹照片，没有人物正脸。"])
    assert "这是你吗" in model_text
    assert "小夜" in model_text
    assert "舞台场馆" in model_text


def test_parse_official_preformatted_quote_and_pure_image_message() -> None:
    pre = (
        "=== 消息 1 ===\n[消息内容] 今天的学习计划已完成\n\n"
        "=== 消息 2 ===\n[消息内容] 很棒！继续保持"
    )
    q = QQIncomingMessage(
        channel_type="group", msg_id="q2", content="  ", group_openid="g1",
        member_openid="u1", message_type=103, msg_elements=[{"content": pre}],
    )
    p = parse_qq_message(q)
    assert p.quote_lines and "今天的学习计划已完成" in p.quote_text_joined()
    assert "=== 消息 1 ===" not in p.quote_text_joined()

    pure_img = QQIncomingMessage(
        channel_type="group", msg_id="m_img_only", content="<@BOT_ID>", group_openid="g1",
        member_openid="u1",
        attachments=[{"content_type": "image/png", "url": "https://gchat.qpic.cn/x/1.png", "size": 99999}],
    )
    pi = parse_qq_message(pure_img)
    assert pi.text == "" and len(pi.images) == 1 and pi.has_any_content
    # Even with empty captions, model input must acknowledge the image exists.
    txt = format_model_user_input(pi, [""])
    assert "图片" in txt and "未能" in txt or "看不清" in txt


def test_format_model_input_pure_text_unchanged() -> None:
    m = QQIncomingMessage(channel_type="group", msg_id="t1", content="普通一句话", group_openid="g")
    p = parse_qq_message(m)
    assert format_model_user_input(p, []) == "普通一句话"


@pytest.mark.asyncio
async def test_vision_captioner_download_caption_cache_and_ssrf_guard() -> None:
    png = _tiny_png()
    posts: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            assert req.url.host == "multimedia.nt.qq.com.cn"
            return httpx.Response(200, content=png, headers={"Content-Type": "image/jpeg"})
        body = __import__("json").loads(req.content.decode("utf-8"))
        posts.append(body)
        assert body["model"] == "deepseek-flash"
        assert body["thinking"] == {"type": "disabled"}
        parts = body["messages"][0]["content"]
        assert parts[1]["type"] == "image_url"
        assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "舞台背景照片，写着‘一番星’。"}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cap = VisionCaptioner(
        api_key="sk-test", model="deepseek-flash", client=client
    )
    url = "https://multimedia.nt.qq.com.cn/download?fileid=x&rkey=secret"
    r1 = await cap.describe(url)
    r2 = await cap.describe(url)
    assert r1 and r1 == r2
    assert len(posts) == 1  # cached by URL, only one LLM call

    # Private IP & non-allowlisted domain blocked before any network fetch.
    bad = await cap.describe("http://127.0.0.1/admin")
    bad2 = await cap.describe("https://evil.example.com/a.jpg")
    assert bad == "" and bad2 == "" and len(posts) == 1
    await cap.aclose()


async def _drain_bridge(bridge: QQBotBridge, predicate: Callable[[], bool]) -> None:
    for _ in range(120):
        if predicate():
            await asyncio.sleep(0.05)
            return
        await asyncio.sleep(0.05)


async def _make_bridge_with_llm(
    llm: ScriptedLLMClient, captioner: Any
) -> tuple[QQBotBridge, SQLiteSessionStore]:
    assets = FileSystemAssetProvider(REPO_ROOT)
    char_id = assets.list_characters()[0].id
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
    cfg = QQBotConfig(
        default_character_id=char_id,
        group_session_scope="per_user",
        owner_openids=[],
        owner_lock_enabled=False,
        bindings_file="",
        aliases_file="",
        vision_enabled=True,
        random_reply_enabled=False,
        avoid_group_at_reply=True,
    )
    bridge = QQBotBridge(
        config=cfg,
        assets=assets,
        store=store,
        memory_store=store,
        orchestrator=orch,
        sender=NoopReplySender(),
        bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
        aliases=QQAliasStore(aliases_file=None),
        vision_captioner=captioner,
    )
    bridge.set_bot_identity(bot_id="BOT_ID", bot_name="藤田ことね")
    return bridge, store


@pytest.mark.asyncio
async def test_bridge_quote_image_and_body_image_and_pure_image_reach_model() -> None:
    llm = ScriptedLLMClient(
        responses=[
            ["[expr:smile]那才不是我呢，只是场馆外面的照片啦！"],
            ["[expr:surprised]麻央和莉波这句我当然熟悉呀……"],
            ["[expr:happy]让我看看这张图里是什么……"],
        ]
    )
    cap = _FakeCaptioner([
        "照片是夜晚演出场馆外景，没有人脸自拍。",
        "对话截图：麻央说「切れ者だね、ことねのプロデューサーは。」莉波回「でしょ？」。",
        "一只趴在钢琴上的橘猫。",
    ])
    bridge, store = await _make_bridge_with_llm(llm, cap)
    try:
        # 1) Quoted image + question (sender nickname 法尧 should appear in user header).
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="group", msg_id="bm1", content="<@BOT_ID> 这是你吗",
                group_openid="g_vis", member_openid="u_fayao", sender_name="法尧",
                mentioned=True, message_type=103, ref_msg_idx="R1",
                msg_elements=[
                    {
                        "msg_idx": "R1", "message_type": 0, "content": "今晚路过拍的",
                        "author": {"member_openid": "u2", "member_nickname": "小夜"},
                        "attachments": [
                            {"content_type": "image/jpeg", "size": 50000, "url": "https://multimedia.nt.qq.com.cn/a"}
                        ],
                    }
                ],
            )
        )
        # 2) Body image attachment + question (秋至 screenshot case).
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="group", msg_id="bm2", content="<@BOT_ID> 你熟悉这段对话吗",
                group_openid="g_vis", member_openid="u_qiuzhi", sender_name="秋至",
                mentioned=True, message_type=0,
                attachments=[
                    {"content_type": "image/png", "size": 80000, "url": "https://gchat.qpic.cn/b"}
                ],
            )
        )
        # 3) Pure image + @bot with no words at all must NOT be dropped at entrance.
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="group", msg_id="bm3", content="<@BOT_ID>", group_openid="g_vis",
                member_openid="u_cat", sender_name="猫友", mentioned=True,
                attachments=[
                    {"content_type": "image/png", "size": 70000, "url": "https://gchat.qpic.cn/c"}
                ],
            )
        )
        # 4) Non-mentioned chatter with image -> stored as marker in group history, NO vision call.
        await bridge.handle_incoming(
            QQIncomingMessage(
                channel_type="group", msg_id="bm4", content="", group_openid="g_vis",
                member_openid="u_other", sender_name="路人", mentioned=False,
                attachments=[
                    {"content_type": "image/png", "size": 70000, "url": "https://gchat.qpic.cn/d"}
                ],
            )
        )
        await _drain_bridge(bridge, lambda: len(llm.recorded_messages) >= 3)
        assert len(llm.recorded_messages) == 3
        assert len(cap.calls) == 3  # chatter image never hit vision API

        prompt_texts = [m[-1]["content"] for m in llm.recorded_messages]
        assert any("场馆外景" in t and "今晚路过拍的" in t and "法尧" in t for t in prompt_texts)
        assert any("切れ者だね" in t and "秋至" in t for t in prompt_texts)
        assert any("橘猫" in t for t in prompt_texts)
        hist_texts = [it.content for it in bridge._group_history.get("g_vis", ())]
        assert any("图片" in h for h in hist_texts)
    finally:
        await bridge.shutdown()
        await store.close()


def test_parallel_mixed_message_101_elements_treated_as_current_not_quote() -> None:
    m = QQIncomingMessage(
        channel_type="group", msg_id="m101", content="<@BOT_ID> 你认识这个吗",
        group_openid="g1", member_openid="u1", message_type=101,
        msg_elements=[
            {"message_type": 0, "content": "你认识这个吗"},
            {
                "message_type": 0, "content": "",
                "attachments": [
                    {"content_type": "image/jpeg", "size": 150000, "url": "https://multimedia.nt.qq.com.cn/mixed.jpg"}
                ],
            },
        ],
    )
    p = parse_qq_message(m)
    assert p.text == "你认识这个吗"
    assert len(p.images) == 1 and p.images[0].origin == "current"
    txt = format_model_user_input(p, ["黄头发Q版角色立牌摆在商场展位上。"])
    assert "[被引用的原消息内容" not in txt
    assert "随消息附带的图片" in txt and "黄头发Q版角色立牌" in txt


@pytest.mark.asyncio
@pytest.mark.parametrize("status,reason,gets,posts", [
    (503, "skipped", 2, 1), (403, "unreadable:http_403", 1, 0),
    (200, "unreadable:decode", 1, 0), (502, "unreadable:http_502", 2, 0),
])
async def test_download_retry_is_bounded_and_only_for_transient_get(
    status: int, reason: str, gets: int, posts: int,
) -> None:
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.method)
        if req.method == "POST":
            return httpx.Response(200, json={"choices": [{"message": {"content": "舞台"}}]})
        if status == 503 and len(calls) == 2:
            return httpx.Response(200, content=_tiny_png())
        return httpx.Response(status, content=b"invalid")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        cap = VisionCaptioner(api_key="test", client=client)
        result = await cap.describe_many_with_status([("图", "https://multimedia.nt.qq.com.cn/image")])
        assert result[0][1] == reason
        assert calls == ["GET"] * gets + ["POST"] * posts
