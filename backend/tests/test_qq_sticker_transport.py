"""Offline QQ protocol checks using the real botpy sender and a recording HTTP double."""

from __future__ import annotations

import base64
import io
from typing import Any
from unittest.mock import AsyncMock

import pytest
from backend.adapters.qq_bot.botpy_client import BotpyReplySender, _raw_msg_idx, _raw_ref_msg_idx
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.qq_bot.sticker_transport import QQStickerTransport
from backend.engine.shared.sticker_config import StickerConfig
from backend.tests.test_qq_stickers import sample
from PIL import Image


def gif_sample(*, animated: bool = True) -> bytes:
    data = io.BytesIO()
    first = Image.new("RGB", (64, 64), "red")
    if animated:
        first.save(
            data,
            "GIF",
            save_all=True,
            append_images=[Image.new("RGB", first.size, "blue")],
            duration=[120, 240],
            loop=0,
        )
    else:
        first.save(data, "GIF")
    return data.getvalue()


def incoming(group: str = "aaa") -> QQIncomingMessage:
    return QQIncomingMessage(
        channel_type="group",
        group_openid=group,
        member_openid="peer",
        content="哈哈",
        msg_id="opaque",
        msg_idx="REFIDX_13",
    )


def private(user: str = "aaa") -> QQIncomingMessage:
    return QQIncomingMessage(
        channel_type="c2c",
        user_openid=user,
        content="发个表情",
        msg_id="private-msg",
        msg_idx="REFIDX_42",
    )


class CaptureAPI:
    def __init__(self) -> None:
        self._http = self
        self.calls: list[dict[str, Any]] = []
        self.uploads: list[dict[str, Any]] = []
        self.urls: list[str] = []
        self.fail = False

    async def request(self, route: Any, **kwargs: Any) -> dict[str, object]:
        assert route.method == "POST" and route.url.endswith("/files")
        self.urls.append(route.url)
        self.uploads.append(kwargs["json"])
        return {"ttl": 60, "file_info": f"key{len(self.uploads)}"}

    async def post_group_message(self, **kwargs: Any) -> dict[str, str]:
        assert "group_openid" in kwargs and "openid" not in kwargs
        return self._record(kwargs)

    async def post_c2c_message(self, **kwargs: Any) -> dict[str, str]:
        assert "openid" in kwargs and "group_openid" not in kwargs
        return self._record(kwargs)

    def _record(self, kwargs: dict[str, Any]) -> dict[str, str]:
        self.calls.append(kwargs)
        if self.fail:
            raise TimeoutError("do not retry")
        return {"id": "sent"}


@pytest.mark.asyncio
async def test_private_gif_passive_reply_uses_the_installed_sdk_without_network() -> None:
    sdk = pytest.importorskip("botpy.api")
    http = AsyncMock()
    http.request.side_effect = ['{"ttl":60,"file_info":"receipt"}', '{"id":"sent"}']
    sender = QQStickerTransport(sdk.BotAPI(http))
    image = gif_sample()
    msg = private("user_1-2")
    assert await sender.picture(msg, image, 2, StickerConfig(), lambda: True) == "sent"
    upload, send = http.request.await_args_list
    assert upload.args[0].url.endswith("/v2/users/user_1-2/files")
    assert upload.kwargs["json"] == {
        "file_type": 1,
        "srv_send_msg": False,
        "file_name": "sticker.gif",
        "file_data": base64.b64encode(image).decode("ascii"),
    }
    assert send.args[0].url.endswith("/v2/users/user_1-2/messages")
    payload = send.kwargs["json"]
    assert payload["msg_id"] == msg.msg_id and payload["msg_seq"] == 2
    assert payload["msg_type"] == 7 and payload["media"] == {"file_info": "receipt"}


@pytest.mark.asyncio
async def test_picture_cache_separates_user_and_group_even_for_equal_ids() -> None:
    pytest.importorskip("botpy")
    api = CaptureAPI()
    sender = QQStickerTransport(api)
    image, opt = sample(), StickerConfig()
    targets = [incoming(), private(), private("bbb"), private(), incoming()]
    for seq, msg in enumerate(targets, 1):
        assert await sender.picture(msg, image, seq, opt, lambda: True) == "sent"
    assert [url.split("/v2/")[-1] for url in api.urls] == [
        "groups/aaa/files",
        "users/aaa/files",
        "users/bbb/files",
    ]
    assert [call["media"]["file_info"] for call in api.calls] == [
        "key1",
        "key2",
        "key3",
        "key2",
        "key1",
    ]
    assert api.calls[2] == {
        "openid": "bbb",
        "msg_id": "private-msg",
        "msg_seq": 3,
        "msg_type": 7,
        "media": {"file_info": "key3"},
    }


@pytest.mark.asyncio
async def test_private_invalid_simulated_and_revoked_requests_never_send() -> None:
    api = CaptureAPI()
    native = AsyncMock(return_value=True)
    sender = QQStickerTransport(api, native=native)
    image, opt = sample(), StickerConfig()
    for values in (
        {"user_openid": "", "member_openid": "other", "group_openid": "room"},
        {"user_openid": "../../other"},
        {"user_openid": "x" * 161},
        {"msg_id": ""},
        {"msg_id": " "},
        {"simulated": True},
        {"author_is_bot": True},
    ):
        msg = private().model_copy(update=values)
        assert await sender.picture(msg, image, 1, opt, lambda: True) == "skipped"
    for seq in (0, 6):
        assert await sender.picture(private(), image, seq, opt, lambda: True) == "skipped"
    assert await sender.picture(private(), image, 1, opt, lambda: False) == "skipped"
    assert await sender.react(private(), "🎉", "quote", opt) == "skipped"
    assert await sender.react(private(), "🎉", "native", opt) == "skipped"
    native.assert_not_awaited()
    assert not api.uploads and not api.calls


@pytest.mark.asyncio
async def test_private_recheck_after_upload_prevents_redirect_or_cancelled_send() -> None:
    pytest.importorskip("botpy")
    api = AsyncMock()
    api._http.request.return_value = {"file_info": "cancelled"}
    sender = QQStickerTransport(api)
    image, opt = sample(), StickerConfig()
    checks = iter((True, False))
    assert await sender.picture(private(), image, 1, opt, lambda: next(checks)) == "skipped"

    msg = private()

    async def change_recipient(*args: Any, **kwargs: Any) -> dict[str, str]:
        msg.user_openid = "other"
        return {"file_info": "stale"}

    api._http.request.side_effect = change_recipient
    assert await sender.picture(msg, image, 1, opt, lambda: True) == "skipped"
    assert api._http.request.await_count == 2
    api.post_c2c_message.assert_not_awaited()
    api.post_group_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_private_failures_do_not_retry_or_post_to_group() -> None:
    pytest.importorskip("botpy")
    api = AsyncMock()
    api._http.request.side_effect = [
        {},
        {"file_info": "no-ack", "ttl": 60},
        {"file_info": "timeout", "ttl": 60},
    ]
    api.post_c2c_message.side_effect = ["{}", TimeoutError("no retries")]
    sender = QQStickerTransport(api)
    image, opt = sample(), StickerConfig()
    assert await sender.picture(private(), image, 1, opt, lambda: True) == "upload_failed"
    assert await sender.picture(private(), image, 1, opt, lambda: True) == "uncertain"
    assert await sender.picture(private(), image, 1, opt, lambda: True) == "uncertain"
    assert api._http.request.await_count == 3
    assert api.post_c2c_message.await_count == 2
    api.post_group_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data,signature,filename",
    [
        (gif_sample(), b"GIF89a", "sticker.gif"),
        (gif_sample(animated=False), b"GIF87a", "sticker.gif"),
        (sample(), b"\x89PNG\r\n\x1a\n", "sticker.png"),
    ],
)
async def test_group_upload_keeps_media_bytes_and_matching_name(
    data: bytes, signature: bytes, filename: str
) -> None:
    pytest.importorskip("botpy")
    assert data.startswith(signature)
    api = CaptureAPI()
    sender = QQStickerTransport(api)
    assert await sender.picture(incoming(), data, 1, StickerConfig(), lambda: True) == "sent"
    (upload,) = api.uploads
    assert upload["file_name"] == filename and upload["file_type"] == 1
    assert upload["srv_send_msg"] is False
    assert base64.b64decode(upload["file_data"]) == data
    assert api.calls == [
        {
            "group_openid": "aaa",
            "msg_id": "opaque",
            "msg_seq": 1,
            "msg_type": 7,
            "media": {"file_info": "key1"},
        }
    ]


@pytest.mark.asyncio
async def test_unrecognized_media_is_not_uploaded_as_png() -> None:
    pytest.importorskip("botpy")
    api = CaptureAPI()
    result = await QQStickerTransport(api).picture(
        incoming(), b"GIF-not-an-image", 1, StickerConfig(), lambda: True
    )
    assert result == "upload_failed" and not api.uploads and not api.calls


@pytest.mark.asyncio
async def test_group_media_ttl_scope_passive_delivery_and_revocation() -> None:
    pytest.importorskip("botpy")
    api = CaptureAPI()
    clock = [4.0]
    sender = QQStickerTransport(api, clock=lambda: clock[0])
    cfg = StickerConfig()
    data = sample()
    for stamp, group in [(4, "aaa"), (10, "aaa"), (10, "bbb"), (65, "aaa")]:
        clock[0] = stamp
        assert await sender.picture(incoming(group), data, 2, cfg, lambda: True) == "sent"
    assert len(api.uploads) == 3
    assert api.uploads[0]["srv_send_msg"] is False
    assert base64.b64decode(api.uploads[0]["file_data"]) == data
    assert [v["media"]["file_info"] for v in api.calls] == ["key1", "key1", "key2", "key3"]
    assert all(
        call["msg_type"] == 7 and call["msg_seq"] == 2 and call["msg_id"] == "opaque"
        for call in api.calls
    )
    assert await sender.picture(incoming(), b"foo", 6, cfg, lambda: True) == "skipped"
    assert await sender.picture(incoming(), b"bar", 2, cfg, lambda: False) == "skipped"
    assert len(api.calls) == 4
    api.fail = True
    assert await sender.picture(incoming(), data, 1, cfg, lambda: True) == "uncertain"
    assert len(api.calls) == 5


@pytest.mark.asyncio
async def test_quoted_emoji_follows_group_mention_switch_without_extra_messages() -> None:
    api = CaptureAPI()
    config = QQBotConfig(avoid_group_at_reply=False)
    sender = BotpyReplySender(api, config)
    msg = incoming()
    assert await sender.stickers.react(msg, "🎉", "quote", StickerConfig()) == "sent"
    config.avoid_group_at_reply = True
    assert await sender.stickers.react(incoming("bbb"), "🎉", "quote", StickerConfig()) == "sent"
    on, off = api.calls
    assert on["msg_type"] == 2 and on["markdown"] == {"content": '<qqbot-at-user id="peer" /> 🎉'}
    assert off["msg_type"] == 0 and off["content"] == "🎉"
    assert on["message_reference"] == off["message_reference"] == {"message_id": "REFIDX_13"}


@pytest.mark.asyncio
async def test_no_implicit_native_reaction_or_unquoted_reply() -> None:
    msg = incoming()
    api = CaptureAPI()
    sender = QQStickerTransport(api)
    assert not sender.native_available
    assert await sender.react(msg, "🎉", "native", StickerConfig()) == "skipped"
    assert await sender.react(msg, "🎉", "quote", StickerConfig()) == "sent"
    assert api.calls == [
        {
            "group_openid": "aaa",
            "msg_type": 0,
            "msg_id": "opaque",
            "msg_seq": 1,
            "content": "🎉",
            "message_reference": {"message_id": "REFIDX_13"},
        }
    ]
    msg.msg_idx = ""
    assert await sender.react(msg, "🎉", "quote", StickerConfig()) == "skipped"
    assert len(api.calls) == 1


def test_qq_scene_reference_is_distinct_from_parent_and_passive_id() -> None:
    raw = {
        "id": "opaque",
        "message_scene": {"ext": ["ref_msg_idx=REFIDX_parent", "msg_idx=REFIDX_self"]},
    }
    assert _raw_msg_idx(raw) == "REFIDX_self"
    assert _raw_ref_msg_idx(raw) == "REFIDX_parent"
    assert not _raw_msg_idx({"id": "opaque"})
    other = {"message_reference": {"message_id": "REFIDX_other"}}
    assert _raw_ref_msg_idx(other) == "REFIDX_other"
    assert _raw_ref_msg_idx(raw | other) == "REFIDX_parent"
    assert not _raw_msg_idx(other)


def test_group_author_bot_markers_are_honored_when_the_sdk_strips_them() -> None:
    from backend.adapters.qq_bot.botpy_client import _author_is_bot

    assert _author_is_bot({"author": {"is_bot": True}}, None)
    assert _author_is_bot({"author": {"bot": True}}, None)
    assert not _author_is_bot({"author": {"bot": False}}, None)


@pytest.mark.asyncio
async def test_sdk_json_text_acknowledgements_and_malformed_responses() -> None:
    pytest.importorskip("botpy")
    api = AsyncMock()
    api._http.request.return_value = '{"ttl":60,"file_info":"ok"}'
    api.post_group_message.return_value = '{"id":"sent"}'
    sender = BotpyReplySender(api)
    msg, cfg = incoming(), StickerConfig()
    image = sample()
    await sender.send_reply(msg, "好呀", 1)
    assert await sender.stickers.picture(msg, image, 2, cfg, lambda: True) == "sent"
    assert await sender.stickers.react(msg, "😆", "quote", cfg) == "sent"
    assert api.post_group_message.await_count == 3
    api.post_group_message.return_value = "[]"
    assert await sender.stickers.picture(msg, image, 3, cfg, lambda: True) == "uncertain"
    api._http.request.return_value = "not json"
    assert (
        await sender.stickers.picture(msg, sample("pink"), 4, cfg, lambda: True) == "upload_failed"
    )
    assert api.post_group_message.await_count == 4
    with pytest.raises(RuntimeError, match="unconfirmed"):
        await sender.send_reply(msg, "不重试", 5)
    api._http.request.return_value = {"file_info": "ok", "ttl": 60}
    for reply in ({"id": "ignored", "code": 403}, {"id": "ignored", "success": False}):
        api.post_group_message.return_value = reply
        assert await sender.stickers.picture(msg, image, 3, cfg, lambda: True) == "uncertain"
        assert await sender.stickers.react(msg, "😆", "quote", cfg) == "uncertain"
    api._http.request.return_value = {"file_info": "invalid", "ttl": 60, "success": False}
    assert await sender.stickers.picture(msg, sample("pink"), 4, cfg, lambda: True) == "upload_failed"
