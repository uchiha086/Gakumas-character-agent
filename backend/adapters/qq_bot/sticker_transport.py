"""Passive QQ group and C2C media replies, plus group-only reactions."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from importlib import import_module
from typing import Any, Literal, NamedTuple

from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.formatter import group_text_payload
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.engine.shared.sticker_config import StickerConfig

Outcome = Literal["sent", "skipped", "upload_failed", "uncertain"]
NativeReaction = Callable[[QQIncomingMessage, str], Awaitable[bool]]


class _MediaKey(NamedTuple):
    channel: str
    openid: str
    digest: str


def sticker_format(data: bytes) -> Literal["png", "gif"]:
    """Use the normalized image bytes for both workshop previews and QQ uploads."""
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    raise ValueError("未识别的表情格式")


def response_fields(result: object) -> dict[str, Any]:
    """botpy returns text for JSON media types with an explicit charset."""
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except (ValueError, RecursionError):
            return {}
    return result if isinstance(result, dict) else {}


def rejected(fields: dict[str, Any]) -> bool:
    return fields.get("code") not in (None, 0, "0") or fields.get("success") is False


def message_id(fields: dict[str, Any]) -> str:
    if rejected(fields):
        return ""
    value = fields.get("id")
    if isinstance(value, str):
        return value.strip()
    return str(value) if type(value) is int and value > 0 else ""


class QQStickerTransport:
    """No group native endpoint exists in botpy. Never route groups through channel APIs."""

    def __init__(
        self,
        api: Any,
        *,
        config: QQBotConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
        native: NativeReaction | None = None,
    ) -> None:
        self.api = api
        self.config = config
        self.clock = clock
        self.native = native
        self.cache: OrderedDict[_MediaKey, tuple[float, str]] = OrderedDict()

    @property
    def native_available(self) -> bool:
        return self.native is not None

    @staticmethod
    def _destination(msg: QQIncomingMessage) -> tuple[str, str, str] | None:
        """Bind an upload and its passive reply to one validated incoming event."""
        if msg.simulated or msg.author_is_bot or not msg.msg_id.strip():
            return None
        if msg.channel_type == "group":
            openid = msg.group_openid
        elif msg.channel_type == "c2c":
            openid = msg.user_openid
        else:
            return None
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", openid):
            return None
        return msg.channel_type, openid, msg.msg_id

    async def _file(self, key: _MediaKey, data: bytes, opt: StickerConfig) -> str:
        now = self.clock()
        cached = self.cache.get(key)
        if cached and cached[0] > now:
            self.cache.move_to_end(key)
            return cached[1]
        self.cache.pop(key, None)
        # botpy 1.2.x exposes only URL uploads in its helpers. Use its authenticated
        # HTTP client to submit the local file without hosting it at a public URL.
        route_type = import_module("botpy.http").Route
        if key.channel == "group":
            route = route_type("POST", "/v2/groups/{group_openid}/files", group_openid=key.openid)
        else:
            route = route_type("POST", "/v2/users/{openid}/files", openid=key.openid)
        result = await self.api._http.request(
            route,
            json={
                "file_type": 1,
                "srv_send_msg": False,
                "file_name": f"sticker.{sticker_format(data)}",
                "file_data": base64.b64encode(data).decode("ascii"),
            },
        )
        fields = response_fields(result)
        if rejected(fields):
            raise ValueError("media upload rejected")
        info = fields.get("file_info")
        if not isinstance(info, str) or not info:
            raise ValueError("upload failed")
        ttl = int(fields.get("ttl", -1))
        if ttl >= 0:
            lifetime = min(ttl or opt.media_cache_seconds, opt.media_cache_seconds)
            self.cache[key] = now + lifetime, info
            while len(self.cache) > opt.max_cache:
                self.cache.popitem(last=False)
        return info

    async def picture(
        self,
        msg: QQIncomingMessage,
        data: bytes,
        seq: int,
        opt: StickerConfig,
        still_allowed: Callable[[], bool],
        upload_progress: Callable[[str], None] | None = None,
    ) -> Outcome:
        destination = self._destination(msg)
        if (
            destination is None
            or type(seq) is not int
            or not 1 <= seq <= 5
            or not data
            or len(data) > opt.max_bytes
            or not still_allowed()
        ):
            return "skipped"
        channel, openid, msg_id = destination
        key = _MediaKey(channel, openid, hashlib.sha256(data).hexdigest())
        attempted = False
        try:
            async with asyncio.timeout(opt.timeout_seconds):
                info = await self._file(key, data, opt)
                if upload_progress:
                    upload_progress("uploaded")
                if not still_allowed() or self._destination(msg) != destination:
                    return "skipped"
                if channel == "group":
                    post, target = self.api.post_group_message, {"group_openid": openid}
                else:
                    post, target = self.api.post_c2c_message, {"openid": openid}
                if upload_progress:
                    upload_progress("sending")
                attempted = True
                result = await post(
                    **target,
                    msg_type=7,
                    msg_id=msg_id,
                    msg_seq=seq,
                    media={"file_info": info},
                )
                if message_id(response_fields(result)):
                    return "sent"
        except Exception:
            # Never log the exception, file_info or a token-bearing URL. Do not retry a
            # potentially delivered message or turn it into an unsolicited active post.
            pass
        self.cache.pop(key, None)
        return "uncertain" if attempted else "upload_failed"

    async def react(
        self,
        msg: QQIncomingMessage,
        emoji: str,
        mode: Literal["quote", "native"],
        opt: StickerConfig,
    ) -> Outcome:
        if msg.channel_type != "group" or self._destination(msg) is None:
            return "skipped"
        try:
            async with asyncio.timeout(opt.timeout_seconds):
                if mode == "native":
                    if not self.native:
                        return "skipped"
                    return "sent" if await self.native(msg, emoji) else "uncertain"
                if mode != "quote" or not msg.msg_idx:
                    return "skipped"
                result = await self.api.post_group_message(
                    group_openid=msg.group_openid,
                    msg_id=msg.msg_id,
                    msg_seq=1,
                    message_reference={"message_id": msg.msg_idx},
                    **group_text_payload(emoji, msg.member_openid, self.config),
                )
                if message_id(response_fields(result)):
                    return "sent"
        except Exception:
            pass
        return "uncertain"
