"""Explicit QQ attachment and public album imports. Never send personal data to search."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from backend.adapters.qq_bot.message_content import _is_image_attachment, normalize_image_url
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.qq_bot.sticker_library import Sticker, StickerLibrary
from backend.adapters.qq_bot.sticker_policy import EMOJI, scope_key
from backend.engine.shared.sticker_config import StickerConfig

_QQ_HOSTS = {
    "multimedia.nt.qq.com",
    "multimedia.nt.qq.com.cn",
    "gchat.qpic.cn",
    "gchat.qpic.com",
    "c2cpicdw.qpic.cn",
    "gchatpic.qpic.cn",
}
_CDN = re.compile(
    r"https://i[012]\.hdslb\.com/bfs/(?:new_dyn|article)/[0-9a-f]{32,64}\.(?:png|jpg|jpeg|webp)(?:@[\w.-]{1,80})?"
)
_ALBUM = re.compile(r"https://www\.bilibili\.com/opus/[0-9]{8,24}")
_INDEX = Path(__file__).resolve().parents[3] / "configs" / "qq_sticker_sources.json"
Kind = Literal["qq", "web", "album"]


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def allowed(url: str, kind: Kind) -> bool:
    if len(url) > 4096 or "\\" in url or any(ord(ch) <= 32 for ch in url):
        return False
    if kind == "web":
        return bool(_CDN.fullmatch(url))
    if kind == "album":
        return bool(_ALBUM.fullmatch(url))
    try:
        parts = urlsplit(url)
        return bool(
            kind == "qq"
            and parts.scheme == "https"
            and parts.netloc in _QQ_HOSTS
            and parts.path.startswith("/")
            and not parts.fragment
        )
    except ValueError:
        return False


def fetch(url: str, kind: Kind, opt: StickerConfig) -> bytes:
    """Only exact HTTPS targets. No cookies, redirects, browser headers or signed URL logs."""
    if not allowed(url, kind):
        raise ValueError("仅支持指定的公开图集或 QQ 图床")
    try:
        with build_opener(_NoRedirect).open(url, timeout=opt.timeout_seconds) as response:
            mime = response.headers.get_content_type()
            if kind == "album" and mime != "text/html":
                raise ValueError("非图集页面")
            if kind != "album" and mime not in {
                "image/png",
                "image/jpeg",
                "image/webp",
                "image/gif",
                "application/octet-stream",
            }:
                raise ValueError("文件类型不支持")
            if int(response.headers.get("Content-Length", "0")) > opt.max_bytes:
                raise ValueError("文件过大")
            data: bytes = response.read(opt.max_bytes + 1)
        if not data or len(data) > opt.max_bytes:
            raise ValueError("资源为空或超过限制")
        return data
    except Exception:
        raise ValueError("获取失败，请核对来源、有效期和大小") from None


class _AlbumImages(HTMLParser):
    """Only image tags from a public article body, never scripts or nested page URLs."""

    def __init__(self) -> None:
        super().__init__()
        self.urls: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "img":
            return
        fields = dict(attrs)
        url = fields.get("data-src") or fields.get("src") or ""
        if url.startswith("//"):
            url = "https:" + url
        if allowed(url, "web") and url not in self.urls:
            self.urls.append(url)


@dataclass(frozen=True)
class PublicImage:
    character: str
    origin: str
    url: str
    label: str
    author: str = ""
    tag: str = ""
    sha256: str = ""

    @property
    def key(self) -> str:
        return scope_key(self.character + self.origin + self.url)


def curated() -> list[PublicImage]:
    if not _INDEX.exists():
        return []
    results = []
    for album in json.loads(_INDEX.read_text(encoding="utf8")):
        source = "https://www.bilibili.com/opus/" + album["opus"]
        for row in album["entries"]:
            if not (
                allowed(source, "album")
                and allowed(row["url"], "web")
                and row["tag"] in EMOJI
                and re.fullmatch("[a-f0-9]{64}", row["sha256"])
            ):
                raise ValueError("公开素材来源配置错误")
            results.append(
                PublicImage(
                    album["character"],
                    source,
                    row["url"],
                    row["title"],
                    album["author"] + (" · " + row["credit"] if row.get("credit") else ""),
                    row["tag"],
                    row["sha256"],
                )
            )
    return results


def discover(url: str, character: str, opt: StickerConfig) -> list[PublicImage]:
    """Operator initiated. A blocked or changed page never silently changes a vetted link."""
    if not allowed(url, "album"):
        raise ValueError("图集地址无效")
    pinned = [img for img in curated() if img.origin == url]
    if pinned:
        same = [img for img in pinned if img.character == character]
        if not same:
            raise ValueError("请选择图集所对应的角色")
        return same
    html = fetch(url, "album", opt).decode("utf8", errors="replace")
    parser = _AlbumImages()
    parser.feed(html)
    return [
        PublicImage(character, url, item, f"图集第 {i} 张")
        for i, item in enumerate(parser.urls[: opt.max_pending], 1)
    ]


def stage_web(library: StickerLibrary, image: PublicImage) -> Sticker:
    if not library.controls().learning or not allowed(image.origin, "album"):
        raise ValueError("学习已暂停或来源无效")
    data = fetch(image.url, "web", library.opt)
    if image.sha256 and hashlib.sha256(data).hexdigest() != image.sha256:
        raise ValueError("图片内容已变化，停止导入")
    return library.stage(
        data,
        source="web",
        character=image.character,
        tag=image.tag,
        origin=image.origin,
        public_key=image.key,
    )


def direct_attachments(msg: QQIncomingMessage) -> list[dict[str, Any]]:
    """QQ stickers are normally filtered out before vision. Never conflate a quote and upload."""
    items = list(msg.attachments)
    if msg.message_type == 101 and not msg.ref_msg_idx:
        for el in msg.msg_elements:
            atts = el.get("attachments")
            if isinstance(atts, list):
                items += [att for att in atts if isinstance(att, dict)]
    unique: dict[str, dict[str, Any]] = {}
    for att in items:
        if _is_image_attachment(att):
            url = normalize_image_url(str(att.get("url") or ""))
            if url:
                unique[url] = att
    return list(unique.values())


@dataclass(frozen=True)
class Recent:
    room: str
    character: str
    ids: tuple[str, ...]
    sender: str
    url: str
    seen: float
    marked: bool


class AttachmentIndex:
    """Short-lived in-memory references. Never persist an attachment automatically."""

    def __init__(self, opt: StickerConfig) -> None:
        self._recent: OrderedDict[str, Recent] = OrderedDict()
        self.opt = opt

    def expire(self) -> None:
        while self._recent and (
            len(self._recent) > self.opt.max_cache
            or time.monotonic() - next(iter(self._recent.values())).seen
            >= self.opt.reference_seconds
        ):
            self._recent.popitem(last=False)

    def remember(self, msg: QQIncomingMessage, character: str) -> None:
        if (
            msg.simulated
            or msg.channel_type != "group"
            or not msg.group_openid
            or not msg.actor_openid
            or not msg.msg_id
        ):
            return
        self.expire()
        images = direct_attachments(msg)
        if len(images) != 1:
            return
        att = images[0]
        url = normalize_image_url(str(att.get("url") or ""))
        if not allowed(url, "qq"):
            return
        key = scope_key(msg.group_openid + "\0" + msg.msg_id)
        if key not in self._recent:
            self._recent[key] = Recent(
                msg.group_openid,
                character,
                tuple(x for x in (msg.msg_id, msg.msg_idx) if x),
                msg.actor_openid,
                url,
                time.monotonic(),
                att.get("sub_type") in (1, "1"),
            )
            self.expire()

    def marked(self) -> dict[str, Recent]:
        self.expire()
        return {key: ref for key, ref in self._recent.items() if ref.marked}

    def forget(self, room: str, actor: str) -> None:
        for key, attachment in tuple(self._recent.items()):
            if attachment.room == room and attachment.sender == actor:
                self._recent.pop(key)

    def resolve(self, msg: QQIncomingMessage, character: str, *, admin: bool) -> str:
        if msg.simulated or msg.channel_type != "group" or not msg.actor_openid:
            raise ValueError("仅支持真实群聊")
        direct = direct_attachments(msg)
        if msg.ref_msg_idx and not direct:
            self.expire()
            matches = [
                it
                for it in self._recent.values()
                if msg.ref_msg_idx in it.ids
                and it.room == msg.group_openid
                and it.character == character
                and (admin or it.sender == msg.actor_openid)
            ]
            if len(matches) == 1:
                return matches[0].url
            raise ValueError("引用无效、已过期或无权投稿，请直接附一张表情")
        if len(direct) == 1 and not msg.ref_msg_idx:
            return normalize_image_url(str(direct[0].get("url") or ""))
        raise ValueError("请只附一张表情，或准确引用本群的一条单图消息")
