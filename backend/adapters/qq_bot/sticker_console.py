"""Local operator endpoints for sticker review, public discovery and runtime controls."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.console_page import UI_HEADERS, console_page
from backend.adapters.qq_bot.sticker_labeler import auto_label_library, guess_label
from backend.adapters.qq_bot.sticker_library import Action
from backend.adapters.qq_bot.sticker_policy import EMOJI, scope_key
from backend.adapters.qq_bot.sticker_sources import (
    PublicImage,
    allowed,
    curated,
    discover,
    stage_web,
)
from backend.adapters.qq_bot.sticker_transport import sticker_format

_LOCAL = {"localhost", "127.0.0.1", "::1"}
_BASE = "/api/qq/stickers"


def _operator(request: Request) -> None:
    # Both the peer and the host must be loopback. The custom write header prevents
    # an unrelated web page from using a local administrator's browser as a deputy.
    if not request.client or request.client.host not in _LOCAL:
        raise HTTPException(403, "仅允许本机管理")
    host = request.headers.get("host", "").lower()
    local_hosts = {"localhost", "127.0.0.1", "[::1]"}
    port = request.scope.get("server", ("", None))[1]
    if port:
        local_hosts |= {f"{name}:{port}" for name in local_hosts}
    if host not in local_hosts or request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "请从本机控制台访问")
    origin = request.headers.get("origin")
    if origin and origin != f"{request.url.scheme}://{host}":
        raise HTTPException(403, "禁止跨站请求")
    if request.method != "GET" and request.headers.get("x-qq-console") != "stickers":
        raise HTTPException(403, "请在本机控制台操作")


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Review(_Body):
    id: str = Field(max_length=40)
    action: Action
    tag: str = Field(default="", max_length=12)
    label: str | None = Field(default=None, max_length=48)
    confirmed: bool = False


class _Search(_Body):
    url: str = Field(max_length=180)
    character: str = Field(max_length=100)


class _Import(_Body):
    key: str = Field(max_length=32)


def register_sticker_routes(app: FastAPI, bridge: QQBotBridge, *, mode_label: str = "mock") -> None:
    router = APIRouter(dependencies=[Depends(_operator)])
    extra: dict[str, PublicImage] = {}

    def sources() -> dict[str, PublicImage]:
        try:
            return {**extra, **{img.key: img for img in curated()}}
        except (OSError, ValueError, TypeError, KeyError):
            return extra.copy()

    def verify_character(char: str) -> None:
        if not char or char not in bridge._available_char_ids():
            raise HTTPException(400, "角色不存在")

    @router.get("/stickers", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return console_page(mode_label)

    @router.get(_BASE + "/workshop", response_class=HTMLResponse)
    def workshop() -> HTMLResponse:
        return HTMLResponse(
            Path(__file__).with_name("sticker_workshop.html").read_text(encoding="utf-8"),
            headers=UI_HEADERS,
        )

    @router.get(_BASE + "/workshop.js", response_class=Response)
    def workshop_script() -> Response:
        return Response(
            Path(__file__).with_name("sticker_ui.js").read_bytes(),
            media_type="text/javascript",
            headers=UI_HEADERS,
        )

    @router.get(_BASE + "/count")
    def pending_count(response: Response) -> dict[str, int]:
        response.headers.update(UI_HEADERS)
        library = bridge.stickers.library
        if library.problem:
            raise HTTPException(503, "表情索引暂不可用")
        return {"pending": sum(it.state == "pending" for it in library.items())}

    @router.get(_BASE)
    async def snapshot(response: Response) -> dict[str, Any]:
        response.headers.update(UI_HEADERS)
        diagnostics = await bridge.stickers.diagnostics.snapshot()
        library = bridge.stickers.library
        known = sources()
        authors = {s.origin: s.author.split(" · ")[0] for s in known.values() if s.author}
        items = []
        for item in library.items():
            row = item.model_dump(
                include={"id", "tag", "state", "source", "label", "character", "created", "format"}
            )
            row["room"] = item.room[:8]
            row["origin"] = item.origin if allowed(item.origin, "album") else ""
            entry = known.get(item.public_key)
            row["author"] = entry.author if entry else authors.get(item.origin, "")
            if entry and not row["label"]:
                row["label"] = entry.label
            items.append(row)
        cfg = bridge.assets.get_config().pipeline.stickers
        return {
            "items": items,
            "tags": list(EMOJI),
            "controls": bridge.stickers.controls.model_dump(),
            "native": bool(
                bridge.stickers.transport and bridge.stickers.transport.native_available
            ),
            "reply": bridge.config.reply_enabled,
            "random": bridge.config.random_reply_enabled,
            "problem": library.problem,
            "characters": [{"id": c.id, "name": c.name} for c in bridge.assets.list_characters()],
            "events": list(bridge.stickers.events),
            "stats": dict(bridge.stickers.stats),
            "diagnostics": diagnostics,
            "group_expression_enabled": cfg.group_expression_enabled,
            "limits": cfg.model_dump(
                include={
                    "group_cooldown",
                    "speaker_cooldown",
                    "reaction_hourly",
                    "sticker_hourly",
                    "repeat_seconds",
                    "max_bytes",
                    "reference_seconds",
                }
            ),
            "recent": [
                {"key": key, "room": scope_key(ref.room)[:8], "character": ref.character}
                for key, ref in bridge.stickers.index.marked().items()
            ]
            if bridge.stickers.controls.learning
            else [],
            "web": [
                {k: v for k, v in asdict(img).items() if k not in {"url", "sha256"}} | {"key": key}
                for key, img in known.items()
            ],
        }

    @router.get(_BASE + "/image/{sid}")
    def image(sid: str) -> Response:
        try:
            data = bridge.stickers.library.image(sid)
            media_type = f"image/{sticker_format(data)}"
        except (OSError, ValueError):
            raise HTTPException(404, "表情不存在或内容已变化") from None
        return Response(data, media_type=media_type, headers=UI_HEADERS)

    @router.post(_BASE + "/review")
    def review(body: _Review) -> dict[str, bool]:
        try:
            bridge.stickers.library.review(
                body.id, body.action, tag=body.tag, label=body.label, confirmed=body.confirmed
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except OSError:
            raise HTTPException(409, "本地文件读写失败") from None
        return {"ok": True}

    @router.post(_BASE + "/controls")
    async def controls(values: dict[str, Any]) -> dict[str, bool]:
        try:
            updated = await asyncio.to_thread(bridge.stickers.library.configure, values)
        except (ValueError, OSError):
            raise HTTPException(400, "无法保存，请核对开关和概率范围") from None
        if not updated.learning:
            bridge.stickers._index = None
            bridge.repeats.reset_learning()
            extra.clear()
        return {"ok": True}

    @router.post(_BASE + "/search")
    async def search(body: _Search) -> dict[str, int]:
        verify_character(body.character)
        if not bridge.stickers.controls.learning or not allowed(body.url, "album"):
            raise HTTPException(400, "请开启学习并提供公开的哔哩哔哩图集链接")
        try:
            found = await asyncio.to_thread(
                discover, body.url, body.character, bridge.stickers.library.opt
            )
        except ValueError:
            raise HTTPException(
                400, "该页面无法公开读取，可选现有来源或上传已获许可的本地图片"
            ) from None
        extra.clear()
        extra.update({img.key: img for img in found})
        return {"count": len(found)}

    @router.post(_BASE + "/import")
    async def queue(body: _Import) -> dict[str, str]:
        if not bridge.stickers.controls.learning:
            raise HTTPException(400, "学习已暂停")
        source = sources().get(body.key)
        lead = bridge.stickers.index.marked().get(body.key)
        try:
            if source:
                verify_character(source.character)
                if bridge.stickers.fetch_slots.locked():
                    raise HTTPException(409, "请稍后再试")
                async with bridge.stickers.fetch_slots:
                    staged = await asyncio.to_thread(stage_web, bridge.stickers.library, source)
            elif lead:
                verify_character(lead.character)
                staged = await bridge.stickers.stage_group(
                    lead.room, lead.character, lead.url, "",
                    lambda: bridge.stickers.index.marked().get(body.key) is lead,
                )
            else:
                raise HTTPException(404, "来源无效或已过期")
        except (ValueError, OSError):
            raise HTTPException(400, "获取失败，可能已过期、内容变化、被拒绝或超出容量") from None
        return {"id": staged.id, "state": staged.state}

    @router.post(_BASE + "/auto-label")
    async def auto_label() -> dict[str, Any]:
        root_path = getattr(bridge.assets, "root", None)
        vis_cfg = bridge.assets.get_config().pipeline.visual_match
        curated_labels = {k: v.label for k, v in sources().items() if v.label}
        result = await asyncio.to_thread(
            auto_label_library, bridge.stickers.library, root_path, vis_cfg, curated_labels
        )
        return {"ok": True, **result}

    @router.post(_BASE + "/upload")
    async def upload(
        request: Request, character: str, tag: str = "", label: str = ""
    ) -> dict[str, str]:
        verify_character(character)
        if not bridge.stickers.controls.learning:
            raise HTTPException(400, "学习已暂停")
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > bridge.stickers.library.opt.max_bytes:
                raise HTTPException(413, "文件过大")
            data.extend(chunk)
        raw = bytes(data)
        try:
            root_path = getattr(bridge.assets, "root", None)
            vis_cfg = bridge.assets.get_config().pipeline.visual_match

            def _stage_upload() -> Any:
                lbl = label.strip() or guess_label(
                    root_path, vis_cfg, raw, animated=raw.startswith(b"GIF")
                )
                return bridge.stickers.library.stage(
                    raw, source="local", character=character, tag=tag, label=lbl
                )

            staged = await asyncio.to_thread(_stage_upload)
        except (ValueError, OSError):
            raise HTTPException(400, "请检查图片格式、文件大小及待审队列容量") from None
        return {"id": staged.id, "state": staged.state}

    app.include_router(router)
