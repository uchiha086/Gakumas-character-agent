"""Local QQ sticker shelf. Atomic journal, immutable media, no chat text or QQ credentials."""

from __future__ import annotations

import hashlib
import io
import os
import threading
import time
from pathlib import Path
from typing import Literal
from uuid import uuid4

from PIL import Image, ImageOps, ImageSequence
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.adapters.qq_bot.sticker_art import CAPTIONS, CAST, render
from backend.adapters.qq_bot.sticker_policy import EMOJI, scope_key
from backend.engine.shared.sticker_config import StickerConfig, StickerControls

Source = Literal["group", "web", "builtin", "local"]
Action = Literal["approve", "reject", "disable", "enable", "delete", "retag"]


class Sticker(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str = Field(pattern=r"^[a-z0-9-]{3,36}$")
    tag: str
    source: Source
    state: Literal["pending", "approved", "disabled"] = "pending"
    room: str = Field(default="", pattern=r"^([0-9a-f]{24})?$")
    character: str = ""
    digest: str = Field(default="", pattern=r"^([0-9a-f]{64})?$")
    format: Literal["png", "gif"] = "png"
    origin: str = ""
    public_key: str = Field(default="", pattern="^([0-9a-f]{24})?$")
    label: str = ""
    variant: int = -1
    created: int = 0


class _Catalog(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = 1
    items: list[Sticker] = Field(default_factory=list)
    disabled: list[str] = Field(default_factory=list)
    # Generated images have no on-disk media to unlink. Remember removals per shelf.
    removed_builtins: list[str] = Field(default_factory=list)
    overrides: dict[str, bool | float | str] = Field(default_factory=dict)
    dismissed: list[str] = Field(default_factory=list)


def _builtins() -> dict[str, Sticker]:
    result: dict[str, Sticker] = {}
    for tag, captions in CAPTIONS.items():
        for v, caption in enumerate(captions):
            item = Sticker(
                id=f"art-{scope_key(tag)[:6]}-{v}",
                tag=tag,
                source="builtin",
                state="approved",
                variant=v,
                label=f"{CAST[v][1]} · {caption}",
            )
            result[item.id] = item
    return result


_ART = _builtins()


def _write_gif(im: Image.Image, buf: io.BytesIO, opt: StickerConfig) -> None:
    """Rebuild composited frames, preserving timing and transparency but no private metadata."""
    if max(im.size) > opt.max_side:
        raise ValueError("动图尺寸过大")
    size = im.size
    # Charge the whole canvas for each frame, even if a GIF only stores a small delta.
    max_frames = opt.max_pixels // (im.width * im.height)
    loop = im.info.get("loop")
    frames: list[Image.Image] = []
    durations: list[int] = []
    # Walk lazily rather than scanning the entire stream for n_frames before admission.
    for n, frame in enumerate(ImageSequence.Iterator(im), 1):
        if n > max_frames:
            raise ValueError("动图帧数或总像素过多")
        if frame.size != size:
            raise ValueError("动图画布尺寸变化")
        durations.append(frame.info.get("duration", 0))
        rgba = frame.convert("RGBA")
        # Reserve palette index 255 for transparent pixels on every frame.
        indexed = rgba.convert("RGB").quantize(colors=255, dither=Image.Dither.NONE)
        indexed.paste(255, mask=ImageOps.invert(rgba.getchannel("A")))
        indexed.info.clear()
        frames.append(indexed)
    if len(frames) < 2:
        raise ValueError("动图不完整")
    frames[0].save(
        buf,
        "GIF",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=loop,
        disposal=2,
        transparency=255,
        background=255,
        optimize=False,
    )


def normalize(data: bytes, opt: StickerConfig, *, allow_gif: bool = False) -> bytes:
    """Only operator uploads may carry animation. Always discard source metadata."""
    if not data or len(data) > opt.max_bytes:
        raise ValueError("图片为空或过大")
    buf = io.BytesIO()
    try:
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP", "GIF")) as im:
            if im.width * im.height > opt.max_pixels or min(im.size) < 32:
                raise ValueError("图片尺寸不合适")
            if getattr(im, "is_animated", False):
                if not allow_gif or im.format != "GIF" or not data.endswith(b";"):
                    raise ValueError("仅本机上传支持完整 GIF 动图")
                _write_gif(im, buf, opt)
            else:
                oriented = ImageOps.exif_transpose(im)
                if oriented is None:
                    raise ValueError("无法读取图片方向")
                frame = oriented.convert("RGBA")
                frame.thumbnail((opt.max_side, opt.max_side), Image.Resampling.LANCZOS)
                clean = Image.new("RGBA", frame.size)
                clean.paste(frame)
                clean.save(buf, "PNG")
    except (OSError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取图片") from exc
    if buf.tell() > opt.max_bytes:
        raise ValueError("转换后的图片过大")
    return buf.getvalue()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{uuid4().hex}.tmp")
    try:
        with temp.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class StickerLibrary:
    """Single-process store. No network access and no writes at bridge construction."""

    def __init__(self, root: Path, opt: StickerConfig) -> None:
        self.root = root
        self.opt = opt
        self._lock = threading.RLock()
        self._index = root / "catalog.json"
        self._catalog = _Catalog()
        self.problem = False
        try:
            if self._index.exists():
                catalog = _Catalog.model_validate_json(self._index.read_bytes())
                for it in catalog.items:
                    if (
                        it.source == "builtin"
                        or it.id in _ART
                        or not it.digest
                        or (it.format == "gif" and it.source != "local")
                        or (it.source == "group" and not it.room)
                        or not it.character
                        or (it.tag not in EMOJI and it.state != "pending")
                    ):
                        raise ValueError("表情索引损坏")
                StickerControls.model_validate(catalog.overrides)
                self._catalog = catalog
        except (OSError, ValidationError, ValueError):
            self.problem = True

    def _commit(self, catalog: _Catalog) -> None:
        if self.problem:
            raise ValueError("索引异常，已停止收录和发送")
        _atomic_write(self._index, catalog.model_dump_json(indent=2).encode())
        self._catalog = catalog

    def controls(self, base: StickerConfig | None = None) -> StickerControls:
        defaults = (base or self.opt).model_dump(include=set(StickerControls.model_fields))
        with self._lock:
            defaults.update(self._catalog.overrides)
            if self.problem:
                defaults.update(enabled=False, learning=False, reaction_mode="off")
        return StickerControls.model_validate(defaults)

    def configure(self, values: dict[str, object]) -> StickerControls:
        with self._lock:
            merged = {**self._catalog.overrides, **values}
            StickerControls.model_validate(merged)
            self._commit(self._catalog.model_copy(update={"overrides": merged}))
        return self.controls()

    def items(self) -> list[Sticker]:
        with self._lock:
            if self.problem:
                return []
            disabled = set(self._catalog.disabled)
            removed = set(self._catalog.removed_builtins)
            return [
                *reversed(self._catalog.items),
                *(
                    st.model_copy(update={"state": "disabled"}) if st.id in disabled else st
                    for st in _ART.values()
                    if st.id not in removed
                ),
            ]

    def find(self, sid: str) -> Sticker:
        found = next((st for st in self.items() if st.id == sid), None)
        if not found:
            raise ValueError("未找到对应表情")
        return found

    def candidates(self, room: str, character: str, tag: str | None = None) -> list[Sticker]:
        if not room or not character or self.problem:
            return []
        key = scope_key(room)
        return [
            st
            for st in self.items()
            if (tag is None or st.tag == tag)
            and st.state == "approved"
            and (not st.room or st.room == key)
            and (not st.character or st.character == character)
        ]

    def private_candidates(self, character: str, tag: str | None = None) -> list[Sticker]:
        """A private reply cannot borrow submissions from any group."""
        if not character or self.problem:
            return []
        return [
            st
            for st in self.items()
            if st.state == "approved"
            and st.source != "group"
            and not st.room
            and (not st.character or st.character == character)
            and (tag is None or st.tag == tag)
        ]

    def _path(self, item: Sticker) -> Path:
        return self.root / f"{item.id}.{item.format}"

    def image(self, sid: str, *, approved: bool = False) -> bytes:
        with self._lock:
            item = self.find(sid)
            if approved and item.state != "approved":
                raise ValueError("表情未启用")
            if item.source != "builtin":
                path = self._path(item)
                if path.is_symlink() or path.stat().st_size > self.opt.max_bytes:
                    raise ValueError("文件异常")
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != item.digest:
                    raise ValueError("图片已变化，请重新收录")
                return data
        return render(item.tag, item.variant)

    def stage(
        self,
        data: bytes,
        *,
        source: Source,
        character: str,
        tag: str,
        room: str = "",
        origin: str = "",
        public_key: str = "",
    ) -> Sticker:
        if (
            source == "builtin"
            or not character
            or (source == "group" and not room)
            or (tag and tag not in EMOJI)
            or (source == "web" and not origin)
            or (source != "web" and (origin or public_key))
        ):
            raise ValueError("来源、角色、群或标签无效")
        if not self.controls().learning:
            raise ValueError("学习已暂停")
        image = normalize(data, self.opt, allow_gif=source == "local")
        key = scope_key(room)
        digest = hashlib.sha256(image).hexdigest()
        with self._lock:
            if not self.controls().learning:
                raise ValueError("学习已暂停")
            old = self._catalog
            if scope_key(key + character + digest) in old.dismissed:
                raise ValueError("该图片已拒绝")
            scoped = [v for v in old.items if v.room == key and v.character == character]
            for item in scoped:
                if item.digest == digest:
                    return item
            if (
                sum(st.state == "pending" for st in scoped) >= self.opt.max_pending
                or len(old.items) >= self.opt.max_items
            ):
                raise ValueError("表情库或待审队列已满")
            item = Sticker(
                id=uuid4().hex[:12],
                tag=tag,
                source=source,
                room=key,
                character=character,
                origin=origin,
                public_key=public_key,
                digest=digest,
                format="gif" if image.startswith(b"GIF") else "png",
                created=int(time.time()),
            )
            path = self._path(item)
            _atomic_write(path, image)
            try:
                self._commit(old.model_copy(update={"items": [*old.items, item]}))
            except Exception:
                path.unlink(missing_ok=True)
                raise
            return item

    def review(
        self,
        sid: str,
        action: Action,
        *,
        room: str | None = None,
        tag: str = "",
        confirmed: bool = False,
        character: str = "",
    ) -> None:
        """A QQ administrator can only moderate submissions in this room and character."""
        if tag and tag not in EMOJI:
            raise ValueError("请使用列表中的标签")
        with self._lock:
            old = self._catalog
            item = self.find(sid)
            if room is not None and (
                not room
                or item.source != "group"
                or item.room != scope_key(room)
                or (character and item.character != character)
            ):
                raise ValueError("未找到对应表情")
            if item.source == "builtin":
                if action not in {"disable", "enable", "delete"} or tag:
                    raise ValueError("内置表情仅可停用、启用或删除")
                disabled = set(old.disabled)
                removed = old.removed_builtins
                if action == "disable":
                    disabled.add(sid)
                else:
                    disabled.discard(sid)
                    if action == "delete":
                        removed = [*removed, sid]
                self._commit(
                    old.model_copy(
                        update={"disabled": sorted(disabled), "removed_builtins": removed}
                    )
                )
                return
            if action in {"delete", "reject"}:
                if action == "reject" and item.state != "pending":
                    raise ValueError("只能拒绝待审项")
                denied = old.dismissed
                if action == "reject":
                    denied = [*denied, scope_key(item.room + item.character + item.digest)][
                        -self.opt.max_items :
                    ]
                self._commit(
                    old.model_copy(
                        update={
                            "items": [x for x in old.items if x.id != sid],
                            "dismissed": denied,
                        }
                    )
                )
                self._path(item).unlink(missing_ok=True)
                return
            target = item.state
            if action == "approve" and item.state == "pending":
                if item.source == "web" and not confirmed:
                    raise ValueError("请先确认素材来源及使用权限")
                target = "approved"
            elif action == "enable" and item.state == "disabled":
                target = "approved"
            elif action == "disable" and item.state == "approved":
                target = "disabled"
            elif action != "retag" or not tag:
                raise ValueError("不允许的状态转换")
            if not (tag or item.tag):
                raise ValueError("请先指定用途标签")
            if target == "approved":
                self.image(sid)
            new = item.model_copy(update={"state": target, "tag": tag or item.tag})
            self._commit(
                old.model_copy(update={"items": [new if v.id == sid else v for v in old.items]})
            )
