"""Explicit sticker submissions and bot administrator review, separate from LLM commands."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from backend.adapters.qq_bot import sticker_sources
from backend.adapters.qq_bot.session_router import QQIncomingMessage, build_session_id
from backend.adapters.qq_bot.sticker_labeler import guess_label
from backend.adapters.qq_bot.sticker_library import Action, Sticker, StickerLibrary
from backend.adapters.qq_bot.sticker_policy import EMOJI, canonical_tag, scope_key
from backend.adapters.qq_bot.sticker_sources import AttachmentIndex

if TYPE_CHECKING:
    from backend.adapters.qq_bot.bridge import QQBotBridge
    from backend.adapters.qq_bot.group_social import Decision

_ACTIONS: dict[str, Action] = {
    "/通过表情": "approve",
    "/审核表情": "approve",
    "/拒绝表情": "reject",
    "/停用表情": "disable",
    "/禁用表情": "disable",
    "/启用表情": "enable",
    "/删除表情": "delete",
    "/标注表情": "retag",
}
_SUBMIT = {"/投稿表情", "/收藏表情", "/收录表情"}
_COMMANDS = _SUBMIT | set(_ACTIONS) | {"/表情待审", "/待审表情", "/表情列表", "/表情帮助"}
_HELP = (
    "说“发个表情”我会按前文挑一张，也可以点名“来张大笑的表情包”或 /发表情 嫌弃。"
    "附自己的单图发 /投稿表情 标签。管理员可引用本群单图发 /收藏表情 标签，"
    "再用 /表情待审、/通过表情 编号 标签 或 /拒绝表情 编号。"
    "请先确认有权使用，不收真人、截图、隐私和违规内容。可用标签 " + "、".join(EMOJI)
)
_STATES = {"pending": "待审", "approved": "已通过", "disabled": "已停用"}


class StickerIntake:
    def __init__(self, bridge: QQBotBridge) -> None:
        self.bridge = bridge
        self._library: StickerLibrary | None = None
        self._library_lock = threading.Lock()
        self._index: AttachmentIndex | None = None
        self.last_submit: OrderedDict[str, float] = OrderedDict()
        self.fetch_slots = asyncio.Semaphore(2)

    @property
    def library(self) -> StickerLibrary:
        # FastAPI picture/review workers and the QQ event loop share one catalog.
        with self._library_lock:
            if self._library is None:
                self._library = StickerLibrary(
                    Path(self.bridge.config.sticker_dir),
                    self.bridge.assets.get_config().pipeline.stickers,
                )
            return self._library

    @property
    def index(self) -> AttachmentIndex:
        if self._index is None:
            self._index = AttachmentIndex(self.library.opt)
        return self._index

    def human(self, msg: QQIncomingMessage) -> bool:
        return bool(
            not msg.simulated
            and not msg.author_is_bot
            and msg.channel_type == "group"
            and msg.group_openid
            and msg.actor_openid
            and msg.msg_id
            and msg.actor_openid != self.bridge._self_bot_id
            and msg.actor_openid not in self.bridge._known_bot_openids
        )

    async def intake(self, msg: QQIncomingMessage, text: str, audit: Decision | None = None) -> bool:
        """Intercept moderation before group history, vision, slash dispatch and generation."""
        parts = text.strip().split() if text.lstrip().startswith("/") else []
        command = parts[0] if parts else ""
        if command not in _COMMANDS:
            if (
                self.human(msg)
                and self.bridge.config.reply_enabled
                and (msg.attachments or msg.msg_elements)
                and self.library.controls().learning
                and not self.bridge._is_expired(msg)
            ):
                sid = build_session_id(msg, self.bridge.config.group_session_scope)
                self.index.remember(msg, self.bridge.resolve_character_id(sid))
            return False
        if (
            not self.human(msg)
            or not msg.mentioned
            or not self.bridge.config.reply_enabled
            or self.bridge._is_expired(msg)
        ):
            return True
        sid = build_session_id(msg, self.bridge.config.group_session_scope)
        generation = self.bridge.session_generation(sid)
        version = self.bridge.auth_version(msg.actor_openid)

        def valid() -> bool:
            return self.bridge.sessions.valid(sid, msg.actor_openid, generation, version)

        async with self.bridge.sessions.work(sid):
            if not valid() or self.bridge._is_expired(msg):
                return True
            try:
                response = await self._command(
                    msg, self.bridge.resolve_character_id(sid), command, parts[1:], valid
                )
            except ValueError as exc:
                # User-facing errors are local messages only, never arbitrary response bodies.
                response = str(exc) if type(exc) is ValueError else "表情内容无效"
            except Exception:
                response = "表情处理失败，请检查本地表情库"
            if valid() and not self.bridge._is_expired(msg) and self.bridge.config.reply_enabled:
                sent = await self.bridge.sessions.notice(msg, response, 1, "workshop", audit)
                if audit:
                    audit.mark("sent" if sent else "unknown", "sticker_intake", "command")
                    audit.segments = int(sent)
        return True

    async def stage_group(
        self, room: str, char: str, url: str, tag: str, valid: Callable[[], bool] | None = None,
    ) -> Sticker:
        if not self.library.controls().learning:
            raise ValueError("表情学习已暂停")
        if tag and tag not in EMOJI:
            raise ValueError("请使用以下标签 " + "、".join(EMOJI))
        if self.fetch_slots.locked():
            raise ValueError("正在收图，请稍后再试")
        async with self.fetch_slots:
            data = await asyncio.to_thread(sticker_sources.fetch, url, "qq", self.library.opt)
            if not self.library.controls().learning or (valid and not valid()):
                raise ValueError("本次收图已失效")
            root_path = getattr(self.bridge.assets, "root", None)
            vis_cfg = self.bridge.assets.get_config().pipeline.visual_match

            def _stage_group() -> Sticker:
                lbl = guess_label(root_path, vis_cfg, data, animated=data.startswith(b"GIF"))
                return self.library.stage(
                    data, room=room, character=char, source="group", tag=tag, label=lbl
                )

            return await asyncio.to_thread(_stage_group)

    async def _command(
        self,
        msg: QQIncomingMessage,
        char: str,
        command: str,
        args: list[str],
        valid: Callable[[], bool] | None = None,
    ) -> str:
        if command == "/表情帮助":
            return _HELP
        actor, room = msg.actor_openid, msg.group_openid
        admin = (
            self.bridge.is_owner_openid(actor) or actor in self.bridge.config.sticker_admin_openids
        )
        if not admin and command != "/投稿表情":
            return "仅机器人管理员可操作。可附自己的图片发 /投稿表情 标签。"
        if args and (command in _SUBMIT or (command in _ACTIONS and len(args) == 2)):
            args[-1] = canonical_tag(args[-1]) or args[-1]
        if command in _SUBMIT:
            if len(args) > 1:
                return _HELP
            url = self.index.resolve(msg, char, admin=admin)
            key = scope_key(room + "\0" + actor)
            now = time.monotonic()
            if now - self.last_submit.get(key, float("-inf")) < self.library.opt.command_cooldown:
                return "提交太快，请稍后再试"
            self.last_submit[key] = now
            self.last_submit.move_to_end(key)
            while len(self.last_submit) > self.library.opt.max_cache:
                self.last_submit.popitem(last=False)
            new = await self.stage_group(room, char, url, args[0] if args else "", valid)
            return f"{_STATES[new.state]} · {new.id} · {new.tag or '需标注'}。管理员请先核对原图和使用权限。"
        if command in _ACTIONS:
            if not 1 <= len(args) <= 2:
                return _HELP
            await asyncio.to_thread(
                self.library.review,
                args[0],
                _ACTIONS[command],
                room=room,
                character=char,
                tag=args[1] if len(args) > 1 else "",
            )
            return f"已处理表情 {args[0]}。"
        entries = [
            f"{st.id} {_STATES[st.state]} {st.tag or '需标注'}"
            for st in self.library.items()
            if st.source == "group"
            and st.room == scope_key(room)
            and st.character == char
            and (st.state == "pending" or command == "/表情列表")
        ]
        return "\n".join(entries[:8]) if entries else "本群当前没有匹配的表情。"
