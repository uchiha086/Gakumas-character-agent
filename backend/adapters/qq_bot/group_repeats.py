"""One draw per human group chain. Live echoes never grant library access."""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from backend.adapters.qq_bot import social_entry, sticker_sources
from backend.adapters.qq_bot.bridge_delivery import guard_reply
from backend.adapters.qq_bot.formatter import sanitize_for_qq
from backend.adapters.qq_bot.group_social import is_group_stop
from backend.adapters.qq_bot.message_content import ParsedQQMessage, normalize_image_url
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.qq_bot.sticker_labeler import guess_label
from backend.adapters.qq_bot.sticker_library import normalize
from backend.engine.shared.sticker_config import StickerConfig

if TYPE_CHECKING:
    from backend.adapters.qq_bot.bridge import QQBotBridge, _QueuedMessage


@dataclass
class _Run:
    key: str
    actor: str
    message: str
    at: float
    claimed: bool = False


@dataclass
class _Room:
    character: str
    sequence: int = 0
    processed: int = 0
    run: _Run | None = None
    images: dict[int, asyncio.Event] = field(default_factory=dict)
    seen: OrderedDict[str, _Run] = field(default_factory=OrderedDict)


@dataclass
class RepeatCheck:
    room: _Room
    sequence: int
    url: str = field(default="", repr=False)
    message_id: str = field(default="", repr=False)
    image: bytes = field(default=b"", repr=False)
    learning_epoch: int | None = None
    run: _Run | None = None
    trigger: bool = False

    def enqueue(self) -> None:
        if self.url:
            self.room.images[self.sequence] = asyncio.Event()

    async def wait_turn(self) -> None:
        # Per-member workers may reach a later image first. Wait before taking
        # any session or room lock so the preceding worker can always proceed.
        while self.url and self.room.images:
            first = next(iter(self.room.images))
            if first == self.sequence:
                return
            await self.room.images[first].wait()

    def finish(self) -> None:
        self.image = b""
        ready = self.room.images.pop(self.sequence, None)
        if ready:
            ready.set()


def _sticker_url(msg: QQIncomingMessage) -> str:
    """Only one actual, current QQ sticker. Size or a filename is not evidence."""
    if msg.content.strip() not in {"", "[表情]", "[动画表情]", "[表情包]"} or msg.message_type == 103:
        return ""
    if len(msg.attachments) > 1:
        return ""
    if msg.msg_elements:
        if msg.message_type != 101 or len(msg.msg_elements) != 1:
            return ""
        el = msg.msg_elements[0]
        if (el.get("content") or el.get("text") or el.get("ark") or el.get("msg_elements")
                or not isinstance(el.get("attachments"), list) or len(el["attachments"]) != 1):
            return ""
    images = sticker_sources.direct_attachments(msg)
    if len(images) != 1:
        return ""
    image = images[0]
    flag = image.get("sub_type")
    if type(flag) not in (int, str) or flag not in (1, "1"):
        return ""
    url = normalize_image_url(str(image.get("url") or ""))
    if not sticker_sources.allowed(url, "qq"):
        return ""
    return url


def _download(url: str, opt: StickerConfig) -> tuple[bytes, bytes, str]:
    raw = sticker_sources.fetch(url, "qq", opt)
    clean = normalize(raw, opt, allow_gif=True)
    return raw, clean, hashlib.sha256(clean).hexdigest()


class GroupRepeats:
    def __init__(self, bridge: QQBotBridge) -> None:
        self.bridge = bridge
        self.rooms: OrderedDict[str, _Room] = OrderedDict()
        self.learning_epoch = 0

    def invalidate(self, room: str) -> None:
        self.rooms.pop(room, None)

    def reset_learning(self) -> None:
        self.learning_epoch += 1
        for room in self.rooms.values():
            room.seen.clear()

    def settings_changed(self, changed: set[str]) -> None:
        if "reply_enabled" in changed:
            self.rooms.clear()
        if "collect_repeated_stickers" in changed:
            self.reset_learning()
        if changed & {"group_repeat_enabled", "random_reply_enabled"}:
            for room in self.rooms.values():
                room.run = None
                room.processed = room.sequence

    def _enabled(self) -> bool:
        b = self.bridge
        return (b.config.group_repeat_enabled and b.config.reply_enabled and b.config.random_reply_enabled
                and b.assets.get_config().pipeline.group_chat.mode != "quiet")

    def _safe_text(self, text: str) -> bool:
        b = self.bridge
        cfg = b.assets.get_config()
        gates = cfg.gates
        if not text or len(text) > min(cfg.pipeline.understanding.group_repeat_max_chars, b.config.max_segment_chars):
            return False
        clean = unicodedata.normalize("NFKC", text)
        if not clean.isprintable() or sanitize_for_qq(text) != text or is_group_stop(clean, cfg):
            return False
        if any(re.search(pattern, clean) for pattern in (
            gates.group_motive_exclude, gates.web_search_sensitive, gates.v6_sensitive,
            gates.sticker_exclude, gates.sticker_distress, gates.group_repeat_unsafe,
            *gates.pre_gate.prompt_injection_patterns,
        )):
            return False
        return not (b.safety_filter.check(text)[0] or b.safety_filter.check(clean)[0]
                    or guard_reply(cfg, text, [], user_text=text)[2])

    def observe(self, msg: QQIncomingMessage, parsed: ParsedQQMessage, char: str) -> RepeatCheck | None:
        """Assign adjacency before asynchronous work, even for messages we won't echo."""
        b = self.bridge
        if msg.channel_type != "group" or msg.simulated or not msg.group_openid:
            return None
        gid = msg.group_openid
        echo = self._enabled()
        collect = b.config.collect_repeated_stickers
        if not b.config.reply_enabled or not (echo or collect):
            self.invalidate(gid)
            return None
        cfg = b.assets.get_config().pipeline
        room = self.rooms.get(gid)
        if room is None or room.character != char:
            room = self.rooms[gid] = _Room(char)
        self.rooms.move_to_end(gid)
        while len(self.rooms) > cfg.understanding.social_audit_size:
            self.rooms.popitem(last=False)
        room.sequence += 1
        check = RepeatCheck(room, room.sequence)
        if (b.stickers.human(msg) and not social_entry.is_self_bot_author(b, msg)
                and not (msg.mentioned or msg.mentions or msg.raw_mentions or msg.ref_msg_idx
                         or msg.ark_data or parsed.quote_lines or parsed.quote_excerpt or msg.message_type == 103)):
            if msg.attachments or msg.msg_elements:
                check.url = _sticker_url(msg)
                if check.url:
                    check.message_id = msg.msg_id
                    controls = b.stickers.controls
                    if collect and controls.learning:
                        check.learning_epoch = self.learning_epoch
                    if check.learning_epoch is not None or (echo and controls.enabled and b.repeat_probability):
                        return check
            elif (echo and msg.content.strip() == parsed.text and not parsed.extra_notes
                  and self._safe_text(parsed.text)):
                self._match(check, msg, "text:" + hashlib.sha256(parsed.text.encode()).hexdigest())
                return check if check.run and check.run.claimed else None
        room.run = None
        room.processed = room.sequence
        return None

    def _match(self, check: RepeatCheck, msg: QQIncomingMessage, key: str) -> None:
        room, stamp = check.room, msg.received_at.timestamp()
        if check.sequence <= room.processed:
            return
        prev = room.run
        seconds = self.bridge.assets.get_config().pipeline.understanding.social_window_seconds
        if (prev is None or prev.key != key or check.sequence != room.processed + 1
                or not 0 <= stamp - prev.at <= seconds):
            room.run = _Run(key, msg.actor_openid, msg.msg_id, stamp)
        else:
            if not prev.claimed and prev.actor != msg.actor_openid and prev.message != msg.msg_id:
                # Claim even on a miss, cancellation or failed send. No reroll for a third speaker.
                prev.claimed = check.trigger = True
            prev.at = stamp
        room.processed = check.sequence
        check.run = room.run

    def _current(self, check: RepeatCheck, item: _QueuedMessage) -> bool:
        msg, b = item.msg, self.bridge
        return (not b._closing and b.config.reply_enabled and b.ticket_current(item)
                and self.rooms.get(msg.group_openid) is check.room
                and b.resolve_character_id(item.session_id) == check.room.character
                and b.stickers.human(msg) and not b._is_expired(msg)
                and b.social.current(item.audit, item.session_id, msg.group_openid, check.room.character))

    async def _image(self, check: RepeatCheck, item: _QueuedMessage) -> None:
        b, msg, room = self.bridge, item.msg, check.room
        shelf = b.stickers
        opt = b.assets.get_config().pipeline.stickers
        learn = check.learning_epoch == self.learning_epoch and b.config.collect_repeated_stickers and shelf.controls.learning
        if not self._current(check, item) or not (learn or (self._enabled() and shelf.controls.enabled)):
            return
        if shelf.fetch_slots.locked():
            item.audit.skip("repeat_capacity")
            return
        async with shelf.fetch_slots:
            try:
                raw, clean, fingerprint = await asyncio.to_thread(_download, check.url, opt)
            except (ValueError, OSError):
                item.audit.skip("repeat_unreadable")
                return
            if not self._current(check, item):
                return
            if self._enabled() and shelf.controls.enabled:
                self._match(check, msg, fingerprint)
                if check.trigger:
                    # Keep only the triggering message's sanitized bytes, never a room-wide image.
                    check.image = clean
            if not (learn and check.learning_epoch == self.learning_epoch
                    and b.config.collect_repeated_stickers and shelf.controls.learning):
                return
            stamp = msg.received_at.timestamp()
            seen = room.seen
            first = seen.get(fingerprint)
            if (not first or not 0 <= stamp - first.at <= opt.reference_seconds
                    or first.actor in b._known_bot_openids):
                seen[fingerprint] = _Run(fingerprint, msg.actor_openid, msg.msg_id, stamp)
                seen.move_to_end(fingerprint)
                while len(seen) > opt.max_cache:
                    seen.popitem(last=False)
            elif first.actor == msg.actor_openid:
                first.at = stamp
            elif not first.claimed and first.message != msg.msg_id:
                try:
                    root_path = getattr(b.assets, "root", None)
                    vis_cfg = b.assets.get_config().pipeline.visual_match

                    def _stage_repeated() -> None:
                        lbl = guess_label(
                            root_path, vis_cfg, clean, animated=clean.startswith(b"GIF")
                        )
                        shelf.library.stage(
                            raw, source="repeated", character=room.character,
                            room=msg.group_openid, tag="", label=lbl,
                            valid=lambda: (check.learning_epoch == self.learning_epoch
                                           and b.config.collect_repeated_stickers
                                           and self.rooms.get(msg.group_openid) is room
                                           and not b._closing and b.config.reply_enabled),
                        )

                    await asyncio.to_thread(_stage_repeated)
                except (ValueError, OSError):
                    b._participation.stats["repeat_stage_skipped"] += 1
                else:
                    first.claimed = True

    def current(self, check: RepeatCheck, item: _QueuedMessage) -> bool:
        run = check.run
        b = self.bridge
        window = b.assets.get_config().pipeline.understanding.social_window_seconds
        if check.url and (not check.image or check.message_id != item.msg.msg_id):
            return False
        return bool(check.trigger and run and check.room.run is run and self._enabled() and b.repeat_probability
                    and run.actor not in b._known_bot_openids and self._current(check, item)
                    and time.time() - item.msg.received_at.timestamp() <= window
                    and (check.url or self._safe_text(item.clean_text))
                    and social_entry.social_current(b, item, check.room.character))

    async def prepare(self, check: RepeatCheck, item: _QueuedMessage) -> bool:
        if check.url:
            await self._image(check, item)
        if not self.current(check, item):
            if item.audit.status != "skipped":
                item.audit.skip("repeat_observed")
            return False
        b = self.bridge
        if b._rng() >= b.repeat_probability:
            item.audit.skip("repeat_sampled_out")
            return False
        item.audit.mark("selected", "repeat", "repeat")
        return True

    async def deliver(self, check: RepeatCheck, item: _QueuedMessage, abort: asyncio.Event) -> None:
        b, msg, audit = self.bridge, item.msg, item.audit
        char = check.room.character

        def valid() -> bool:
            return not abort.is_set() and self.current(check, item)

        if not check.run or not valid():
            audit.skip("stale")
            return
        if check.url:
            ok = await b.stickers.repeat(item, char, check.run.key, abort, valid)
        else:
            receipts: list[str] = []
            ok = await b.sessions.notice(
                msg.without_group_mention(), item.clean_text, 1, "repeat", audit, receipts=receipts
            )
            audit.mark("sent" if ok else "unknown", "repeat", "repeat")
            audit.segments = int(ok)
            if ok and valid():
                b._observe_group(
                    msg, item.clean_text, is_bot=True, speaker_name=b.assets.get_character_card(char).name,
                    speaker_id=f"bot:{char}", event_key=audit.key + ".repeat", receipt=receipts[-1],
                )
        if ok:
            b._participation.delivered(msg.group_openid)
            b._participation.stats["repeat_sent"] += 1
