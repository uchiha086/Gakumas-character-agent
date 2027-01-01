"""Shared dataclasses and sender protocols for QQBotBridge."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Protocol

from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.formatter import group_reply_text
from backend.adapters.qq_bot.group_repeats import RepeatCheck
from backend.adapters.qq_bot.group_social import Decision
from backend.adapters.qq_bot.message_content import ParsedQQMessage
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.engine.shared.models import (
    GroupImageItem,
    GroupMessageItem,
    ImageEvidence,
)


class ReplySenderProtocol(Protocol):
    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> str | None: ...


@dataclass
class _QueuedMessage:
    msg: QQIncomingMessage
    session_id: str
    clean_text: str
    enqueued_at: float
    audit: Decision = field(default_factory=Decision)
    group_recent: list[GroupMessageItem] = field(default_factory=list)
    random_trigger: bool = False
    reaction_only: bool = False
    solo_only: bool = False
    sticker_decided: bool = False
    prepend_attempted: bool = False
    repeat: RepeatCheck | None = None
    request_tag: str = ""
    quote_author_id: str = ""
    reply_to_speaker_fallback: str = ""
    reply_to_excerpt: str = ""
    interaction_target: str = ""
    interaction_target_openid: str = ""
    original_text: str = ""
    pending_image: ParsedQQMessage | None = None
    attachments: list[ImageEvidence] = field(default_factory=list)
    recent_images: list[GroupImageItem] = field(default_factory=list)
    image_reference_missing: bool = False
    playful_mode: bool = False
    fact_check_mode: bool = False

    @property
    def generation(self) -> int:
        return self.audit.generation

    @property
    def auth_version(self) -> int:
        return self.audit.auth_version


@dataclass
class _PendingGroupTurn:
    item: _QueuedMessage
    timer: asyncio.Task[None] | None = None


class NoopReplySender:
    """Used in --mock / console simulation mode to capture outbound replies."""

    def __init__(self, config: QQBotConfig | None = None) -> None:
        self.config = config
        self.sent: list[tuple[str, int, str]] = []

    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> str:
        if msg.channel_type == "group":
            text = group_reply_text(
                text, msg.reply_mention_openid, self.config, mention=msg.group_reply_mention
            )
        self.sent.append((msg.msg_id, msg_seq, text))
        return f"sim-{msg.msg_id}-{msg_seq}"
