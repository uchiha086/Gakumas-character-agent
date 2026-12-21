"""Session ID mapping, character binding store, and slash command parsing for QQ Bot."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from backend.adapters.qq_bot.config import GroupSessionScope


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class QQIncomingMessage(BaseModel):
    channel_type: Literal["c2c", "group"]
    msg_id: str
    content: str
    user_openid: str = ""
    group_openid: str = ""
    member_openid: str = ""
    received_at: datetime = Field(default_factory=_utc_now)

    @property
    def actor_openid(self) -> str:
        return self.user_openid if self.channel_type == "c2c" else self.member_openid


def build_session_id(msg: QQIncomingMessage, group_scope: GroupSessionScope) -> str:
    if msg.channel_type == "c2c":
        uid = msg.user_openid or "anonymous"
        return f"qq_c2c_{uid}"
    gid = msg.group_openid or "unknown_grp"
    if group_scope == "shared_group":
        return f"qq_grp_{gid}"
    mid = msg.member_openid or msg.user_openid or "anonymous"
    return f"qq_grp_{gid}_{mid}"


class QQBindingStore:
    """Persists session_id -> character_id bindings with safe JSON file storage."""

    def __init__(
        self,
        *,
        default_character_id: str,
        bindings_file: str | Path | None = None,
    ) -> None:
        self.default_character_id = default_character_id
        self._path = Path(bindings_file) if bindings_file else None
        self._bindings: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._bindings = {str(k): str(v) for k, v in raw.items()}
        except Exception:
            self._bindings = {}

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps(self._bindings, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get_character_id(self, session_id: str, available_ids: list[str]) -> str:
        bound = self._bindings.get(session_id)
        if bound and bound in available_ids:
            return bound
        if self.default_character_id in available_ids:
            return self.default_character_id
        return available_ids[0] if available_ids else self.default_character_id

    def set_character_id(self, session_id: str, character_id: str) -> None:
        self._bindings[session_id] = character_id
        self._save()

    def list_bindings(self) -> dict[str, str]:
        return dict(self._bindings)


@dataclass(frozen=True)
class ParsedCommand:
    name: Literal["help", "characters", "switch", "reset", "status"]
    arg: str = ""


def parse_slash_command(clean_text: str) -> ParsedCommand | None:
    text = clean_text.strip()
    if not text.startswith("/"):
        return None
    parts = text.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    if cmd in {"/help", "/h"}:
        return ParsedCommand("help")
    if cmd in {"/characters", "/chars", "/list"}:
        return ParsedCommand("characters")
    if cmd == "/switch":
        return ParsedCommand("switch", arg)
    if cmd == "/reset":
        return ParsedCommand("reset")
    if cmd in {"/status", "/state"}:
        return ParsedCommand("status")
    return None
