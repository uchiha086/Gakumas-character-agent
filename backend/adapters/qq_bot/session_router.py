"""Session ID mapping, character binding store, and slash command parsing for QQ Bot."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.adapters.qq_bot.config import GroupSessionScope


def _utc_now() -> datetime:
    return datetime.now(UTC)


class QQMention(BaseModel):
    openid: str = ""
    name: str = ""
    is_bot: bool = False


class QQIncomingMessage(BaseModel):
    channel_type: Literal["c2c", "group"]
    msg_id: str
    content: str
    user_openid: str = ""
    group_openid: str = ""
    member_openid: str = ""
    received_at: datetime = Field(default_factory=_utc_now)
    simulated: bool = False
    mentioned: bool = True
    mentions: list[QQMention] = Field(default_factory=list)
    raw_mentions: list[dict[str, Any]] = Field(default_factory=list)
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    msg_elements: list[dict[str, Any]] = Field(default_factory=list)
    message_type: int = 0
    ark_data: dict[str, Any] = Field(default_factory=dict)
    msg_idx: str = ""
    ref_msg_idx: str = ""
    sender_name: str = ""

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


def parse_session_id(
    session_id: str, group_scope: GroupSessionScope
) -> tuple[Literal["c2c", "group"], str, str]:
    """Best-effort reverse parse of (channel_type, group_openid, actor_openid) from session_id."""
    if session_id.startswith("qq_c2c_"):
        return "c2c", "", session_id[len("qq_c2c_") :]
    if session_id.startswith("qq_grp_"):
        rest = session_id[len("qq_grp_") :]
        if group_scope == "shared_group":
            return "group", rest, ""
        # Fallback split when exact metadata is absent (handles single-token or last underscore)
        if "_" in rest:
            gid, mid = rest.rsplit("_", 1)
            return "group", gid, mid
        return "group", rest, ""
    return "c2c", "", session_id


class QQAliasStore:
    """Stores readable local aliases, exact session routing metadata, and owner OpenIDs."""

    def __init__(self, aliases_file: str | Path | None = None) -> None:
        self._path = Path(aliases_file) if aliases_file else None
        self._groups: dict[str, str] = {}
        self._members: dict[str, str] = {}
        self._member_names: dict[str, str] = {}
        self._session_meta: dict[str, dict[str, str]] = {}
        self._owner_openids: set[str] = set()
        self._revoked_env_owners: set[str] = set()
        self._load()

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if isinstance(raw.get("groups"), dict):
                    self._groups = {str(k): str(v) for k, v in raw["groups"].items()}
                if isinstance(raw.get("members"), dict):
                    self._members = {str(k): str(v) for k, v in raw["members"].items()}
                if isinstance(raw.get("member_names"), dict):
                    self._member_names = {
                        str(k): str(v).strip()
                        for k, v in raw["member_names"].items()
                        if str(v).strip()
                    }
                if isinstance(raw.get("session_meta"), dict):
                    self._session_meta = {
                        str(k): {str(sk): str(sv) for sk, sv in v.items()}
                        for k, v in raw["session_meta"].items()
                        if isinstance(v, dict)
                    }
                if isinstance(raw.get("owner_openids"), list):
                    self._owner_openids = {
                        str(x).strip() for x in raw["owner_openids"] if str(x).strip()
                    }
                if isinstance(raw.get("revoked_env_owners"), list):
                    self._revoked_env_owners = {
                        str(x).strip() for x in raw["revoked_env_owners"] if str(x).strip()
                    }
        except Exception:
            pass

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "groups": self._groups,
            "members": self._members,
            "member_names": self._member_names,
            "session_meta": self._session_meta,
            "owner_openids": sorted(self._owner_openids),
            "revoked_env_owners": sorted(self._revoked_env_owners),
        }
        self._path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_owner_openids(self) -> list[str]:
        return sorted(self._owner_openids)

    def get_revoked_env_owners(self) -> list[str]:
        return sorted(self._revoked_env_owners)

    def is_owner(self, actor_openid: str, env_owners: set[str] | None = None) -> bool:
        aid = actor_openid.strip()
        if not aid:
            return False
        if aid in self._owner_openids:
            return True
        return bool(env_owners and aid in env_owners and aid not in self._revoked_env_owners)

    def set_owner(
        self, actor_openid: str, is_owner: bool, *, env_owners: set[str] | None = None
    ) -> list[str]:
        aid = actor_openid.strip()
        if not aid:
            return self.get_owner_openids()
        if is_owner:
            self._owner_openids.add(aid)
            self._revoked_env_owners.discard(aid)
        else:
            self._owner_openids.discard(aid)
            if env_owners and aid in env_owners:
                self._revoked_env_owners.add(aid)
        self._save()
        return self.get_owner_openids()

    def set_alias(self, kind: Literal["group", "member"], openid: str, alias: str) -> None:
        clean = alias.strip()
        target = self._groups if kind == "group" else self._members
        if clean:
            target[openid] = clean
        else:
            target.pop(openid, None)
        self._save()

    def get_group_alias(self, group_openid: str) -> str:
        return self._groups.get(group_openid, "")

    def get_member_alias(self, actor_openid: str) -> str:
        return self._members.get(actor_openid, "")

    def record_member_name(self, actor_openid: str, name: str) -> None:
        """Remember the latest non-empty platform nickname for an actor.

        Manual member aliases stay separate and always win at display time.
        """
        aid = (actor_openid or "").strip()
        clean = (name or "").strip()
        if not aid or not clean or self._member_names.get(aid) == clean:
            return
        self._member_names[aid] = clean
        self._save()

    def get_member_name(self, actor_openid: str) -> str:
        return self._members.get(actor_openid, "") or self._member_names.get(actor_openid, "")

    def find_member_openids_by_name(self, name: str) -> list[str]:
        """Resolve a display name to member openids using manual aliases, nicknames, and session meta."""
        wanted = (name or "").strip()
        if not wanted:
            return []
        found: set[str] = set()
        for openid, alias in self._members.items():
            if alias.strip() == wanted:
                found.add(openid)
        for openid, nickname in self._member_names.items():
            if nickname.strip() == wanted:
                found.add(openid)
        for meta in self._session_meta.values():
            actor = str(meta.get("actor_openid") or "").strip()
            if actor and str(meta.get("sender_name") or "").strip() == wanted:
                found.add(actor)
        return sorted(found)

    def record_session_meta(
        self,
        session_id: str,
        *,
        channel_type: Literal["c2c", "group"],
        group_openid: str,
        actor_openid: str,
        sender_name: str = "",
    ) -> None:
        prev = self._session_meta.get(session_id, {})
        clean_name = sender_name.strip() or str(prev.get("sender_name") or "").strip()
        meta = {
            "channel_type": channel_type,
            "group_openid": group_openid,
            "actor_openid": actor_openid,
            "sender_name": clean_name,
        }
        if self._session_meta.get(session_id) != meta:
            self._session_meta[session_id] = meta
            self._save()

    def get_session_meta(self, session_id: str) -> dict[str, str] | None:
        return self._session_meta.get(session_id)

    def dump_aliases(self) -> dict[str, dict[str, str]]:
        return {"groups": dict(self._groups), "members": dict(self._members)}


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
