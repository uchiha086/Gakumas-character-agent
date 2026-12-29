"""Session ID mapping, character binding store, and slash command parsing for QQ Bot."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr

from backend.adapters.qq_bot.config import GroupSessionScope
from backend.engine.shared.errors import SessionNotFoundError
from backend.engine.shared.protocols import SessionStoreProtocol


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Replace grants/bindings atomically. Never truncate a live permission file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
        temp = Path(fp.name)
    try:
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class QQMention(BaseModel):
    openid: str = ""
    name: str = ""
    is_bot: bool = False
    is_you: bool | None = None

    def matches_self(self, bot_id: str, *bot_names: str) -> bool:
        """Prefer the per-event QQ self flag over fallible display names."""
        if self.is_you is not None:
            return self.is_you and self.is_bot and bool(self.openid)
        return bool((bot_id and self.openid == bot_id) or (self.name and self.name in bot_names))


class QQIncomingMessage(BaseModel):
    channel_type: Literal["c2c", "group"]
    msg_id: str
    content: str
    user_openid: str = ""
    group_openid: str = ""
    member_openid: str = ""
    received_at: datetime = Field(default_factory=_utc_now)
    simulated: bool = False
    author_is_bot: bool = False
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
    _reply_mention: str = PrivateAttr(default="")
    _suppress_group_mention: bool = PrivateAttr(default=False)

    @property
    def actor_openid(self) -> str:
        return self.user_openid if self.channel_type == "c2c" else self.member_openid

    def room_bot_id(self, login_id: str) -> str:
        """A bot's QQ member ID can differ from its WebSocket login ID."""
        ids = [m.openid for m in self.mentions if m.is_you and m.is_bot and m.openid]
        return ids[0] if len(ids) == 1 else login_id

    def mentioned_peers(self, login_id: str) -> tuple[str, ...]:
        """Only structured, non-self mentions are evidence for later cross-speaker turns."""
        room_self = self.room_bot_id(login_id)
        return tuple(dict.fromkeys(
            m.openid for m in self.mentions if m.openid and not m.matches_self(room_self)
        ))

    @property
    def reply_mention_openid(self) -> str:
        return self._reply_mention or self.member_openid

    @property
    def group_reply_mention(self) -> bool:
        return not self._suppress_group_mention

    def for_group_reply(self, target_openid: str) -> QQIncomingMessage:
        """Bind a verified notification to this send only, preserving the original actor."""
        outgoing = self.model_copy()
        outgoing._reply_mention = target_openid
        outgoing._suppress_group_mention = False
        return outgoing

    def without_group_mention(self) -> QQIncomingMessage:
        """Send this group reply as plain text without @-mentioning the speaker."""
        outgoing = self.model_copy()
        outgoing._suppress_group_mention = True
        return outgoing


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
        self._auth_versions: dict[str, int] = {}
        self._load()

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._auth_versions = {k: int(v) for k, v in raw.get("auth_versions", {}).items()}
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
            else:
                raise ValueError("Expected an object")
        except Exception as exc:
            raise ValueError("QQ 权限文件无效，请恢复本地备份后重启。") from exc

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
            "auth_versions": self._auth_versions,
        }
        _write_json(self._path, payload)

    def auth_version(self, actor_openid: str) -> int:
        return self._auth_versions.get(actor_openid.strip(), 0)

    def actor_sessions(self, actor_openid: str) -> set[str]:
        # Never infer a group/member pair by splitting on underscores.
        return {f"qq_c2c_{actor_openid}"} | {
            sid for sid, meta in self._session_meta.items()
            if meta.get("actor_openid") == actor_openid and confirmed_member_route(sid, meta)
        }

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
        previous = self._owner_openids.copy(), self._revoked_env_owners.copy(), self._auth_versions.copy()
        if is_owner:
            self._owner_openids.add(aid)
            self._revoked_env_owners.discard(aid)
        else:
            self._owner_openids.discard(aid)
            if env_owners and aid in env_owners:
                self._revoked_env_owners.add(aid)
        self._auth_versions[aid] = self.auth_version(aid) + 1
        try:
            self._save()
        except BaseException:
            self._owner_openids, self._revoked_env_owners, self._auth_versions = previous
            raise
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
        if channel_type == "group":
            # Older versions recorded raw events before detecting route collisions.
            # Never upgrade that metadata merely by displaying a name in the console.
            meta["route_source"] = "checked_group_event_v1"
        if self._session_meta.get(session_id) != meta:
            self._session_meta[session_id] = meta
            self._save()

    def get_session_meta(self, session_id: str) -> dict[str, str] | None:
        return self._session_meta.get(session_id)

    def dump_aliases(self) -> dict[str, dict[str, str]]:
        return {"groups": dict(self._groups), "members": dict(self._members)}


def confirmed_member_route(session_id: str, meta: dict[str, str] | None) -> bool:
    """Underscores occur in both identifiers. Parsing a legacy key cannot prove a member route."""
    if not meta or meta.get("channel_type") != "group" or meta.get("route_source") != "checked_group_event_v1":
        return False
    group, actor = meta.get("group_openid"), meta.get("actor_openid")
    return bool(group and actor and session_id == f"qq_grp_{group}_{actor}")


async def compatible_group_route(
    store: SessionStoreProtocol, aliases: QQAliasStore, session_id: str, msg: QQIncomingMessage,
) -> bool:
    """Do not let an event overwrite another room's metadata when the legacy IDs collide."""
    group, actor = msg.group_openid, msg.actor_openid
    if not group.strip() or not actor.strip():
        return False
    shared = session_id == f"qq_grp_{group}"

    def matches(meta: dict[str, str]) -> bool:
        return (meta.get("channel_type") == "group" and meta.get("group_openid") == group
                and (shared or meta.get("actor_openid") == actor))

    known = aliases.get_session_meta(session_id)
    if known and known.get("route_source") == "checked_group_event_v1":
        return matches(known)
    # A cold store can lack the aliases file. A saved trace can recover its binding,
    # whereas an unverified legacy actor must not acquire the old room via /reset.
    try:
        state = await store.get_state(session_id)
    except SessionNotFoundError:
        pass
    else:
        trace = await store.get_trace_by_turn(session_id, state.turn_count)
        ctx = trace.group_context if trace else None
        if (not trace or trace.session_id != session_id or trace.group_scope != group
                or not ctx or ctx.group_scope != group or ctx.mode != "group"
                or (not shared and ctx.speaker_id != actor)):
            return False
    # The first event for this route may have completed while SQLite was being read.
    current = aliases.get_session_meta(session_id)
    return not current or current.get("route_source") != "checked_group_event_v1" or matches(current)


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
        self._generations: dict[str, int] = {}
        self._pending: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("Expected an object")
            self._generations = {k: int(v) for k, v in raw.pop("$generations", {}).items()}
            self._pending = {k: str(v) for k, v in raw.pop("$pending", {}).items()}
            self._bindings = {str(k): str(v) for k, v in raw.items()}
        except Exception as exc:
            raise ValueError("QQ 角色绑定文件无效，请恢复本地备份后重启。") from exc

    def _save(self) -> None:
        if self._path is None:
            return
        _write_json(self._path, {
            **self._bindings, "$generations": self._generations, "$pending": self._pending,
        })

    def generation(self, session_id: str) -> int:
        return self._generations.get(session_id, 0)

    def pending(self, session_id: str) -> str:
        return self._pending.get(session_id, "")

    def pending_sessions(self) -> tuple[str, ...]:
        return tuple(self._pending)

    def advance(self, session_id: str, target: str = "") -> None:
        """Fence old tasks before DB mutation. Failed mutations never reuse an epoch."""
        if session_id in self._pending:
            raise RuntimeError("会话角色绑定仍在对账。")
        old = self.generation(session_id)
        self._generations[session_id] = old + 1
        if target:
            self._pending[session_id] = target
        try:
            self._save()
        except BaseException:
            self._generations[session_id] = old
            self._pending.pop(session_id, None)
            raise

    def reconcile(self, session_id: str, stored: str) -> None:
        """An interrupted switch uses the SQLite transaction's committed character."""
        previous = self._bindings.copy(), self._pending.copy()
        if stored:
            self._bindings[session_id] = stored
        self._pending.pop(session_id, None)
        try:
            self._save()
        except BaseException:
            self._bindings, self._pending = previous
            raise

    def get_character_id(self, session_id: str, available_ids: list[str]) -> str:
        bound = self._bindings.get(session_id)
        if bound and bound in available_ids:
            return bound
        if self.default_character_id in available_ids:
            return self.default_character_id
        return available_ids[0] if available_ids else self.default_character_id

    def set_character_id(self, session_id: str, character_id: str) -> None:
        self.reconcile(session_id, character_id)

    def list_bindings(self) -> dict[str, str]:
        return dict(self._bindings)


@dataclass(frozen=True)
class ParsedCommand:
    name: Literal["help", "characters", "switch", "reset", "forget", "status"]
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
    if cmd == "/forget":
        return ParsedCommand("forget")
    if cmd in {"/status", "/state"}:
        return ParsedCommand("status")
    return None
