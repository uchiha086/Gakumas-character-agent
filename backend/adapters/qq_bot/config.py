"""Environment-driven configuration for the QQ Bot channel adapter."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field

GroupSessionScope = Literal["per_user", "shared_group"]


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    seen: set[str] = set()
    items: list[str] = []
    for part in raw.split(","):
        clean = part.strip()
        if clean and clean not in seen:
            seen.add(clean)
            items.append(clean)
    return items


class QQBotConfig(BaseModel):
    appid: str = ""
    secret: str = ""
    sandbox: bool = False
    default_character_id: str = "fujita_kotone"
    group_session_scope: GroupSessionScope = "per_user"
    max_queue_depth: int = Field(default=2, ge=1, le=20)
    passive_reply_ttl_seconds: float = Field(default=270.0, gt=0.0)
    max_segment_chars: int = Field(default=300, ge=40, le=1800)
    send_bubbles_separately: bool = True
    safety_words_file: str = ""
    bindings_file: str = "./data/qq_bindings.json"
    aliases_file: str = "./data/qq_aliases.json"
    console_host: str = "127.0.0.1"
    console_port: int = Field(default=8088, ge=1, le=65535)
    owner_openids: list[str] = Field(default_factory=list)
    owner_lock_enabled: bool = True
    owner_role_title: str = "制作人"
    non_owner_allow_long_term_memory: bool = True
    busy_reply_text: str = "等一下嘛，上一句我还在组织语言呢，马上回你~"
    queue_full_reply_text: str = "慢点发啦，我这边还在同时想前面好几句呢，稍等几秒再来~"


def load_qq_bot_config() -> QQBotConfig:
    scope_raw = os.environ.get("QQ_GROUP_SESSION_SCOPE", "per_user").strip().lower()
    group_scope: GroupSessionScope = (
        "shared_group" if scope_raw == "shared_group" else "per_user"
    )
    return QQBotConfig(
        appid=os.environ.get("QQ_BOT_APPID", "").strip(),
        secret=os.environ.get("QQ_BOT_SECRET", "").strip(),
        sandbox=_parse_bool(os.environ.get("QQ_BOT_SANDBOX"), default=False),
        default_character_id=os.environ.get("QQ_BOT_DEFAULT_CHARACTER", "fujita_kotone").strip()
        or "fujita_kotone",
        group_session_scope=group_scope,
        max_queue_depth=max(1, int(os.environ.get("QQ_SESSION_MAX_QUEUE_DEPTH", "2") or 2)),
        passive_reply_ttl_seconds=float(
            os.environ.get("QQ_PASSIVE_REPLY_TTL_SECONDS", "270") or 270
        ),
        max_segment_chars=max(40, int(os.environ.get("QQ_MAX_SEGMENT_CHARS", "300") or 300)),
        send_bubbles_separately=_parse_bool(
            os.environ.get("QQ_SEND_BUBBLES_SEPARATELY"), default=True
        ),
        safety_words_file=os.environ.get("QQ_SAFETY_WORDS_FILE", "").strip(),
        bindings_file=os.environ.get("QQ_BINDINGS_FILE", "./data/qq_bindings.json").strip()
        or "./data/qq_bindings.json",
        aliases_file=os.environ.get("QQ_ALIASES_FILE", "./data/qq_aliases.json").strip()
        or "./data/qq_aliases.json",
        console_host=os.environ.get("QQ_CONSOLE_HOST", "127.0.0.1").strip() or "127.0.0.1",
        console_port=int(os.environ.get("QQ_CONSOLE_PORT", "8088") or 8088),
        owner_openids=_parse_csv(os.environ.get("QQ_OWNER_OPENIDS")),
        owner_lock_enabled=_parse_bool(os.environ.get("QQ_OWNER_LOCK_ENABLED"), default=True),
        owner_role_title=os.environ.get("QQ_OWNER_ROLE_TITLE", "制作人").strip() or "制作人",
        non_owner_allow_long_term_memory=_parse_bool(
            os.environ.get("QQ_NON_OWNER_LONG_TERM_MEMORY"), default=True
        ),
    )
