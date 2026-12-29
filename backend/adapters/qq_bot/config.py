"""Environment-driven configuration for the QQ Bot channel adapter."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

GroupSessionScope = Literal["per_user", "shared_group"]
RUNTIME_SETTING_KEYS: tuple[str, ...] = (
    "send_bubbles_separately",
    "reply_enabled",
    "random_reply_enabled",
    "random_reply_probability",
    "group_repeat_enabled",
    "group_repeat_probability",
    "collect_repeated_stickers",
    "avoid_group_at_reply",
)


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


def _clamp_prob(raw: Any, default: float = 0.1) -> float:
    if raw is None or str(raw).strip() == "":
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, val))


def load_runtime_settings_file(path: str | Path) -> dict[str, Any]:
    """Load persisted runtime console settings if the file exists and is valid."""
    target = Path(path) if path else None
    if target is None or not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key in (
        "send_bubbles_separately",
        "reply_enabled",
        "random_reply_enabled",
        "group_repeat_enabled",
        "collect_repeated_stickers",
        "avoid_group_at_reply",
    ):
        if key in raw and isinstance(raw[key], bool):
            out[key] = raw[key]
    if "random_reply_probability" in raw and isinstance(
        raw["random_reply_probability"], (int, float)
    ) and not isinstance(raw["random_reply_probability"], bool):
        out["random_reply_probability"] = max(0.0, min(1.0, float(raw["random_reply_probability"])))
    rate = raw.get("group_repeat_probability")
    if isinstance(rate, (int, float)) and not isinstance(rate, bool) and 0 <= rate <= 1:
        out["group_repeat_probability"] = float(rate)
    return out


def save_runtime_settings_file(path: str | Path, settings: dict[str, Any]) -> None:
    """Atomically persist runtime console settings to JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    filtered = {k: settings[k] for k in RUNTIME_SETTING_KEYS if settings.get(k) is not None}
    tmp = target.with_suffix(f"{target.suffix}.tmp")
    tmp.write_text(json.dumps(filtered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)


class QQBotConfig(BaseModel):
    appid: str = ""
    secret: str = ""
    sandbox: bool = False
    default_character_id: str = "fujita_kotone"
    group_session_scope: GroupSessionScope = "per_user"
    group_rhythm_enabled: bool = False
    group_rhythm_canary_groups: list[str] = Field(default_factory=list)
    group_observation_window_seconds: float = Field(default=2.5, ge=0.0, le=8.0)
    group_in_flight_max_age_seconds: float = Field(default=4.0, ge=0.5, le=30.0)
    recent_image_index_enabled: bool = True
    recent_image_ttl_seconds: float = Field(default=1800.0, ge=30.0, le=7200.0)
    recent_image_max_per_group: int = Field(default=8, ge=1, le=30)
    max_queue_depth: int = Field(default=2, ge=1, le=20)
    diagnostic_body_hours: float = Field(default=0.0, ge=0, le=24)
    passive_reply_ttl_seconds: float = Field(default=270.0, gt=0.0)
    max_segment_chars: int = Field(default=300, ge=40, le=1800)
    send_bubbles_separately: bool = True
    reply_enabled: bool = True
    random_reply_enabled: bool = False
    random_reply_probability: float = Field(default=0.1, ge=0.0, le=1.0)
    group_repeat_enabled: bool = False
    # A missing runtime override follows the current pipeline configuration.
    group_repeat_probability: float | None = Field(default=None, strict=True, ge=0.0, le=1.0)
    collect_repeated_stickers: bool = False
    avoid_group_at_reply: bool = True
    runtime_settings_file: str = "./data/qq_runtime_settings.json"
    safety_words_file: str = ""
    bindings_file: str = "./data/qq_bindings.json"
    aliases_file: str = "./data/qq_aliases.json"
    console_host: str = "127.0.0.1"
    console_port: int = Field(default=8088, ge=1, le=65535)
    sticker_admin_openids: list[str] = Field(default_factory=list)
    sticker_dir: str = "./data/qq_stickers"
    owner_openids: list[str] = Field(default_factory=list)
    owner_lock_enabled: bool = True
    owner_role_title: str = "制作人"
    non_owner_allow_long_term_memory: bool = True
    busy_reply_text: str = "等一下嘛，上一句我还在组织语言呢，马上回你~"
    queue_full_reply_text: str = "前面几条我还没看完，这条和接着连发的消息可能接不到。等我回完，把漏掉的合成一条再发吧。"
    vision_enabled: bool = True
    vision_model: str = "deepseek-flash"
    vision_max_images_per_turn: int = Field(default=3, ge=1, le=6)
    vision_timeout_seconds: float = Field(default=15.0, gt=2, le=60)
    vision_web_research_enabled: bool = True
    vision_total_timeout_seconds: float = Field(default=40.0, gt=5, le=120)
    vision_web_research_timeout_seconds: float = Field(default=14.0, gt=2, le=60)

    def runtime_settings(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in RUNTIME_SETTING_KEYS}

    def apply_runtime_settings(self, updates: dict[str, Any]) -> set[str]:
        """Validate and persist first. Keep inherited rates unset across unrelated edits."""
        if not updates:
            raise ValueError("settings 更新不能为空")
        unknown = set(updates) - set(RUNTIME_SETTING_KEYS)
        if unknown:
            raise ValueError(f"未知的设置项: {', '.join(sorted(unknown))}")
        validated: dict[str, Any] = {}
        for key, value in updates.items():
            if key in ("random_reply_probability", "group_repeat_probability"):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"{key} 必须是 0~1 之间的数值")
                if not 0 <= value <= 1:
                    raise ValueError(f"{key} 必须在 0.0~1.0 之间")
                validated[key] = float(value)
            elif isinstance(value, bool):
                validated[key] = value
            else:
                raise ValueError(f"{key} 必须是布尔值")
        if self.runtime_settings_file:
            save_runtime_settings_file(self.runtime_settings_file, {**self.runtime_settings(), **validated})
        changed = {key for key, value in validated.items() if getattr(self, key) != value}
        for key in changed:
            setattr(self, key, validated[key])
        return changed


def load_qq_bot_config() -> QQBotConfig:
    scope_raw = os.environ.get("QQ_GROUP_SESSION_SCOPE", "per_user").strip().lower()
    group_scope: GroupSessionScope = (
        "shared_group" if scope_raw == "shared_group" else "per_user"
    )
    runtime_settings_file = (
        os.environ.get("QQ_RUNTIME_SETTINGS_FILE", "./data/qq_runtime_settings.json").strip()
        or "./data/qq_runtime_settings.json"
    )
    # QQ, HTTP and CLI must load the same saved provider and billing policy from any working directory.
    runtime_settings_file = str(Path(__file__).resolve().parents[3] / runtime_settings_file)
    persisted = load_runtime_settings_file(runtime_settings_file)
    return QQBotConfig(
        appid=os.environ.get("QQ_BOT_APPID", "").strip(),
        secret=os.environ.get("QQ_BOT_SECRET", "").strip(),
        sandbox=_parse_bool(os.environ.get("QQ_BOT_SANDBOX"), default=False),
        default_character_id=os.environ.get("QQ_BOT_DEFAULT_CHARACTER", "fujita_kotone").strip()
        or "fujita_kotone",
        group_session_scope=group_scope,
        group_rhythm_enabled=_parse_bool(
            os.environ.get("QQ_GROUP_RHYTHM_ENABLED"), default=False
        ),
        group_rhythm_canary_groups=_parse_csv(
            os.environ.get("QQ_GROUP_RHYTHM_CANARY_GROUPS")
        ),
        group_observation_window_seconds=max(
            0.0,
            min(
                8.0,
                float(os.environ.get("QQ_GROUP_OBSERVATION_WINDOW_SECONDS", "2.5") or 2.5),
            ),
        ),
        group_in_flight_max_age_seconds=max(
            0.5,
            min(
                30.0,
                float(os.environ.get("QQ_GROUP_IN_FLIGHT_MAX_AGE_SECONDS", "4") or 4),
            ),
        ),
        recent_image_index_enabled=_parse_bool(
            os.environ.get("QQ_RECENT_IMAGE_INDEX_ENABLED"), default=True
        ),
        recent_image_ttl_seconds=max(
            30.0,
            min(
                7200.0,
                float(os.environ.get("QQ_RECENT_IMAGE_TTL_SECONDS", "1800") or 1800),
            ),
        ),
        recent_image_max_per_group=max(
            1, min(30, int(os.environ.get("QQ_RECENT_IMAGE_MAX_PER_GROUP", "8") or 8))
        ),
        max_queue_depth=max(1, int(os.environ.get("QQ_SESSION_MAX_QUEUE_DEPTH", "2") or 2)),
        diagnostic_body_hours=float(os.environ.get("QQ_DIAGNOSTIC_BODY_HOURS", "0") or 0),
        passive_reply_ttl_seconds=float(
            os.environ.get("QQ_PASSIVE_REPLY_TTL_SECONDS", "270") or 270
        ),
        max_segment_chars=max(40, int(os.environ.get("QQ_MAX_SEGMENT_CHARS", "300") or 300)),
        send_bubbles_separately=bool(
            persisted.get(
                "send_bubbles_separately",
                _parse_bool(os.environ.get("QQ_SEND_BUBBLES_SEPARATELY"), default=True),
            )
        ),
        reply_enabled=bool(
            persisted.get(
                "reply_enabled",
                _parse_bool(os.environ.get("QQ_REPLY_ENABLED"), default=True),
            )
        ),
        random_reply_enabled=bool(
            persisted.get(
                "random_reply_enabled",
                _parse_bool(os.environ.get("QQ_RANDOM_REPLY_ENABLED"), default=False),
            )
        ),
        random_reply_probability=float(
            persisted.get(
                "random_reply_probability",
                _clamp_prob(os.environ.get("QQ_RANDOM_REPLY_PROBABILITY"), default=0.1),
            )
        ),
        group_repeat_enabled=persisted.get("group_repeat_enabled", False),
        group_repeat_probability=persisted.get("group_repeat_probability"),
        collect_repeated_stickers=persisted.get("collect_repeated_stickers", False),
        avoid_group_at_reply=bool(
            persisted.get(
                "avoid_group_at_reply",
                _parse_bool(os.environ.get("QQ_AVOID_GROUP_AT_REPLY"), default=True),
            )
        ),
        runtime_settings_file=runtime_settings_file,
        safety_words_file=os.environ.get("QQ_SAFETY_WORDS_FILE", "").strip(),
        bindings_file=os.environ.get("QQ_BINDINGS_FILE", "./data/qq_bindings.json").strip()
        or "./data/qq_bindings.json",
        aliases_file=os.environ.get("QQ_ALIASES_FILE", "./data/qq_aliases.json").strip()
        or "./data/qq_aliases.json",
        console_host=os.environ.get("QQ_CONSOLE_HOST", "127.0.0.1").strip() or "127.0.0.1",
        console_port=int(os.environ.get("QQ_CONSOLE_PORT", "8088") or 8088),
        sticker_admin_openids=_parse_csv(os.environ.get("QQ_STICKER_ADMIN_OPENIDS")),
        owner_openids=_parse_csv(os.environ.get("QQ_OWNER_OPENIDS")),
        owner_lock_enabled=_parse_bool(os.environ.get("QQ_OWNER_LOCK_ENABLED"), default=True),
        owner_role_title=os.environ.get("QQ_OWNER_ROLE_TITLE", "制作人").strip() or "制作人",
        non_owner_allow_long_term_memory=_parse_bool(
            os.environ.get("QQ_NON_OWNER_LONG_TERM_MEMORY"), default=True
        ),
        vision_enabled=_parse_bool(os.environ.get("QQ_VISION_ENABLED"), default=True),
        vision_model=os.environ.get("QQ_VISION_MODEL", "deepseek-flash").strip() or "deepseek-flash",
        vision_max_images_per_turn=max(
            1, min(6, int(os.environ.get("QQ_VISION_MAX_IMAGES", "3") or 3))
        ),
        vision_timeout_seconds=float(
            os.environ.get("QQ_VISION_TIMEOUT_SECONDS", "15") or 15
        ),
        vision_web_research_enabled=_parse_bool(
            os.environ.get("QQ_VISION_WEB_RESEARCH"), default=True
        ),
        vision_total_timeout_seconds=float(
            os.environ.get("QQ_VISION_TOTAL_TIMEOUT", "40") or 40
        ),
        vision_web_research_timeout_seconds=float(
            os.environ.get("QQ_VISION_WEB_RESEARCH_TIMEOUT", "14") or 14
        ),
    )
