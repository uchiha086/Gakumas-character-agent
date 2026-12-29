"""Build and configuration identifiers for turn diagnostics."""
from __future__ import annotations

import hashlib
import os
from importlib import metadata as importlib_metadata
from typing import Any


def resolve_build_id() -> str:
    for key in ("APP_BUILD_ID", "QQ_BUILD_ID", "GIT_COMMIT_SHA"):
        value = os.environ.get(key, "").strip()
        if value:
            return value[:64]
    try:
        return importlib_metadata.version("anime-character-agent-workspace")[:64]
    except Exception:
        return "3.0.0"


def config_hash(cfg: Any) -> str:
    try:
        payload = cfg.model_dump_json()
    except Exception:
        payload = repr(cfg)
    return hashlib.sha256(payload.encode("utf-8", errors="ignore")).hexdigest()[:12]
