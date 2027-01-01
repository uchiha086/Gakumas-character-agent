"""Contract test keeping frontend TurnTrace TypeScript interface synced with backend model."""

from __future__ import annotations

import re
from pathlib import Path

from backend.engine.shared.models import TurnTrace

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _extract_interface_body(ts_source: str, name: str) -> str:
    match = re.search(rf"export interface {re.escape(name)}\s*\{{", ts_source)
    assert match is not None, f"{name} interface not found in frontend/src/types.ts"
    depth = 1
    idx = match.end()
    while idx < len(ts_source) and depth > 0:
        ch = ts_source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        idx += 1
    assert depth == 0, f"Unclosed interface {name} in frontend/src/types.ts"
    return ts_source[match.end() : idx - 1]


def test_frontend_turn_trace_covers_all_backend_fields() -> None:
    ts_source = (_REPO_ROOT / "frontend" / "src" / "types.ts").read_text(encoding="utf-8")
    body = _extract_interface_body(ts_source, "TurnTrace")
    # Remove nested object literals like `{ intent?: ... }` before extracting top-level keys.
    top_level = body
    while True:
        reduced = re.sub(r"\{[^{}]*\}", "{}", top_level)
        if reduced == top_level:
            break
        top_level = reduced
    ts_fields = set(re.findall(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\??\s*:", top_level, flags=re.M))
    backend_fields = set(TurnTrace.model_fields)
    missing = sorted(backend_fields - ts_fields)
    assert not missing, f"frontend/src/types.ts TurnTrace missing fields: {missing}"
