"""Layer 4 generic filler-reply detector (pure deterministic pre-emit check).

Flags two cross-topic failure modes without calling an LLM:
  1. Explicit search-report narration ("我在网上刷到" / "根据搜索" / "搜索结果显示").
  2. Pure empty evasion: contains an evasive formula, yet offers neither a concrete
     named person from retrieved grounding, nor an explicit preference/judgment.

Deliberately conservative: short banter, playful refusals with a specific stance,
and honest uncertainty answers are never flagged.
"""

from __future__ import annotations

import re

from backend.engine.shared.config import GatesConfig

_EXPR_PREFIX_RE = re.compile(r"^\[expr:[a-z_]+\]\s*", re.IGNORECASE)


def detect_filler_reason(
    *,
    body: str,
    gates: GatesConfig,
    min_body_chars: int,
    grounding_names: list[str] | None = None,
) -> str:
    clean = _EXPR_PREFIX_RE.sub("", body or "").strip()
    if len(clean) < min_body_chars:
        return ""
    if gates.filler_tool_narration and re.search(gates.filler_tool_narration, clean):
        return "tool_narration"
    if gates.filler_empty_evade and re.search(gates.filler_empty_evade, clean):
        if gates.filler_stance_marker and re.search(gates.filler_stance_marker, clean):
            return ""
        names = [n for n in (grounding_names or []) if n and len(n.strip()) >= 2]
        if any(n in clean for n in names):
            return ""
        return "empty_evasion"
    return ""
