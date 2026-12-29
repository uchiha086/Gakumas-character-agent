"""Canon-calibrated opener control (pure helper extracted from orchestrator)."""

from __future__ import annotations

import re
from typing import Any

from backend.engine.shared.models import GroupMessageItem

_EXPR_PREFIX_RE = re.compile(r"^\[expr:([a-z_]+)\]\s*")
_INTERJECTION_LEADS = frozenset("嗯诶哦啊唉呜呃哼唔")
_OPENER_STRIP_PUNCT = " \t\r\n，。、…—～「」『』（）()~!！?？:：·-"


def _split_expr_and_body(line: str, default_expr: str = "neutral") -> tuple[str, str]:
    m = _EXPR_PREFIX_RE.match(line.strip())
    if m:
        return m.group(1), line.strip()[m.end() :]
    return default_expr, line.strip()


def _normalize_opener_key(body: str) -> str:
    s = body.lstrip(_OPENER_STRIP_PUNCT)
    if not s:
        return ""
    if s[0] in _INTERJECTION_LEADS:
        return s[0]
    chars = [ch for ch in s if ch.isalnum()][:2]
    return "".join(chars) if chars else s[:1]


def select_opener_cues(
    history: list[Any],
    *,
    canon_lines: list[str],
    catchphrases: list[str],
    room: list[GroupMessageItem] | None = None,
    window: int = 12,
    min_count: int = 2,
    excess_factor: float = 2.5,
    excess_margin: float = 0.12,
) -> tuple[list[str], str]:
    """Canon-calibrated opener control.

    Returns (hard_avoid, streak_word):
    - hard_avoid: openers occurring >= min_count AND over-represented vs canon baseline,
      never including character catchphrases.
    - streak_word: last assistant turn's opener (private chat only).
    - Public replies use the room's recent delivered text and require a consecutive repeat.
    """
    counts: dict[str, int] = {}
    recency: dict[str, int] = {}
    last_key = ""
    scanned = 0
    bodies = (
        (row.content for row in reversed(room)
         if row.is_self and row.source == "delivered" and not row.content.startswith("[表情包"))
        if room is not None else
        (m.content for m in reversed(history) if m.role == "assistant" and not getattr(m, "aborted", False))
    )
    consecutive = 0
    for idx, content in enumerate(bodies):
        scanned += 1
        if scanned > window:
            break
        _, body = _split_expr_and_body(content)
        key = _normalize_opener_key(body)
        if not key:
            continue
        if not last_key:
            last_key = key
        if key == last_key and consecutive == idx:
            consecutive += 1
        counts[key] = counts.get(key, 0) + 1
        if key not in recency:
            recency[key] = idx
    total = sum(counts.values())
    canon_counts: dict[str, int] = {}
    canon_total = 0
    for line in canon_lines:
        ck = _normalize_opener_key(line)
        if ck:
            canon_counts[ck] = canon_counts.get(ck, 0) + 1
            canon_total += 1
    protected = {_normalize_opener_key(p) for p in catchphrases if _normalize_opener_key(p)}

    hard: list[str] = []
    if total > 0:
        ranked: list[tuple[float, str]] = []
        for k, c in counts.items():
            if c < min_count or k in protected:
                continue
            s_share = c / total
            canon_share = (canon_counts.get(k, 0) / canon_total) if canon_total else 0.0
            threshold = max(canon_share * excess_factor, canon_share + excess_margin)
            if s_share >= threshold:
                ranked.append((s_share - canon_share, k))
        ranked.sort(key=lambda item: (-item[0], recency.get(item[1], 0)))
        hard = [k for _, k in ranked[:3]]

    if room is not None:
        return ([last_key] if consecutive >= min_count and last_key in hard else []), ""
    streak = last_key if (last_key and last_key not in hard) else ""
    return hard, streak
