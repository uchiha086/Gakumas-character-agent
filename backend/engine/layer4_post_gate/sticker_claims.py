"""Group text cannot serve as a receipt for an image delivery."""

from __future__ import annotations

import re

from backend.engine.shared.config import GatesConfig

_TEXT_ONLY = "这条只回文字，没附图哦。"
_PUNCTUATION = "，,。！？!?；;…—~～♪♡"


def _compact(part: str) -> str:
    return "".join(part.split()).strip(_PUNCTUATION)


def screen_sticker_claims(
    gates: GatesConfig, text: str, user_text: str, quote: str = ""
) -> tuple[str, bool]:
    cleaned, markers = re.subn(gates.sticker_claim_placeholder, "", text)
    contextual = bool(markers) or any(
        re.search(gates.sticker_claim_context, t.strip()) for t in (user_text, quote)
    )

    def claims(part: str) -> bool:
        value = _compact(part)
        if contextual and re.fullmatch(gates.sticker_claim_implied, value):
            return True
        matched = re.fullmatch(gates.sticker_claim_send, value)
        if not matched or not (contextual or re.search(gates.sticker_claim_media, value)):
            return False
        # Bare verb-object steps (e.g. rule lists) carry no actor/tense/recipient/tone cue.
        cues = matched.groupdict()
        return not cues or any(cues.values())

    kept: list[str] = []
    blocked = bool(markers)
    for clause in re.split(gates.sticker_claim_boundary, cleaned):
        # A bubble boundary can fall inside a verb, its object or an attachment marker.
        if claims(clause):
            blocked = True
            continue
        lines = clause.splitlines(keepends=True)
        if len(lines) > 1:
            safe = "".join(line for line in lines if not claims(line))
            blocked |= safe != clause
            clause = safe
        kept.append(clause)
    if not blocked:
        return text, False
    rest = "".join(
        part
        for part in kept
        if _compact(part) and not re.fullmatch(gates.sticker_claim_remnant, _compact(part))
    ).strip()
    return (rest.rstrip("，,；;—") + "\n" if rest else "") + _TEXT_ONLY, True
