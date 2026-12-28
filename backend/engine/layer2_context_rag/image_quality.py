"""Check image search against its own attachment, never against a neighbouring image."""
from __future__ import annotations

import re
import unicodedata

from backend.engine.shared.config import GatesConfig
from backend.engine.shared.models import FactDecision, ImageEvidence, WorldCanonPack


def _fold(value: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def _matches(text: str, terms: list[str]) -> bool:
    flat = _fold(text)
    return any(len(alias := _fold(t)) >= 2 and alias in flat for t in terms)


def appearance_conflicts(visual: str, claim: str, rules: GatesConfig) -> bool:
    for pattern in (rules.image_hair, rules.image_eyes):
        known = set("".join(re.findall(pattern, visual)))
        given = set("".join(re.findall(pattern, claim)))
        if known and given and known.isdisjoint(given):
            return True
    return bool(re.search(rules.image_no_accessory, visual)
                and not re.search(rules.image_no_accessory, claim)
                and re.search(rules.image_accessory, claim))


def inspect_image(
    image: ImageEvidence, names: list[str], pack: WorldCanonPack,
    rules: GatesConfig, titles: dict[str, list[str]], decision: FactDecision, *, single: bool,
) -> list[str]:
    parts = image.parts
    prose, sources = image.lookup
    issues: list[str] = []
    marks = {title: [title, *titles.get(title, [])] for title in pack.other_works}
    if pack.work_aliases:
        marks[pack.work_aliases[0]] = list(pack.work_aliases)
    printed = {key for key, words in marks.items() if _matches(parts.watermark, words)}
    if (printed and pack.work_aliases and pack.work_aliases[0] not in printed
            and image.comparison.startswith("外观候选（非确认）")
            and any(e.id in pack.work_members and e.name_zh in image.comparison for e in pack.entities)):
        issues.append("work_mismatch")
    if single:
        if len(printed) == 1:
            decision.watermark_title = next(iter(printed))
        for pattern in (rules.image_hair, rules.image_eyes):
            features = {m.group() for m in re.finditer(pattern, parts.subject)
                        if not parts.subject[m.end():].startswith(("夹", "绳", "箍", "卡", "圈", "饰"))}
            if len(features) == 1:
                decision.visual_clues.append(next(iter(features)))
    if not prose:
        return issues
    primary = re.split(r"[。！？；\n]", prose)[0]
    claimed = {key for key, words in marks.items() if _matches(primary, words)}
    if any(e.id in pack.work_members and e.name_zh in names for e in pack.entities) and pack.work_aliases:
        claimed.add(pack.work_aliases[0])
    if printed and claimed and printed.isdisjoint(claimed) and "work_mismatch" not in issues:
        issues.append("work_mismatch")
    if appearance_conflicts(parts.subject, prose, rules):
        issues.append("appearance_mismatch")
    if (image.research_status == "unverified" or "未实际联网" in prose
            or (image.research_status in {"searched", "cached"} and not sources and decision.identity_question)):
        issues.append("unverified")
    if sources:
        terms = [a for e in pack.entities if e.name_zh in names for a in (e.name_zh, e.name_ja, *e.aliases)]
        terms.extend(t for key in claimed for t in marks[key])
        terms.extend(re.findall(r"[《「“]([^》」”]{2,32})[》」”]", primary))
        if terms and not any(_matches(source, terms) for source in sources):
            issues.append("off_topic")
    return issues
