"""Resolve candidate provenance independently of optional story retrieval."""
from __future__ import annotations

import re

from backend.engine.layer1_perception.conversation import person_names
from backend.engine.shared.config import GatesConfig
from backend.engine.shared.models import (
    ConversationState,
    EvidenceLedger,
    FactDecision,
    WorldCanonPack,
)


def work_conflict(text: str, decision: FactDecision, rules: GatesConfig) -> bool:
    """Only check explicit origin claims about a registered subject, never title co-occurrence."""
    for clause in re.split(r"[。！？!?，,；;\n]", text.casefold()):
        if any(word in clause for word in ("不是", "并非", "不属于", "不来自", "误认", "认错", "联动",
                                            "不像", "看起来像", "好像", "还是", "说错", "以为", "没有")):
            continue
        if not any(name.casefold() in clause for name in decision.member_aliases):
            continue
        if not re.search(rules.conversation_work_claim, clause):
            continue
        if any(title.casefold() in clause for title in decision.other_works):
            return True
    return False


def decide(
    state: ConversationState, ledger: EvidenceLedger, pack: WorldCanonPack, rules: GatesConfig,
    *, question: str, web: str = "", quote: str = "",
) -> FactDecision:
    result = FactDecision(focus=list(state.focus))
    sources: dict[str, list[str]] = {}

    def record(kind: str, text: str) -> None:
        if text:
            names = person_names(text, pack.entities)
            sources[kind] = list(dict.fromkeys([*sources.get(kind, []), *names]))

    record("user", question)
    record("quote", quote)
    if state.topic:
        record("prior_user", state.topic)
    if web:
        record("web" if ledger.has_web_research else "model_guess", web)
    for image in ledger.images:
        record("recent_caption" if image.origin == "recent" else "visual", image.visual)
        record("visual_comparison", image.comparison)
        record("image_research", image.research)
        if image.research and "未实际联网" in image.research:
            record("model_guess", image.research)

    image_kinds = ("visual", "recent_caption", "visual_comparison", "image_research")
    result.candidates = list(dict.fromkeys(n for k in image_kinds for n in sources.get(k, [])))
    relevant = set(result.focus + result.candidates)
    if not state.ambiguous and not relevant and state.referential and len(sources.get("quote", [])) == 1:
        result.focus = sources["quote"]
        relevant.update(result.focus)
    members = [ent for ent in pack.entities if ent.id in pack.work_members and ent.name_zh in relevant]
    if members:
        sources["pack"] = [ent.name_zh for ent in members]
        result.work_aliases = pack.work_aliases
        result.other_works = pack.other_works
        result.member_aliases = [term for ent in members for term in (ent.name_zh, ent.name_ja, *ent.aliases)
                                 if len(term) >= 2]
        for kind, prose in [("user", question), ("web", web), ("quote", quote),
                            *(("image_research", im.research) for im in ledger.images),
                            *(("visual", im.visual) for im in ledger.images)]:
            if work_conflict(prose, result, rules):
                result.conflicts.append(kind + ":work")
    if ledger.images:
        if len(ledger.images) == 1 and len(result.candidates) > 1:
            result.conflicts.append("candidate_disagreement")
        if (len(ledger.images) == 1 and result.focus and result.candidates
                and not set(result.focus).intersection(result.candidates)):
            result.conflicts.append("user_candidate_disagreement")
        if state.correction:
            result.conflicts.append("identity_challenged")
        result.identity = "disputed" if result.conflicts else "tentative" if result.candidates else "unresolved"
    result.sources = sources
    return result
