"""Resolve candidate provenance independently of optional story retrieval."""
from __future__ import annotations

import re

from backend.engine.layer1_perception.conversation import person_names
from backend.engine.layer1_perception.group_reactions import group_reaction
from backend.engine.layer1_perception.research_followup import failed_image_action
from backend.engine.layer2_context_rag.image_quality import inspect_image
from backend.engine.shared.config import ConversationConfig, GatesConfig
from backend.engine.shared.models import (
    ConversationState,
    EvidenceLedger,
    FactDecision,
    GroupContext,
    ImageEvidence,
    WorldCanonPack,
)


def private_image_memory(
    images: list[ImageEvidence] | None, prior: ImageEvidence | None, turn: int,
) -> dict[str, str | int]:
    """Persist only one public caption from a structured attachment. Never trust text markers."""
    if prior:
        return {"source_turn": int(prior.reference_id.removeprefix("turn:"))}
    if not images or len(images) != 1 or images[0].origin == "recent":
        return {}
    image = images[0]
    text = image.parts.public
    if not text or any(term in text + image.comparison for term in ("data:image", "://", "[联网检索参考]")):
        return {}
    return {"source_turn": turn, "visual": text[:620], "comparison": image.comparison[:200]}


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
    *, question: str, web: str = "", quote: str = "", titles: dict[str, list[str]] | None = None,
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
    result.identity_question = bool(ledger.images and re.search(rules.image_identify, question))
    for idx, image in enumerate(ledger.images):
        record("recent_caption" if image.origin == "recent" else "visual", image.parts.subject)
        record("visual_comparison", image.comparison)
        prose, _ = image.lookup
        record("image_research", prose)
        issues = inspect_image(image, person_names(prose, pack.entities), pack, rules, titles or {}, result,
                               single=len(ledger.images) == 1)
        result.image_checks.append(issues)
        if "unverified" in issues:
            record("model_guess", prose)
        if issues:
            result.excluded_images.append(idx)
            result.conflicts.extend("image:" + issue for issue in issues)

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
                            *(("image_research", im.lookup[0]) for im in ledger.images),
                            *(("visual", im.parts.subject) for im in ledger.images)]:
            if work_conflict(prose, result, rules):
                result.conflicts.append(kind + ":work")
    # Eye colour is useful when asked, but a cartoon animal can have black pupils too.
    figure = any(im.parts.has_figure for im in ledger.images) or any(
        re.fullmatch(rules.image_hair, clue) for clue in result.visual_clues
    )
    if ledger.images and (result.identity_question or result.candidates or result.conflicts
                          or figure):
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


def image_hints(ledger: EvidenceLedger) -> tuple[dict[str, str], dict[str, str]]:
    """Ordered untrusted observations and conservative, explicit labels for diagnostics."""
    observations: dict[str, str] = {}
    labels: dict[str, str] = {}
    if any(not c.startswith("image:") for c in ledger.decision.conflicts):
        return observations, labels
    origins = {"current": "当前图", "quote": "引用图", "recent": "旧图"}
    for origin, title in origins.items():
        for i, im in enumerate(ledger.images):
            text = " ".join(im.research.split())
            if i in ledger.decision.excluded_images or im.origin != origin or not text:
                continue
            key = ledger.image_ids[i] if i < len(ledger.image_ids) else f"recent:{im.reference_id or i}"
            if key in observations:
                continue
            # Never promote comparison examples, rejected guesses or title lists to labels.
            first = re.split(r"[。；！？]", text)[0]
            match = re.search(r'(?:是|像|角色|形象|名为|叫做?|候选[：:])\s*[“「"]([\w· -]+)[”」"]', first)
            if (match and im.visual and "未实际联网" not in text
                    and not re.search(r"不[是像]|并非|排除|不同|误认|无法|真人|人脸|对比|或者|可能性", text[:match.end()])):
                label = match.group(1).strip()
                rejected = re.search(r"^(?:[，, ]*(?:对比|已被排除|已排除|不符|并不相符|不同))", first[match.end():])
                if label and not rejected and not re.search(re.escape(label) + r'[”」"]?(?:已被排除|与.{0,12}不同)', text):
                    labels[key] = label
                    text = first
            observations[key] = f"[{title}{i + 1}的图片检索线索，不能确认身份] {text}"
    return observations, labels


def review_action(
    question: str, pack: WorldCanonPack, rules: GatesConfig, ledger: EvidenceLedger,
    group: GroupContext | None = None, cfg: ConversationConfig | None = None, *, speech_act: str = "",
) -> str:
    """Do not grant a personal relationship from a name in public or group text."""
    current = [im for im in ledger.images if im.origin != "recent"]
    if current:
        if (len(current) == 1 and current[0].visual and current[0].research_status == "skipped_photo"
                and re.search(rules.reaction_photo, question)):
            return "photo_banter"
        if ((not question or re.search(rules.image_evaluation, question) or re.search(rules.image_question, question))
                and all(not im.visual and im.research_status.startswith("unreadable") for im in current)):
            return failed_image_action(current[0].research_status) if len(current) == 1 else "failed_review"
        if (len(current) == 1 and current[0].parts.body
                and re.fullmatch(rules.reaction_quote_review, question)):
            return "screenshot_review"
        return ""
    if re.fullmatch(rules.reaction_ambiguous_buy, question) and not ledger.has_quote:
        return "clarify_item"
    if cfg and (reaction := group_reaction(question, group, rules, cfg, speech_act)):
        return reaction
    match = re.fullmatch(rules.review_subject, question.strip())
    if not match or person_names(match[1], pack.entities):
        return ""
    return "unverified_review"
