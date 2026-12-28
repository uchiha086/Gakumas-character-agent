"""Check disputed image attributions independently of the model's confidence wording."""
from __future__ import annotations

import re

from backend.engine.layer2_context_rag.image_quality import appearance_conflicts
from backend.engine.shared.config import GatesConfig
from backend.engine.shared.models import EvidenceLedger

_SELF_CLAIM = re.compile(
    r"(?<![不非])(?<!不太)(?<!不怎么)(?<!不一定)(?<!不确定)"
    r"(?:是|像|画的|原型是)(?:[Qq]版的?|迷你版的?|小时候的|以前的)?(?:我(?:自己)?|本人)"
    r"(?=[呀吧啊吗呢哦啦嘛～~。！？!?，,\s]|$)"
)


def asserts_identity(text: str, rules: GatesConfig) -> bool:
    """Only a positive assertion counts, even if a different clause contains a denial."""
    for clause in re.split(r"[。！!，,；;\n]+|(?<=[？?])", text):
        if clause.strip().endswith(("?", "？", "吗")):
            continue
        if re.search(rules.v6_identity_assert, clause) and not re.search(
                r"不敢|不能|不一定|不确定|不是|不会就是|难道就是|没有确定|没确定", clause):
            return True
    return False


def unsupported_identity(text: str, ledger: EvidenceLedger, rules: GatesConfig) -> str:
    result = ledger.decision
    if not result.identity_question or len(ledger.images) != 1:
        return ""
    image = ledger.images[0]
    visual = image.parts.subject
    if appearance_conflicts(visual, text, rules):
        return "identity:appearance"
    if (result.identity in {"unresolved", "disputed"} or result.local_candidate and not result.is_self_candidate):
        if _SELF_CLAIM.search(text):
            return "identity:unsupported"
    if result.local_candidate:
        if asserts_identity(text, rules):
            return "identity:uncertain"
        for clause in re.split(r"[。！？!?，,\n]", text):
            self_claim = _SELF_CLAIM.search(clause)
            for match in re.finditer(rules.image_name_claim, clause):
                label = match[1]
                if (self_claim and result.is_self_candidate and match.end() >= self_claim.end()
                        and match.start() <= self_claim.start()):
                    continue
                if any(label.startswith(name) for name in result.member_aliases):
                    continue
                if (label not in visual and not re.search(rules.image_object_phrase, label)
                        and not re.search(rules.image_safe_lead, label)
                        and not re.search(r"不[是像]|并非", match[0])):
                    return "identity:unsupported"
        return ""
    if result.identity not in {"disputed", "unresolved"}:
        return ""
    if result.excluded_images and (bare := re.match(rules.image_bare_reply, text.strip())):
        label = bare[1]
        if (label not in visual and label != result.watermark_title
                and not re.search(rules.image_safe_lead, label)
                and not re.search(rules.image_object_phrase, label)):
            return "identity:bare_name"
    for m in re.finditer(rules.image_name_claim, text):
        label = m[1]
        if label == result.watermark_title and text[m.end():].startswith(("》的角色", "》里的角色")):
            continue
        if label in result.work_aliases and text[m.end():].startswith(("》的角色", "》里的角色")):
            continue
        # A pack can correct a work attribution without ruling out resemblance.
        # This exception never applies to a rejected source or a newly invented name.
        if (result.conflicts == ["image_research:work"] and not result.excluded_images
                and label in result.member_aliases and len(result.candidates) == 1
                and "像" in m[0] and re.search(rules.conversation_hedge, m[0])):
            continue
        # Match equivalent tentative wording only for a delivered image candidate.
        if (ledger.image_research_used and any(label.startswith(n) for n in ledger.delivered_image_candidates)
                and re.search(rules.conversation_hedge, text[m.start():m.start(1)].replace("看起来像", "看着像"))):
            continue
        if label in visual or re.search(rules.image_object_phrase, label):
            continue
        if m.start() and text[m.start()-1] in "不并非":
            continue
        if result.watermark_title and label.startswith(result.watermark_title) and "水印" in text[:m.start()]:
            continue
        return "identity:unsupported"
    return ""


def describe_evidence(ledger: EvidenceLedger) -> str:
    result = ledger.decision
    clues = "、".join(result.visual_clues)
    title = result.watermark_title
    if title and clues:
        if "image:work_mismatch" in result.conflicts and ledger.images[0].research_status == "searched":
            return f"{clues}，水印对得上《{title}》。可图搜给的作品对不上，具体是哪位我还真拿不准。"
        return f"{clues}，水印对得上《{title}》。具体是哪位我还真拿不准。"
    if title:
        return f"水印里能看到《{title}》。具体是哪位，我还没认出来。"
    if clues:
        return f"我能看清{clues}，名字还真认不准。有更清楚的图吗？"
    # Only a single visible subject can establish the medium. OCR and lookup prose cannot.
    if ledger.can_see_image and len(ledger.images) == 1:
        subject = ledger.images[0].parts.subject
        if "表情包" in subject or "贴纸" in subject:
            return "这个表情里的角色我还认不准。你有更清晰的原图吗？"
        if "截图" in subject or "截屏" in subject:
            return "截图里这位我还认不准。有更完整的画面吗？"
        if any(marker in subject for marker in ("书页", "漫画页", "漫画内页", "绘本内页")):
            return "我还认不准这个角色。有没有带名字的那一页呀？"
    return "这个角色我还没认出来。还有别的线索吗？"
