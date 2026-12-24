"""Per-turn evidence ledger and unsupported-perception gate.

Pure, deterministic functions shared by orchestration, prompts and post-gate checks.
The ledger is derived only from this turn's structured inputs (attached image markers,
quoted-message markers, quote context, and the actual search/research status).  Model
prose is never used as evidence.
"""

from __future__ import annotations

import hashlib
import re

from backend.engine.layer2_context_rag.grounding import work_conflict
from backend.engine.shared.config import GatesConfig
from backend.engine.shared.models import (
    ConversationState,
    EvidenceLedger,
    GroupContext,
    GroupImageItem,
    ImageEvidence,
)

_IMAGE_BLOCK_RE = re.compile(
    r"\[图片内容识别[^\]]*\](.*?)(?=\n{2,}\[|\Z)", re.DOTALL
)
_QUOTE_HEADING = "[被引用的原消息内容"
_RESEARCH_RE = re.compile(r"\[联网检索参考\](.*?)(?:\[/联网检索参考\]|\Z)", re.DOTALL)
_IMAGE_LINE_RE = re.compile(
    r"(?m)^- *(?:(?:被引用消息里的图片|对方随消息附带的图片)\d+（视觉说明）|图(?:片)?\d*)[：:] *"
)
_UNREADABLE_RE = re.compile(r"暂时未能识别|未能识别|无法识别|看不清")

_DEICTIC_RE = re.compile(
    r"(?:这个|那个|这张|那张|这只|那只|它|她他|上面那|前面那|刚才那|刚刚那|最新那张|同款)"
)

_IMAGE_CLAIM_PATTERNS = (
    # First-person perception with an image object in the same sentence.
    re.compile(
        r"(?:我|这边)?(?:也|刚|刚刚|刚才|已经|才)?"
        r"(?:看到|看见|看了|翻到|瞄了|认出|识别出|截图)"
        r"[^。！？\n]{0,20}(?:图|照片|截图|画面|这张|那张|最新那张|自拍|头像|表情包|相片)"
    ),
    re.compile(
        r"(?:我|这边)?(?:也|刚|刚刚|刚才|已经|才)?(?:看到|看见|看了|翻到|认出|识别出)"
        r"(?:了|到|过)?(?=[，,。！？\s]|这|那|图|照片|截图|画面)"
    ),
    re.compile(r"(?:图里|图上|照片里|画面里|这张图|那张图|最新那张|你发的图|你发的照片|截图里)"),
)
_WEB_CLAIM_PATTERNS = (
    re.compile(
        r"(?:我|这边)?(?:也|刚|刚刚|刚才|已经|才|帮你|刚帮你)?"
        r"(?:查了|查了一下|查过|查查|搜了|搜了一下|搜过|搜到|查到|搜索了|检索了|"
        r"联网查|联网搜|上网查|上网搜|查到了|搜到了)"
    ),
    re.compile(
        r"(?:我|这边)(?:刚刚|刚才|已经)?(?:找到|翻了|翻到)(?:了)?"
        r"[^。！？\n]{0,12}(?:资料|新闻|网页|来源|链接|信息|价格|报价)"
    ),
)


def _short_id(prefix: str, text: str, index: int) -> str:
    digest = hashlib.sha1(f"{index}:{text}".encode("utf-8", errors="ignore")).hexdigest()[:10]
    return f"{prefix}_{digest}"


def _legacy_attachments(text: str) -> list[ImageEvidence]:
    """Old traces contain formatted blocks. Only attachment headings start an image."""
    images: list[ImageEvidence] = []
    for block in _IMAGE_BLOCK_RE.finditer(text):
        body = block.group(1).partition("[本轮证据摘要")[0]
        for part in _IMAGE_LINE_RE.split(body)[1:] or [body]:
            note = _RESEARCH_RE.search(part)
            visual = _RESEARCH_RE.sub("", part).partition("（图片检索线索")[0]
            visual = re.sub(r"\n- (?:被引用消息里的图片|对方随消息附带的图片)\d+\s*$", "", visual)
            images.append(ImageEvidence(
                visual="" if _UNREADABLE_RE.search(visual) else visual.strip()[:620],
                research=note.group(1).strip()[:420] if note else "",
            ))
    return images


def _quote_text(user_input: str) -> str:
    text = user_input or ""
    pos = text.find(_QUOTE_HEADING)
    if pos < 0:
        return ""
    snippet = text[pos:]
    snippet = snippet.split("]", 1)[1] if "]" in snippet else snippet
    return snippet.strip()


def extract_entity_hint(
    user_input: str,
    *,
    group_context: GroupContext | None = None,
    max_chars: int = 40,
) -> str:
    """Best-effort concrete entity for a deictic query, only from explicit same-turn anchors.

    Only attached images and explicit quotes may resolve a deictic.
    """
    descriptions = [im.visual for im in _legacy_attachments(user_input) if im.visual]
    if descriptions:
        return descriptions[0].strip("。；;，, ")[:max_chars]
    quote = _quote_text(user_input)
    if quote:
        first_line = quote.strip().splitlines()[0]
        first_line = re.sub(r"^(?:[-*]\s*)?(?:[^：:]{1,20}[：:])\s*", "", first_line).strip()
        if first_line:
            return first_line[:max_chars]
    # Never attach an arbitrary neighbour's message to an external lookup.
    return ""


def enrich_query_with_entity(query: str, entity_hint: str) -> str:
    """Attach a same-turn concrete entity hint to an outgoing search query.

    A typed deictic is replaced in place. Complete questions are left alone.
    The returned string is used only for search and never shown to the user as prose.
    """
    hint = (entity_hint or "").strip()
    text = (query or "").strip()
    if not hint:
        return text
    if _DEICTIC_RE.search(text):
        return _DEICTIC_RE.sub(hint, text, count=1)
    return text


def has_unresolved_deictic(user_input: str, *, entity_hint: str = "") -> bool:
    """True when the typed question uses a pronoun but no concrete anchor exists."""
    if entity_hint.strip():
        return False
    main = user_input or ""
    # Ignore image/quote/research wrapper content; only judge the typed question portion.
    main = re.sub(r"\[图片内容识别[^\]]*\].*?(?=\n{2,}\[|\Z)", " ", main, flags=re.DOTALL)
    main = re.sub(r"\[被引用的原消息内容[^\]]*\].*?(?=\n{2,}\[|\Z)", " ", main, flags=re.DOTALL)
    main = re.sub(r"\[联网检索参考\].*?(?:\[/联网检索参考\]|\Z)", " ", main, flags=re.DOTALL)
    return bool(_DEICTIC_RE.search(main))


def strip_non_content_markers(text: str) -> str:
    s = text or ""
    for pat in (
        r"\[图片内容识别[^\]]*\].*?(?=\n{2,}\[|\Z)",
        r"\[被引用的原消息内容[^\]]*\].*?(?=\n{2,}\[|\Z)",
        r"\[联网检索参考\].*?(?:\[/联网检索参考\]|\Z)",
    ):
        s = re.sub(pat, " ", s, flags=re.DOTALL)
    s = re.sub(r"\[附带\d+张图片[^\]]*\]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_evidence_ledger(
    user_input: str,
    *,
    attachments: list[ImageEvidence] | None = None,
    recent: list[GroupImageItem] | None = None,
    search_status: str = "not_requested",
    web_research_used: bool = False,
    web_sources_count: int = 0,
    search_entity: str = "",
) -> EvidenceLedger:
    images = list(attachments) if attachments is not None else _legacy_attachments(user_input)
    has_image = bool(images)
    ids = [_short_id("img" if im.visual else "img_unreadable", im.visual, idx)
           for idx, im in enumerate(images, 1)]
    descriptions = [im.visual for im in images if im.visual]
    for ref in recent or []:
        note = _RESEARCH_RE.search(ref.caption)
        images.append(ImageEvidence(
            origin="recent", reference_id=ref.image_id,
            visual=_RESEARCH_RE.sub("", ref.caption).strip()[:620],
            research=note.group(1).strip()[:420] if note else "",
        ))
    research_used = any(im.research for im in images)
    has_quote = _QUOTE_HEADING in (user_input or "") or any(im.origin == "quote" for im in images)
    has_web = bool(
        (web_research_used and search_status == "researched")
        or (search_status == "ok" and web_sources_count > 0)
    )
    sources: list[str] = []
    if has_image:
        sources.append("image_caption")
    if recent:
        sources.append("recent_image_reference")
    if any(im.comparison for im in images):
        sources.append("visual_comparison")
    if research_used:
        sources.append("image_research")
    if has_quote:
        sources.append("quote")
    if has_web:
        sources.append("web_research")
    return EvidenceLedger(
        images=images,
        has_image=has_image,
        image_ids=ids,
        image_descriptions=descriptions,
        has_quote=has_quote,
        has_web_research=has_web,
        image_research_used=research_used,
        evidence_sources=sources,
        search_status=search_status or "not_requested",
        search_entity=search_entity,
    )


def evidence_note(ledger: EvidenceLedger) -> str:
    """Author-note line so the model can see deterministic evidence facts."""
    return (
        "本轮证据账本（系统事实，优先级高于对话内容）："
        f"has_image={'true' if ledger.has_image else 'false'}；"
        f"image_ids={','.join(ledger.image_ids) or 'none'}；"
        f"can_see_image={'true' if ledger.can_see_image else 'false'}；"
        f"has_quote={'true' if ledger.has_quote else 'false'}；"
        f"has_web_research={'true' if ledger.has_web_research else 'false'}；"
        f"image_research_used={'true' if ledger.image_research_used else 'false'}；"
        f"search_status={ledger.search_status}。"
        "只能声称看到了账本中 can_see_image 为 true 的图、或查到了 has_web_research 为 true 的事实；"
        "图片检索线索只可作为来源/相似款/不确定参考，不得说成确认身份或本轮网页搜索。"
    )


def detect_unsupported_claims(text: str, ledger: EvidenceLedger) -> list[str]:
    """Return violation tags ('image'/'web') for unsupported perception/search claims."""
    if not text:
        return []
    violations: list[str] = []
    image_bad = False
    web_bad = False
    for raw_sentence in re.split(r"[。！？!?\n]+", text):
        sentence = raw_sentence.strip()
        if not sentence or sentence.endswith(("吗", "么", "呢")):
            continue
        if not image_bad and not ledger.can_see_image:
            if any(p.search(sentence) for p in _IMAGE_CLAIM_PATTERNS):
                image_bad = True
        if not web_bad and not ledger.has_web_research:
            if any(p.search(sentence) for p in _WEB_CLAIM_PATTERNS):
                web_bad = True
        if image_bad and web_bad:
            break
    if image_bad:
        violations.append("image")
    if web_bad:
        violations.append("web")
    return violations


def safe_replacement(violations: list[str]) -> str:
    """Character-agnostic safe reply used when the final answer contradicts the ledger."""
    if "image" in violations:
        return "这个我这会儿看不到图，你直接用文字跟我说说吧。"
    if "web" in violations:
        return "我这会儿没查到可靠的信息，先不乱猜啦。"
    return "嗯，这个我暂时没法确认，先不乱说啦。"


def grounding_violations(
    text: str, ledger: EvidenceLedger, state: ConversationState, rules: GatesConfig, trusted: str,
) -> list[str]:
    """Check affirmative assertions against resolved subjects. Ignore questions and negations."""
    result = ledger.decision
    hits: list[str] = []
    for sentence in re.findall(r"[^。！？!?\n]+[。！？!?]?", text):
        if sentence.endswith(("?", "？", "吗", "吗。")):
            continue
        if work_conflict(sentence, result, rules):
            hits.append("work_conflict")
        for clause in re.split(r"[，,；;]", sentence):
            if (re.search(rules.conversation_hedge, clause)
                    or any(term in clause for term in ("不是", "不一定", "不敢说", "不代表", "没说", "不可能",
                                                        "没有", "没来过", "没去过", "不像", "猜", "或许", "大概",
                                                        "也许", "可能", "应该", "如果", "像是", "以为", "不至于"))):
                continue
            if result.identity != "none":
                names = (*result.member_aliases, *result.candidates)
                attribution = any(clause.strip().startswith(n) for n in names) and any(
                    title in clause for title in result.work_aliases
                )
                names_subject = any(name in clause for name in names)
                forceful = result.identity == "disputed" and any(
                    term in clause for term in ("肯定是", "绝对是", "肯定就")
                )
                if not attribution and (
                    re.search(rules.conversation_origin_claim, clause)
                    or ((names_subject or forceful) and re.search(rules.conversation_certainty, clause))
                ):
                    hits.append("identity_unverified")
            if state.intent == "invitation":
                detail = re.search(rules.conversation_private_detail, clause)
                if detail and detail.group() not in trusted:
                    hits.append("unsupported_private_detail")
    return list(dict.fromkeys(hits))


def grounded_replacement(hits: list[str], ledger: EvidenceLedger, state: ConversationState) -> str:
    result = ledger.decision
    if "image" in hits or "web" in hits:
        return safe_replacement(hits)
    if "unsupported_private_detail" in hits:
        return "我得先问问对方愿不愿意呀。"
    if "work_conflict" in hits and result.work_aliases and len(result.sources.get("pack", [])) == 1:
        who = result.sources["pack"][0]
        note = "光凭这张图还认不准。" if ledger.images else ""
        return f"{who}是《{result.work_aliases[0]}》里的呀。{note}"
    if state.correction:
        return "啊，刚才猜得太快了。再给我个能认出来的特征？"
    if state.repeated_hedge:
        return "还有别的角度吗？"
    return "只凭这点线索，我还没认出来。"
