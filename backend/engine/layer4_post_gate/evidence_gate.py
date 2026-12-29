"""Per-turn evidence ledger and unsupported-perception gate.

Pure, deterministic functions shared by orchestration, prompts and post-gate checks.
The ledger is derived only from this turn's structured inputs (attached image markers,
quoted-message markers, quote context, and the actual search/research status).  Model
prose is never used as evidence.
"""

from __future__ import annotations

import hashlib
import re

from backend.engine.layer1_perception.group_focus import GroupFocus
from backend.engine.layer2_context_rag.grounding import work_conflict
from backend.engine.layer2_context_rag.web_retriever import search_observation_line
from backend.engine.layer4_post_gate.image_claims import describe_evidence, unsupported_identity
from backend.engine.layer4_post_gate.perception_claims import (
    detect_unsupported_claims as detect_unsupported_claims,
)
from backend.engine.layer4_post_gate.perception_claims import image_topic
from backend.engine.shared.config import GatesConfig
from backend.engine.shared.models import (
    ConversationState,
    EvidenceLedger,
    GroupContext,
    GroupImageItem,
    ImageEvidence,
)
from backend.engine.shared.visual_text import split_comparison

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
    r"(?:这个|那个|这张|那张|这只|那只|这首|那首|它|她他|上面那|前面那|刚才那|刚刚那|最新那张|同款)"
)

def _short_id(prefix: str, text: str, index: int) -> str:
    digest = hashlib.sha1(f"{index}:{text}".encode("utf-8", errors="ignore")).hexdigest()[:10]
    return f"{prefix}_{digest}"


def _legacy_attachments(text: str) -> list[ImageEvidence]:
    """Old traces contain formatted blocks. Only attachment headings start an image."""
    images: list[ImageEvidence] = []
    for block in _IMAGE_BLOCK_RE.finditer(text):
        body = block.group(1).partition("[本轮证据摘要")[0]
        headings = [m.group() for m in _IMAGE_LINE_RE.finditer(body)]
        for idx, part in enumerate(_IMAGE_LINE_RE.split(body)[1:] or [body]):
            note = _RESEARCH_RE.search(part)
            visual = _RESEARCH_RE.sub("", part).partition("（图片检索线索")[0]
            visual = re.sub(r"\n- (?:被引用消息里的图片|对方随消息附带的图片)\d+\s*$", "", visual)
            images.append(ImageEvidence(
                origin="quote" if headings and "被引用" in headings[idx] else "current",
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
    private_reference: ImageEvidence | None = None,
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
        visual, comparison = split_comparison(_RESEARCH_RE.sub("", ref.caption))
        images.append(ImageEvidence(
            origin="recent", reference_id=ref.image_id,
            visual=visual[:620], comparison=comparison[:200],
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
    if (private_reference and private_reference.origin == "recent" and private_reference.visual
            and not images and not has_quote):
        images.append(private_reference.model_copy(update={"research": "", "research_status": "unknown"}))
        sources.append("private_image_reference")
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
        image_topic=bool(images) or image_topic(strip_non_content_markers(user_input)),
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
    memory = (" 本轮在追问先前图片。可以根据旧图说明回忆，不要声称重看或向对方索取已有的描述。"
              if "private_image_reference" in ledger.evidence_sources else "")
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
        "图片检索线索只可作为来源/相似款/不确定参考，不得说成确认身份或本轮网页搜索。" + memory
    )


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
    if issue := unsupported_identity(text, ledger, rules):
        hits.append(issue)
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
            if result.identity != "none" or any(name in clause for name in ledger.delivered_image_candidates):
                names = (*result.member_aliases, *result.candidates, *ledger.delivered_image_candidates)
                attribution = any(clause.strip().startswith(n) for n in names) and any(
                    title in clause for title in result.work_aliases
                )
                names_subject = any(name in clause for name in names)
                if ledger.delivered_image_candidates and re.search(r"(?:这|图中|图里|那)[^，。]{0,6}(?:就是|肯定是|绝对是)", clause):
                    names_subject = True
                forceful = result.identity == "disputed" and any(
                    term in clause for term in ("肯定是", "绝对是", "肯定就")
                )
                if not attribution and (
                    (
                        re.search(rules.conversation_origin_claim, clause)
                        and (result.identity_question or names_subject or bool(ledger.delivered_image_candidates))
                    )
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
    recall = "private_image_reference" in ledger.evidence_sources
    clues = "、".join(result.visual_clues)
    if (result.local_candidate and result.identity_question and (recall or ledger.can_see_image)
            and hits and all(tag == "image" or tag.startswith("identity") for tag in hits)):
        who = "我" if result.is_self_candidate else result.local_candidate
        lead = "刚才那张" if recall else "你引用的这张" if ledger.has_quote else "这张"
        detail = f"里的{clues}" if clues else ""
        return f"{lead}{detail}，看着有点像{who}。不过我可不敢打包票哦。"
    if recall and any(tag == "image" or tag.startswith("identity") for tag in hits):
        lead = f"刚才那张我记得有{clues}。" if clues else "刚才那张我还记得。"
        return lead + "具体是谁，我还认不准。"
    if result.identity_question and (result.identity == "disputed" or any(h.startswith("identity:") for h in hits)):
        return describe_evidence(ledger)
    if "image" in hits and not (ledger.image_topic or ledger.images or ledger.has_image):
        if len(result.focus) == 1 and state.followup:
            return f"关于{result.focus[0]}，我也没有更多消息了。"
        return "这点我还不能确定。"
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


def group_violations(text: str, focus: GroupFocus, kept: list[int], rules: GatesConfig) -> list[str]:
    """Only contradict denials with actually retained, positive human evidence."""
    if focus.scope.match:
        statements = [focus.scope.statements[i] for i in kept]
        if not statements and not re.search(rules.group_target_unknown, text):
            return ["group:unresolved_speaker"]
        for term in focus.scope.foreign:
            if term in text and not any(term in row for row in statements):
                return ["group:wrong_speaker"]
        for phrase in re.findall(rules.group_target_claim, text):
            if not any(phrase in row for row in statements):
                return ["group:unsupported_quote"]
    if focus.identity and re.search(rules.group_take_credit, text):
        return ["group:credit"]
    if any(i in focus.clocks for i in kept) and re.search(rules.group_denial, text):
        return ["group:denial"]
    if focus.numeric and not text.endswith(("?", "？")):
        for bound in re.findall(rules.group_at_limit, text.casefold()):
            if any(bound in focus.limits.get(i, []) for i in kept):
                return ["group:limit"]
    if focus.daily:
        claimed = re.findall(rules.group_conflate, text)
        if any(focus.round_seconds.get(i) == value != focus.daily for value in claimed for i in kept):
            return ["group:duration"]
    if focus.ambiguous_time and re.search(rules.group_elapsed, text):
        return ["group:elapsed"]
    return []


def group_replacement(focus: GroupFocus, kept: list[int], rules: GatesConfig, draft: str = "") -> str:
    if focus.scope.match:
        quotes = [focus.scope.excerpts[i] for i in reversed(kept) if i in focus.scope.excerpts]
        if quotes:
            quote = next((q for q in quotes if q in draft), quotes[0])
            return f"我看完记得最清楚的就是那句「{quote}」。还挺会挑词的嘛。"
        return "我没分清你指哪句，能引用一下原话吗？"
    if focus.numeric and not focus.daily:
        return "刚好卡在门槛上怎么办，前面还没说清楚呢。"
    if focus.daily:
        return "每天的总时间和开局那一轮的用时得分开算呀。"
    if focus.ambiguous_time:
        return "啊，你是在补充时间呀。前面那个是上午还是下午？"
    times = list(dict.fromkeys(focus.qualified.get(i, focus.clocks[i]) for i in kept if i in focus.clocks
                               and re.fullmatch(rules.group_clock, focus.clocks[i])))
    return "群里有人提到" + "、".join(times) + "。这些是群里的说法，具体安排还得确认。"


def delivery_notes(
    evidence_ledger: EvidenceLedger, search_status: str, *, homepage: bool = False,
) -> dict[tuple[bool, bool], str]:
    """Build immutable note variants before the first budget pass or a retry."""
    def delivery_note(*, web: bool, images: bool) -> str:
        note = evidence_note(evidence_ledger.model_copy(update={
            "has_web_research": web and evidence_ledger.has_web_research,
            "image_research_used": images,
            "search_status": "not_delivered" if not web and evidence_ledger.has_web_research else search_status,
        }))
        if web:
            note += " 先回答资料能支持的部分，保留适用范围与时区；引用不等于官方确认，不当成个人经历。"
            note += " 对方要官网，原样附上资料里给出的主页地址，不推测其他链接。" if homepage else " 别照念网址。"
            if not evidence_ledger.web_searched:
                note += " 不声称刚刚亲自搜索过。"
        elif evidence_ledger.web_quality == "conflict":
            note += " 资料与已知归属冲突，不使用该说法。"
        elif evidence_ledger.web_quality == "budget":
            note += " 本轮剩余时间不足，没有发出查询。说明还没核实，可以请对方稍后重试。"
        elif evidence_ledger.web_state != "not_requested" or search_status in {"needs_entity", "needs_detail"}:
            status = "not_delivered" if evidence_ledger.has_web_research else search_status
            note += " " + search_observation_line(status)
            if evidence_ledger.web_searched:
                note += " 可说查过但未核实，不能说搜到了结论。"
            note += " 群里若有相关说法，明确归给群友，与网页结论分开。没有线索时只追问一个必要信息。"
        if images:
            note += (" 问图中动画角色或物品时，若视觉特征吻合，直接用“看着像…”说出对应图的候选和依据。"
                     "不认真人，不猜新名字，不把排除项或别图的线索当答案。")
        return note

    return {(web, images): delivery_note(web=web, images=images)
            for web in (False, True) for images in (False, True)}


def sync_delivery(evidence_ledger: EvidenceLedger, delivered: list[str],
                  image_labels: dict[str, str], web: bool) -> None:
    evidence_ledger.image_research_used = bool(delivered)
    evidence_ledger.delivered_image_candidates = list(dict.fromkeys(
        image_labels[k] for k in delivered if k in image_labels
    ))
    if not delivered and "image_research" in evidence_ledger.evidence_sources:
        evidence_ledger.evidence_sources.remove("image_research")
    elif delivered and "image_research" not in evidence_ledger.evidence_sources:
        evidence_ledger.evidence_sources.append("image_research")
    evidence_ledger.has_web_research = web
    evidence_ledger.evidence_sources = [
        source for source in evidence_ledger.evidence_sources if source != "web_research"
    ]
    if web:
        evidence_ledger.evidence_sources.append("web_research")


def web_violations(
    text: str, ledger: EvidenceLedger, focus: GroupFocus, kept: list[int], rules: GatesConfig, observation: str,
) -> list[str]:
    """Bound public claims to the actual web payload, separately from room timestamps."""
    if ledger.web_state == "not_requested":
        return []
    delivered = ledger.has_web_research
    if re.search(rules.web_official_assert, text) and (
        not delivered or (ledger.web_quality != "official_source"
                          and not re.search(rules.web_official_assert, observation))
    ):
        return ["web:official"]
    if not (focus.time_topic or re.search(rules.web_schedule, ledger.search_entity)):
        return []
    if (not delivered and any(i in focus.clocks for i in kept)
            and re.search(rules.web_uncertainty, text) and not re.sub(rules.web_empty_reply, "", text)):
        return ["web:local_context"]
    for sentence in re.split(r"[。！？!?\n]", text):
        local = (re.search(rules.web_local_attribution, sentence)
                 and not re.search(rules.web_official_assert, sentence))
        for clock in re.findall(rules.group_clock, sentence):
            if local and any(focus.clocks.get(i) == clock for i in kept):
                continue
            if not delivered or clock not in observation:
                return ["web:time"]
    return []


def web_replacement(ledger: EvidenceLedger, focus: GroupFocus, kept: list[int], rules: GatesConfig) -> str:
    if focus.time_topic and any(i in focus.clocks for i in kept):
        local = group_replacement(focus, kept, rules)
        return "网页上没核实到准信。" + local if ledger.web_searched and not ledger.has_web_research else local
    if ledger.web_state == "not_delivered":
        return "具体内容我这边还确认不了，先不报细节啦。"
    if ledger.web_quality == "conflict":
        return "这条说法和我知道的对不上，先别当成准信呀。"
    if ledger.search_status in {"timeout", "unavailable", "client_error"}:
        return "这次没能核实到，晚点再试试吧。"
    if ledger.has_web_research:
        return "资料还不能证明这点，我先不下结论啦。"
    return safe_replacement(["web"])
