"""Deterministic privacy-verified public anchor grounding for outbound search.

Zero-trust contract: model-proposed `plan.terms` may NEVER leave the engine unless
verbatim-grounded in a read-only pack source or an explicit public conversation turn,
and verified free of PII, peer nicknames, mentions, and sensitive/private cues.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from backend.engine.layer2_context_rag.web_retriever import is_research_text_safe
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    CanonEpisode,
    FactDecision,
    GroupContext,
    LorebookEntry,
    RetrievalPlan,
    WorldCanonPack,
    WorldCanonSelection,
)

_QUOTED_WORK_RE = re.compile(r"《([^《》\n]{2,40})》")
_QUOTED_TERM_RE = re.compile(r"「([^「」\n]{2,30})」")
_LEADING_AT_RE = re.compile(r"^\[@[^\]]+\]\s*")
_WRAPPER_QUOTES = " \t\r\n《》「」『』\"'“”‘’"
_PURE_AMOUNT_RE = re.compile(
    r"^[\d.,\s]+(?:元|块|rmb|人民币|日元|円|美元|usd|jpy|cny)?$", re.IGNORECASE
)
_SEARCH_INTENT_MODIFIERS = frozenset(
    {
        "歌词", "歌詞", "lyrics", "lyric", "原文", "原句", "完整版",
        "作词", "作曲", "作詞", "cv", "声优", "声優",
        "出处", "出典", "含义", "意思", "官方", "公式", "歌名", "曲名",
    }
)
_LYRIC_MODIFIERS = frozenset({"歌词", "歌詞", "lyrics", "lyric"})
_NORM_PUNCT_RE = re.compile(r"[\s！!？?，,。.、・「」『』《》\"'“”‘’()（）:：~～]+")
_JP_CHAR_RE = re.compile(r"[\u3040-\u30ff]")


def _norm_match(text: str) -> str:
    return _NORM_PUNCT_RE.sub("", text or "").casefold()
_GENERIC_TERMS = frozenset(
    {
        "这个",
        "那个",
        "这首",
        "那首",
        "这里",
        "那里",
        "我们",
        "你们",
        "他们",
        "她们",
        "自己",
        "角色",
        "人物",
        "剧情",
        "设定",
        "官方",
        "问题",
        "东西",
        "事情",
        "大家",
        "朋友",
        "同学",
        "个人",
        "首歌",
        "歌曲",
        "曲子",
        "音乐",
    }
)


@dataclass(frozen=True)
class GroundedAnchor:
    subject: str = ""
    from_character_pack: bool = False
    source: str = ""


def _normalize_term(raw: str) -> str:
    return (raw or "").strip(_WRAPPER_QUOTES).strip()


def _peer_names(group_context: GroupContext | None) -> list[str]:
    if group_context is None:
        return []
    names = [
        group_context.speaker_name,
        group_context.reply_to_speaker,
        *group_context.mentioned_names,
    ]
    names.extend(m.speaker_name for m in group_context.recent_messages if not m.is_self)
    return [n.strip() for n in names if n and n.strip()]


def is_safe_public_term(
    term: str,
    group_context: GroupContext | None,
    cfg: RuntimeConfig,
) -> bool:
    """Return True only if `term` is a clean, non-private, non-peer public entity candidate."""
    cand = _normalize_term(term)
    if len(cand) < 2 or len(cand) > 40:
        return False
    if "@" in cand or "＠" in cand:
        return False
    if cand in _GENERIC_TERMS or _PURE_AMOUNT_RE.fullmatch(cand):
        return False
    if not is_research_text_safe(cand, cfg):
        return False
    gates = cfg.gates
    if any(
        re.search(pat, cand)
        for pat in (
            gates.v6_sensitive,
            gates.web_interpersonal,
            gates.web_room_private,
            gates.web_gap_private,
        )
    ):
        return False
    for name in _peer_names(group_context):
        pattern = re.escape(name)
        if name.isascii() and name.isalnum():
            pattern = rf"(?<![a-z0-9]){pattern}(?![a-z0-9])"
        if re.search(pattern, cand, re.IGNORECASE):
            return False
    return True


def _extract_bracketed_title(
    text: str,
    patterns: tuple[re.Pattern[str], ...],
    group_context: GroupContext | None,
    cfg: RuntimeConfig,
) -> str:
    raw = _LEADING_AT_RE.sub("", (text or "").strip())
    if not raw:
        return ""
    for pat in patterns:
        for m in pat.finditer(raw):
            candidate = _normalize_term(m.group(1))
            if is_safe_public_term(candidate, group_context, cfg):
                return candidate
    return ""


def _build_pack_lore_canon_haystack(
    lore_hits: list[LorebookEntry],
    canon_hits: list[CanonEpisode],
) -> str:
    parts: list[str] = []
    for entry in lore_hits:
        parts.append(entry.title or "")
        parts.extend(entry.triggers or ())
        parts.append(entry.content or "")
    for ep in canon_hits:
        parts.append(ep.title or "")
        parts.append(ep.summary or "")
    return "\n".join(parts).casefold()


def _build_world_haystack(world_selection: WorldCanonSelection | None) -> str:
    if world_selection is None:
        return ""
    parts: list[str] = []
    for ent in world_selection.context_entities:
        parts.append(ent.name_zh or "")
        parts.append(ent.name_ja or "")
        parts.extend(ent.aliases or ())
    return "\n".join(parts).casefold()


def resolve_public_anchor(
    *,
    typed_question: str,
    plan: RetrievalPlan | None,
    decision: FactDecision,
    lore_hits: list[LorebookEntry],
    world_selection: WorldCanonSelection | None,
    canon_hits: list[CanonEpisode],
    linked_texts: list[str],
    quote_text: str,
    group_context: GroupContext | None,
    cfg: RuntimeConfig,
    image: bool = False,
) -> GroundedAnchor:
    """Resolve and verify a single safe public subject anchor for outbound search."""
    # Tier 1: Zero-trust verification of understanding-layer proposed `plan.terms`.
    if (
        plan is not None
        and plan.terms
        and plan.intent not in {"memory", "image"}
        and not image
    ):
        pack_lore_canon = _build_pack_lore_canon_haystack(lore_hits, canon_hits)
        pack_world = _build_world_haystack(world_selection)
        public_context = "\n".join(
            [typed_question or "", quote_text or "", *(linked_texts or ())]
        ).casefold()
        for raw_term in plan.terms:
            cand = _normalize_term(raw_term)
            if not is_safe_public_term(cand, group_context, cfg):
                continue
            folded = cand.casefold()
            if pack_lore_canon and folded in pack_lore_canon:
                return GroundedAnchor(subject=cand, from_character_pack=True, source="plan_pack")
            if pack_world and folded in pack_world:
                return GroundedAnchor(subject=cand, from_character_pack=False, source="plan_world")
            if public_context and folded in public_context:
                return GroundedAnchor(subject=cand, from_character_pack=False, source="plan_context")

    # Tier 2: Existing WorldCanon entity grounding from FactDecision.
    sources = decision.sources
    names = sources.get("user") or sources.get("quote") or []
    if not names and not image and not decision.conflicts:
        names = decision.focus
    if len(names) == 1 and is_safe_public_term(names[0], group_context, cfg):
        return GroundedAnchor(
            subject=_normalize_term(names[0]),
            from_character_pack=False,
            source="world_canon",
        )

    # Tier 3: Fallback when understanding timed out or returned empty terms.
    if not image and not decision.conflicts:
        if quote_text:
            title = _extract_bracketed_title(
                quote_text, (_QUOTED_WORK_RE, _QUOTED_TERM_RE), group_context, cfg
            )
            if title:
                return GroundedAnchor(subject=title, from_character_pack=False, source="quote_title")
        for entry in lore_hits:
            title = _extract_bracketed_title(
                entry.title or "", (_QUOTED_WORK_RE,), group_context, cfg
            )
            if title:
                return GroundedAnchor(subject=title, from_character_pack=True, source="lore_title")
        for text in reversed(linked_texts or ()):
            title = _extract_bracketed_title(
                text, (_QUOTED_WORK_RE,), group_context, cfg
            )
            if title:
                return GroundedAnchor(subject=title, from_character_pack=False, source="linked_title")

    return GroundedAnchor()


def _build_pack_keyword_haystack(
    pack: WorldCanonPack | None,
    character_name: str,
    lore_hits: list[LorebookEntry],
    world_selection: WorldCanonSelection | None,
    canon_hits: list[CanonEpisode],
) -> str:
    parts: list[str] = [
        character_name or "",
        _build_pack_lore_canon_haystack(lore_hits, canon_hits),
        _build_world_haystack(world_selection),
    ]
    if pack is not None:
        parts.extend(pack.work_aliases or ())
        for ent in pack.entities:
            parts.extend((ent.name_zh or "", ent.name_ja or "", *(ent.aliases or ())))
    return _norm_match("\n".join(parts))


def resolve_search_keywords(
    *,
    typed_question: str,
    plan: RetrievalPlan | None,
    pack: WorldCanonPack | None,
    character_name: str,
    lore_hits: list[LorebookEntry],
    world_selection: WorldCanonSelection | None,
    canon_hits: list[CanonEpisode],
    linked_texts: list[str],
    quote_text: str,
    group_context: GroupContext | None,
    cfg: RuntimeConfig,
    search_kind: str = "",
    image: bool = False,
) -> tuple[str, str]:
    """Build a zero-trust keyword query from understanding's `search_keywords`."""
    if image or plan is None or plan.intent in {"memory", "image"} or not plan.search_keywords:
        return "", ""
    pack_haystack = _build_pack_keyword_haystack(
        pack, character_name, lore_hits, world_selection, canon_hits
    )
    user_haystack = _norm_match(
        "\n".join([typed_question or "", quote_text or "", *(linked_texts or ())])
    )
    accepted: list[str] = []
    non_modifiers: list[str] = []
    seen: set[str] = set()
    for raw_kw in plan.search_keywords:
        kw = _normalize_term(raw_kw)
        if not is_safe_public_term(kw, group_context, cfg):
            continue
        is_mod = kw.casefold() in _SEARCH_INTENT_MODIFIERS
        nm = _norm_match(kw)
        if not is_mod and (len(nm) < 2 or (nm not in pack_haystack and nm not in user_haystack)):
            continue
        if nm in seen:
            continue
        seen.add(nm)
        accepted.append(kw)
        if not is_mod:
            non_modifiers.append(kw)
    if not non_modifiers:
        return "", ""
    has_jp = bool(_JP_CHAR_RE.search(typed_question or "")) or any(
        _JP_CHAR_RE.search(kw) for kw in accepted
    )
    if search_kind == "lyrics":
        work_and_char: list[str] = []
        if character_name:
            work_and_char.append(character_name)
        if pack is not None:
            work_and_char.extend(pack.work_aliases or ())
            for ent in pack.entities:
                if character_name and (
                    ent.name_zh == character_name
                    or ent.name_ja == character_name
                    or character_name in (ent.aliases or ())
                ):
                    work_and_char.extend((ent.name_zh, ent.name_ja, *(ent.aliases or ())))
        anchor_norms = {_norm_match(t) for t in work_and_char if t}
        if not any(_norm_match(kw) in anchor_norms for kw in non_modifiers):
            char_anchor = ""
            if pack is not None and character_name:
                for ent in pack.entities:
                    if ent.name_zh == character_name or character_name in (ent.aliases or ()):
                        char_anchor = ent.name_ja if has_jp and ent.name_ja else (ent.name_zh or character_name)
                        break
            if not char_anchor:
                char_anchor = character_name
            if char_anchor and is_safe_public_term(char_anchor, group_context, cfg):
                cn = _norm_match(char_anchor)
                if cn not in seen:
                    accepted.insert(0, char_anchor)
                    non_modifiers.insert(0, char_anchor)
                    seen.add(cn)
        if not any(kw.casefold() in _LYRIC_MODIFIERS for kw in accepted):
            mod = "歌詞" if has_jp else "歌词"
            accepted.append(mod)
            seen.add(_norm_match(mod))
    cap = cfg.pipeline.web_search.external_query_max_chars
    chosen: list[str] = []
    cur_len = 0
    for kw in accepted:
        add_len = len(kw) + (1 if chosen else 0)
        if cur_len + add_len > cap:
            continue
        chosen.append(kw)
        cur_len += add_len
    if not chosen:
        return "", ""
    skip_norms = {_norm_match(character_name)} if character_name else set()
    if pack is not None:
        skip_norms.update(_norm_match(a) for a in (pack.work_aliases or ()))
        for ent in pack.entities:
            if character_name and (
                ent.name_zh == character_name or character_name in (ent.aliases or ())
            ):
                skip_norms.update(_norm_match(x) for x in (ent.name_zh, ent.name_ja, *(ent.aliases or ())))
    primary = next(
        (kw for kw in non_modifiers if _norm_match(kw) not in skip_norms),
        non_modifiers[0],
    )
    return " ".join(chosen), primary


def select_linked_public_texts(
    *,
    understanding_plan: RetrievalPlan | None,
    topic_history: list[str],
    history: Sequence[object],
    is_group: bool,
) -> list[str]:
    """Extract sanitized public conversation snippets eligible for anchor grounding."""

    def _clean(raw: str) -> str:
        s = re.sub(r"^\[expr:[a-z_]+\]\s*", "", raw or "")
        s = s.split("[图片内容识别", 1)[0]
        s = re.sub(r"\[联网检索参考\].*?(?:\[/联网检索参考\]|$)", "", s, flags=re.DOTALL)
        return re.sub(r"\s+", " ", s).strip()

    out: list[str] = []
    if understanding_plan and understanding_plan.links and topic_history:
        link_set = set(understanding_plan.links)
        for row in topic_history:
            parts = row.split(" ", 2)
            if (
                len(parts) == 3
                and parts[0].isdigit()
                and int(parts[0]) in link_set
                and not parts[1].startswith("自己")
            ):
                cleaned = _clean(parts[2])
                if cleaned:
                    out.append(cleaned)
    elif not is_group:
        for hm in history[-2:]:
            if getattr(hm, "aborted", False) or getattr(hm, "role", "") == "assistant":
                continue
            cleaned = _clean(str(getattr(hm, "content", "") or ""))
            if cleaned:
                out.append(cleaned)
    return out
