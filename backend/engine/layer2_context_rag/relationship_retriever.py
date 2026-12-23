"""Layer 2 pure-engine Structured Relationship Retriever & canon-hit filter.

Features:
  - CJK Simplified/Traditional/Japanese Kanji normalization so queries match
    regardless of glyph variant (e.g. "美铃" <-> "美鈴", "筱泽" <-> "篠澤").
  - Exact matching over target_name and >=2-char aliases independently of Lorebook.
  - Lightweight 2-char surname fuzzy fallback for typos / homophone nicknames.
  - Stage/flag gating and canon-hit filtering on relationship-origin queries.
"""

from __future__ import annotations

import re

from backend.engine.shared.config import RelationshipsBudgetConfig
from backend.engine.shared.models import (
    STAGE_ORDER,
    CanonEpisode,
    CharacterState,
    RelationshipEntry,
    RelationshipsPack,
)
from backend.engine.shared.text_utils import CJK_VARIANT_TABLE

_STAGE_RANK = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}

# Common JP/Traditional Kanji -> Simplified Chinese normalization for robust matching
_CJK_NORM_TABLE = CJK_VARIANT_TABLE

_CJK_SURNAME_RE = re.compile(r"^[\u4e00-\u9fff]{2}")
_ASCII_TERM_RE = re.compile(r"^[a-z0-9_-]+$", re.IGNORECASE)


def _normalize_text(text: str, *, case_sensitive: bool = False) -> str:
    norm = text.translate(_CJK_NORM_TABLE)
    return norm if case_sensitive else norm.lower()


def _term_matches(needle: str, haystack: str, *, case_sensitive: bool = False) -> bool:
    if _ASCII_TERM_RE.match(needle):
        flags = 0 if case_sensitive else re.IGNORECASE
        return re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", haystack, flags) is not None
    return needle in haystack


def _nonneg_contains(needle: str, text: str, *, case_sensitive: bool = False) -> bool:
    """Substring match ignoring negated occurrences like 非同学 / 不同班."""
    if not needle or not text:
        return False
    n = _normalize_text(needle, case_sensitive=case_sensitive)
    t = _normalize_text(text, case_sensitive=case_sensitive)
    for m in re.finditer(re.escape(n), t):
        if m.start() == 0 or t[m.start() - 1] not in ("非", "不"):
            return True
    return False


def _candidate_terms(entry: RelationshipEntry) -> list[str]:
    raw_terms = [entry.target_name, *entry.aliases, *entry.signature_phrases]
    terms: list[str] = []
    seen: set[str] = set()
    for t in raw_terms:
        s = t.strip()
        if len(s) < 2 or s in seen:
            continue
        seen.add(s)
        terms.append(s)
    return terms


def matched_signature_phrase(
    entry: RelationshipEntry,
    query: str,
    *,
    case_sensitive: bool = False,
) -> str | None:
    """Return the longest signature_phrase matched inside query, or None."""
    if not entry.signature_phrases or not query.strip():
        return None
    haystack = _normalize_text(query, case_sensitive=case_sensitive)
    best_raw: str | None = None
    best_len = 0
    for phrase in entry.signature_phrases:
        raw = phrase.strip()
        if len(raw) < 2:
            continue
        needle = _normalize_text(raw, case_sensitive=case_sensitive)
        if _term_matches(needle, haystack, case_sensitive=case_sensitive) and len(needle) > best_len:
            best_len = len(needle)
            best_raw = raw
    return best_raw


def _is_eligible(
    entry: RelationshipEntry,
    state: CharacterState,
    respect_stage_gates: bool,
    respect_flag_gates: bool = True,
) -> bool:
    if not entry.enabled:
        return False
    if respect_stage_gates:
        current_stage_rank = _STAGE_RANK.get(state.relationship_stage, 0)
        req_rank = _STAGE_RANK.get(entry.min_relationship_stage, 0)
        if current_stage_rank < req_rank:
            return False
    if respect_flag_gates and any(
        not bool(state.custom_flags.get(flag)) for flag in entry.required_flags
    ):
        return False
    return True


_ROLE_NAME_SUFFIXES = (
    "前辈", "学园长", "园长", "社长", "会长", "老师", "同学",
    "先生", "小姐", "校长", "理事长", "代表", "主任", "班长",
)
_NON_SURNAME_PREFIXES = frozenset(
    {"打工", "兼职", "学园", "学園", "偶像", "校园", "学生会"}
)


def _extract_surname(target_name: str) -> str:
    """Return 2-char CJK surname only for person-name-like strings, never job/role labels."""
    norm = _normalize_text(target_name.strip(), case_sensitive=False)
    if not (3 <= len(norm) <= 4) or not _CJK_SURNAME_RE.match(norm):
        return ""
    if norm.endswith(_ROLE_NAME_SUFFIXES) or norm[:2] in _NON_SURNAME_PREFIXES:
        return ""
    return norm[:2]


class RelationshipRetriever:
    def __init__(self, config: RelationshipsBudgetConfig) -> None:
        self._config = config

    def update_config(self, config: RelationshipsBudgetConfig) -> None:
        self._config = config

    def retrieve(
        self,
        *,
        pack: RelationshipsPack,
        state: CharacterState,
        query: str,
    ) -> list[RelationshipEntry]:
        if not self._config.enabled or not pack.entries or not query.strip():
            return []

        haystack = _normalize_text(query, case_sensitive=self._config.case_sensitive)
        hits: list[tuple[int, int, str, RelationshipEntry]] = []
        for entry in pack.entries:
            if not _is_eligible(entry, state, self._config.respect_stage_gates and self._config.knowledge_stage_gate_enabled, self._config.respect_flag_gates):
                continue
            best_len = 0
            for term in _candidate_terms(entry):
                needle = _normalize_text(term, case_sensitive=self._config.case_sensitive)
                if _term_matches(needle, haystack, case_sensitive=self._config.case_sensitive) and len(needle) > best_len:
                    best_len = len(needle)
            if best_len > 0:
                hits.append((best_len, entry.priority, entry.id, entry))

        hits.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return [item[3] for item in hits[: self._config.max_entries]]

    def retrieve_with_hints(
        self,
        *,
        pack: RelationshipsPack,
        state: CharacterState,
        query: str,
    ) -> tuple[list[RelationshipEntry], list[RelationshipEntry]]:
        """Return (exact_hits, fuzzy_surname_hints) with CJK normalization."""
        exact_hits = self.retrieve(pack=pack, state=state, query=query)
        if not self._config.enabled or not pack.entries or not query.strip():
            return exact_hits, []

        remaining = self._config.max_entries - len(exact_hits)
        if remaining <= 0:
            return exact_hits, []

        haystack = _normalize_text(query, case_sensitive=self._config.case_sensitive)
        exact_ids = {e.id for e in exact_hits}
        # A person card matched via alias (e.g. target_name="学园长", alias="十王邦夫")
        # still covers that surname, so same-surname relatives are NOT "user typos".
        covered_surnames = {
            sn
            for e in exact_hits
            for term in [e.target_name, *e.aliases]
            if (sn := _extract_surname(term))
        }

        fuzzy: list[tuple[int, str, RelationshipEntry]] = []
        for entry in pack.entries:
            if entry.id in exact_ids or not _is_eligible(entry, state, self._config.respect_stage_gates and self._config.knowledge_stage_gate_enabled, self._config.respect_flag_gates):
                continue
            surname = _extract_surname(entry.target_name)
            if not surname or surname in covered_surnames:
                continue
            if surname in haystack:
                fuzzy.append((entry.priority, entry.id, entry))

        fuzzy.sort(key=lambda item: (-item[0], item[1]))
        return exact_hits, [item[2] for item in fuzzy[:remaining]]

    def retrieve_supplements(
        self,
        *,
        pack: RelationshipsPack,
        state: CharacterState,
        query: str,
        context_text: str = "",
        exclude_ids: set[str] | None = None,
        max_supplements: int | None = None,
    ) -> list[RelationshipEntry]:
        """Collective/social-circle supplement cards (grounding stance material).

        Only runs when the query itself raises a social-circle collective topic
        (configured group_role_terms). Candidates come from non-negated role
        matches in relation_type/affiliation plus entity bridging from already
        retrieved trusted facts (lorebook / canon / world canon text).
        """
        cap = self._config.supplement_max_entries if max_supplements is None else max_supplements
        if not self._config.enabled or not self._config.supplement_enabled or cap <= 0:
            return []
        if not pack.entries or not query.strip():
            return []

        cs = self._config.case_sensitive
        q_norm = _normalize_text(query, case_sensitive=cs)
        active_terms = [
            t.strip()
            for t in self._config.group_role_terms
            if t and t.strip() and _nonneg_contains(t.strip(), q_norm, case_sensitive=cs)
        ]
        if not active_terms:
            return []

        ctx_norm = _normalize_text(context_text, case_sensitive=cs)
        excluded = exclude_ids or set()
        scored: list[tuple[float, int, str, RelationshipEntry]] = []
        for entry in pack.entries:
            if entry.id in excluded or not _is_eligible(
                entry,
                state,
                self._config.respect_stage_gates and self._config.knowledge_stage_gate_enabled,
                self._config.respect_flag_gates,
            ):
                continue
            vibe = (entry.attitude_and_vibe or "").strip()
            if len(vibe) < 25 or vibe.startswith("证据不足"):
                continue
            rel_type_norm = _normalize_text(entry.relation_type or "", case_sensitive=cs)
            affil_norm = _normalize_text(entry.affiliation or "", case_sensitive=cs)

            group_score = 0.0
            for term in active_terms:
                if _nonneg_contains(term, rel_type_norm, case_sensitive=cs) or (
                    term != "大家" and _nonneg_contains(term, affil_norm, case_sensitive=cs)
                ):
                    group_score += 2.0 * len(term)

            identity_terms = [
                t.strip()
                for t in [entry.target_name, *entry.aliases]
                if t and len(t.strip()) >= (2 if t == entry.target_name else 3)
            ]
            bridge_hits = 0
            seen_terms: set[str] = set()
            for t in identity_terms:
                tn = _normalize_text(t, case_sensitive=cs)
                if tn and tn not in seen_terms:
                    seen_terms.add(tn)
                    if tn in ctx_norm:
                        bridge_hits += 1
            bridge_score = 10.0 * min(bridge_hits, 2)
            total = (
                group_score
                + bridge_score
                + (1.0 if len(vibe) >= 50 else 0.0)
                + (-4.0 if "交集有限" in rel_type_norm else 0.0)
            )
            if total >= 5.0:
                scored.append((total, entry.priority, entry.id, entry))

        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return [item[3] for item in scored[:cap]]


def filter_canon_hits_for_relationship_query(
    canon_hits: list[CanonEpisode],
    rel_hits: list[RelationshipEntry],
    *,
    max_supporting: int = 1,
) -> list[CanonEpisode]:
    """Keep only canon episodes referencing a matched person on origin/relationship queries."""
    if not canon_hits or not rel_hits:
        return canon_hits

    match_terms: set[str] = set()
    for rel in rel_hits:
        for term in _candidate_terms(rel):
            match_terms.add(_normalize_text(term, case_sensitive=False))
    if not match_terms:
        return canon_hits

    filtered: list[CanonEpisode] = []
    for ep in canon_hits:
        blob = _normalize_text(
            " ".join([ep.title, ep.summary, *ep.participants, *ep.entities]),
            case_sensitive=False,
        )
        if any(_term_matches(t, blob, case_sensitive=False) for t in match_terms):
            filtered.append(ep)
            if len(filtered) >= max_supporting:
                break
    return filtered
