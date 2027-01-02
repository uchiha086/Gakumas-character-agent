"""Stage-, flag- and continuity-gated Lorebook retriever (keyword + secondary/exclude + scan depth + vector)."""

from __future__ import annotations

import math
import re

from backend.engine.shared.config import LorebookBudgetConfig
from backend.engine.shared.models import (
    STAGE_ORDER,
    CharacterState,
    Lorebook,
    LorebookEntry,
)
from backend.engine.shared.text_utils import find_nonself_possessive_owners

_STAGE_RANK = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}

# Media-level continuity tags (character-agnostic; mirrors lorebook_entry.continuity enum).
_CONTINUITY_ALIASES: dict[str, tuple[str, ...]] = {
    "manga_gold_rush": ("gold rush", "ゴールドラッシュ", "漫画", "犬束静红", "犬束", "花冈雅"),
    "four_koma": ("四格", "4コマ", "4koma", "公式四格"),
    "collab": ("联动", "联名", "collab"),
    "spinoff": ("外传", "衍生", "spinoff"),
}


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / math.sqrt(na * nb)


def compute_lore_vector_scores(
    *, query_vector: list[float] | None, entry_vectors: dict[str, list[float]]
) -> dict[str, float]:
    """Pure-cosine similarity between query vector and precomputed lore entry vectors."""
    if not query_vector or not entry_vectors:
        return {}
    return {eid: _cosine(query_vector, vec) for eid, vec in entry_vectors.items()}


class LorebookRetriever:
    def __init__(self, config: LorebookBudgetConfig) -> None:
        self._config = config

    def update_config(self, config: LorebookBudgetConfig) -> None:
        self._config = config

    def _continuity_allowed(self, entry: LorebookEntry, state: CharacterState, query: str) -> bool:
        if not getattr(self._config, "respect_continuity", False):
            return True
        continuity = getattr(entry, "continuity", "game_main")
        if not continuity or continuity == "game_main":
            return True
        if state.custom_flags.get(f"continuity_{continuity}"):
            return True
        q_lower = query.lower()
        if continuity.lower() in q_lower:
            return True
        return any(alias.lower() in q_lower for alias in _CONTINUITY_ALIASES.get(continuity, ()))

    def retrieve(
        self,
        *,
        lorebook: Lorebook,
        state: CharacterState,
        query: str,
        exact: bool = False,
        direct_text: str = "",
        context_texts: list[str] | None = None,
        vector_scores: dict[str, float] | None = None,
        self_terms: list[str] | None = None,
    ) -> list[LorebookEntry]:
        if not query.strip():
            return []
        case_sensitive = self._config.case_sensitive
        q_hay = query if case_sensitive else query.lower()
        work_query = not exact and any(term in q_hay for term in self._config.work_name_terms)
        if work_query:
            q_hay += " " + " ".join(alias for key, alias in self._config.work_aliases.items() if key in q_hay)
        current_stage_rank = _STAGE_RANK.get(state.relationship_stage, 0)
        min_chars = max(1, int(getattr(self._config, "min_trigger_chars", 2)))

        def _prep(text: str) -> str:
            return text if case_sensitive else text.lower()

        kw_hits: list[tuple[int, LorebookEntry]] = []
        explicit_vec_hits: list[tuple[float, LorebookEntry]] = []
        fallback_vec_hits: list[tuple[float, LorebookEntry]] = []
        fallback_enabled = bool(not exact and getattr(self._config, "vector_fallback_enabled", False))
        fallback_min_cos = float(getattr(self._config, "vector_fallback_min_cosine", 0.46))
        fallback_max = max(1, int(getattr(self._config, "vector_fallback_max_entries", 2)))
        for entry in lorebook.entries:
            if not entry.enabled:
                continue
            stage_gate_on = (
                self._config.respect_stage_gates
                and getattr(self._config, "knowledge_stage_gate_enabled", False)
            )
            if stage_gate_on:
                req_rank = _STAGE_RANK.get(entry.min_relationship_stage, 0)
                if current_stage_rank < req_rank:
                    continue
            if getattr(self._config, "respect_flag_gates", True) and any(
                not bool(state.custom_flags.get(flag)) for flag in entry.required_flags
            ):
                continue
            if not self._continuity_allowed(entry, state, query):
                continue
            if entry.self_profile_only and find_nonself_possessive_owners(
                query, self_terms or ()
            ):
                continue

            # Negative keys apply to the current user turn only.
            if any(
                _prep(t).strip() and _prep(t) in q_hay
                for t in getattr(entry, "exclude_triggers", []) or []
            ):
                continue

            depth = entry.scan_depth if entry.scan_depth > 0 else self._config.context_scan_depth
            window_texts = [q_hay]
            if not exact and depth > 0 and context_texts:
                window_texts.extend(t for t in context_texts[-depth:] if t.strip())
            full_hay = "\n".join(_prep(t) for t in window_texts)

            # Secondary keys narrow both primary-keyword and vectorized hits.
            if entry.secondary_triggers and not any(
                _prep(t).strip() and _prep(t) in full_hay for t in entry.secondary_triggers
            ):
                continue

            matched = False
            match_count = 0
            candidates = [entry.title, *entry.triggers]
            for trigger in candidates:
                if len(trigger.strip()) < min_chars:
                    continue
                needle = _prep(trigger)
                if not needle:
                    continue
                if exact:
                    if needle == q_hay:
                        matched = True
                        match_count = max(match_count, 1)
                        break
                elif needle in full_hay or (len(q_hay) >= 2 and q_hay in needle):
                    matched = True
                    match_count += 1

            # A generic name trigger should not suppress retrieval of a work.
            if work_query and "名字" in entry.triggers and not any(
                term in entry.title for term in self._config.work_name_terms
            ):
                continue
            if matched:
                kw_hits.append((match_count, entry))
            elif vector_scores:
                score = vector_scores.get(entry.id, 0.0)
                if entry.vectorized and score >= self._config.vector_min_cosine:
                    explicit_vec_hits.append((score, entry))
                elif fallback_enabled and not entry.vectorized and score >= fallback_min_cos:
                    fallback_vec_hits.append((score, entry))

        # Rank direct user triggers before matches in quotations, rewrites and history.
        direct = _prep(direct_text)
        kw_hits.sort(
            key=lambda item: (
                not any(
                    len(term.strip()) >= min_chars and _prep(term) in direct
                    for term in item[1].triggers
                ),
                -item[1].priority,
                -item[0],
                item[1].id,
            )
        )
        explicit_vec_hits.sort(key=lambda item: (-item[0], -item[1].priority, item[1].id))
        fallback_vec_hits.sort(key=lambda item: (-item[0], -item[1].priority, item[1].id))

        ordered_entries = [entry for _, entry in kw_hits] + [
            entry for _, entry in explicit_vec_hits
        ]
        if not kw_hits:
            ordered_entries.extend(entry for _, entry in fallback_vec_hits[:fallback_max])
        elif work_query:
            # Only supplement weak keyword hits. Don't displace a concrete work.
            works = [e for _, e in fallback_vec_hits if "《" in e.title and any(
                term in e.title for term in self._config.work_name_terms
            )]
            if not any(any(t in e.title for t in self._config.work_name_terms) for _, e in kw_hits):
                ordered_entries[:0] = works[:fallback_max]

        out: list[LorebookEntry] = []
        seen_titles: set[str] = set()
        seen_bodies: set[str] = set()
        for entry in ordered_entries:
            norm_title = re.sub(r"[\W_]+", "", entry.title.lower())
            norm_content = re.sub(r"[\W_]+", "", entry.content.lower())[:120]
            if (norm_title and norm_title in seen_titles) or (norm_content and norm_content in seen_bodies):
                continue
            if norm_title:
                seen_titles.add(norm_title)
            if norm_content:
                seen_bodies.add(norm_content)
            out.append(entry)
            if len(out) >= self._config.max_entries:
                break
        return out
