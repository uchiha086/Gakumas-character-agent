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
        current_stage_rank = _STAGE_RANK.get(state.relationship_stage, 0)
        min_chars = max(1, int(getattr(self._config, "min_trigger_chars", 2)))

        def _prep(text: str) -> str:
            return text if case_sensitive else text.lower()

        hits: list[tuple[bool, int, LorebookEntry]] = []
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
            window_texts = [query]
            if not exact and depth > 0 and context_texts:
                window_texts.extend(t for t in context_texts[-depth:] if t.strip())
            full_hay = "\n".join(_prep(t) for t in window_texts)

            # Secondary keys narrow both primary-keyword and vectorized hits.
            if entry.secondary_triggers and not any(
                _prep(t).strip() and _prep(t) in full_hay for t in entry.secondary_triggers
            ):
                continue

            matched = False
            kw_matched = False
            match_count = 0
            candidates = [entry.title, *entry.triggers] if exact else entry.triggers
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
                elif needle in full_hay:
                    matched = True
                    kw_matched = True
                    match_count += 1

            if (
                not matched
                and entry.vectorized
                and vector_scores
                and vector_scores.get(entry.id, 0.0) >= self._config.vector_min_cosine
            ):
                matched = True

            if matched:
                # Keyword/secondary matched entries always outrank vector-only semantic activations.
                hits.append((kw_matched, match_count, entry))

        # Rank direct user triggers before matches in quotations, rewrites and history.
        direct = _prep(direct_text)
        hits.sort(key=lambda item: (
            not any(len(term.strip()) >= min_chars and _prep(term) in direct for term in item[2].triggers),
            not item[0], -item[2].priority, -item[1], item[2].id,
        ))
        out: list[LorebookEntry] = []
        seen_titles: set[str] = set()
        seen_bodies: set[str] = set()
        for _kw, _cnt, entry in hits:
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
