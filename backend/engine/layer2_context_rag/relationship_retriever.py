"""Layer 2 pure-engine Structured Relationship Retriever & canon-hit filter.

Matches target_name and >=2-char aliases independently of Lorebook max_entries,
respects stage/flag gates, and filters unrelated dramatic canon episodes when the
user asks a relationship-origin or familiarity question.
"""

from __future__ import annotations

from backend.engine.shared.config import RelationshipsBudgetConfig
from backend.engine.shared.models import (
    STAGE_ORDER,
    CanonEpisode,
    CharacterState,
    RelationshipEntry,
    RelationshipsPack,
)

_STAGE_RANK = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}


def _candidate_terms(entry: RelationshipEntry) -> list[str]:
    raw_terms = [entry.target_name, *entry.aliases]
    terms: list[str] = []
    seen: set[str] = set()
    for t in raw_terms:
        s = t.strip()
        # Guard against 1-char false substring hits (e.g. "燕" matching "燕子", "广" matching "广场")
        if len(s) < 2 or s in seen:
            continue
        seen.add(s)
        terms.append(s)
    return terms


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

        haystack = query if self._config.case_sensitive else query.lower()
        current_stage_rank = _STAGE_RANK.get(state.relationship_stage, 0)

        hits: list[tuple[int, int, str, RelationshipEntry]] = []
        for entry in pack.entries:
            if not entry.enabled:
                continue
            if self._config.respect_stage_gates:
                req_rank = _STAGE_RANK.get(entry.min_relationship_stage, 0)
                if current_stage_rank < req_rank:
                    continue
                if any(not bool(state.custom_flags.get(flag)) for flag in entry.required_flags):
                    continue

            best_len = 0
            for term in _candidate_terms(entry):
                needle = term if self._config.case_sensitive else term.lower()
                if needle in haystack and len(needle) > best_len:
                    best_len = len(needle)
            if best_len > 0:
                hits.append((best_len, entry.priority, entry.id, entry))

        hits.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return [item[3] for item in hits[: self._config.max_entries]]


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
            match_terms.add(term.lower())
    if not match_terms:
        return canon_hits

    filtered: list[CanonEpisode] = []
    for ep in canon_hits:
        blob = " ".join([ep.title, ep.summary, *ep.participants, *ep.entities]).lower()
        if any(t in blob for t in match_terms):
            filtered.append(ep)
            if len(filtered) >= max_supporting:
                break
    return filtered
