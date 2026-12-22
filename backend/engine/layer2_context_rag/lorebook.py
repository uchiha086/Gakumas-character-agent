"""Stage- and flag-gated Lorebook retriever (Phase 1A exact/alias trigger matching)."""

from __future__ import annotations

from backend.engine.shared.config import LorebookBudgetConfig
from backend.engine.shared.models import (
    STAGE_ORDER,
    CharacterState,
    Lorebook,
    LorebookEntry,
)

_STAGE_RANK = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}


class LorebookRetriever:
    def __init__(self, config: LorebookBudgetConfig) -> None:
        self._config = config

    def update_config(self, config: LorebookBudgetConfig) -> None:
        self._config = config

    def retrieve(
        self,
        *,
        lorebook: Lorebook,
        state: CharacterState,
        query: str,
        exact: bool = False,
    ) -> list[LorebookEntry]:
        if not query.strip():
            return []
        haystack = query if self._config.case_sensitive else query.lower()
        current_stage_rank = _STAGE_RANK.get(state.relationship_stage, 0)

        hits: list[LorebookEntry] = []
        for entry in lorebook.entries:
            if not entry.enabled:
                continue
            if exact or self._config.respect_stage_gates:
                req_rank = _STAGE_RANK.get(entry.min_relationship_stage, 0)
                if current_stage_rank < req_rank:
                    continue
                if any(not bool(state.custom_flags.get(flag)) for flag in entry.required_flags):
                    continue
            matched = False
            for trigger in ([entry.title, *entry.triggers] if exact else entry.triggers):
                needle = trigger if self._config.case_sensitive else trigger.lower()
                if needle and (needle == haystack if exact else needle in haystack):
                    matched = True
                    break
            if matched:
                hits.append(entry)

        hits.sort(key=lambda e: (-e.priority, e.id))
        return hits[: self._config.max_entries]
