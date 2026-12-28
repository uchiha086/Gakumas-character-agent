"""Scoped retrieval for lightweight public group-chat memory (P2)."""

from __future__ import annotations

from datetime import datetime

from backend.engine.shared.config import GroupMemoryConfig
from backend.engine.shared.models import GroupPublicMemory, utc_now
from backend.engine.shared.protocols import MemoryStoreProtocol


class GroupPublicMemoryRetriever:
    """Selects a few public group facts relevant to the current group message.

    Retrieval is deliberately lexical and deterministic (no embedding call):
    keyword hits win, then up to ``ambient_limit`` high-confidence facts provide
    light continuity for inside jokes / shared plans.
    """

    def __init__(
        self,
        memory_store: MemoryStoreProtocol,
        config: GroupMemoryConfig,
    ) -> None:
        self._store = memory_store
        self._config = config

    def update_config(self, config: GroupMemoryConfig) -> None:
        self._config = config

    @staticmethod
    def _matched_keywords(item: GroupPublicMemory, query_lower: str) -> int:
        seen: set[str] = set()
        matched = 0
        for raw in item.keywords:
            keyword = raw.strip().lower()
            if not keyword or keyword in seen:
                continue
            seen.add(keyword)
            if keyword in query_lower:
                matched += 1
        return matched

    async def retrieve(
        self,
        *,
        character_id: str,
        group_scope: str,
        query_text: str,
        now: datetime | None = None,
        focused: bool = False,
    ) -> list[GroupPublicMemory]:
        if not self._config.enabled or self._config.max_injected <= 0:
            return []
        if not character_id.strip() or not group_scope.strip():
            return []
        reference = now or utc_now()
        rows = await self._store.list_group_public_memories(
            character_id,
            group_scope,
            now=reference,
        )
        if not rows:
            return []
        query_lower = query_text.lower()
        scored: list[tuple[float, int, GroupPublicMemory]] = []
        for item in rows:
            effective = item.effective_confidence(
                reference,
                decay_per_day=self._config.confidence_decay_per_day,
            )
            if effective < self._config.min_inject_confidence:
                continue
            matched = self._matched_keywords(item, query_lower)
            if focused and not matched:
                continue
            age_days = max(0.0, (reference - item.updated_at).total_seconds() / 86400.0)
            recency = max(0.0, 1.0 - age_days / max(1, self._config.ttl_days))
            score = effective + recency * 0.15 + matched * 1.0
            scored.append((score, matched, item))

        if not scored:
            return []
        scored.sort(key=lambda entry: (entry[0], entry[2].updated_at), reverse=True)
        relevant = [entry for entry in scored if entry[1] > 0]
        ambient = [entry for entry in scored if entry[1] == 0][: self._config.ambient_limit]
        combined = [*relevant, *ambient]
        combined.sort(key=lambda entry: (entry[0], entry[2].updated_at), reverse=True)
        selected: list[GroupPublicMemory] = []
        used_chars = 0
        for entry in combined:
            if len(selected) >= self._config.max_injected:
                break
            item = entry[2]
            if any(
                item.content.strip() == other.content.strip()
                or (item.source_message_ids and set(item.source_message_ids) == set(other.source_message_ids)
                    and set(item.keywords).intersection(other.keywords))
                for other in selected
            ):
                continue
            cost = len(item.content) + 4
            if selected and used_chars + cost > self._config.injection_max_chars:
                continue
            selected.append(item)
            used_chars += cost
        return selected
