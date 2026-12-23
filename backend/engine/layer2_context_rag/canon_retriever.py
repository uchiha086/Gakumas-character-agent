"""Layer 2 pure-engine read-only Canon Story Semantic Retriever.

Reuses Layer 1 precomputed query vector (zero duplicate embedding latency),
applies pure-cosine admission (+ lexical overlap floor), stage/flag gating,
and RRF fusion with priority tie-break. Never writes to session SQLite.
"""

from __future__ import annotations

from backend.engine.shared.config import CanonStoryRagConfig
from backend.engine.shared.models import (
    STAGE_ORDER,
    CanonEpisode,
    CanonHitTrace,
    CharacterState,
)
from backend.engine.shared.protocols import CanonStoreProtocol, EmbeddingProviderProtocol

_STAGE_RANK = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}


class CanonStoryRetriever:
    def __init__(
        self,
        *,
        config: CanonStoryRagConfig,
        canon_store: CanonStoreProtocol,
        embedding_provider: EmbeddingProviderProtocol | None = None,
    ) -> None:
        self._config = config
        self._store = canon_store
        self._embed = embedding_provider

    def update_config(self, config: CanonStoryRagConfig) -> None:
        self._config = config

    async def retrieve_with_metrics(
        self,
        *,
        character_id: str,
        state: CharacterState,
        query: str,
        precomputed_query_vector: list[float] | None = None,
    ) -> tuple[list[CanonEpisode], list[CanonHitTrace]]:
        if not self._config.enabled or not query.strip():
            return [], []

        q_vec = precomputed_query_vector
        if q_vec is None and self._embed is not None:
            q_vec = await self._embed.embed_query(query)
        if not q_vec:
            return [], []

        vec_candidates = await self._store.search_canon_vectors(
            character_id, q_vec, top_k=20
        )
        if not vec_candidates:
            return [], []

        lex_ids = await self._store.search_canon_lexical(character_id, query, top_k=10)
        lex_rank_map = {eid: idx + 1 for idx, eid in enumerate(lex_ids)}
        vec_rank_map = {ep.id: idx + 1 for idx, (ep, _) in enumerate(vec_candidates)}
        current_stage_rank = _STAGE_RANK.get(state.relationship_stage, 0)

        sem_thr = self._config.min_semantic_similarity
        lex_floor = self._config.lexical_min_cosine_floor
        rrf_k = self._config.rrf_k
        max_rrf = 2.0 / (rrf_k + 1)

        admitted: list[tuple[float, int, CanonEpisode, CanonHitTrace]] = []
        for ep, raw_cos in vec_candidates:
            if not ep.enabled:
                continue
            if self._config.respect_stage_gates and self._config.knowledge_stage_gate_enabled:
                req_rank = _STAGE_RANK.get(ep.min_relationship_stage, 0)
                if current_stage_rank < req_rank:
                    continue
            if self._config.respect_flag_gates and any(
                not bool(state.custom_flags.get(flag)) for flag in ep.required_flags
            ):
                continue

            lex_rank = lex_rank_map.get(ep.id)
            passed_vec = raw_cos >= sem_thr
            passed_lex = lex_rank is not None and raw_cos >= lex_floor
            if not (passed_vec or passed_lex):
                continue

            rrf_raw = 1.0 / (rrf_k + vec_rank_map[ep.id])
            if lex_rank is not None:
                rrf_raw += 1.0 / (rrf_k + lex_rank)
            score = rrf_raw / max_rrf if max_rrf > 0 else 0.0
            trace = CanonHitTrace(
                episode_id=ep.id,
                story_id=ep.story_id,
                title=ep.title,
                raw_cosine=round(raw_cos, 4),
                lexical_rank=lex_rank,
                score=round(score, 4),
            )
            admitted.append((score, ep.priority, ep, trace))

        admitted.sort(key=lambda item: (-item[0], -item[1], item[2].id))
        picked = admitted[: self._config.top_k]
        return [item[2] for item in picked], [item[3] for item in picked]
