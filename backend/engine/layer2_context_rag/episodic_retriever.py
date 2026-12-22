"""Layer 2 Hybrid Episodic Retriever: pure-cosine admission + RRF fusion + weighted rerank.

Honors v2.1 invariants:
  - Reuses Layer 1 precomputed query vector & vector candidates (zero duplicate compute).
  - Stage 1 admission uses PURE semantic similarity (or BM25 exact hit + cosine floor).
    Never mixes recency/importance into admission.
  - Stage 2 ranks admitted items using normalized RRF + recency + importance.
"""

from __future__ import annotations

import math
from datetime import datetime

from backend.engine.shared.config import EpisodicRagConfig
from backend.engine.shared.models import (
    EpisodicMemory,
    MemorySnippet,
    RagHitTrace,
    RagRetrievalMetrics,
    utc_now,
)
from backend.engine.shared.protocols import EmbeddingProviderProtocol, MemoryStoreProtocol


def _recency_score(created_at: datetime, now: datetime) -> float:
    age_days = max(0.0, (now - created_at).total_seconds() / 86400.0)
    # Smooth half-life decay (~30 days -> 0.5)
    return math.exp(-age_days / 43.28)


class HybridEpisodicRetriever:
    def __init__(
        self,
        *,
        config: EpisodicRagConfig,
        memory_store: MemoryStoreProtocol,
        embedding_provider: EmbeddingProviderProtocol | None = None,
    ) -> None:
        self._config = config
        self._store = memory_store
        self._embed = embedding_provider

    def update_config(self, config: EpisodicRagConfig) -> None:
        self._config = config

    async def retrieve_with_metrics(
        self,
        *,
        character_id: str,
        session_id: str,
        query: str,
        top_k: int | None = None,
        lorebook_hits: list[str] | None = None,
        precomputed_query_vector: list[float] | None = None,
        precomputed_vector_candidates: list[tuple[EpisodicMemory, float]] | None = None,
        now: datetime | None = None,
        speaker_id: str = "default",
    ) -> tuple[list[MemorySnippet], RagRetrievalMetrics]:
        current = now or utc_now()
        limit = top_k if top_k is not None else self._config.top_k

        vec_candidates = precomputed_vector_candidates
        if vec_candidates is None:
            q_vec = precomputed_query_vector
            if q_vec is None and self._embed is not None:
                q_vec = await self._embed.embed_query(query)
            if q_vec:
                vec_candidates = await self._store.search_episodic_vectors(
                    character_id, session_id, q_vec, top_k=30, now=current, speaker_id=speaker_id
                )
            else:
                vec_candidates = []

        bm25_ids = await self._store.search_episodic_bm25(
            character_id, session_id, query, top_k=10, now=current, speaker_id=speaker_id
        )
        bm25_rank_map = {mid: idx + 1 for idx, mid in enumerate(bm25_ids)}
        vec_rank_map = {mem.id: idx + 1 for idx, (mem, _) in enumerate(vec_candidates)}
        mem_map: dict[str, EpisodicMemory] = {mem.id: mem for mem, _ in vec_candidates}
        cos_map: dict[str, float] = {mem.id: cos for mem, cos in vec_candidates}

        top1_cosine = vec_candidates[0][1] if vec_candidates else 0.0
        sem_thr = self._config.min_semantic_similarity
        bm25_floor = self._config.bm25_min_cosine_floor
        rrf_k = self._config.rrf_k
        max_rrf = 2.0 / (rrf_k + 1)
        weights = self._config.scoring_weights

        admitted: list[tuple[float, MemorySnippet, RagHitTrace]] = []
        dropped = 0
        for mid, mem in mem_map.items():
            if mem.expired_at(current) or not mem.visible_to(speaker_id):
                continue
            raw_cos = cos_map[mid]
            bm_rank = bm25_rank_map.get(mid)
            # Stage 1: pure-cosine admission gate
            passed_vec = raw_cos >= sem_thr
            short_exact = (2 <= len(query) <= self._config.short_query_chars
                           and (query in mem.content or query in mem.entities))
            floor = self._config.short_exact_cosine_floor if short_exact else bm25_floor
            passed_bm25 = bm_rank is not None and raw_cos >= floor
            if not (passed_vec or passed_bm25):
                dropped += 1
                continue

            # Stage 2: RRF fusion (normalized to [0, 1]) + weighted rerank
            rrf_raw = 1.0 / (rrf_k + vec_rank_map[mid])
            if bm_rank is not None:
                rrf_raw += 1.0 / (rrf_k + bm_rank)
            rrf_norm = rrf_raw / max_rrf if max_rrf > 0 else 0.0
            recency = _recency_score(mem.created_at, current)
            final_score = (
                weights.relevance_rrf * rrf_norm
                + weights.recency * recency
                + weights.importance * mem.importance
            )
            snippet = MemorySnippet(
                memory_id=mid,
                content=mem.content,
                event_date=mem.event_date,
                raw_cosine=round(raw_cos, 4),
                bm25_rank=bm_rank,
                score=round(final_score, 4),
                importance=mem.importance,
                created_at=mem.created_at,
            )
            trace = RagHitTrace(
                memory_id=mid,
                raw_cosine=round(raw_cos, 4),
                bm25_rank=bm_rank,
                score=round(final_score, 4),
            )
            admitted.append((final_score, snippet, trace))

        admitted.sort(key=lambda item: item[0], reverse=True)
        picked = admitted[:limit]
        metrics = RagRetrievalMetrics(
            lorebook_hits=list(lorebook_hits or []),
            bm25_hits=bm25_ids,
            embedding_top1_cosine=round(top1_cosine, 4),
            fusion_method=self._config.fusion_method,
            episodic_hits=[t for _, _, t in picked],
            dropped_below_threshold=dropped,
        )
        return [s for _, s, _ in picked], metrics
