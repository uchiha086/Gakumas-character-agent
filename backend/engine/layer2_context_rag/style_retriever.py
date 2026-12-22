"""Layer 2 pure-engine Dynamic Style Few-Shot Exemplar Retriever.

Reuses Layer 1 precomputed query vector (zero duplicate embedding latency),
applies RRF fusion over vector + lexical hits, and applies a gentle mood-gear
tie-break so retrieved voice exemplars match the character's current energy.
"""

from __future__ import annotations

from backend.engine.shared.config import StyleExemplarRagConfig
from backend.engine.shared.models import (
    CharacterState,
    StyleExemplar,
    StyleHitTrace,
)
from backend.engine.shared.protocols import EmbeddingProviderProtocol, StyleExemplarStoreProtocol


def _bigram_jaccard(a: str, b: str) -> float:
    ba = {a[i : i + 2] for i in range(max(0, len(a) - 1))}
    bb = {b[i : i + 2] for i in range(max(0, len(b) - 1))}
    if not ba or not bb:
        return 0.0
    return len(ba & bb) / len(ba | bb)


class StyleExemplarRetriever:
    def __init__(
        self,
        *,
        config: StyleExemplarRagConfig,
        style_store: StyleExemplarStoreProtocol,
        embedding_provider: EmbeddingProviderProtocol | None = None,
    ) -> None:
        self._config = config
        self._store = style_store
        self._embed = embedding_provider

    def update_config(self, config: StyleExemplarRagConfig) -> None:
        self._config = config

    async def retrieve_with_metrics(
        self,
        *,
        character_id: str,
        state: CharacterState,
        query: str,
        precomputed_query_vector: list[float] | None = None,
    ) -> tuple[list[StyleExemplar], list[StyleHitTrace]]:
        if not self._config.enabled or not query.strip():
            return [], []

        q_vec = precomputed_query_vector
        if q_vec is None and self._embed is not None:
            q_vec = await self._embed.embed_query(query)
        if not q_vec:
            return [], []

        vec_candidates = await self._store.search_style_vectors(
            character_id, q_vec, top_k=20
        )
        if not vec_candidates:
            return [], []

        lex_ids = await self._store.search_style_lexical(character_id, query, top_k=10)
        lex_rank_map = {eid: idx + 1 for idx, eid in enumerate(lex_ids)}
        vec_rank_map = {ex.id: idx + 1 for idx, (ex, _) in enumerate(vec_candidates)}

        sem_thr = self._config.min_semantic_similarity
        lex_floor = self._config.lexical_min_cosine_floor
        rrf_k = self._config.rrf_k
        max_rrf = 2.0 / (rrf_k + 1)
        preferred_gear = self._config.mood_to_gear.get(state.mood.lower(), "casual_banter")
        gear_w = self._config.gear_bonus_weight

        scored: list[tuple[float, StyleExemplar, StyleHitTrace]] = []
        for ex, raw_cos in vec_candidates:
            if not ex.enabled:
                continue
            lex_rank = lex_rank_map.get(ex.id)
            passed_vec = raw_cos >= sem_thr
            passed_lex = lex_rank is not None and raw_cos >= lex_floor
            if not (passed_vec or passed_lex):
                continue

            rrf_raw = 1.0 / (rrf_k + vec_rank_map[ex.id])
            if lex_rank is not None:
                rrf_raw += 1.0 / (rrf_k + lex_rank)
            score = rrf_raw / max_rrf if max_rrf > 0 else 0.0
            gear_bonus = 1 if ex.mood_gear == preferred_gear else 0
            trace = StyleHitTrace(
                exemplar_id=ex.id,
                story_id=ex.story_id,
                mood_gear=ex.mood_gear,
                raw_cosine=round(raw_cos, 4),
                lexical_rank=lex_rank,
                score=round(score + gear_bonus * gear_w, 4),
            )
            scored.append((score + gear_bonus * gear_w, ex, trace))

        # Greedy MMR over char-bigram Jaccard redundancy (diversifies cadence among top_k)
        pool = sorted(scored, key=lambda item: (-item[0], item[1].id))
        lam = self._config.mmr_lambda
        picked: list[tuple[float, StyleExemplar, StyleHitTrace]] = []
        while pool and len(picked) < self._config.top_k:
            def mmr_value(idx: int) -> float:
                rel = pool[idx][0]
                redundancy = max(
                    (_bigram_jaccard(pool[idx][1].zh_exemplar, p[1].zh_exemplar) for p in picked),
                    default=0.0,
                )
                return lam * rel - (1.0 - lam) * redundancy

            best_i = max(range(len(pool)), key=mmr_value)
            picked.append(pool.pop(best_i))
        return [item[1] for item in picked], [item[2] for item in picked]
