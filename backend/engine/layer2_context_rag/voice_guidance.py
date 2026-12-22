"""Layer 2 pure-engine Voice & Pragmatics Guidance Engine.

Selects the best learned situational acting policy + audience register for the
current turn by reusing the Layer 1 query vector (zero duplicate embedding cost),
and deterministically falls back to the casual_idle policy so voice guidance is
never empty.
"""

from __future__ import annotations

from backend.engine.shared.config import VoiceGuidanceConfig
from backend.engine.shared.models import (
    AudienceRegister,
    CharacterState,
    GroupContext,
    RelationshipEntry,
    VoiceGuidancePlan,
    VoicePolicy,
)
from backend.engine.shared.protocols import EmbeddingProviderProtocol, VoiceModelStoreProtocol


def _infer_audience_key(
    *,
    group_context: GroupContext | None,
    relationship_hits: list[RelationshipEntry],
    registers: dict[str, AudienceRegister],
) -> str:
    if not registers:
        return ""
    if group_context is not None and group_context.mode == "group":
        speaker = group_context.speaker_name or ""
        if speaker:
            for reg_key, reg in registers.items():
                if reg.match_speaker_keywords and any(k in speaker for k in reg.match_speaker_keywords):
                    return reg_key
        if "group_public" in registers:
            return "group_public"
    for rel in relationship_hits:
        rel_blob = f"{rel.relation_type} {rel.affiliation}"
        for reg_key, reg in registers.items():
            if reg.match_relation_keywords and any(k in rel_blob for k in reg.match_relation_keywords):
                return reg_key
    # Default to the first register declaring speaker keywords (primary counterpart), else first key
    for reg_key, reg in registers.items():
        if reg.match_speaker_keywords:
            return reg_key
    return next(iter(registers))


def _format_director_cue(policy: VoicePolicy) -> str:
    beats = " → ".join(policy.acting_beats)
    lo, hi = policy.target_chars_range[0], policy.target_chars_range[-1]
    parts = [
        f"情境：{policy.label}",
        f"节奏目标：{policy.target_sentences}（建议 {lo}~{hi} 字，短碎留白优先）",
        f"演技拍子：{beats}",
    ]
    if policy.sentence_patterns:
        parts.append("可用口语起手/句式：" + " / ".join(policy.sentence_patterns[:3]))
    if policy.avoid_patterns:
        parts.append("本情境忌讳：" + "；".join(policy.avoid_patterns[:3]))
    return "\n".join(parts)


class VoiceGuidanceEngine:
    def __init__(
        self,
        *,
        config: VoiceGuidanceConfig,
        voice_store: VoiceModelStoreProtocol,
        embedding_provider: EmbeddingProviderProtocol | None = None,
    ) -> None:
        self._config = config
        self._store = voice_store
        self._embed = embedding_provider

    def update_config(self, config: VoiceGuidanceConfig) -> None:
        self._config = config

    async def plan_turn(
        self,
        *,
        character_id: str,
        state: CharacterState,
        query: str,
        group_context: GroupContext | None = None,
        relationship_hits: list[RelationshipEntry] | None = None,
        precomputed_query_vector: list[float] | None = None,
    ) -> VoiceGuidancePlan | None:
        if not self._config.enabled:
            return None

        await self._store.ensure_indexed(character_id)
        pack = self._store.get_pack(character_id)
        active = [p for p in pack.policies if p.enabled]
        if not active:
            return None

        fallback_pol = next((p for p in active if p.is_fallback), active[0])
        chosen: VoicePolicy | None = None

        # High-priority lexical match (fast exact trigger for relationship / meme / praise cues)
        lex_ids = await self._store.search_policy_lexical(character_id, query, top_k=6)
        lex_rank_map = {pid: idx + 1 for idx, pid in enumerate(lex_ids)}

        q_vec = precomputed_query_vector
        if q_vec is None and self._embed is not None and query.strip():
            q_vec = await self._embed.embed_query(query)

        if q_vec:
            vec_candidates = await self._store.search_policy_vectors(
                character_id, q_vec, top_k=len(active)
            )
            vec_rank_map = {pol.id: idx + 1 for idx, (pol, _) in enumerate(vec_candidates)}
            rrf_k = self._config.rrf_k
            sem_thr = self._config.min_semantic_similarity
            lex_floor = self._config.lexical_min_cosine_floor

            best_score = -1.0
            for pol, raw_cos in vec_candidates:
                lex_rank = lex_rank_map.get(pol.id)
                passed_vec = raw_cos >= sem_thr
                passed_lex = lex_rank is not None and raw_cos >= lex_floor
                if not (passed_vec or passed_lex):
                    continue
                score = 1.0 / (rrf_k + vec_rank_map[pol.id])
                if lex_rank is not None:
                    score += 1.4 / (rrf_k + lex_rank)
                if score > best_score:
                    best_score = score
                    chosen = pol
        elif lex_ids:
            pol_map = {p.id: p for p in active}
            chosen = pol_map.get(lex_ids[0])

        # Prefer relationship_question when explicit relationship card matched & no meme triggered
        if chosen is None:
            chosen = fallback_pol

        rel_list = relationship_hits or []
        aud_key = _infer_audience_key(
            group_context=group_context,
            relationship_hits=rel_list,
            registers=pack.audience_registers,
        )
        aud_reg = pack.audience_registers.get(aud_key)
        aud_cue = aud_reg.style_cue if aud_reg is not None else ""

        return VoiceGuidancePlan(
            policy=chosen,
            audience_key=aud_key,
            audience_cue=aud_cue,
            director_cue=_format_director_cue(chosen),
            demo_pairs=chosen.dialogue_pairs[: self._config.max_demo_pairs],
            contrastive_examples=chosen.contrastive_examples[:2],
            voice_fingerprint=pack.voice_fingerprint,
        )
