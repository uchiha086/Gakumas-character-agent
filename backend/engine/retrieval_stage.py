"""Stateless Layer 2 retrieval helpers extracted from TurnOrchestrator (Slice B4)."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from backend.engine.layer2_context_rag.canon_retriever import (
    CanonStoryRetriever,
    build_guided_selection_messages,
    is_producer_episode,
    parse_guided_selection,
    resolve_lore_linked_episodes,
)
from backend.engine.layer2_context_rag.lorebook import compute_lore_vector_scores
from backend.engine.layer2_context_rag.relationship_retriever import (
    filter_canon_hits_for_relationship_query,
)
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    CanonEpisode,
    CanonHitTrace,
    CharacterState,
    LorebookEntry,
    RelationshipEntry,
)
from backend.engine.shared.protocols import EmbeddingProviderProtocol, LLMClientProtocol
from backend.engine.shared.turn_budget import TurnDeadline


async def get_lore_vector_scores(
    *,
    cache: dict[str, tuple[str, dict[str, list[float]]]],
    character_id: str,
    entries: list[LorebookEntry],
    query_vector: list[float],
    embedder: EmbeddingProviderProtocol,
) -> dict[str, float]:
    """Compute lorebook vector scores using a per-character cache (no cross-character thrashing)."""
    cache_key = str(
        hash(
            tuple(
                (e.id, e.title, tuple(e.triggers[:12]), e.content[:160])
                for e in entries
            )
        )
    )
    cached = cache.get(character_id)
    if cached is not None and cached[0] == cache_key:
        entry_vectors = cached[1]
    else:
        texts = [
            f"{e.title}。{'、'.join(e.triggers[:12])}。{e.content[:160]}"
            for e in entries
        ]
        vecs = await embedder.embed_documents(texts)
        entry_vectors = {e.id: v for e, v in zip(entries, vecs, strict=True)}
        cache[character_id] = (cache_key, entry_vectors)
    return compute_lore_vector_scores(query_vector=query_vector, entry_vectors=entry_vectors)


async def run_canon_retrieval(
    *,
    want_canon: bool,
    canon_retriever: CanonStoryRetriever | None,
    event_match: Any | None,
    character_id: str,
    state: CharacterState,
    canon_query: str,
    query: str,
    query_vector: list[float] | None,
    focus_person_names: list[str],
    canon_pool_diag: list[dict[str, Any]],
    cfg: RuntimeConfig,
    usable: Any | None,
    typed_question: str,
    rel_hits: list[RelationshipEntry],
    fuzzy_rel_hits: list[RelationshipEntry],
    lore_hits: list[LorebookEntry],
    load_episodes: Callable[[], list[CanonEpisode]],
    owner_shared_exp_q: bool,
    dry_run_only: bool,
    llm: LLMClientProtocol,
    deadline: TurnDeadline,
) -> tuple[list[CanonEpisode], list[CanonHitTrace], str, bool]:
    """Run Layer 2 canon episode retrieval, optional v6 retry, guided selection & lore links."""
    canon_trait_hint = ""
    local_retry = False
    if not (want_canon and canon_retriever is not None):
        return [], [], canon_trait_hint, local_retry
    if event_match is not None:
        return event_match.episodes, [
            CanonHitTrace(
                episode_id=ep.id, story_id=ep.story_id, title=ep.title,
                raw_cosine=0.0, lexical_rank=None, score=0.0,
            )
            for ep in event_match.episodes
        ], canon_trait_hint, local_retry

    v6 = cfg.pipeline.understanding
    canon_cfg = cfg.pipeline.context_budget.canon_story_rag
    chits, ctraces, gs_pool_pairs = await canon_retriever.retrieve_with_pool(
        character_id=character_id,
        state=state,
        query=canon_query,
        precomputed_query_vector=None if canon_query != query else query_vector,
        focus_person_names=focus_person_names,
        pool_diag=canon_pool_diag,
    )
    if (v6.enabled and usable and usable.intent in {"canon", "followup", "correction"}
            and usable.query and re.search(cfg.gates.v6_result, typed_question)
            and not any(re.search(cfg.gates.v6_answer_result, ep.summary) for ep in chits)):
        local_retry = True
        more, traces, _ = await canon_retriever.retrieve_with_pool(
            character_id=character_id, state=state, query=f"{usable.query} 胜负 结果",
            focus_person_names=focus_person_names,
        )
        selected = [ep for ep in more if ep.split == "train"
                    and re.search(cfg.gates.v6_answer_result, ep.summary)]
        ids = {ep.id for ep in selected}
        chits = [*selected, *(ep for ep in chits if ep.id not in ids)][:canon_cfg.top_k]
        ctraces = [t for t in traces if t.episode_id in ids] + [
            t for t in ctraces if t.episode_id not in ids and t.episode_id in {ep.id for ep in chits}
        ]
    rel_origin_q = bool(
        (rel_hits or fuzzy_rel_hits)
        and re.search(cfg.gates.relationship_origin_question, query)
    )
    if rel_origin_q and chits:
        chits = filter_canon_hits_for_relationship_query(
            chits, [*rel_hits, *fuzzy_rel_hits]
        )
        kept_ids = {ep.id for ep in chits}
        ctraces = [tr for tr in ctraces if tr.episode_id in kept_ids]

    if canon_cfg.guided_selection_enabled and gs_pool_pairs and not dry_run_only:
        pool_eps = [ep for ep, _ in gs_pool_pairs]
        cos_map = {ep.id: rc for ep, rc in gs_pool_pairs}
        try:
            raw = await llm.complete_json(
                messages=build_guided_selection_messages(
                    query=query, pool=pool_eps,
                    max_picked=canon_cfg.guided_selection_max_picked,
                ),
                model=(cfg.pipeline.models.canon_selector
                       or cfg.pipeline.models.planner_and_tools),
                temperature=0.1,
                max_tokens=160,
                timeout_seconds=deadline.require(canon_cfg.guided_selection_timeout_seconds),
            )
            gs_picked, hint = parse_guided_selection(
                raw=raw, pool=pool_eps,
                max_picked=canon_cfg.guided_selection_max_picked,
            )
            if gs_picked is not None:
                if rel_origin_q and gs_picked:
                    gs_picked = filter_canon_hits_for_relationship_query(
                        gs_picked, [*rel_hits, *fuzzy_rel_hits]
                    )
                chits = gs_picked
                ctraces = [
                    CanonHitTrace(
                        episode_id=ep.id,
                        story_id=ep.story_id,
                        title=ep.title,
                        raw_cosine=round(cos_map.get(ep.id, 0.0), 4),
                        lexical_rank=None,
                        score=round(cos_map.get(ep.id, 0.0), 4),
                    )
                    for ep in chits
                ]
                canon_trait_hint = hint
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("guided_selection_failed type=%s", type(exc).__name__)
    if lore_hits and canon_cfg.lore_story_link_enabled:
        linked = resolve_lore_linked_episodes(
            lore_hits=lore_hits,
            episodes=load_episodes(),
            config=canon_cfg,
            state=state,
        )
        if linked:
            linked_ids = {ep.id for ep in linked}
            chits = (linked + [ep for ep in chits if ep.id not in linked_ids])[
                : max(canon_cfg.top_k, len(linked))
            ]
            trace_map = {tr.episode_id: tr for tr in ctraces}
            l_traces = [
                trace_map.get(ep.id)
                or CanonHitTrace(
                    episode_id=ep.id,
                    story_id=ep.story_id,
                    title=ep.title,
                    raw_cosine=0.0,
                    lexical_rank=None,
                    score=round(canon_cfg.min_semantic_similarity + 0.1, 4),
                )
                for ep in linked
            ]
            kept_ids = {ep.id for ep in chits}
            ctraces = l_traces + [
                tr for tr in ctraces if tr.episode_id in kept_ids and tr.episode_id not in linked_ids
            ]
    if owner_shared_exp_q:
        chits = [
            ep for ep in chits
            if is_producer_episode(ep, canon_cfg.producer_episode_terms)
        ]
        kept_ids = {ep.id for ep in chits}
        ctraces = [tr for tr in ctraces if tr.episode_id in kept_ids]
    return chits, ctraces, canon_trait_hint, local_retry
