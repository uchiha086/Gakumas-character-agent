"""Layer 2 pure-engine read-only Canon Story Semantic Retriever.

Reuses Layer 1/Layer 2 precomputed query vector (zero duplicate embedding latency),
applies multi-lane admission (semantic / explicit-intent / lexical-confirmed / strong-term),
stage/flag gating, and optional Guided Selection (GS) + Attribute Extraction (AE) helpers.
Never writes to session SQLite and never stores per-turn mutable state on the instance.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from functools import lru_cache
from typing import Any

from backend.engine.shared.config import CanonSceneRagConfig, CanonStoryRagConfig
from backend.engine.shared.models import (
    STAGE_ORDER,
    CanonDialogueTurn,
    CanonEpisode,
    CanonHitTrace,
    CanonLineHit,
    CanonScene,
    CanonSceneHit,
    CanonScenesPack,
    CharacterState,
    LorebookEntry,
)
from backend.engine.shared.protocols import CanonStoreProtocol, EmbeddingProviderProtocol

_STAGE_RANK = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}
_COMPACT_RE = re.compile(r"[\W_]+")
_QUESTION_MARKS = ("?", "？", "吗", "什么", "怎么", "为什么", "哪", "谁", "是不是", "有没有", "多少", "如何")
_MACRO_QUERY_RE = re.compile(
    r"主线|STEP|step|整体|脉络|阶段|分几步|怎么.{0,6}(?:走到|成长|组成|成团)|成长历程|总览|经历了哪些"
)
_STOP_QUESTION_RE = re.compile(
    r"什么|怎么|为什么|是不是|有没有|多少|怎么样|如何|一下|记得吗|当时|后来|你们|我们|这个|那个"
)


def _apply_query_synonyms(query: str, mapping: dict[str, str]) -> str:
    """Normalize colloquial query spans to canon书面 terms (longest-first), retrieval-only."""
    if not mapping:
        return query
    out = query
    for src in sorted(mapping, key=len, reverse=True):
        dst = mapping[src]
        if src and dst and src in out:
            out = out.replace(src, dst)
    return out


def _compact(text: str) -> str:
    return _COMPACT_RE.sub("", text.lower())


# Cached character n-gram sets are strictly read-only for callers.
@lru_cache(maxsize=32768)
def _content_bigrams(text: str) -> set[str]:
    cleaned = _STOP_QUESTION_RE.sub("", _compact(text))
    return {cleaned[i : i + 2] for i in range(max(0, len(cleaned) - 1))}


def should_retrieve_canon(
    *,
    config: CanonStoryRagConfig,
    has_retriever: bool,
    deflect_in_character: bool,
    is_meta_attack: bool,
    phatic: bool,
) -> bool:
    """Shared orchestrator + offline-eval gate policy: no brittle keyword pre-gate."""
    return (
        has_retriever
        and config.enabled
        and not deflect_in_character
        and not is_meta_attack
        and not phatic
    )


def passes_canon_gates(
    config: CanonStoryRagConfig, ep: CanonEpisode, state: CharacterState
) -> bool:
    if not ep.enabled:
        return False
    if config.respect_stage_gates and config.knowledge_stage_gate_enabled:
        current_stage_rank = _STAGE_RANK.get(state.relationship_stage, 0)
        req_rank = _STAGE_RANK.get(ep.min_relationship_stage, 0)
        if current_stage_rank < req_rank:
            return False
    if config.respect_flag_gates and any(
        not bool(state.custom_flags.get(flag)) for flag in ep.required_flags
    ):
        return False
    return True


def _matched_terms(ep: CanonEpisode, q_comp: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in (*ep.entities, *ep.keywords):
        t = raw.strip()
        ct = _compact(t)
        if len(ct) >= 2 and ct in q_comp and ct not in seen:
            seen.add(ct)
            out.append(t)
    return out


_STORY_REF_TOKEN_RE = re.compile(r"(?:adv|ep)_[A-Za-z0-9_-]+")


def resolve_lore_linked_episodes(
    *,
    lore_hits: list[LorebookEntry],
    episodes: list[CanonEpisode],
    config: CanonStoryRagConfig,
    state: CharacterState,
) -> list[CanonEpisode]:
    """Deterministically resolve high-confidence lorebook hits to their source canon episodes.

    Uses explicit `story_refs` plus exact `adv_...`/`ep_...` tokens cited in lore content, then
    falls back to tiny episode families (<= 4) only. Stage/flag/enabled gates still apply.
    """
    if not config.lore_story_link_enabled or config.lore_story_link_max <= 0 or not lore_hits:
        return []
    by_id = {ep.id: ep for ep in episodes}
    by_sid: dict[str, CanonEpisode] = {}
    for ep in episodes:
        by_sid.setdefault(ep.story_id, ep)

    def _resolve_ref(ref: str) -> list[CanonEpisode]:
        ref = ref.strip().strip("。，、；：`'\"")
        if not ref:
            return []
        exact = by_id.get(ref) or by_sid.get(ref)
        if exact is not None:
            return [exact]
        fam = [
            ep for ep in episodes
            if ep.story_id.startswith(ref + "_") or ep.story_id.startswith(ref + "-")
        ]
        if 1 <= len(fam) <= 4:
            return sorted(fam, key=lambda e: e.story_id)
        return []

    out: list[CanonEpisode] = []
    seen: set[str] = set()
    for entry in lore_hits:
        refs = list(entry.story_refs or [])
        refs.extend(_STORY_REF_TOKEN_RE.findall(entry.content or ""))
        for ref in refs:
            for ep in _resolve_ref(ref):
                if ep.id in seen or not passes_canon_gates(config, ep, state):
                    continue
                seen.add(ep.id)
                out.append(ep)
                if len(out) >= config.lore_story_link_max:
                    return out
    return out


def _admission_and_score(
    config: CanonStoryRagConfig,
    ep: CanonEpisode,
    raw_cos: float,
    lex_rank: int | None,
    query: str,
) -> float | None:
    """Return blended relevance score when admitted, else None. Pure and deterministic."""
    q_comp = _compact(query)
    terms = _matched_terms(ep, q_comp)
    strong_kw = any(len(_compact(t)) >= 3 for t in terms)
    explicit_intent = bool(re.search(config.canon_query_intent, query))
    char_question = bool(re.search(config.character_question_intent, query))
    intent_hit = explicit_intent or char_question
    is_question = intent_hit or any(mark in query for mark in _QUESTION_MARKS)

    meta_profile_only = bool(
        re.search(config.meta_profile_intent, query)
        and not re.search(config.plot_word_intent, query)
    )
    intent_floor = (
        config.min_semantic_similarity if meta_profile_only else config.intent_semantic_floor
    )

    passed = False
    if raw_cos >= config.min_semantic_similarity:
        passed = True
    elif intent_hit and raw_cos >= intent_floor:
        passed = True
    elif (
        raw_cos >= config.lexical_min_cosine_floor
        and terms
        and lex_rank is not None
        and lex_rank <= config.lexical_min_rank
    ):
        passed = True
    elif strong_kw and is_question and raw_cos >= config.keyword_min_cosine_floor:
        passed = True

    qb = _content_bigrams(query)
    doc_bg = _content_bigrams(ep.title + ep.summary)
    overlap_ratio = len(qb & doc_bg) / len(qb) if qb else 0.0
    if (
        not passed
        and overlap_ratio >= config.summary_overlap_min_ratio
        and raw_cos >= config.summary_overlap_min_cosine
        and is_question
    ):
        passed = True

    if not passed:
        return None

    score = raw_cos + config.summary_overlap_score_weight * overlap_ratio
    score += min(0.06, 0.015 * len(terms))
    if lex_rank is not None:
        score += max(0.0, 0.04 - 0.004 * (lex_rank - 1))
    is_macro = ep.episode_kind == "macro"
    macro_q = bool(_MACRO_QUERY_RE.search(query))
    if is_macro:
        score += config.macro_query_bonus if macro_q else -0.015
    if explicit_intent:
        score += 0.01
    return score


# Cached character n-gram sets are strictly read-only for callers.
@lru_cache(maxsize=32768)
def _char_trigrams(text: str) -> set[str]:
    compact = _compact(text)
    return {compact[i : i + 3] for i in range(max(0, len(compact) - 2))}


_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]")
_KANA_OR_ASCII_RE = re.compile(r"[A-Za-z0-9\u3040-\u30ff]")
_JP_PAREN_RE = re.compile(r"[（(]([^（）()]{1,40})[）)]")


def _is_japanese_like(text: str) -> bool:
    if _KANA_RE.search(text):
        return True
    return bool(_ASCII_WORD_RE.search(text) and not _CJK_RE.search(text))


def _scene_zh_meta(scene: CanonScene) -> str:
    return " ".join(
        [
            scene.title,
            *scene.topic_labels,
            *scene.context_keywords,
            *scene.co_speakers,
        ]
    )


def _scene_japanese_terms(scene: CanonScene) -> list[str]:
    """Extract Japanese/ASCII metadata surface forms from bilingual `context_keywords`."""
    out: list[str] = []
    seen: set[str] = set()

    def add(raw: str, *, allow_kanji_prefix: bool = False) -> None:
        raw = raw.strip()
        if not raw or len(_compact(raw)) < 2:
            return
        if not allow_kanji_prefix and not _is_japanese_like(raw):
            return
        compact = _compact(raw)
        if compact in seen:
            return
        seen.add(compact)
        out.append(raw)

    for raw in (*scene.context_keywords, *scene.co_speakers):
        add(raw)
        for match in _JP_PAREN_RE.finditer(raw):
            add(match.group(1))
            prefix = raw[: match.start()].strip()
            add(prefix, allow_kanji_prefix=True)
    return out


def _japanese_query_variants(
    query: str,
    alias_terms: list[tuple[str, str]] | None,
    *,
    max_variants: int,
) -> list[str]:
    """Generate Japanese query variants from Chinese world-canon names/aliases."""
    variants: list[str] = [query]
    seen = {_compact(query)}
    if not alias_terms:
        return variants
    matched_japanese: list[str] = []
    for raw_zh, raw_ja in alias_terms:
        zh = raw_zh.strip()
        ja = raw_ja.strip()
        if not zh or not ja or zh == ja or zh not in query:
            continue
        matched_japanese.append(ja)
        replaced = query.replace(zh, ja)
        compact = _compact(replaced)
        if compact not in seen:
            seen.add(compact)
            variants.append(replaced)
        if len(variants) >= max_variants:
            return variants
    if matched_japanese and len(variants) < max_variants:
        appended = query + " " + " ".join(dict.fromkeys(matched_japanese))
        compact = _compact(appended)
        if compact not in seen:
            seen.add(compact)
            variants.append(appended)
    return variants[:max_variants]


def _trim_scene_turns(
    scene: CanonScene,
    turns: list[CanonDialogueTurn],
    *,
    max_turns: int,
    max_chars: int,
    q_bg: set[str],
) -> list[CanonDialogueTurn]:
    if not turns:
        return []
    chosen = turns
    if max_turns > 0 and len(chosen) > max_turns:
        best_idx = 0
        best_overlap = -1
        for idx, turn in enumerate(chosen):
            overlap = len(
                q_bg & _content_bigrams(turn.speaker + turn.jp_text + (turn.zh_ref or ""))
            )
            if overlap > best_overlap:
                best_overlap = overlap
                best_idx = idx
        start = max(0, min(best_idx - max_turns // 2, len(chosen) - max_turns))
        chosen = chosen[start : start + max_turns]

    def _cost(items: list[CanonDialogueTurn]) -> int:
        return sum(
            len(t.speaker) + len(t.jp_text) + len(t.zh_ref or "") + 8 for t in items
        )

    trimmed = list(chosen)
    while len(trimmed) > 1 and _cost(trimmed) > max_chars:
        trimmed.pop()
    if trimmed and _cost(trimmed) > max_chars:
        first = trimmed[0]
        zh = first.zh_ref or ""
        remaining = max(24, max_chars - len(first.speaker) - 8)
        jp_keep = max(12, remaining // 2 if zh else remaining)
        zh_keep = max(12, remaining - jp_keep) if zh else 0
        updates: dict[str, Any] = {}
        if len(first.jp_text) > jp_keep:
            updates["jp_text"] = first.jp_text[:jp_keep] + "…"
        if zh and len(zh) > zh_keep:
            updates["zh_ref"] = zh[:zh_keep] + "…"
        if updates:
            trimmed[0] = first.model_copy(update=updates)
    return trimmed


def _scene_direct_terms(scene: CanonScene) -> list[str]:
    terms: list[str] = [scene.title]
    terms.extend(scene.topic_labels)
    terms.extend(scene.context_keywords)
    terms.extend(scene.co_speakers)
    out: list[str] = []
    seen: set[str] = set()
    for raw in terms:
        compact = _compact(raw)
        if len(compact) >= 2 and compact not in seen:
            seen.add(compact)
            out.append(raw)
    return out


class CanonStoryRetriever:
    def __init__(
        self,
        *,
        config: CanonStoryRagConfig,
        canon_store: CanonStoreProtocol,
        embedding_provider: EmbeddingProviderProtocol | None = None,
        scene_pack_loader: Callable[[str], CanonScenesPack] | None = None,
    ) -> None:
        self._config = config
        self._store = canon_store
        self._embed = embedding_provider
        self._scene_loader = scene_pack_loader

    def update_config(self, config: CanonStoryRagConfig) -> None:
        self._config = config

    def retrieve_scene_evidence(
        self,
        *,
        character_id: str,
        state: CharacterState,
        query: str,
        config: CanonSceneRagConfig,
        picked_episode_ids: list[str] | None = None,
        alias_terms: list[tuple[str, str]] | None = None,
    ) -> tuple[list[CanonSceneHit], list[CanonLineHit]]:
        """Bilingual Level-2 scene windows + Level-3 line quote lookup (no embedding call)."""
        if not config.enabled or not query.strip() or self._scene_loader is None:
            return [], []
        query = _apply_query_synonyms(query, self._config.query_synonym_map)
        try:
            pack = self._scene_loader(character_id)
        except Exception:
            return [], []
        if not pack.scenes:
            return [], []

        picked_ids = set(picked_episode_ids or [])
        q_comp = _compact(query)
        q_bg = _content_bigrams(query)
        bilingual = config.bilingual_enabled
        jp_queries = (
            _japanese_query_variants(
                query,
                alias_terms if config.alias_expansion_enabled else None,
                max_variants=config.max_japanese_query_variants,
            )
            if bilingual
            else []
        )
        q_jp_comp = "|".join(_compact(v) for v in jp_queries)
        q_tri: set[str] = set()
        for variant in jp_queries:
            q_tri |= _char_trigrams(variant)

        gated_scenes = [
            scene
            for scene in pack.scenes
            if scene.enabled and passes_canon_gates(self._config, scene, state)  # type: ignore[arg-type]
        ]
        if not gated_scenes:
            return [], []

        # Channel 1: Chinese translations + Chinese metadata.
        zh_ranked: list[tuple[float, int, CanonScene]] = []
        # Channel 2: Japanese original metadata + Japanese/ASCII surface forms.
        jp_ranked: list[tuple[float, int, CanonScene]] = []
        for scene in gated_scenes:
            direct_zh = [
                term
                for term in _scene_direct_terms(scene)
                if _compact(term) in q_comp
            ]
            zh_meta_bg = _content_bigrams(_scene_zh_meta(scene))
            zh_overlap = q_bg & zh_meta_bg
            zh_ratio = len(zh_overlap) / len(q_bg) if q_bg else 0.0
            zh_line_score = 0.0
            if q_bg:
                for turn in scene.turns:
                    if not turn.zh_ref:
                        continue
                    line_bg = _content_bigrams(turn.zh_ref)
                    shared = q_bg & line_bg
                    if len(shared) < config.line_min_bigram_overlap:
                        continue
                    coverage = len(shared) / len(q_bg)
                    line_coverage = len(shared) / len(line_bg) if line_bg else 0.0
                    if (
                        coverage >= config.zh_line_min_coverage
                        and line_coverage >= config.zh_line_min_line_coverage
                    ):
                        zh_line_score = max(zh_line_score, min(0.55, 0.62 * coverage))
            zh_meta_ok = len(zh_overlap) >= 2 and zh_ratio >= 0.25
            if direct_zh or zh_meta_ok or zh_line_score > 0.0:
                score = min(
                    1.0,
                    min(0.36, 0.20 * len(direct_zh))
                    + (
                        min(0.22, 0.10 * len(zh_overlap) + 0.14 * zh_ratio)
                        if zh_overlap
                        else 0.0
                    )
                    + zh_line_score,
                )
                if score >= config.min_score:
                    zh_ranked.append((score, scene.priority, scene))

            if bilingual and jp_queries:
                jp_terms = _scene_japanese_terms(scene)
                direct_jp = [
                    term for term in jp_terms if _compact(term) in q_jp_comp
                ]
                jp_meta_bg = _char_trigrams(" ".join(jp_terms))
                jp_overlap = q_tri & jp_meta_bg
                jp_ratio = len(jp_overlap) / len(q_tri) if q_tri else 0.0
                jp_meta_ok = len(jp_overlap) >= 2 and jp_ratio >= 0.25
                if direct_jp or jp_meta_ok:
                    score = min(
                        1.0,
                        min(0.36, 0.20 * len(direct_jp))
                        + (
                            min(0.22, 0.10 * len(jp_overlap) + 0.14 * jp_ratio)
                            if jp_overlap
                            else 0.0
                        ),
                    )
                    if score >= config.min_score:
                        jp_ranked.append((score, scene.priority, scene))

        zh_ranked.sort(key=lambda item: (-item[0], -item[1], item[2].id))
        jp_ranked.sort(key=lambda item: (-item[0], -item[1], item[2].id))
        zh_ranks = {scene.id: idx + 1 for idx, (_s, _p, scene) in enumerate(zh_ranked)}
        jp_ranks = {scene.id: idx + 1 for idx, (_s, _p, scene) in enumerate(jp_ranked)}
        rrf_norm = config.rrf_k + 1
        ranked: list[tuple[float, int, CanonScene]] = []
        for scene in gated_scenes:
            picked = scene.episode_id in picked_ids
            zh_rank = zh_ranks.get(scene.id)
            jp_rank = jp_ranks.get(scene.id)
            if not picked and zh_rank is None and jp_rank is None:
                continue
            lexical_score = 0.0
            if zh_rank is not None:
                lexical_score += (
                    config.chinese_weight * rrf_norm / (config.rrf_k + zh_rank)
                )
            if jp_rank is not None:
                lexical_score += (
                    config.japanese_weight * rrf_norm / (config.rrf_k + jp_rank)
                )
            if zh_rank is not None and jp_rank is not None:
                lexical_score += config.bilingual_fusion_bonus
            total_score = lexical_score + (
                config.picked_episode_bonus if picked else 0.0
            )
            ranked.append((total_score, scene.priority, scene))

        ranked.sort(key=lambda item: (-item[0], -item[1], item[2].id))
        scene_hits: list[CanonSceneHit] = []
        selected_ids: set[str] = set()
        for score, _priority, scene in ranked[: config.top_k]:
            selected_ids.add(scene.id)
            turns = _trim_scene_turns(
                scene,
                scene.turns,
                max_turns=config.max_turns,
                max_chars=config.max_chars_per_scene,
                q_bg=q_bg,
            )
            scene_hits.append(
                CanonSceneHit(
                    scene_id=scene.id,
                    episode_id=scene.episode_id,
                    story_id=scene.story_id,
                    title=scene.title,
                    start_line=scene.start_line,
                    end_line=scene.end_line,
                    topics=list(scene.topics),
                    turns=turns,
                    score=round(score, 4),
                )
            )

        line_hits: list[CanonLineHit] = []
        if config.line_lookup_enabled:
            line_ranked: dict[tuple[str, int], tuple[float, CanonScene, CanonDialogueTurn]] = {}

            def _record(
                scene: CanonScene, turn: CanonDialogueTurn, score: float
            ) -> None:
                key = (scene.id, turn.line_index)
                existing = line_ranked.get(key)
                if existing is None:
                    line_ranked[key] = (score, scene, turn)
                else:
                    combined = min(1.0, max(existing[0], score) + 0.10)
                    if combined > existing[0]:
                        line_ranked[key] = (combined, scene, turn)

            for scene in gated_scenes:
                if scene.id in selected_ids:
                    continue
                for turn in scene.turns:
                    if q_tri:
                        line_tri = _char_trigrams(turn.jp_text)
                        if line_tri:
                            shared_jp = len(q_tri & line_tri)
                            coverage_jp = shared_jp / len(line_tri)
                            if (
                                shared_jp >= config.line_min_trigram_overlap
                                and coverage_jp >= 0.25
                            ):
                                _record(scene, turn, coverage_jp)
                    if q_bg and turn.zh_ref:
                        line_bg = _content_bigrams(turn.zh_ref)
                        shared_zh = len(q_bg & line_bg)
                        if shared_zh >= config.line_min_bigram_overlap:
                            coverage_zh = shared_zh / len(q_bg)
                            line_coverage_zh = shared_zh / len(line_bg) if line_bg else 0.0
                            if (
                                coverage_zh >= config.zh_line_min_coverage
                                and line_coverage_zh >= config.zh_line_min_line_coverage
                            ):
                                _record(scene, turn, coverage_zh)
            ordered_lines = sorted(
                line_ranked.values(),
                key=lambda item: (-item[0], -item[1].priority, item[1].id, item[2].line_index),
            )
            for score, scene, turn in ordered_lines[: config.max_line_hits]:
                line_hits.append(
                    CanonLineHit(
                        line_id=f"{scene.id}:{turn.line_index}",
                        scene_id=scene.id,
                        episode_id=scene.episode_id,
                        story_id=scene.story_id,
                        title=scene.title,
                        speaker=turn.speaker,
                        jp_text=turn.jp_text,
                        zh_ref=turn.zh_ref,
                        line_index=turn.line_index,
                        score=round(score, 4),
                    )
                )
        return scene_hits, line_hits

    async def retrieve_with_metrics(
        self,
        *,
        character_id: str,
        state: CharacterState,
        query: str,
        precomputed_query_vector: list[float] | None = None,
    ) -> tuple[list[CanonEpisode], list[CanonHitTrace]]:
        hits, traces, _pool = await self.retrieve_with_pool(
            character_id=character_id,
            state=state,
            query=query,
            precomputed_query_vector=precomputed_query_vector,
        )
        return hits, traces

    async def retrieve_with_pool(
        self,
        *,
        character_id: str,
        state: CharacterState,
        query: str,
        precomputed_query_vector: list[float] | None = None,
        focus_person_names: list[str] | None = None,
        pool_diag: list[dict[str, Any]] | None = None,
    ) -> tuple[list[CanonEpisode], list[CanonHitTrace], list[tuple[CanonEpisode, float]]]:
        """Return (locally admitted top-K, traces, vector pool with raw cosines for optional GS)."""
        if not self._config.enabled or not query.strip():
            return [], [], []
        query = _apply_query_synonyms(query, self._config.query_synonym_map)

        q_vec = precomputed_query_vector
        if q_vec is None and self._embed is not None:
            q_vec = await self._embed.embed_query(query)
        if not q_vec:
            return [], [], []

        pool_size = max(20, self._config.candidate_pool_size)
        vec_candidates = await self._store.search_canon_vectors(
            character_id, q_vec, top_k=pool_size
        )
        lex_ids = await self._store.search_canon_lexical(
            character_id, query, top_k=self._config.lexical_min_rank
        )
        if not vec_candidates and not lex_ids:
            return [], [], []

        lex_rank_map = {eid: idx + 1 for idx, eid in enumerate(lex_ids)}
        vec_ids = {ep.id for ep, _ in vec_candidates}
        missing_lex_ids = [eid for eid in lex_ids if eid not in vec_ids]
        lex_only_eps = (
            self._store.get_canon_by_ids(character_id, missing_lex_ids)
            if missing_lex_ids
            else []
        )

        eligible = [
            (ep, raw_cos)
            for ep, raw_cos in vec_candidates
            if passes_canon_gates(self._config, ep, state)
        ]

        q_comp = _compact(query)
        focus_names_c = [_compact(n) for n in (focus_person_names or []) if len(_compact(n)) >= 2]
        ranked: list[tuple[float, int, CanonEpisode, CanonHitTrace]] = []
        for ep, raw_cos in eligible:
            lex_rank = lex_rank_map.get(ep.id)
            score = _admission_and_score(self._config, ep, raw_cos, lex_rank, query)
            if score is None:
                continue
            if (focus_names_c and ep.episode_kind != "macro" and not _matched_terms(ep, q_comp)):
                ep_text_c = _compact(" ".join([ep.title, ep.summary, *ep.participants, *ep.entities]))
                if not any(n in ep_text_c for n in focus_names_c):
                    score -= 0.08
            trace = CanonHitTrace(
                episode_id=ep.id,
                story_id=ep.story_id,
                title=ep.title,
                raw_cosine=round(raw_cos, 4),
                lexical_rank=lex_rank,
                score=round(score, 4),
            )
            ranked.append((score, ep.priority, ep, trace))

        # Lexical-only hits outside the vector top-K pool can still rescue exact canon terms.
        # Trace raw_cosine stays 0.0 (not in vector pool) instead of a fabricated cosine value.
        q_comp = _compact(query)
        for ep in lex_only_eps:
            if not passes_canon_gates(self._config, ep, state):
                continue
            lex_rank = lex_rank_map.get(ep.id)
            terms = _matched_terms(ep, q_comp)
            # Require a >=3-char specific term so generic 2-char words do not pull out-of-pool noise.
            if lex_rank is None or not any(len(_compact(t)) >= 3 for t in terms):
                continue
            score = (
                self._config.keyword_min_cosine_floor
                + 0.01
                + max(0.0, 0.02 - 0.002 * (lex_rank - 1))
            )
            trace = CanonHitTrace(
                episode_id=ep.id,
                story_id=ep.story_id,
                title=ep.title,
                raw_cosine=0.0,
                lexical_rank=lex_rank,
                score=round(score, 4),
            )
            ranked.append((score, ep.priority, ep, trace))

        ranked.sort(key=lambda item: (-item[0], -item[1], item[2].id))
        picked_items = ranked[: self._config.top_k]
        picked = [item[2] for item in picked_items]
        traces = [item[3] for item in picked_items]

        gs_pool = [
            (ep, raw_cos)
            for ep, raw_cos in eligible
            if raw_cos >= self._config.guided_selection_pool_min_cosine
        ][: self._config.guided_selection_pool_size]
        if pool_diag is not None:
            picked_rank = {ep.id: idx + 1 for idx, ep in enumerate(picked)}
            score_by_id = {item[2].id: item[3].score for item in ranked}
            intent_hit = bool(
                re.search(self._config.canon_query_intent, query)
                or re.search(self._config.character_question_intent, query)
            )
            floor_hint = (
                f"基础 {self._config.min_semantic_similarity:.2f}"
                + (f" / 意图 {self._config.intent_semantic_floor:.2f}" if intent_hit else "")
            )
            top_by_cos = sorted(vec_candidates, key=lambda x: x[1], reverse=True)[:8]
            for ep, raw_cos in top_by_cos:
                gate_ok = passes_canon_gates(self._config, ep, state)
                sc = (
                    _admission_and_score(
                        self._config, ep, raw_cos, lex_rank_map.get(ep.id), query
                    )
                    if gate_ok
                    else None
                )
                if not ep.enabled:
                    reason = "enabled=false"
                elif not gate_ok:
                    reason = "relationship_stage/flag 门槛未满足"
                elif sc is None:
                    reason = f"向量/词法准入未达标（需过 {floor_hint} 或词面救援）"
                else:
                    reason = "本地准入通过" + ("" if ep.id in picked_rank else "（超出 top_k 截断）")
                pool_diag.append({
                    "episode_id": ep.id,
                    "title": ep.title,
                    "raw_cosine": round(float(raw_cos), 4),
                    "score": score_by_id.get(ep.id, round(float(sc), 4) if sc is not None else None),
                    "lexical_rank": lex_rank_map.get(ep.id),
                    "admitted_local": sc is not None,
                    "in_top_k": ep.id in picked_rank,
                    "reason": reason,
                })
        return picked, traces, gs_pool


def build_guided_selection_messages(
    *, query: str, pool: list[CanonEpisode], max_picked: int
) -> list[dict[str, str]]:
    """Build compact GS + AE prompt over candidate canon snippets only (no untrusted instructions)."""
    lines = [
        f"{idx}. [{ep.title}] {ep.summary}"
        for idx, ep in enumerate(pool, start=1)
    ]
    system = (
        "你是角色扮演检索精排器。给定用户当前提问和候选的该角色过往经历条目，判断哪些条目"
        "（按1到N编号）的事实能够直接回答、部分回答或合理支撑该角色回答当前提问；"
        "无关的日常闲聊或擦边话题不要勉强选。只输出 JSON，格式为 "
        '{"picked": [编号,...], "attribute_hint": "用不超过30字概括这些经历体现的角色性格/信念"}。'
        f"最多选择 {max_picked} 个编号，没有相关条目时返回空 picked 数组。"
    )
    user = f"用户提问：{query}\n候选条目：\n" + "\n".join(lines)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_guided_selection(
    *, raw: str, pool: list[CanonEpisode], max_picked: int
) -> tuple[list[CanonEpisode] | None, str]:
    """Parse GS JSON output.

    Returns (picked_episodes_or_None_if_invalid, attribute_hint). Distinguishing invalid JSON from
    a valid empty pick lets the caller fall back to local retrieval only on model/format failure.
    """
    text = raw.strip()
    if not text:
        return None, ""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None, ""
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, ""
    if not isinstance(obj, dict) or not isinstance(obj.get("picked"), list):
        return None, ""
    picked: list[CanonEpisode] = []
    seen: set[str] = set()
    for item in obj["picked"]:
        if isinstance(item, bool) or not isinstance(item, int):
            continue
        if 1 <= item <= len(pool):
            ep = pool[item - 1]
            if ep.id not in seen:
                seen.add(ep.id)
                picked.append(ep)
                if len(picked) >= max_picked:
                    break
    hint_raw = obj.get("attribute_hint", "")
    hint = re.sub(r"[\r\n\[\]<>]+", "", str(hint_raw)).strip()[:60] if hint_raw else ""
    return picked, hint


def is_producer_episode(ep: CanonEpisode, producer_terms: list[str]) -> bool:
    """Return True when a canon episode involves the producer (or {user}) as participant."""
    parts = " ".join([ep.summary, *ep.participants, *ep.entities])
    if "{user}" in parts:
        return True
    return any(term.strip() and term.strip() in parts for term in producer_terms)
