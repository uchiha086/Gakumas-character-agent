"""Layer 2 pure-engine read-only Canon Story Semantic Retriever.

Reuses Layer 1/Layer 2 precomputed query vector (zero duplicate embedding latency),
applies multi-lane admission (semantic / explicit-intent / lexical-confirmed / strong-term),
stage/flag gating, and optional Guided Selection (GS) + Attribute Extraction (AE) helpers.
Never writes to session SQLite and never stores per-turn mutable state on the instance.
"""

from __future__ import annotations

import json
import re
from typing import Any

from backend.engine.shared.config import CanonStoryRagConfig
from backend.engine.shared.models import (
    STAGE_ORDER,
    CanonEpisode,
    CanonHitTrace,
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


def _compact(text: str) -> str:
    return _COMPACT_RE.sub("", text.lower())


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
