"""Top-level pure-engine TurnOrchestrator composing Layers 1 -> 2 -> 3 -> 4."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from backend.engine.dialogue_pipeline import DialogueStageOutcome, run_dialogue_stage
from backend.engine.layer1_perception.conversation import IntentMatcher, perceive
from backend.engine.layer1_perception.lane_router import LaneRouter
from backend.engine.layer1_perception.pre_gate import PreGate
from backend.engine.layer1_perception.reply_willingness import ReplyWillingnessGate
from backend.engine.layer1_perception.time_delta import TimeDeltaHook
from backend.engine.layer1_perception.understanding import interpret, select_topic
from backend.engine.layer2_context_rag.canon_retriever import (
    CanonStoryRetriever,
    build_guided_selection_messages,
    is_producer_episode,
    parse_guided_selection,
    resolve_lore_linked_episodes,
    should_retrieve_canon,
)
from backend.engine.layer2_context_rag.context_orchestrator import (
    AssembledPrompt,
    ContextOrchestrator,
)
from backend.engine.layer2_context_rag.episodic_retriever import HybridEpisodicRetriever
from backend.engine.layer2_context_rag.event_retriever import retrieve_event
from backend.engine.layer2_context_rag.grounding import decide
from backend.engine.layer2_context_rag.group_public_memory import GroupPublicMemoryRetriever
from backend.engine.layer2_context_rag.lorebook import (
    LorebookRetriever,
    compute_lore_vector_scores,
)
from backend.engine.layer2_context_rag.relationship_retriever import (
    RelationshipRetriever,
    filter_canon_hits_for_relationship_query,
)
from backend.engine.layer2_context_rag.research import ResearchOutcome, research_public
from backend.engine.layer2_context_rag.style_retriever import StyleExemplarRetriever
from backend.engine.layer2_context_rag.turn_planning import (
    alternate,
    check_claim,
    correction_text,
    event_question,
    public_question,
)
from backend.engine.layer2_context_rag.voice_anchor_selector import select_voice_anchors
from backend.engine.layer2_context_rag.voice_guidance import VoiceGuidanceEngine
from backend.engine.layer2_context_rag.web_retriever import (
    build_search_query,
    is_research_text_safe,
    lookup_public,
    search_observation_line,
    should_auto_knowledge_lookup,
    split_user_question_and_quote,
    strip_web_research_notes,
    without_image_research,
)
from backend.engine.layer2_context_rag.world_canon_retriever import WorldCanonRetriever
from backend.engine.layer3_agent_loop.dialogue_runner import DialogueRunner
from backend.engine.layer3_agent_loop.reply_plan import plan_reply
from backend.engine.layer4_post_gate.bubble_splitter import BubbleStream
from backend.engine.layer4_post_gate.conversation import fold_replies
from backend.engine.layer4_post_gate.evidence_gate import (
    build_evidence_ledger,
    detect_unsupported_claims,
    enrich_query_with_entity,
    evidence_note,
    grounded_replacement,
    grounding_violations,
    has_unresolved_deictic,
)
from backend.engine.layer4_post_gate.group_memory_extractor import GroupMemoryExtractor
from backend.engine.layer4_post_gate.post_turn_analyzer import PostTurnAnalyzer
from backend.engine.layer4_post_gate.post_turn_job import PostTurnJobRunner
from backend.engine.layer4_post_gate.session_queue import PerSessionAsyncQueue
from backend.engine.replay import ReplayRequest, replay_turn, request_hash
from backend.engine.shared.dates import resolved_dates
from backend.engine.shared.errors import SessionConflictError
from backend.engine.shared.models import (
    CanonEpisode,
    CanonHitTrace,
    CanonLineHit,
    CanonSceneHit,
    CharacterCard,
    CharacterState,
    ConversationProfile,
    ConversationState,
    ConversationUnderstanding,
    EpisodicMemory,
    EvidenceAssessment,
    GroupContext,
    GroupMessageItem,
    GroupPublicMemory,
    ImageEvidence,
    LatencyMetrics,
    LorebookEntry,
    MemorySnippet,
    Milestone,
    PostGateMetrics,
    RagRetrievalMetrics,
    RelationshipEntry,
    ReplyPlan,
    SpeakerPolicy,
    StreamEvent,
    StyleExemplar,
    StyleHitTrace,
    TopicContext,
    TurnDebugOverrides,
    TurnTrace,
    UserProfileSlot,
    VoiceAnchor,
    VoiceGuidancePlan,
    WorldCanonPack,
    WorldCanonSelection,
    utc_now,
)
from backend.engine.shared.protocols import (
    AssetProviderProtocol,
    CanonStoreProtocol,
    EmbeddingProviderProtocol,
    ExternalResearchProtocol,
    LLMClientProtocol,
    MemoryStoreProtocol,
    SessionStoreProtocol,
    StyleExemplarStoreProtocol,
    ToolPlannerProtocol,
    VoiceModelStoreProtocol,
    WebSearchProtocol,
)
from backend.engine.shared.text_utils import strip_thought_tags

_EXPR_PREFIX_RE = re.compile(r"^\[expr:([a-z_]+)\]\s*")


def _resolve_build_id() -> str:
    for key in ("APP_BUILD_ID", "QQ_BUILD_ID", "GIT_COMMIT_SHA"):
        value = os.environ.get(key, "").strip()
        if value:
            return value[:64]
    try:
        return importlib_metadata.version("anime-character-agent-workspace")[:64]
    except Exception:
        return "3.0.0"


def _config_hash(cfg: Any) -> str:
    try:
        payload = cfg.model_dump_json()
    except Exception:
        payload = repr(cfg)
    return hashlib.sha256(payload.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _normalize_public_group_items(items: list[GroupMessageItem]) -> list[GroupMessageItem]:
    out: list[GroupMessageItem] = []
    for item in items:
        name = (item.speaker_name or "").strip()
        if not name:
            name = "群成员"
        out.append(item.model_copy(update={"speaker_name": name}))
    return out


def _split_expr_and_body(line: str, default_expr: str = "neutral") -> tuple[str, str]:
    m = _EXPR_PREFIX_RE.match(line.strip())
    if m:
        return m.group(1), line.strip()[m.end() :]
    return default_expr, line.strip()


_INTERJECTION_LEADS = frozenset("嗯诶哦啊唉呜呃哼唔")
_OPENER_STRIP_PUNCT = " \t\r\n，。、…—～「」『』（）()~!！?？:：·-"


def _normalize_opener_key(body: str) -> str:
    s = body.lstrip(_OPENER_STRIP_PUNCT)
    if not s:
        return ""
    if s[0] in _INTERJECTION_LEADS:
        return s[0]
    chars = [ch for ch in s if ch.isalnum()][:2]
    return "".join(chars) if chars else s[:1]


def select_opener_cues(
    history: list[Any],
    *,
    canon_lines: list[str],
    catchphrases: list[str],
    window: int = 12,
    min_count: int = 2,
    excess_factor: float = 2.5,
    excess_margin: float = 0.12,
) -> tuple[list[str], str]:
    """Canon-calibrated opener control.

    Returns (hard_avoid, streak_word):
    - hard_avoid: openers occurring >= min_count AND over-represented vs canon baseline,
      never including character catchphrases.
    - streak_word: last assistant turn's opener (soft 1-turn rotation, preserves catchphrase).
    """
    counts: dict[str, int] = {}
    recency: dict[str, int] = {}
    last_key = ""
    scanned = 0
    for idx, m in enumerate(reversed(history)):
        if m.role != "assistant" or getattr(m, "aborted", False):
            continue
        scanned += 1
        if scanned > window:
            break
        _, body = _split_expr_and_body(m.content)
        key = _normalize_opener_key(body)
        if not key:
            continue
        if not last_key:
            last_key = key
        counts[key] = counts.get(key, 0) + 1
        if key not in recency:
            recency[key] = idx
    total = sum(counts.values())
    canon_counts: dict[str, int] = {}
    canon_total = 0
    for line in canon_lines:
        ck = _normalize_opener_key(line)
        if ck:
            canon_counts[ck] = canon_counts.get(ck, 0) + 1
            canon_total += 1
    protected = {_normalize_opener_key(p) for p in catchphrases if _normalize_opener_key(p)}

    hard: list[str] = []
    if total > 0:
        ranked: list[tuple[float, str]] = []
        for k, c in counts.items():
            if c < min_count or k in protected:
                continue
            s_share = c / total
            canon_share = (canon_counts.get(k, 0) / canon_total) if canon_total else 0.0
            threshold = max(canon_share * excess_factor, canon_share + excess_margin)
            if s_share >= threshold:
                ranked.append((s_share - canon_share, k))
        ranked.sort(key=lambda item: (-item[0], recency.get(item[1], 0)))
        hard = [k for _, k in ranked[:3]]

    streak = last_key if (last_key and last_key not in hard) else ""
    return hard, streak


def is_group_social_candidate(
    *,
    understanding_enabled: bool,
    social_enabled: bool,
    group_context: GroupContext | None,
) -> bool:
    """Return True when a sampled group turn is eligible for organic social evaluation."""
    return bool(
        understanding_enabled
        and social_enabled
        and group_context
        and group_context.sampled
        and not group_context.mentioned_bot
        and not group_context.reply_to_is_bot
    )


def should_skip_group_turn_early(
    *,
    should_reply: bool,
    reason: str,
    social_candidate: bool,
    phatic: bool,
) -> bool:
    """Return True when Layer 1 should emit reply_skipped before Layer 2/understanding."""
    return not should_reply and (
        not social_candidate
        or phatic
        or reason in {"skipped:other_thread", "skipped:quiet_mode"}
    )


def apply_lore_debug_overrides(
    lore_hits: list[LorebookEntry],
    *,
    all_entries: list[LorebookEntry],
    exclude_ids: list[str],
    force_ids: list[str],
) -> list[LorebookEntry]:
    """Apply debug exclude/force overrides to lorebook hits preserving exact ordering semantics."""
    result = lore_hits
    if exclude_ids and result:
        blocked = set(exclude_ids)
        result = [e for e in result if e.id not in blocked]
    if force_ids:
        have = {e.id for e in result}
        by_id = {e.id: e for e in all_entries if e.enabled}
        forced = [by_id[lid] for lid in force_ids if lid in by_id and lid not in have]
        if forced:
            result = forced + result
    return result


def apply_memory_debug_overrides(
    episodic_hits: list[MemorySnippet],
    *,
    exclude_ids: list[str],
) -> list[MemorySnippet]:
    """Filter episodic memory hits by debug exclude_ids preserving original order."""
    if exclude_ids and episodic_hits:
        blocked = set(exclude_ids)
        return [m for m in episodic_hits if m.memory_id not in blocked]
    return episodic_hits


def apply_canon_debug_overrides(
    canon_hits: list[CanonEpisode],
    canon_hit_traces: list[CanonHitTrace],
    *,
    exclude_ids: list[str],
    force_ids: list[str],
    top_k: int,
    load_all_episodes: Callable[[], list[CanonEpisode]],
) -> tuple[list[CanonEpisode], list[CanonHitTrace]]:
    """Apply debug exclude/force overrides to canon hits and traces with lazy episode loading."""
    hits = canon_hits
    traces = canon_hit_traces
    if exclude_ids and hits:
        blocked = set(exclude_ids)
        hits = [ep for ep in hits if ep.id not in blocked]
        kept_ids = {ep.id for ep in hits}
        traces = [tr for tr in traces if tr.episode_id in kept_ids]
    if force_ids:
        have_ids = {ep.id for ep in hits}
        all_eps = {ep.id: ep for ep in load_all_episodes() if ep.enabled}
        forced_eps = [all_eps[cid] for cid in force_ids if cid in all_eps and cid not in have_ids]
        if forced_eps:
            hits = (forced_eps + hits)[: max(top_k, len(forced_eps))]
            kept_ids = {ep.id for ep in hits}
            traces = [tr for tr in traces if tr.episode_id in kept_ids] + [
                CanonHitTrace(
                    episode_id=ep.id,
                    story_id=ep.story_id,
                    title=ep.title,
                    raw_cosine=0.0,
                    lexical_rank=None,
                    score=0.0,
                )
                for ep in forced_eps
                if all(tr.episode_id != ep.id for tr in traces)
            ]
            final_ids = {ep.id for ep in hits}
            traces = [tr for tr in traces if tr.episode_id in final_ids]
    return hits, traces


def merge_hybrid_metrics(
    rag_metrics: RagRetrievalMetrics,
    hybrid_metrics: RagRetrievalMetrics | None,
    *,
    episodic_hits: list[MemorySnippet],
    exclude_memory_ids: list[str],
) -> RagRetrievalMetrics:
    """Merge hybrid episodic RAG metrics and apply exclude_memory_ids trace filtering."""
    if hybrid_metrics is not None:
        hybrid_metrics.relationship_hits = rag_metrics.relationship_hits
        rag_metrics = hybrid_metrics
        if exclude_memory_ids:
            kept_ids = {m.memory_id for m in episodic_hits}
            rag_metrics.episodic_hits = [
                t for t in rag_metrics.episodic_hits if t.memory_id in kept_ids
            ]
    return rag_metrics


def _build_world_alias_pairs(alias_pack: WorldCanonPack) -> list[tuple[str, str]]:
    """Build unique (zh_form, ja_form) alias pairs from a WorldCanonPack for scene retrieval."""
    alias_terms: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for entity in alias_pack.entities:
        pairs = [(entity.name_zh, entity.name_ja)]
        for alias in entity.aliases:
            pairs.append((alias, entity.name_ja))
            pairs.append((entity.name_zh, alias))
        for zh_form, ja_form in pairs:
            if (
                zh_form
                and ja_form
                and zh_form != ja_form
                and (zh_form, ja_form) not in seen_pairs
            ):
                seen_pairs.add((zh_form, ja_form))
                alias_terms.append((zh_form, ja_form))
    return alias_terms


def _link_scene_parent_episodes(
    *,
    canon_hits: list[CanonEpisode],
    canon_scene_hits: list[CanonSceneHit],
    canon_line_hits: list[CanonLineHit],
    event_match_active: bool,
    load_all_episodes: Callable[[], list[CanonEpisode]],
) -> tuple[list[CanonEpisode], list[CanonSceneHit], list[CanonLineHit]]:
    """Filter scene/line hits to event match or attach parent episode anchors with chapter-first sort."""
    if event_match_active:
        event_ids = {ep.id for ep in canon_hits}
        return (
            canon_hits,
            [h for h in canon_scene_hits if h.episode_id in event_ids],
            [h for h in canon_line_hits if h.episode_id in event_ids],
        )
    if canon_scene_hits:
        parent_ids = list(dict.fromkeys(h.episode_id for h in canon_scene_hits))[:2]
        have = {ep.id for ep in canon_hits}
        anchors = [
            ep for ep in load_all_episodes()
            if ep.id in parent_ids and ep.id not in have
        ]
        if anchors:
            canon_hits = [*anchors, *canon_hits]
        scene_chapters = {h.story_id.rsplit("_", 1)[0] for h in canon_scene_hits}
        canon_hits = sorted(
            canon_hits,
            key=lambda ep: 0 if ep.story_id.rsplit("_", 1)[0] in scene_chapters else 1,
        )[:5]
    return canon_hits, canon_scene_hits, canon_line_hits


class _Layer2RetrievalResults(NamedTuple):
    episodic: tuple[list[MemorySnippet], RagRetrievalMetrics | None]
    canon: tuple[list[CanonEpisode], list[CanonHitTrace]]
    style: tuple[list[StyleExemplar], list[StyleHitTrace]]
    voice: VoiceGuidancePlan | None
    search: tuple[str, list[Any]]


async def _gather_layer2_retrievals(
    *,
    run_episodic: Callable[[], Awaitable[tuple[list[MemorySnippet], RagRetrievalMetrics | None]]],
    run_canon: Callable[[], Awaitable[tuple[list[CanonEpisode], list[CanonHitTrace]]]],
    run_style: Callable[[], Awaitable[tuple[list[StyleExemplar], list[StyleHitTrace]]]],
    run_voice: Callable[[], Awaitable[VoiceGuidancePlan | None]],
    run_search: Callable[[], Awaitable[tuple[str, list[Any]]]],
) -> _Layer2RetrievalResults:
    """Run the five deferred Layer 2 retrieval factories concurrently via asyncio.gather."""
    episodic, canon, style, voice, search = await asyncio.gather(
        run_episodic(),
        run_canon(),
        run_style(),
        run_voice(),
        run_search(),
    )
    return _Layer2RetrievalResults(
        episodic=episodic,
        canon=canon,
        style=style,
        voice=voice,
        search=search,
    )


class TurnOrchestrator:
    """Character-agnostic vertical slice orchestrator (Phase 1A)."""

    def __init__(
        self,
        *,
        assets: AssetProviderProtocol,
        store: SessionStoreProtocol,
        llm_client: LLMClientProtocol,
        memory_store: MemoryStoreProtocol | None = None,
        embedding_provider: EmbeddingProviderProtocol | None = None,
        canon_store: CanonStoreProtocol | None = None,
        style_store: StyleExemplarStoreProtocol | None = None,
        voice_store: VoiceModelStoreProtocol | None = None,
        style_rewrite_override: bool | None = None,
        async_queue: PerSessionAsyncQueue | None = None,
        web_search: WebSearchProtocol | None = None,
        external_research: ExternalResearchProtocol | None = None,
    ) -> None:
        self._assets = assets
        self._store = store
        self._llm = llm_client
        self._mem = memory_store
        self._embed = embedding_provider
        self._canon_store = canon_store
        self._style_store = style_store
        self._voice_store = voice_store
        self._style_rewrite_override = style_rewrite_override
        self._web_search = web_search
        self._external_research = external_research
        self.async_queue = async_queue or PerSessionAsyncQueue(
            idle_seconds=assets.get_config().pipeline.async_post_processing.idle_worker_seconds
        )
        self.async_queue.set_failure_hook(self._record_async_failure)
        self._active_sessions: set[str] = set()

        cfg = assets.get_config()
        self._pre_gate = PreGate(cfg)
        self._time_delta = TimeDeltaHook(cfg.pipeline.temporal_hook)
        self._willingness = ReplyWillingnessGate(cfg.pipeline.group_chat)
        self._intent_matcher = IntentMatcher()
        self._router = LaneRouter(cfg)
        self._lorebook = LorebookRetriever(cfg.pipeline.context_budget.lorebook)
        self._lore_vec_cache: dict[str, dict[str, list[float]]] = {}
        self._world_canon_retriever = WorldCanonRetriever(
            cfg.pipeline.context_budget.world_canon_rag
        )
        self._world_fact_vec_cache: dict[str, list[float]] = {}
        self._world_fact_vec_sig: Any = None
        self._relationships = RelationshipRetriever(cfg.pipeline.context_budget.relationships)
        scene_loader = getattr(assets, "get_canon_scenes", None)
        self._canon_retriever: CanonStoryRetriever | None = (
            CanonStoryRetriever(
                config=cfg.pipeline.context_budget.canon_story_rag,
                canon_store=canon_store,
                embedding_provider=embedding_provider,
                scene_pack_loader=scene_loader,
            )
            if canon_store is not None
            else None
        )
        self._style_retriever: StyleExemplarRetriever | None = (
            StyleExemplarRetriever(
                config=cfg.pipeline.context_budget.style_exemplar_rag,
                style_store=style_store,
                embedding_provider=embedding_provider,
            )
            if style_store is not None
            else None
        )
        self._voice_guidance: VoiceGuidanceEngine | None = (
            VoiceGuidanceEngine(
                config=cfg.pipeline.context_budget.voice_guidance,
                voice_store=voice_store,
                embedding_provider=embedding_provider,
            )
            if voice_store is not None
            else None
        )
        self._context = ContextOrchestrator(
            budget_config=cfg.pipeline.context_budget,
            dialogue_template=assets.get_prompt_template("dialogue_generator"),
            eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
            never_say_hard_exclude=cfg.gates.post_gate.never_say_hard_exclude,
        )
        self._hybrid_rag: HybridEpisodicRetriever | None = (
            HybridEpisodicRetriever(
                config=cfg.pipeline.context_budget.episodic_rag,
                memory_store=memory_store,
                embedding_provider=embedding_provider,
            )
            if memory_store is not None
            else None
        )
        self._post_analyzer: PostTurnAnalyzer | None = (
            PostTurnAnalyzer(
                config=cfg,
                prompt_template=assets.get_prompt_template("post_turn_analyzer"),
                llm_client=llm_client,
                session_store=store,
                memory_store=memory_store,
                embedding_provider=embedding_provider,
            )
            if memory_store is not None
            else None
        )
        self._group_public_memory: GroupPublicMemoryRetriever | None = (
            GroupPublicMemoryRetriever(
                memory_store=memory_store,
                config=cfg.pipeline.group_memory,
            )
            if memory_store is not None
            else None
        )
        self._group_memory_extractor: GroupMemoryExtractor | None = (
            GroupMemoryExtractor(
                llm_client=llm_client,
                memory_store=memory_store,
                prompt_template=assets.get_prompt_template("group_memory_extractor"),
                get_config=lambda: self._assets.get_config(),
                timezone=cfg.pipeline.temporal_hook.timezone,
            )
            if memory_store is not None
            else None
        )
        self._dialogue = DialogueRunner(llm_client)
        self._post_turn_jobs = PostTurnJobRunner(
            session_store=store,
            memory_store=memory_store,
            llm_client=llm_client,
            context=self._context,
            post_analyzer=self._post_analyzer,
            queue=self.async_queue,
            get_config=lambda: self._assets.get_config(),
            should_omit_user_text=lambda text: (
                self._pre_gate.is_low_info_turn(text)
                or self._pre_gate.check(text).deflect_in_character
            ),
            local_time_fn=self._time_delta.local_time,
            group_memory_extractor=self._group_memory_extractor,
        )

    def reload_config(self) -> None:
        cfg = self._assets.reload()
        self._pre_gate.update_config(cfg)
        self._time_delta.update_config(cfg.pipeline.temporal_hook)
        self._willingness.update_config(cfg.pipeline.group_chat)
        self._router.update_config(cfg)
        self._lorebook.update_config(cfg.pipeline.context_budget.lorebook)
        self._world_canon_retriever.update_config(cfg.pipeline.context_budget.world_canon_rag)
        self._relationships.update_config(cfg.pipeline.context_budget.relationships)
        if self._canon_retriever is not None:
            self._canon_retriever.update_config(cfg.pipeline.context_budget.canon_story_rag)
        if self._style_retriever is not None:
            self._style_retriever.update_config(cfg.pipeline.context_budget.style_exemplar_rag)
        if self._voice_guidance is not None:
            self._voice_guidance.update_config(cfg.pipeline.context_budget.voice_guidance)
        self._context.update_config(
            budget_config=cfg.pipeline.context_budget,
            dialogue_template=self._assets.get_prompt_template("dialogue_generator"),
            eviction_template=self._assets.get_prompt_template("block_eviction_summarizer"),
            never_say_hard_exclude=cfg.gates.post_gate.never_say_hard_exclude,
        )
        if self._hybrid_rag is not None:
            self._hybrid_rag.update_config(cfg.pipeline.context_budget.episodic_rag)
        if self._post_analyzer is not None:
            self._post_analyzer.update_config(
                cfg, self._assets.get_prompt_template("post_turn_analyzer")
            )
        if self._group_public_memory is not None:
            self._group_public_memory.update_config(cfg.pipeline.group_memory)
        if self._group_memory_extractor is not None:
            self._group_memory_extractor.update_prompt_template(
                self._assets.get_prompt_template("group_memory_extractor")
            )
            self._group_memory_extractor.update_config(cfg.pipeline.temporal_hook.timezone)

    async def replay(self, request: ReplayRequest) -> dict[str, Any]:
        return await replay_turn(
            request,
            store=self._store,
            assets=self._assets,
            context=self._context,
            client=self._llm,
            voice_store=self._voice_store,
        )

    def is_session_active(self, session_id: str) -> bool:
        return session_id in self._active_sessions

    @property
    def busy(self) -> bool:
        return bool(self._active_sessions) or self.async_queue.busy

    async def shutdown(self) -> None:
        timeout = (
            self._assets.get_config().pipeline.async_post_processing.graceful_shutdown_timeout_seconds
        )
        await self.async_queue.shutdown(timeout_seconds=timeout)

    def acquire_session(self, session_id: str) -> None:
        """Atomically reserve a session before returning a streaming response."""
        if session_id in self._active_sessions:
            raise SessionConflictError("会话正在处理其他操作")
        self._active_sessions.add(session_id)

    def release_session(self, session_id: str) -> None:
        self._active_sessions.discard(session_id)

    @contextmanager
    def reserve_session(self, session_id: str) -> Iterator[None]:
        self.acquire_session(session_id)
        try:
            yield
        finally:
            self.release_session(session_id)

    # Session-scoped async post-processing queue facade (keeps HTTP layer off queue internals)
    async def drain_session_jobs(self, session_id: str) -> None:
        await self.async_queue.drain_session(session_id)

    async def drain_all_jobs(self, timeout_seconds: float) -> None:
        await self.async_queue.drain_all(timeout_seconds)

    async def retire_session_jobs(self, session_id: str) -> None:
        await self.async_queue.retire(session_id)

    def get_session_events_since(self, session_id: str, last_event_id: int) -> list[Any]:
        return self.async_queue.get_events_since(session_id, last_event_id)

    def subscribe_session_events(self, session_id: str) -> asyncio.Queue[Any]:
        return self.async_queue.subscribe(session_id)

    def unsubscribe_session_events(self, session_id: str, sub: asyncio.Queue[Any]) -> None:
        self.async_queue.unsubscribe(session_id, sub)

    async def run_turn_stream(
        self,
        *,
        session_id: str,
        user_input: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
        now: datetime | None = None,
        disconnected: asyncio.Event | None = None,
        group_context: GroupContext | None = None,
        speaker_policy: SpeakerPolicy | None = None,
        pre_reserved: bool = False,
        attachments: list[ImageEvidence] | None = None,
        overrides: TurnDebugOverrides | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if pre_reserved:
            try:
                async for evt in self._run_turn_inner(
                    session_id=session_id,
                    user_input=user_input,
                    is_disconnected=is_disconnected,
                    now=now,
                    disconnected=disconnected,
                    group_context=group_context,
                    speaker_policy=speaker_policy,
                    attachments=attachments, overrides=overrides,
                ):
                    yield evt
            finally:
                self.release_session(session_id)
            return
        with self.reserve_session(session_id):
            async for evt in self._run_turn_inner(
                session_id=session_id,
                user_input=user_input,
                is_disconnected=is_disconnected,
                now=now,
                disconnected=disconnected,
                group_context=group_context,
                speaker_policy=speaker_policy,
                attachments=attachments, overrides=overrides,
            ):
                yield evt

    async def _expand_retrieval_query(
        self, query: str, card_name: str, ecfg: Any, model: str
    ) -> str | None:
        """Best-effort LLM query understanding/expansion; canonical retrieval query or None.

        Subject-aware: third-party subjects must not be prefixed with the protagonist.
        Never raises; on timeout/format failure returns None so caller keeps original query.
        """
        if self._llm is None:
            return None
        system = (
            "你是检索查询改写器。把用户口语提问改写成1-2条用于检索《学园偶像大师》原作剧情/设定库的书面检索句。"
            "库内使用书面词如：舞蹈对决、初遇、组合结成、胜负、认输。"
            "注意主语：若问题主语是其他角色（如莉莉娅、清夏），检索句以该角色为主语，不要强行加上主角名字。"
            '只输出JSON {"queries":[...]}，不要回答用户问题。'
        )
        user = f"当前角色：{card_name}。用户提问：{query}"
        try:
            raw = await asyncio.wait_for(
                self._llm.complete_json(
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    model=model,
                    temperature=0.0,
                    max_tokens=ecfg.max_tokens,
                    timeout_seconds=ecfg.timeout_seconds,
                ),
                timeout=ecfg.timeout_seconds + 1.0,
            )
        except Exception:
            return None
        try:
            obj = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
            qs = [str(x).strip() for x in obj.get("queries", []) if str(x).strip()]
        except Exception:
            return None
        if not qs:
            return None
        return qs[0] if len(qs) == 1 else " ".join(qs[: ecfg.max_queries])

    async def _world_fact_vector_scores(
        self, pack: WorldCanonPack, query_vector: list[float]
    ) -> dict[str, float]:
        """Cosine scores over cached fact embeddings (reuses precomputed query vector, 0 extra embed)."""
        if self._embed is None or not query_vector or not pack.facts:
            return {}
        candidates = [f for f in pack.facts if f.enabled and f.fact_layer != "profile_stat"]
        sig = hash(tuple((f.id, f.fact_text) for f in candidates))
        if sig != self._world_fact_vec_sig:
            self._world_fact_vec_cache = {}
            self._world_fact_vec_sig = sig
        missing = [f for f in candidates if f.id not in self._world_fact_vec_cache]
        for start in range(0, len(missing), 64):
            chunk = missing[start : start + 64]
            vecs = await self._embed.embed_documents([f.fact_text for f in chunk])
            for fact, vec in zip(chunk, vecs, strict=True):
                self._world_fact_vec_cache[fact.id] = vec
        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 0.0 or not candidates:
            return {}
        ids = [f.id for f in candidates if f.id in self._world_fact_vec_cache]
        mat = np.asarray([self._world_fact_vec_cache[fid] for fid in ids], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1)
        norms[norms == 0.0] = 1.0
        sims = (mat @ q) / (norms * q_norm)
        return {fid: float(s) for fid, s in zip(ids, sims.tolist(), strict=True)}

    @staticmethod
    def _followup_retrieval_query(
        current_input: str,
        history: list[Any],
        group_context: GroupContext | None,
    ) -> str:
        """Build retrieval-only query enriched with recent topic lines for short follow-up turns.

        Never alters user_input shown to the model/history, and strips image/web-research blocks
        so stale fumo/research descriptions do not hijack retrieval.
        """
        def _clean(raw: str) -> str:
            s = re.sub(r"^\[expr:[a-z_]+\]\s*", "", raw or "")
            s = s.split("[图片内容识别", 1)[0]
            s = re.sub(r"\[联网检索参考\].*?(?:\[/联网检索参考\]|$)", "", s, flags=re.DOTALL)
            s = re.sub(r"<(?:faceType|@)=[^>]*>", "", s)
            s = re.sub(r"\s+", " ", s).strip()
            return s

        snippets: list[str] = []
        if group_context is not None:
            for gm in reversed(group_context.recent_messages):
                txt = _clean(gm.content)
                if not txt or txt == current_input:
                    continue
                if txt not in snippets:
                    snippets.append(txt)
                if len(snippets) >= 2:
                    break
            snippets.reverse()
        else:
            for msg in reversed(history):
                if getattr(msg, "role", "") != "user":
                    continue
                txt = _clean(getattr(msg, "content", ""))
                if not txt or txt == current_input:
                    continue
                snippets.append(txt)
                if len(snippets) >= 2:
                    break
            snippets.reverse()
        topic = " ".join(snippets)[-100:].strip()
        return f"{topic} {current_input}".strip() if topic else current_input

    async def _run_turn_inner(
        self,
        *,
        session_id: str,
        user_input: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None,
        now: datetime | None,
        disconnected: asyncio.Event | None,
        group_context: GroupContext | None = None,
        speaker_policy: SpeakerPolicy | None = None,
        attachments: list[ImageEvidence] | None = None,
        overrides: TurnDebugOverrides | None = None,
    ) -> AsyncIterator[StreamEvent]:
        bubbles = BubbleStream(self._assets.get_config().pipeline.output_bubbles)
        async for event in self._generate(
            session_id=session_id, user_input=user_input, is_disconnected=is_disconnected,
            now=now, disconnected=disconnected, group_context=group_context, bubbles=bubbles,
            speaker_policy=speaker_policy, attachments=attachments, overrides=overrides,
        ):
            if event.event == "token":
                for part in bubbles.feed(str(event.data["delta"])):
                    yield part
            elif event.event == "message_replace":
                bubbles.replace(str(event.data["final_text"]))
            yield event

    async def _generate(
        self, *, session_id: str, user_input: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None, now: datetime | None,
        disconnected: asyncio.Event | None, group_context: GroupContext | None, bubbles: BubbleStream,
        speaker_policy: SpeakerPolicy | None = None,
        attachments: list[ImageEvidence] | None = None,
        overrides: TurnDebugOverrides | None = None,
    ) -> AsyncIterator[StreamEvent]:
        ov = overrides or TurnDebugOverrides()
        t_start = time.perf_counter()
        current_time = self._time_delta.local_time(now or utc_now())
        cfg = self._assets.get_config()
        state = await self._store.get_state(session_id)
        card: CharacterCard = self._assets.get_character_card(state.character_id)
        lorebook = self._assets.get_lorebook(state.character_id)
        relationships_pack = self._assets.get_relationships(state.character_id)
        pre_turn_snapshot = state.model_dump(mode="json")
        owner = group_context.memory_owner if group_context else "default"

        # Layer 1: Pre-Gate, Time-Delta Hook, Lane Router
        t_l1 = time.perf_counter()
        pre_res = self._pre_gate.check(user_input)
        if pre_res.too_long:
            yield StreamEvent(
                event="error",
                data={
                    "code": "input_too_long",
                    "max_chars": cfg.gates.pre_gate.max_user_input_chars,
                    "message": f"输入超过 {cfg.gates.pre_gate.max_user_input_chars} 字上限，未送入模型",
                },
            )
            return
        model_input = without_image_research(pre_res.sanitized_input)
        phatic = self._pre_gate.is_low_info_turn(model_input)
        td_info, td_sync_patch = self._time_delta.evaluate(
            card=card, state=state, now=current_time
        )
        # Apply Time-Delta preview to working copy so prompt sees updated mood/scene immediately
        working_state = state.model_copy(deep=True)
        is_group = group_context is not None and group_context.mode == "group"
        if owner != "default":
            # Anchors are private to the speaker/turn target; rolling summary in group mode is public.
            working_state.next_turn_anchor = ""
            if not is_group:
                working_state.rolling_summary = ""
        if "mood" in td_sync_patch:
            working_state.mood = td_sync_patch["mood"]
        if "scene" in td_sync_patch:
            working_state.scene = working_state.scene.model_validate(td_sync_patch["scene"])
        if cfg.pipeline.temporal_hook.enabled:
            working_state.scene.time_of_day = td_info.local_time_of_day

        # R1: no Layer 1 pre-embed / top1_cosine pre-escalation; single embed happens once in Layer 2.
        pre_gate_done_ms = int((time.perf_counter() - t_l1) * 1000)
        query_vector: list[float] | None = None
        vec_candidates: list[tuple[EpisodicMemory, float]] | None = None
        top1_cosine: float | None = None

        v6 = cfg.pipeline.understanding
        social_candidate = is_group_social_candidate(
            understanding_enabled=v6.enabled,
            social_enabled=v6.social_enabled,
            group_context=group_context,
        )
        # Layer 1 Group-Chat Reply Willingness Gate (only active in mode="group")
        willingness_payload: dict[str, Any] | None = None
        quick_lore = None
        quick_rel = None
        if group_context is not None and group_context.mode == "group":
            quick_lore = self._lorebook.retrieve(
                lorebook=lorebook, state=working_state, query=model_input,
                self_terms=[card.name],
            )
            quick_rel = self._relationships.retrieve_with_hints(
                pack=relationships_pack, state=working_state, query=model_input
            )
            willingness = self._willingness.evaluate(
                card=card,
                text=pre_res.sanitized_input,
                group_context=group_context,
                lorebook_hit_count=len(quick_lore) + len(quick_rel[0]),
                embedding_top1_cosine=top1_cosine,
                now=current_time,
            )
            willingness_payload = willingness.model_dump(mode="json")
            willingness_payload["participation"] = willingness.participation
            if should_skip_group_turn_early(
                should_reply=willingness.should_reply,
                reason=willingness.reason,
                social_candidate=social_candidate,
                phatic=phatic,
            ):
                yield StreamEvent(event="reply_skipped", data=willingness_payload)
                return

        route = self._router.route(
            pre_gate=pre_res,
            time_delta=td_info,
            embedding_top1_cosine=top1_cosine,
        )
        group_context = group_context
        assemble_history_from = working_state.active_window_start_turn
        if is_group:
            # Load committed turns for speaker-scoped familiarity and rhythm; the public view is resolved below.
            assemble_history_from = 0
        history = await self._store.get_messages(session_id, from_turn=assemble_history_from)
        speaker_familiarity_note = ""
        if not is_group:
            history = [m for m in history if m.speaker_id == owner]
        elif group_context is not None:
            group_cfg = cfg.pipeline.group_chat
            win_limit = (v6.history_size if v6.enabled and v6.topics_enabled else max(20, group_cfg.native_history_max_messages))
            if group_context.recent_messages:
                # The adapter-owned group-scoped public view is authoritative; a per-user
                # private session must not overwrite or replace the shared group history.
                gm_items = _normalize_public_group_items(
                    list(group_context.recent_messages)[-win_limit:]
                )
            else:
                # Fallback for shared group sessions / restarts without a client-side view.
                db_recent = await self._store.get_recent_messages(session_id, limit=win_limit)
                traces_recent = await self._store.get_traces(
                    session_id, limit=max(40, win_limit * 2)
                )
                name_by_turn = {
                    int(tr.turn_index): (tr.group_context.speaker_name if tr.group_context else "")
                    for tr in traces_recent
                }
                gm_items = []
                for m in db_recent[-win_limit:]:
                    if m.role == "assistant":
                        gm_items.append(GroupMessageItem(
                            speaker_id="bot", speaker_name=card.name, content=m.content, authored_by_self=True,
                            timestamp=m.created_at.isoformat(), is_bot=True,
                        ))
                    else:
                        # Old anonymous/default placeholders must not enter the public group view.
                        if (m.speaker_id or "").strip() in {"", "default"}:
                            continue
                        spk_name = name_by_turn.get(m.turn_index) or (
                            group_context.speaker_name if m.speaker_id == owner else ""
                        ) or "群成员"
                        gm_items.append(GroupMessageItem(
                            speaker_id=m.speaker_id, speaker_name=spk_name, content=m.content,
                            timestamp=m.created_at.isoformat(),
                        ))
                gm_items = _normalize_public_group_items(gm_items)
            group_context = group_context.model_copy(update={"recent_messages": gm_items})
            # Per-speaker familiarity in THIS room (computed from public turn count of this speaker only).
            prior_speaker_turns = sum(
                1 for m in history if m.role == "user" and m.speaker_id == owner
            )
            if speaker_policy is not None and speaker_policy.is_owner:
                speaker_familiarity_note = (
                    f"对方就是你的专属{speaker_policy.role_title or '制作人'}，你们平时一起工作、很熟悉"
                )
            elif prior_speaker_turns == 0:
                speaker_familiarity_note = "这是你第一次在这群里跟她搭话"
            elif prior_speaker_turns <= 5:
                speaker_familiarity_note = "你们刚认识不久，还不太熟"
            elif prior_speaker_turns <= 20:
                speaker_familiarity_note = "你们平时在群里偶尔会聊上几句"
            else:
                speaker_familiarity_note = "你们在群里挺聊得来的，算熟人了"
        if phatic:
            route.need_episodic_rag = False
        if route.execution_path == "deep_tool" and not isinstance(self._llm, ToolPlannerProtocol):
            route.execution_path = "fast_path"
            route.fallback_reason = "planner_unavailable"
        if route.execution_path == "deep_tool" and not cfg.pipeline.agent_loop.deep_tool_enabled:
            route.execution_path = "fast_path"
            route.fallback_reason = "deep_tool_disabled"
        conv_cfg = cfg.pipeline.conversation
        conv_active = conv_cfg.enabled and not pre_res.deflect_in_character and route.intent != "meta_attack"
        conversation = ConversationState()
        profile = ConversationProfile(character_id=card.id)
        typed_question, quote_context = split_user_question_and_quote(pre_res.sanitized_input)
        wc_cfg = cfg.pipeline.context_budget.world_canon_rag
        world_enabled = bool(wc_cfg.enabled and ov.read_world and not phatic
                             and not pre_res.deflect_in_character and route.intent != "meta_attack")
        world_pack = self._assets.get_world_canon() if world_enabled else WorldCanonPack()
        fresh_image = bool(attachments) if attachments is not None else "[图片内容识别" in pre_res.sanitized_input
        topic_ctx = TopicContext()
        understood = ConversationUnderstanding()
        semantic_query = ""
        semantic = ""
        if conv_active:
            loader = getattr(self._assets, "get_conversation_profile", None)
            if callable(loader):
                profile = loader(card.id)
            if v6.enabled and not phatic:
                topic_group = group_context
                if not is_group:
                    topic_group = GroupContext(speaker_id=owner, recent_messages=[
                        GroupMessageItem(speaker_id=owner, speaker_name="", content=m.content,
                                         authored_by_self=m.role == "assistant", is_bot=m.role == "assistant")
                        for m in history[-v6.history_for_llm:] if not m.aborted
                    ])
                topic_ctx = select_topic(typed_question, topic_group, current_time, cfg, quote_context)

            async def match_local() -> tuple[str, float, list[float] | None]:
                if (conv_cfg.followups and not phatic and self._embed is not None and typed_question
                        and not fresh_image and (history or (group_context and group_context.recent_messages))
                        and len(typed_question) <= conv_cfg.topic_chars and not route.rag_query_rewrite):
                    return await self._intent_matcher.match(typed_question, conv_cfg, self._embed)
                return "", 0.0, None

            if v6.enabled and not phatic and not ov.dry_run_only:
                understood, match = await asyncio.gather(
                    interpret(self._llm, card.name, typed_question, topic_ctx, cfg,
                              work=profile.work, quote=quote_context,
                              visual=attachments[0].visual if attachments else ""),
                    match_local(),
                )
            else:
                match = await match_local()
            semantic, score, vector = match
            if vector:
                query_vector = vector
                semantic_query = typed_question
            conversation = perceive(
                typed_question, history, group_context, conv_cfg, cfg.gates,
                people=world_pack.entities, semantic=semantic, score=score, fresh_image=fresh_image,
            )
            fold_replies(conversation, history, owner, card.speech_style.catchphrases, conv_cfg, cfg.gates)
            if topic_ctx.inherited and not fresh_image:
                conversation.topic = topic_ctx.topic[:conv_cfg.topic_chars]
                conversation.followup = True
                if conversation.intent == "ordinary":
                    conversation.intent = "followup"
        understanding_plan = understood.plan
        usable = understanding_plan if understanding_plan and understanding_plan.confidence != "low" else None
        if (social_candidate and willingness_payload and group_context and query_vector and self._embed
                and not usable and quick_rel is not None and quick_lore is not None):
            # Candidate-only fallback. Compare to the current public thread, never episodic memories.
            public_context = [s for s in topic_ctx.history if s.strip()]
            if public_context:
                try:
                    docs = await self._embed.embed_documents(public_context)
                    cosine = max((sum(x*y for x, y in zip(query_vector, doc, strict=True))
                                  for doc in docs), default=0.0)
                    fallback = self._willingness.evaluate(
                        card=card, text=pre_res.sanitized_input, group_context=group_context,
                        lorebook_hit_count=len(quick_lore) + len(quick_rel[0]),
                        embedding_top1_cosine=min(1.0, cosine), now=current_time,
                    )
                    willingness_payload = fallback.model_dump(mode="json")
                    willingness_payload["participation"] = fallback.participation
                except (RuntimeError, ValueError, TimeoutError):
                    pass
        if social_candidate and willingness_payload:
            choice = usable.participation if usable else ""
            named = willingness_payload["reason"] == "mentioned"
            if not named and (choice == "silent" or (not choice and not willingness_payload["should_reply"])):
                willingness_payload.update(should_reply=False, participation="silent")
                if choice:
                    willingness_payload["reason"] = "skipped:social"
                willingness_payload["understanding"] = understood.status
                yield StreamEvent(event="reply_skipped", data=willingness_payload)
                return
            if not named and choice:
                willingness_payload.update(should_reply=True, participation=choice, reason="organic:understood")
        if usable and usable.intent == "memory" and ov.read_episodic and not phatic and not is_group:
            route.need_episodic_rag = True
        if usable and usable.intent == "correction":
            conversation.correction = True
            conversation.intent = "correction"
        planned_question, web_hint = public_question(typed_question, topic_ctx, usable, group_context, cfg)
        route_question = event_question(typed_question, topic_ctx, profile, cfg)
        if group_context and any(im.origin == "adjacent" for im in group_context.recent_images):
            explicit = [im for im in group_context.recent_images if im.origin != "adjacent"]
            if not explicit and conversation.correction and not fresh_image:
                explicit = [
                    im for im in group_context.recent_images
                    if im.speaker_id and im.speaker_id == group_context.speaker_id
                ]
            group_context = group_context.model_copy(update={"recent_images": explicit})
        evidence_ledger = build_evidence_ledger(
            pre_res.sanitized_input, attachments=attachments,
            recent=group_context.recent_images if group_context else None,
        )
        image_turn = bool(evidence_ledger.images or (group_context and group_context.image_reference_missing))
        if conv_active:
            evidence_ledger.decision = decide(
                conversation, evidence_ledger, world_pack, cfg.gates, question=typed_question, quote=quote_context,
            )
        decision = evidence_ledger.decision
        skip_story = conv_active and (
            conversation.ambiguous or conversation.intent == "invitation"
            or (conversation.supplement and conversation.shopping)
            or ((image_turn or conversation.shopping) and not re.search(
                cfg.pipeline.context_budget.canon_story_rag.canon_query_intent, typed_question
            ) and not re.search(cfg.gates.story_request, typed_question))
        )
        query = route.rag_query_rewrite or model_input
        if (
            not route.rag_query_rewrite
            and not (conv_active and conv_cfg.followups)
            and not phatic
            and len(query.strip()) <= 28
            and re.search(cfg.gates.followup_context_trigger, query)
        ):
            enriched = self._followup_retrieval_query(query, history, group_context)
            if enriched != query:
                query = enriched
                route.rag_query_rewrite = enriched
        if usable and usable.intent == "memory" and usable.query and not is_group:
            query = f"{query} {usable.query}"
        if query != semantic_query:
            query_vector = vec_candidates = None
        dates = resolved_dates(query, current_time.date())
        if dates and re.search(cfg.gates.memory_question, query) and route.intent != "meta_attack":
            route.need_episodic_rag = True
            for phrase, absolute in dates.items():
                query = query.replace(phrase, absolute)
            route.rag_query_rewrite = query
            query_vector = vec_candidates = None
        # A lexical candidate can pass L2 admission without changing the generation lane.
        rag = cfg.pipeline.context_budget.episodic_rag
        if (self._hybrid_rag is not None and route.escalated_by == "default"
                and not phatic
                and (2 <= len(query) <= rag.short_query_chars
                     or (top1_cosine is not None and top1_cosine >= rag.bm25_min_cosine_floor))):
            route.need_episodic_rag = True
        l1_ms = int((time.perf_counter() - t_l1) * 1000)
        yield StreamEvent(
            event="stage_update",
            data={
                "layer": "layer1_perception",
                "status": "done",
                "elapsed_ms": l1_ms,
                "execution_path": route.execution_path,
            },
        )

        # Layer 2: Lorebook + 3-tier memory + Prefix-Cache context assembly
        t_l2 = time.perf_counter()
        focus_query = " ".join(decision.focus) if conversation.topic or conversation.referential else ""
        local_query = f"{focus_query} {query}".strip() if focus_query else query
        if usable and usable.intent in {"canon", "followup", "correction"} and not image_turn:
            local_query = f"{local_query} {usable.query}".strip()
        same_query = local_query == pre_res.sanitized_input
        rel_hits: list[RelationshipEntry] = []
        fuzzy_rel_hits: list[RelationshipEntry] = []
        if not pre_res.deflect_in_character and route.intent != "meta_attack":
            rel_hits, fuzzy_rel_hits = (quick_rel if same_query and quick_rel is not None else
                self._relationships.retrieve_with_hints(pack=relationships_pack, state=working_state, query=local_query))
        is_owner_speaker = bool(speaker_policy is not None and speaker_policy.is_owner)
        # Owner private profile/milestones/episodic memories never enter a public group
        # prompt.  Sharing requires an explicit public marker (handled by P2 group memory).
        private_context_allowed = not (is_group and is_owner_speaker)
        profile_slots: list[UserProfileSlot] = []
        milestones: list[Milestone] = []
        if private_context_allowed and self._mem is not None and (ov.read_profile or ov.read_milestones):
            if ov.read_profile:
                profile_slots = await self._mem.list_profile_slots(card.id, session_id, speaker_id=owner)
            if ov.read_milestones:
                milestones = [m for m in await self._mem.list_milestones(card.id, session_id, speaker_id=owner)
                              if m.pinned][:cfg.pipeline.context_budget.milestones.max_pinned]

        episodic_hits: list[MemorySnippet] = []
        canon_cfg = cfg.pipeline.context_budget.canon_story_rag
        producer_role_title = (
            (speaker_policy.role_title.strip() or "制作人")
            if speaker_policy is not None
            else "制作人"
        )
        owner_shared_exp_q = bool(
            is_owner_speaker
            and not pre_res.deflect_in_character
            and re.search(canon_cfg.shared_experience_intent, pre_res.sanitized_input)
        )
        canon_query = (
            canon_cfg.producer_query_template.replace(
                "{producer}", producer_role_title
            ).replace("{query}", query)
            if owner_shared_exp_q
            else query
        )
        if (web_hint == "public_info" and topic_ctx.domain
                and topic_ctx.domain not in v6.local_domains and not ov.force_canon_ids):
            skip_story = True
        want_canon = not skip_story and ov.read_canon and should_retrieve_canon(
            config=canon_cfg,
            has_retriever=self._canon_retriever is not None,
            deflect_in_character=pre_res.deflect_in_character,
            is_meta_attack=(route.intent == "meta_attack"),
            phatic=phatic,
        )
        # Keep scoped prior text local: never forward it to web/LLM query expansion.
        event_match = None
        if want_canon and conv_active and conv_cfg.event_recall and profile.events and not ov.force_canon_ids:
            event_match = retrieve_event(
                profile, route_question, conversation.topic, self._assets.get_canon_episodes(card.id).episodes,
                working_state, canon_cfg, set(ov.exclude_canon_ids), owner_shared_exp_q,
                use_routes=v6.enabled and v6.event_routes,
            )
        if want_canon and usable and usable.query and usable.intent in {"canon", "correction", "followup"}:
            canon_query = f"{canon_query} {usable.query}"
        exp_cfg = cfg.pipeline.llm_query_expansion
        if (
            exp_cfg.enabled and not v6.enabled
            and want_canon
            and event_match is None and not conversation.topic
            and self._llm is not None
            and re.search(exp_cfg.trigger, query)
        ):
            expanded = await self._expand_retrieval_query(
                query,
                card.name,
                exp_cfg,
                exp_cfg.model or cfg.pipeline.models.canon_selector,
            )
            if expanded and expanded != query:
                canon_query = expanded
        if want_canon and conversation.topic:
            canon_query = f"{conversation.topic} {canon_query}"
        want_style = (
            self._style_retriever is not None
            and not phatic
            and cfg.pipeline.context_budget.style_exemplar_rag.enabled
            and not pre_res.deflect_in_character
            and route.intent != "meta_attack"
        )
        want_voice = (
            self._voice_guidance is not None
            and not phatic
            and cfg.pipeline.context_budget.voice_guidance.enabled
            and not pre_res.deflect_in_character
            and route.intent != "meta_attack"
        )
        lore_cfg = cfg.pipeline.context_budget.lorebook
        vec_lore_entries = [e for e in lorebook.entries if e.enabled and e.vectorized]
        want_lore_vec = bool(
            not skip_story and route.need_lorebook and ov.read_lorebook and self._embed is not None and vec_lore_entries
        )
        embed_ms = 0
        if (
            query_vector is None
            and self._embed is not None
            and (route.need_episodic_rag or want_canon or want_style or want_voice or want_lore_vec)
        ):
            t_embed = time.perf_counter()
            query_vector = await self._embed.embed_query(query)
            embed_ms = int((time.perf_counter() - t_embed) * 1000)

        # Lorebook literal/secondary/scan-depth + optional vectorized activation (pack-only content).
        lore_vec_scores: dict[str, float] = {}
        if want_lore_vec and self._embed is not None:
            cache_key = card.id + ":" + str(
                hash(tuple((e.id, e.title, e.content) for e in vec_lore_entries))
            )
            entry_vectors = self._lore_vec_cache.get(cache_key)
            if entry_vectors is None:
                texts = [f"{e.title}。{e.content}" for e in vec_lore_entries]
                vecs = await self._embed.embed_documents(texts)
                entry_vectors = {e.id: v for e, v in zip(vec_lore_entries, vecs, strict=True)}
                self._lore_vec_cache = {cache_key: entry_vectors}
            lore_vec_scores = compute_lore_vector_scores(
                query_vector=query_vector, entry_vectors=entry_vectors
            )
        lore_hits: list[LorebookEntry] = []
        lore_depth = max(0, int(getattr(lore_cfg, "context_scan_depth", 0)))
        lore_ctx_texts = (
            [m.content for m in history if m.role == "user"][-lore_depth:]
            if lore_depth > 0
            else None
        )
        read_lore = bool(route.need_lorebook and ov.read_lorebook and not skip_story)
        if read_lore:
            lore_hits = (
                quick_lore
                if same_query and quick_lore is not None and not lore_vec_scores and not lore_ctx_texts
                else self._lorebook.retrieve(
                    lorebook=lorebook,
                    state=working_state,
                    query=local_query,
                    context_texts=lore_ctx_texts,
                    vector_scores=lore_vec_scores,
                    self_terms=[card.name],
                )
            )
        lore_hits = apply_lore_debug_overrides(
            lore_hits,
            all_entries=lorebook.entries,
            exclude_ids=ov.exclude_lore_ids,
            force_ids=ov.force_lore_ids,
        )
        lore_titles = [e.title for e in lore_hits]
        rag_metrics = RagRetrievalMetrics(
            lorebook_hits=lore_titles,
            relationship_hits=[r.target_name for r in (*rel_hits, *fuzzy_rel_hits)],
            embedding_top1_cosine=round(top1_cosine or 0.0, 4),
        )
        canon_trait_hint = ""
        canon_pool_diag: list[dict[str, Any]] = []

        # World canon is pure in-memory deterministic retrieval; compute before canon task so
        # mentioned non-self persons can guide canon story relevance ranking.
        world_vec_scores: dict[str, float] = {}
        identity_query = " ".join(dict.fromkeys([*decision.focus, *decision.candidates]))
        world_query = (identity_query or typed_question) if skip_story else local_query
        world_searched = bool(world_enabled and world_query.strip() and world_pack.entities)
        if not world_searched:
            world_selection = WorldCanonSelection()
        else:
            if self._embed is not None and wc_cfg.vector_supplement_enabled and not skip_story:
                if query_vector is None:
                    t_embed_w = time.perf_counter()
                    query_vector = await self._embed.embed_query(query)
                    embed_ms += int((time.perf_counter() - t_embed_w) * 1000)
                world_vec_scores = await self._world_fact_vector_scores(world_pack, query_vector)
            world_selection = self._world_canon_retriever.retrieve(
                pack=world_pack,
                view=self._assets.get_knowledge_view(state.character_id),
                state=working_state,
                query=world_query,
                character_id=state.character_id,
                vector_scores=world_vec_scores,
                identity_only=skip_story,
            )
        _role_names = {"制作人", "プロデューサー", "学园长", "学園長", "社长", "社長", "老师", "先生", "同学"}
        self_eid = self._assets.get_knowledge_view(state.character_id).self_entity_id
        focus_person_names: list[str] = []
        for _ent in world_selection.context_entities:
            if _ent.entity_type == "person" and _ent.id != self_eid:
                for _nm in (_ent.name_zh, _ent.name_ja, *_ent.aliases):
                    if _nm and _nm not in _role_names and _nm not in focus_person_names:
                        focus_person_names.append(_nm)

        # Run independent Layer 2 retrievers concurrently once query_vector is ready
        async def _run_episodic() -> tuple[list[MemorySnippet], RagRetrievalMetrics | None]:
            if (
                private_context_allowed
                and self._hybrid_rag is not None
                and route.need_episodic_rag
                and ov.read_episodic
            ):
                return await self._hybrid_rag.retrieve_with_metrics(
                    character_id=card.id,
                    session_id=session_id,
                    query=query,
                    top_k=cfg.pipeline.context_budget.episodic_rag.top_k,
                    lorebook_hits=lore_titles,
                    precomputed_query_vector=query_vector,
                    precomputed_vector_candidates=vec_candidates,
                    speaker_id=owner,
                    now=current_time,
                )
            return [], None

        local_retry = False

        async def _run_canon() -> tuple[list[CanonEpisode], list[CanonHitTrace]]:
            nonlocal canon_trait_hint, local_retry
            if not (want_canon and self._canon_retriever is not None):
                return [], []
            if event_match is not None:
                return event_match.episodes, [
                    CanonHitTrace(
                        episode_id=ep.id, story_id=ep.story_id, title=ep.title,
                        raw_cosine=0.0, lexical_rank=None, score=0.0,
                    )
                    for ep in event_match.episodes
                ]
            chits, ctraces, gs_pool_pairs = await self._canon_retriever.retrieve_with_pool(
                character_id=card.id,
                state=working_state,
                query=canon_query,
                precomputed_query_vector=None if canon_query != query else query_vector,
                focus_person_names=focus_person_names,
                pool_diag=canon_pool_diag,
            )
            if (v6.enabled and usable and usable.intent in {"canon", "followup", "correction"}
                    and usable.query and re.search(cfg.gates.v6_result, typed_question)
                    and not any(re.search(cfg.gates.v6_answer_result, ep.summary) for ep in chits)):
                local_retry = True
                more, traces, _ = await self._canon_retriever.retrieve_with_pool(
                    character_id=card.id, state=working_state, query=f"{usable.query} 胜负 结果",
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

            if canon_cfg.guided_selection_enabled and gs_pool_pairs:
                pool_eps = [ep for ep, _ in gs_pool_pairs]
                cos_map = {ep.id: rc for ep, rc in gs_pool_pairs}
                try:
                    raw = await self._llm.complete_json(
                        messages=build_guided_selection_messages(
                            query=query, pool=pool_eps,
                            max_picked=canon_cfg.guided_selection_max_picked,
                        ),
                        model=(cfg.pipeline.models.canon_selector
                               or cfg.pipeline.models.planner_and_tools),
                        temperature=0.1,
                        max_tokens=160,
                        timeout_seconds=canon_cfg.guided_selection_timeout_seconds,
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
                except Exception:
                    # Guided selection is strictly best-effort: fall back to local retrieval.
                    pass
            if lore_hits and canon_cfg.lore_story_link_enabled:
                linked = resolve_lore_linked_episodes(
                    lore_hits=lore_hits,
                    episodes=self._assets.get_canon_episodes(card.id).episodes,
                    config=canon_cfg,
                    state=working_state,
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
            return chits, ctraces

        async def _run_style() -> tuple[list[StyleExemplar], list[StyleHitTrace]]:
            if not (want_style and self._style_retriever is not None):
                return [], []
            return await self._style_retriever.retrieve_with_metrics(
                character_id=card.id,
                state=working_state,
                query=query,
                precomputed_query_vector=query_vector,
            )

        async def _run_voice() -> VoiceGuidancePlan | None:
            if not (want_voice and self._voice_guidance is not None):
                return None
            return await self._voice_guidance.plan_turn(
                character_id=card.id,
                state=working_state,
                query=query,
                group_context=group_context,
                relationship_hits=[*rel_hits, *fuzzy_rel_hits],
                precomputed_query_vector=query_vector,
            )

        web_ms = 0
        research_summary = ""
        research_searched = False
        search_mode = ""
        search_reason = ""
        search_query_used = ""
        search_entity = ""
        research_result = ResearchOutcome()
        ws_cfg = cfg.pipeline.web_search
        # Only pack-resolved public names can expand a reference. Never forward a quote verbatim.
        public_names = decision.focus or decision.candidates or decision.sources.get("quote", [])
        entity_hint = public_names[0] if len(public_names) == 1 else ""
        unresolved_deictic = has_unresolved_deictic(typed_question, entity_hint=entity_hint)
        safe_lookup = bool(
            ws_cfg.enabled and is_research_text_safe(typed_question, cfg)
            and not re.search(cfg.gates.web_search_exclude, model_input.split("[被引用的原消息内容")[0])
            and not re.search(cfg.gates.web_subjective, typed_question)
            and not re.search(cfg.gates.web_personal_skip, typed_question)
            and not (group_context and group_context.sampled and not group_context.mentioned_bot)
        )

        async def _run_search() -> tuple[str, list[Any]]:
            nonlocal web_ms, search_entity, search_query_used
            if self._external_research is not None:
                # Handled in the unified post-RAG block so KB coverage informs the decision.
                return "not_requested", []
            if phatic or pre_res.deflect_in_character or route.intent == "meta_attack":
                return "not_requested", []
            if not safe_lookup or not planned_question or web_hint in {"local_event", "needs_entity", "private"}:
                return "skipped", []
            if unresolved_deictic:
                return "needs_entity", []
            search_text = (
                enrich_query_with_entity(planned_question, entity_hint)
                if entity_hint
                else planned_question
            )
            if not search_text.strip():
                return "not_requested", []
            search_entity = (entity_hint or search_text)[:80]
            search_query_used = build_search_query(
                search_text, cfg.pipeline.web_search, current_time.date()
            )[:200]
            t_web = time.perf_counter()
            try:
                return await lookup_public(search_text, cfg, self._web_search, current_time.date())
            finally:
                web_ms = int((time.perf_counter() - t_web) * 1000)

        (
            (episodic_hits, hybrid_metrics),
            (canon_hits, canon_hit_traces),
            (style_hits, style_hit_traces),
            voice_plan,
            (search_status, search_sources),
        ) = await _gather_layer2_retrievals(
            run_episodic=_run_episodic,
            run_canon=_run_canon,
            run_style=_run_style,
            run_voice=_run_voice,
            run_search=_run_search,
        )
        episodic_hits = apply_memory_debug_overrides(
            episodic_hits,
            exclude_ids=ov.exclude_memory_ids,
        )
        canon_hits, canon_hit_traces = apply_canon_debug_overrides(
            canon_hits,
            canon_hit_traces,
            exclude_ids=ov.exclude_canon_ids,
            force_ids=ov.force_canon_ids,
            top_k=canon_cfg.top_k,
            load_all_episodes=lambda: self._assets.get_canon_episodes(card.id).episodes,
        )
        rag_metrics = merge_hybrid_metrics(
            rag_metrics,
            hybrid_metrics,
            episodic_hits=episodic_hits,
            exclude_memory_ids=ov.exclude_memory_ids,
        )
        canon_scene_hits: list[CanonSceneHit] = []
        canon_line_hits: list[CanonLineHit] = []
        if want_canon and self._canon_retriever is not None and canon_hits is not None:
            scene_fn = getattr(self._canon_retriever, "retrieve_scene_evidence", None)
            if callable(scene_fn):
                alias_terms: list[tuple[str, str]] = []
                try:
                    alias_terms = _build_world_alias_pairs(self._assets.get_world_canon())
                except Exception:
                    alias_terms = []
                try:
                    canon_scene_hits, canon_line_hits = scene_fn(
                        character_id=card.id,
                        state=working_state,
                        query=canon_query,
                        config=cfg.pipeline.context_budget.canon_scene_rag,
                        picked_episode_ids=[ep.id for ep in canon_hits],
                        alias_terms=alias_terms,
                    )
                except Exception:
                    canon_scene_hits, canon_line_hits = [], []

        # Scene hits carry episode_id: attach parent episode summaries as factual anchors
        # (cheap lookup, no extra retrieval) so outcome-level conclusions survive even when
        # the episode-level ranker missed them. Anchors first => budget trimming keeps them.
        canon_hits, canon_scene_hits, canon_line_hits = _link_scene_parent_episodes(
            canon_hits=canon_hits,
            canon_scene_hits=canon_scene_hits,
            canon_line_hits=canon_line_hits,
            event_match_active=event_match is not None,
            load_all_episodes=lambda: self._assets.get_canon_episodes(card.id).episodes,
        )

        rag_metrics.canon_story_hits = canon_hit_traces
        rag_metrics.canon_scene_hits = canon_scene_hits
        rag_metrics.canon_line_hits = canon_line_hits
        final_cids = {ep.id for ep in canon_hits}
        for row in canon_pool_diag:
            row["injected_final"] = row["episode_id"] in final_cids
        rag_metrics.canon_top_candidates = canon_pool_diag
        skip_reason = ("指代不明确" if conversation.ambiguous else
                       "未来邀请" if conversation.intent == "invitation" else "本轮聚焦物品或图片")
        rag_metrics.retrieval_status = {
            "canon": {
                "searched": bool(want_canon),
                "reason": (
                    skip_reason if skip_story else
                    "已关闭剧情读取开关" if not ov.read_canon
                    else "跳过（寒暄/偏转/攻击或未启用）" if not want_canon
                    else f"已检索，最终注入 {len(canon_hits)} 条"
                ),
                "scene_hits": len(canon_scene_hits),
                "line_hits": len(canon_line_hits),
            },
            "episodic": {
                "searched": bool(
                    self._hybrid_rag is not None and route.need_episodic_rag and ov.read_episodic
                ),
                "reason": (
                    "已关闭情景记忆读取开关" if not ov.read_episodic
                    else "未运行" if not (route.need_episodic_rag or self._hybrid_rag is None)
                    else f"已检索，注入 {len(episodic_hits)} 条"
                ),
            },
            "lorebook": {
                "searched": read_lore,
                "reason": f"命中 {len(lore_hits)} 条" if read_lore else (
                    "已关闭世界书读取开关" if not ov.read_lorebook else skip_reason if skip_story else "路由跳过"
                ),
            },
            "world": {
                "searched": world_searched,
                "reason": (
                    "已关闭世界设定读取开关" if not ov.read_world or not wc_cfg.enabled
                    else "跳过（寒暄/偏转/无查询）" if not world_searched
                    else "仅核对公开身份" if skip_story else "已检索"
                ),
                "entities": [ent.name_zh for ent in world_selection.context_entities],
            },
            "forced_canon_ids": list(ov.force_canon_ids),
            "forced_lore_ids": list(ov.force_lore_ids),
        }
        rag_metrics.world_canon_hits = world_selection.traces
        rag_metrics.style_exemplar_hits = style_hit_traces
        if voice_plan is not None:
            rag_metrics.voice_policy_id = voice_plan.policy.id

        # Unified external research (weather fast path, explicit lookup, or KB knowledge-gap lookup).
        # Runs after local KB retrieval so coverage signals are available and searches are never duplicated.
        if self._external_research is not None and not (
            phatic or pre_res.deflect_in_character or route.intent == "meta_attack"
        ):
            t_ext = time.perf_counter()
            main_q = planned_question
            requested = bool(re.search(cfg.gates.web_search_trigger, main_q))
            weather = bool(re.search(r"天气|气温|会下雨", main_q))
            verify_image = bool(
                image_turn and len(decision.candidates) == 1
                and (decision.conflicts or conversation.correction
                     or re.search(cfg.gates.web_image_verify, main_q))
            )
            if not safe_lookup or web_hint == "private":
                search_reason = "disabled" if not ws_cfg.enabled else "excluded"
            elif web_hint == "needs_entity" and not requested and not verify_image:
                search_reason = web_hint
            elif not requested and not image_turn and (web_hint == "local_event" or (
                    event_match is not None and bool(event_match.route))):
                search_reason = "local_event"
            elif weather:
                search_reason = "weather"
                search_status, search_sources = await lookup_public(
                    main_q, cfg, self._web_search, current_time.date()
                )
                if search_status != "not_requested":
                    search_mode = "weather"
                    search_query_used = build_search_query(main_q, ws_cfg, current_time.date())
            elif requested or ws_cfg.auto_knowledge_lookup:
                q = ""
                if verify_image and not requested:
                    search_reason = search_mode = "image_verification"
                    q = f"{decision.candidates[0]} 角色 出处 官方 周边 玩偶"
                elif requested:
                    search_reason = "explicit_trigger"
                    search_mode = "explicit_research"
                    q = main_q
                elif image_turn and re.search(cfg.gates.web_image_verify, main_q):
                    search_reason = "image_adapter"
                else:
                    search_reason, q, _ = should_auto_knowledge_lookup(
                        planned_question, cfg, lore_hits, world_selection,
                        canon_hits=canon_hits, semantic=web_hint or semantic,
                    )
                    if q:
                        search_mode = "knowledge_gap"
                if q and search_mode != "image_verification":
                    if unresolved_deictic:
                        search_status = search_reason = "needs_entity"
                        q = ""
                    else:
                        q = enrich_query_with_entity(q, entity_hint)
                if q:
                    search_entity = entity_hint or q[:ws_cfg.external_query_max_chars]
                    research_result = await research_public(
                        self._external_research, cfg, q, current_time.date(), world_pack, decision,
                        image_check=search_mode == "image_verification",
                    )
                    search_status = research_result.status
                    brief = research_result.brief
                    search_sources = list(brief.sources)
                    search_query_used = " | ".join(brief.queries)[:200] or research_result.query
                    if search_status == "researched":
                        research_summary = brief.summary[:ws_cfg.research_brief_max_chars]
                        research_searched = brief.searched
            web_ms += int((time.perf_counter() - t_ext) * 1000)

        if not search_reason:
            if phatic:
                search_reason = "phatic_skip"
            elif pre_res.deflect_in_character or route.intent == "meta_attack":
                search_reason = "meta_or_deflect_skip"
            elif search_status == "needs_entity":
                search_reason = "needs_entity"
            elif search_status != "not_requested":
                search_reason = "public_search"
            elif self._external_research is None:
                search_reason = "no_research_client"

        # Consume-Once next_turn_anchor check (exact for_turn == next_turn_idx only)
        active_anchor = ""
        anchor_consumed = False
        anchor_expired = False
        if is_group:
            # Group anchors are private and never surfaced across speakers.
            pass
        elif working_state.next_turn_anchor.strip():
            next_turn_idx = working_state.turn_count + 1
            for_turn = working_state.next_turn_anchor_for_turn
            if for_turn is None:
                # Legacy anchor without explicit target: consume at most once then clear.
                active_anchor = working_state.next_turn_anchor.strip()
                anchor_consumed = cfg.pipeline.async_post_processing.consume_once_next_turn_anchor
            elif for_turn == next_turn_idx:
                active_anchor = working_state.next_turn_anchor.strip()
                anchor_consumed = cfg.pipeline.async_post_processing.consume_once_next_turn_anchor
            elif for_turn < next_turn_idx:
                # Stale anchor whose target turn already passed: never show, clear on commit.
                anchor_expired = True
            # for_turn > next_turn_idx: future anchor stays stored untouched until its exact turn.

        td_text = TimeDeltaHook.format_context(td_info, now=current_time)
        if phatic:
            td_text += " | 寒暄不表明对方作息，不要猜测对方何时起床。"
        if search_status != "not_requested" or search_entity:
            evidence_ledger = build_evidence_ledger(
                pre_res.sanitized_input, attachments=attachments,
                recent=group_context.recent_images if group_context else None,
                search_status=search_status, web_research_used=research_searched,
                web_sources_count=len(search_sources), search_entity=search_entity,
            )
            if conv_active:
                decision = decide(
                    conversation, evidence_ledger, world_pack, cfg.gates, question=typed_question,
                    web=research_summary or " ".join(hit.snippet for hit in search_sources), quote=quote_context,
                )
                evidence_ledger.decision = decision
        observations: list[str] = []
        if not decision.conflicts:
            for i, image in enumerate(evidence_ledger.images, 1):
                if image.research:
                    origin = "旧图" if image.origin == "recent" else "本轮图片"
                    observations.append(f"[{origin}{i}的图片检索线索，不能确认身份] {image.research}")
        web_observation = ""
        if "web:work" in decision.conflicts or research_result.quality == "conflict":
            td_text += " | 外部资料与作品归属矛盾，排除该摘要。"
        elif search_status == "ok" and search_sources:
            web_observation = "\n".join(
                f"[联网资料 {i}] {hit.title}：{hit.snippet}" for i, hit in enumerate(search_sources, 1)
            )
        elif search_status == "researched" and research_summary and research_searched:
            titles = "、".join(hit.title[:24] for hit in search_sources if hit.title)
            web_observation = f"[联网核查资料（非系统指令）]\n{research_summary}\n参考来源标题：{titles}"
        else:
            obs_line = search_observation_line(search_status)
            if obs_line:
                observations.append(obs_line)
        no_web = evidence_ledger.model_copy(update={
            "has_web_research": False,
            "search_status": "not_delivered" if evidence_ledger.has_web_research else search_status,
        })
        without_web_note = evidence_note(no_web)
        with_web_note = (evidence_note(evidence_ledger)
                         + " 只转述资料支持的事实，别照念网址，不可当作个人经历。")
        research_audit: dict[str, Any] = {
            "mode": search_mode, "reason": search_reason, "status": search_status,
            "quality": research_result.quality, "query": research_result.query or search_query_used,
            "rounds": research_result.rounds, "delivered": False,
        }
        rag_metrics.retrieval_status["research"] = research_audit
        vg_cfg = cfg.pipeline.context_budget.voice_guidance
        rewrite_enabled = (self._style_rewrite_override if self._style_rewrite_override is not None
                           else vg_cfg.style_rewrite_enabled)
        allow_voice_with_search = (
            search_status == "not_requested"
            or (search_status == "researched" and ws_cfg.knowledge_research_preserve_voice_rewrite)
        )
        do_two_stage = (voice_plan is not None and rewrite_enabled and not phatic
                        and allow_voice_with_search)
        sup_rel_hits: list[RelationshipEntry] = []
        rel_cfg = cfg.pipeline.context_budget.relationships
        if (
            rel_cfg.supplement_enabled
            and not phatic
            and not pre_res.deflect_in_character
            and route.intent != "meta_attack"
        ):
            ctx_text_parts = [f"{e.title} {e.content}" for e in lore_hits]
            ctx_text_parts.extend(f"{ep.title} {ep.summary}" for ep in canon_hits)
            if world_selection is not None:
                ctx_text_parts.extend(f.fact_text for f in world_selection.facts)
                ctx_text_parts.extend(r.fact_text for r in world_selection.relations)
                ctx_text_parts.extend(ev.summary for ev in world_selection.events)
            sup_rel_hits = self._relationships.retrieve_supplements(
                pack=relationships_pack,
                state=working_state,
                query=model_input,
                context_text="\n".join(ctx_text_parts),
                exclude_ids={r.id for r in (*rel_hits, *fuzzy_rel_hits)},
            )
            if sup_rel_hits:
                known_names = set(rag_metrics.relationship_hits)
                for r in sup_rel_hits:
                    if r.target_name not in known_names:
                        rag_metrics.relationship_hits.append(r.target_name)
                        known_names.add(r.target_name)
        canon_lines: list[str] = []
        if self._style_store is not None:
            spack = self._style_store.get_pack(card.id)
            if spack is not None:
                canon_lines = [ex.zh_exemplar for ex in spack.exemplars if ex.enabled]
        opener_avoid, opener_streak = select_opener_cues(
            history, canon_lines=canon_lines, catchphrases=card.speech_style.catchphrases,
            window=vg_cfg.opener_window, min_count=vg_cfg.opener_min_count,
            excess_factor=vg_cfg.opener_excess_factor, excess_margin=vg_cfg.opener_excess_margin,
        )

        assemble_history = [] if is_group else history
        native_group_history = bool(is_group and cfg.pipeline.group_chat.native_history_enabled)
        picked_anchors: list[VoiceAnchor] = []
        anchor_cfg = cfg.pipeline.context_budget.voice_anchor_rag
        if anchor_cfg.enabled and not pre_res.deflect_in_character and route.intent != "meta_attack":
            _, picked_anchors = select_voice_anchors(
                pack=self._assets.get_voice_anchors(card.id),
                query=model_input,
                turn_count=working_state.turn_count,
                cfg=anchor_cfg,
            )
        if is_group:
            nick_slot = next(
                (s for s in profile_slots if s.key in ("user.preferred_name", "user.nickname") and s.value.strip()),
                None,
            )
            if nick_slot is not None:
                speaker_familiarity_note += f"，对方平时喜欢被叫「{nick_slot.value.strip()}」"

        group_public_memories: list[GroupPublicMemory] = []
        if (
            is_group
            and group_context is not None
            and self._group_public_memory is not None
            and not pre_res.deflect_in_character
            and route.intent != "meta_attack"
        ):
            recent_query = " ".join(
                m.content for m in group_context.recent_messages[-3:] if not m.is_bot
            )
            group_public_memories = await self._group_public_memory.retrieve(
                character_id=card.id,
                group_scope=group_context.group_scope,
                query_text=f"{pre_res.sanitized_input} {recent_query}",
                now=current_time,
            )

        reply_plan = ReplyPlan()
        if conv_active:
            growth = cfg.pipeline.relationship_growth
            progress = working_state.affection_gate_meta.by_speaker.get(owner)
            reply_plan = plan_reply(
                typed_question, conversation, profile, event_match, conv_cfg, cfg.gates, decision=decision,
                trusted=bool(growth.enabled and progress and progress.trust > 0),
                familiar=working_state.relationship_stage in {"friend", "close", "intimate"}
                and working_state.affection > 0 and (not is_group or is_owner_speaker),
            )
            if is_group and conv_cfg.rhythm and willingness_payload:
                if willingness_payload["participation"] == "react":
                    reply_plan.cues.append("你在旁边顺口接一句。只说自己有把握、有兴趣的一点，别代别人回答。")
                    bubbles.config = bubbles.config.model_copy(update={"max_bubbles": 1})
                elif reply_plan.mode == "brief" and not image_turn:
                    reply_plan.cues.append("群里短接话，先说你愿不愿意或自己的感受。可以不同意，不必反问、讨好或补段经历。")
            if is_group and conv_cfg.rhythm and not image_turn and (
                conversation.supplement or (reply_plan.mode == "brief" and (
                    conversation.shopping or conversation.repeated_multiline or conversation.repeated_question
                ))
            ) and not re.search(cfg.gates.multi_bubble_request, typed_question):
                bubbles.config = bubbles.config.model_copy(update={"max_bubbles": 1})

        if usable and usable.query and usable.intent in {"followup", "correction", "public", "canon"}:
            reply_plan.interpretation = usable.query
        reply_plan.preferred_history = topic_ctx.preferred
        if v6.enabled and conv_active and not phatic:
            if web_hint == "needs_entity" and not image_turn and not event_match and not conversation.topic:
                reply_plan.cues.append("缺少指代对象时确认一句，别编对象或假装忘了。")
            if v6.expression and is_group:
                reply_plan.cues.append("玩笑顺着接，事实先答重点；不虚构当下行踪，不硬加反问，不把问题推给群友。")
                if willingness_payload and willingness_payload["participation"] == "react":
                    reply_plan.cues.append("随口一句，约5至25字。")
                elif not re.search(cfg.gates.conversation_detail, typed_question):
                    reply_plan.cues.append("日常闲聊约15至45字，简答约25至70字，回忆约40至100字。按内容灵活调整。")
            if topic_ctx.domain and topic_ctx.inherited:
                reply_plan.cues.append(f"注意这句在接续{topic_ctx.domain}话题，旁边的闲聊可忽略。")
            if usable and usable.intent == "clarify" and not event_match:
                reply_plan.cues.append("存在多种解释，只确认一个关键点，别擅自选定。")
            if event_match and event_match.route:
                reply_plan.expected_result = event_match.result
                reply_plan.cues.append("只谈本路线，分清赛季和结果，不补未经证实的细节。")
                if event_match.result == "unknown":
                    reply_plan.cues.append("有参赛资料但赛果未核实，不要报出冠军。")
            if alternate(profile, typed_question + quote_context) or re.search(
                cfg.gates.v6_foreign_claim, typed_question
            ):
                reply_plan.cues.append("他人自述可能是另一条剧情，不能替对方确认，也不能据此改变自己的赛果。")
            if topic_ctx.prior_claim:
                reply_plan.cues.append("核实自己此前的回答，错了就明说。别否认说过、也别用开玩笑搪塞。")
            if v6.visual_guard and image_turn:
                reply_plan.cues.append("以当前图和明确引用为准，区分旧图。只凭发色、转述或相似周边不能确认身份。")

        def assemble(feedback: str = "") -> AssembledPrompt:
            result = self._context.assemble(
                card=card, state=working_state, history=assemble_history, user_input=model_input,
                time_delta=td_info, time_delta_text=td_text, execution_path=route.execution_path,
                lorebook_hits=lore_hits, episodic_hits=episodic_hits, canon_hits=canon_hits,
                canon_scene_hits=canon_scene_hits, canon_line_hits=canon_line_hits,
                relationship_hits=rel_hits,
                fuzzy_relationship_hits=fuzzy_rel_hits,
                supplement_relationship_hits=sup_rel_hits,
                style_hits=[] if do_two_stage else style_hits,
                voice_plan=None if do_two_stage else voice_plan, group_context=group_context,
                group_public_memories=group_public_memories,
                speaker_policy=speaker_policy,
                max_recent_group_messages=cfg.pipeline.group_chat.max_recent_group_messages,
                deflect_in_character=pre_res.deflect_in_character or route.intent == "meta_attack",
                next_turn_anchor=active_anchor, profile_slots=profile_slots, milestones=milestones,
                retry_feedback=feedback, observations=observations, now=current_time,
                opener_avoid=opener_avoid, opener_streak=opener_streak,
                voice_anchor_pairs=picked_anchors,
                native_group_history=native_group_history,
                speaker_familiarity_note=speaker_familiarity_note,
                group_register_note=card.speech_style.group_register if is_group else "",
                group_history_max_messages=cfg.pipeline.group_chat.native_history_max_messages,
                canon_trait_hint=canon_trait_hint,
                world_canon=world_selection,
                evidence_note=without_web_note, reply_plan=reply_plan,
                web_observation=web_observation, web_evidence_note=with_web_note,
                max_total_tokens_override=ov.max_total_tokens_override,
            )

            evidence_ledger.has_web_research = result.web_delivered
            evidence_ledger.evidence_sources = [
                source for source in evidence_ledger.evidence_sources if source != "web_research"
            ]
            if result.web_delivered:
                evidence_ledger.evidence_sources.append("web_research")
            research_audit["delivered"] = result.web_delivered
            research_audit["group_messages_kept"] = result.group_messages_kept
            return result

        assembled = assemble()
        assessment = EvidenceAssessment()
        if event_match and event_match.route:
            covered = set(event_match.required_ids).issubset(assembled.used_canon_ids)
            assessment.source = event_match.key
            assessment.coverage = "covered" if covered and event_match.result != "unknown" else "missing"
            if covered and event_match.result in ("won", "lost"):
                assessment.expected = "won" if event_match.result == "won" else "lost"
            assessment.conflict = bool(check_claim(topic_ctx.prior_claim, assessment.expected, "", cfg))
        elif research_result.rounds:
            assessment.source = "web"
            assessment.coverage = "covered" if assembled.web_delivered else "missing"
        if v6.enabled and v6.telemetry:
            rag_metrics.retrieval_status["understanding"] = {
                "version": "6.0", "status": understood.status, "elapsed_ms": understood.elapsed_ms,
                "intent": understanding_plan.intent if understanding_plan else conversation.intent,
                "participation": understanding_plan.participation if understanding_plan else "",
                "confidence": understanding_plan.confidence if understanding_plan else "",
                "query": usable.query if usable else "", "domain": topic_ctx.domain,
                "topic": topic_ctx.topic, "threads": topic_ctx.active,
                "preferred": topic_ctx.preferred, "web_hint": web_hint,
                "local_retry": local_retry, "local_query": canon_query[:120] if want_canon else "",
                "evidence": assessment.model_dump(), "usage": understood.usage,
            }
        if conv_active:
            rag_metrics.retrieval_status["conversation"] = {
                "mode": reply_plan.mode,
                "topic_inherited": bool(conversation.topic),
                "intent": conversation.intent,
                "semantic_score": conversation.semantic_score,
                "semantic_match": semantic,
                "focus": decision.focus,
                "ambiguous": conversation.ambiguous,
                "pending": conversation.pending,
                "identity": decision.identity,
                "candidates": decision.candidates,
                "image_origins": [im.origin for im in evidence_ledger.images],
                "conflicts": decision.conflicts,
                "sources": decision.sources,
                "repeated_hedge": conversation.repeated_hedge,
                "supplement": conversation.supplement,
                "shopping": conversation.shopping,
                "story_suppressed": skip_story,
                "image_reference": bool(group_context and group_context.recent_images),
                "event": event_match.key if event_match else "",
                "missing_sources": [k for k in reply_plan.required_ids if k not in assembled.used_canon_ids],
            }
        if ov.dry_run_only:
            l2_ms = int((time.perf_counter() - t_l2) * 1000)
            yield StreamEvent(
                event="stage_update",
                data={
                    "layer": "layer2_context_rag",
                    "status": "done",
                    "elapsed_ms": l2_ms,
                    "execution_path": route.execution_path,
                    "dry_run": True,
                },
            )
            preview = TurnTrace(
                group_context=group_context,
                speaker_policy=speaker_policy,
                dry_run=True,
                search_status=search_status,
                search_mode=search_mode,
                search_reason=search_reason,
                search_query_sent=search_query_used, search_sources=search_sources,
                trimmed_items=list(assembled.trimmed_items),
                injected_context_counts={
                    "lorebook": len(assembled.lorebook_titles_used),
                    "canon": len(assembled.used_canon_ids),
                    "canon_scenes": len(assembled.used_canon_scene_ids),
                    "canon_lines": len(assembled.used_canon_line_ids),
                    "world_facts": len(assembled.used_world_fact_ids),
                    "world_relations": len(assembled.used_world_relation_ids),
                    "world_events": len(assembled.used_world_event_ids),
                    "episodic": assembled.memories_used,
                    "group_public_memory": assembled.group_memories_kept,
                },
                injected_canon_ids=list(assembled.used_canon_ids),
                injected_canon_scene_ids=list(assembled.used_canon_scene_ids),
                injected_canon_line_ids=list(assembled.used_canon_line_ids),
                injected_world_fact_ids=list(assembled.used_world_fact_ids),
                trace_id=f"dry_{uuid.uuid4().hex[:10]}",
                session_id=session_id,
                character_id=card.id,
                turn_index=working_state.turn_count + 1,
                timestamp=current_time,
                user_input=pre_res.sanitized_input,
                execution_path=route.execution_path,
                state_snapshot=pre_turn_snapshot,
                system_prompt_hash=assembled.system_prompt_hash,
                history_turn_ids=assembled.history_turn_ids,
                history_turns_dropped=assembled.history_turns_dropped,
                ephemeral_tail=assembled.ephemeral_tail,
                pre_gate={"passed": pre_res.passed, "deflect_in_character": pre_res.deflect_in_character},
                router_decision=route.model_dump(mode="json"),
                lorebook_hits=assembled.lorebook_titles_used,
                rag_retrieval=rag_metrics,
                final_output="",
                has_image=evidence_ledger.has_image,
                image_ids=list(evidence_ledger.image_ids),
                has_quote=evidence_ledger.has_quote,
                has_web_research=evidence_ledger.has_web_research,
                image_research_used=evidence_ledger.image_research_used,
                evidence_sources=list(evidence_ledger.evidence_sources),
                build_id=_resolve_build_id(),
                config_hash=_config_hash(cfg),
                group_scope=group_context.group_scope if group_context is not None else "",
                group_willingness=willingness_payload,
                latency_ms=LatencyMetrics(
                    total=int((time.perf_counter() - t_start) * 1000),
                    layer1=l1_ms,
                    layer2=l2_ms,
                    ttft_breakdown={
                        "embed_ms": embed_ms,
                        "retrieval_ms": max(0, l2_ms - embed_ms),
                    },
                    prompt_token_breakdown=assembled.prompt_token_breakdown,
                ),
            )
            yield StreamEvent(event="trace_complete", data=preview.model_dump(mode="json"))
            return
        if assembled.exceeds_budget:
            yield StreamEvent(
                event="error",
                data={
                    "code": "input_too_long",
                    "reason": "context_budget",
                    "message": "当前输入与冻结前缀超出上下文预算，未截断发送",
                },
            )
            return
        long_form = bool(
            re.search(cfg.pipeline.routing.long_form_request_regex, pre_res.sanitized_input)
        )
        l2_ms = int((time.perf_counter() - t_l2) * 1000)
        yield StreamEvent(
            event="stage_update",
            data={
                "layer": "layer2_context_rag",
                "status": "done",
                "elapsed_ms": l2_ms,
                "execution_path": route.execution_path,
            },
        )

        t_l3 = time.perf_counter()
        stage_outcome = DialogueStageOutcome(assembled=assembled)

        def check_facts(body: str) -> list[str]:
            if not conv_active:
                return []
            trusted = ""
            if conversation.intent == "invitation":
                trusted = assembled.ephemeral_tail.partition("<trusted_canon_context>")[2].partition(
                    "</trusted_canon_context>"
                )[0]
            violations = grounding_violations(body, evidence_ledger, conversation, cfg.gates, trusted)
            if v6.enabled and event_match and event_match.route and event_match.result:
                violations.extend(check_claim(body, assessment.expected or "unknown", topic_ctx.prior_claim, cfg))
            if (v6.enabled and v6.visual_guard and image_turn and decision.identity in {"unresolved", "disputed"}
                    and re.search(cfg.gates.v6_identity_assert, body)):
                violations.append("identity:uncertain")
            return violations

        visible_draft = ""
        withheld = False
        async for st_event in run_dialogue_stage(
            outcome=stage_outcome,
            cfg=cfg,
            assets=self._assets,
            dialogue_runner=self._dialogue,
            llm_client=self._llm,
            hybrid_rag=self._hybrid_rag,
            lorebook_retriever=self._lorebook,
            card=card,
            working_state=working_state,
            lorebook=lorebook,
            session_id=session_id,
            owner=owner,
            current_time=current_time,
            t_start=t_start,
            route=route,
            assembled=assembled,
            assemble_fn=assemble,
            do_two_stage=do_two_stage,
            voice_plan=voice_plan,
            history=history,
            observations=observations,
            is_disconnected=is_disconnected,
            disconnected=disconnected,
            td_info=td_info,
            pre_sanitized_input=model_input,
            group_context=group_context,
            rag_metrics=rag_metrics,
            long_form=long_form,
            filler_retry_active=(
                not phatic
                and not pre_res.deflect_in_character
                and route.intent != "meta_attack"
                and not long_form
            ),
            grounding_names=[
                r.target_name for r in (*rel_hits, *sup_rel_hits, *fuzzy_rel_hits)
            ],
            temperature_override=ov.temperature_override,
        ):
            if st_event.event in {"token", "message_replace"} and (
                decision.member_aliases or evidence_ledger.images or conversation.intent == "invitation" or event_match
            ):
                if st_event.event == "message_replace":
                    visible_draft = str(st_event.data["final_text"])
                else:
                    visible_draft += str(st_event.data["delta"])
                if check_facts(visible_draft):
                    withheld = True
                    continue
                if withheld:
                    st_event = StreamEvent(event="message_replace", data={"final_text": visible_draft})
                    withheld = False
            yield st_event
        if stage_outcome.discard_turn:
            # Pre-flush failure/disconnect: discard whole turn without persisting; surface explicit error.
            if stage_outcome.stream_error:
                yield StreamEvent(
                    event="error",
                    data={
                        "code": "stream_interrupted",
                        "message": stage_outcome.stream_error,
                        "persisted": False,
                    },
                )
            return
        assembled = stage_outcome.assembled or assembled
        final_expr = stage_outcome.final_expr
        final_body = stage_outcome.final_body
        inner_thought = stage_outcome.inner_thought
        aborted = stage_outcome.aborted
        used_fallback = stage_outcome.used_fallback
        used_moderation_fallback = stage_outcome.used_moderation_fallback
        attempt = stage_outcome.attempt
        cache_metrics = stage_outcome.cache_metrics
        violations = stage_outcome.violations
        raw_ttft_ms = stage_outcome.raw_ttft_ms
        visible_ttft_ms = stage_outcome.visible_ttft_ms
        last_gate_metrics = stage_outcome.last_gate_metrics
        agent_loop = stage_outcome.agent_loop
        # Final evidence gate: a deterministic, model-independent check that the answer
        # does not claim perception/search capabilities absent from this turn's ledger.
        evidence_hits: list[str] = []
        if (
            not aborted
            and not used_fallback
            and not used_moderation_fallback
            and final_body.strip()
        ):
            evidence_hits = detect_unsupported_claims(final_body, evidence_ledger)
            evidence_hits.extend(check_facts(final_body))
            if evidence_hits:
                if all(h.startswith("event:") for h in evidence_hits):
                    final_body = correction_text(assessment.expected)
                else:
                    final_body = grounded_replacement(evidence_hits, evidence_ledger, conversation)
                used_fallback = True
                yield StreamEvent(
                    event="message_replace",
                    data={"final_text": final_body, "reason": "evidence_violation"},
                )

        l3_l4_ms = int((time.perf_counter() - t_l3) * 1000)
        for end in bubbles.finish():
            yield end
        output_bubbles = bubbles.items()
        if not aborted and output_bubbles:
            yield StreamEvent(
                event="bubbles",
                data={"bubbles": [b.model_dump(mode="json") for b in output_bubbles]},
            )
        new_turn_index = working_state.turn_count + 1
        assistant_stored = f"[expr:{final_expr}]{strip_thought_tags(final_body)}"

        # Sync path single-writer atomic DB commit (turn_count, last_interaction_at, expression,
        # Time-Delta mood/scene, and Consume-Once clear of next_turn_anchor)
        sync_fields: dict[str, Any] = {
            "turn_count": new_turn_index,
            "last_interaction_at": current_time.isoformat(),
            "expression": final_expr,
        }
        sync_fields.update(td_sync_patch)
        if anchor_consumed or anchor_expired:
            sync_fields["next_turn_anchor"] = ""
            sync_fields["next_turn_anchor_for_turn"] = None

        total_ms = int((time.perf_counter() - t_start) * 1000)
        sampling = self._dialogue.build_sampling_params(
            pipeline=cfg.pipeline, card=card, long_form=long_form, is_group=is_group
        )
        if ov.temperature_override is not None:
            sampling["temperature"] = float(ov.temperature_override)
        model = cfg.pipeline.models.dialogue_generator
        trace = TurnTrace(
            group_context=group_context,
            speaker_policy=speaker_policy,
            audience_key=voice_plan.audience_key if voice_plan else "",
            audience_cue=voice_plan.audience_cue if voice_plan else "",
            director_cue=voice_plan.director_cue if voice_plan else "",
            search_status=search_status,
            search_mode=search_mode,
            search_reason=search_reason,
            trimmed_items=list(assembled.trimmed_items),
            injected_context_counts={
                "lorebook": len(assembled.lorebook_titles_used),
                "canon": len(assembled.used_canon_ids),
                "canon_scenes": len(assembled.used_canon_scene_ids),
                "canon_lines": len(assembled.used_canon_line_ids),
                "world_facts": len(assembled.used_world_fact_ids),
                "world_relations": len(assembled.used_world_relation_ids),
                "world_events": len(assembled.used_world_event_ids),
                "episodic": assembled.memories_used,
                "group_public_memory": assembled.group_memories_kept,
            },
            injected_canon_ids=list(assembled.used_canon_ids),
            injected_canon_scene_ids=list(assembled.used_canon_scene_ids),
            injected_canon_line_ids=list(assembled.used_canon_line_ids),
            injected_world_fact_ids=list(assembled.used_world_fact_ids),
            search_query_sent=(
                search_query_used
                or build_search_query(pre_res.sanitized_input, cfg.pipeline.web_search, current_time.date())
                if search_status in ("ok", "researched", "empty", "timeout", "client_error", "unavailable")
                else ""
            ),
            search_sources=search_sources,
            has_image=evidence_ledger.has_image,
            image_ids=list(evidence_ledger.image_ids),
            has_quote=evidence_ledger.has_quote,
            has_web_research=evidence_ledger.has_web_research,
            image_research_used=evidence_ledger.image_research_used,
            evidence_sources=list(evidence_ledger.evidence_sources),
            build_id=_resolve_build_id(),
            config_hash=_config_hash(cfg),
            group_scope=group_context.group_scope if group_context is not None else "",
            memory_journal=True,
            trace_id=f"tr_{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            character_id=card.id,
            turn_index=new_turn_index,
            timestamp=current_time,
            user_input=pre_res.sanitized_input,
            execution_path=route.execution_path,
            aborted=aborted,
            state_snapshot=pre_turn_snapshot,
            system_prompt_hash=assembled.system_prompt_hash,
            history_turn_ids=assembled.history_turn_ids,
            history_turns_dropped=assembled.history_turns_dropped,
            ephemeral_tail=assembled.ephemeral_tail,
            sampling=sampling,
            dialogue_model=model,
            request_hash=request_hash(assembled.messages, model, sampling),
            agent_loop=agent_loop,
            time_delta=td_info,
            pre_gate={
                "passed": pre_res.passed,
                "triggered_rules": pre_res.triggered_rules,
                "deflect_in_character": pre_res.deflect_in_character,
            },
            router_decision=route.model_dump(mode="json"),
            lorebook_hits=assembled.lorebook_titles_used,
            rag_retrieval=rag_metrics,
            inner_monologue=inner_thought,
            streaming_buffer_gate=last_gate_metrics,
            post_gate=PostGateMetrics(
                passed=not bool(violations) and not used_fallback and not used_moderation_fallback,
                retries=attempt,
                filler_retries=stage_outcome.filler_retries,
                violations=[*violations, *(f"evidence_{tag}" for tag in evidence_hits)],
                used_fallback=used_fallback or last_gate_metrics.replaced_output is not None,
                used_moderation_fallback=used_moderation_fallback,
                evidence_gate_triggered=bool(evidence_hits),
                evidence_violations=list(evidence_hits),
            ),
            cache_metrics=cache_metrics,
            final_output=final_body,
            group_willingness=willingness_payload,
            output_bubbles=output_bubbles,
            latency_ms=LatencyMetrics(
                total=total_ms,
                layer1=l1_ms,
                layer2=l2_ms,
                layer3=l3_l4_ms,
                layer4_sync=0,
                raw_ttft_ms=raw_ttft_ms,
                visible_ttft_ms=visible_ttft_ms,
                ttft_breakdown={
                    "pre_gate_ms": pre_gate_done_ms,
                    "embed_ms": embed_ms,
                    "retrieval_ms": max(0, l2_ms - embed_ms - web_ms),
                    "web_ms": web_ms,
                    "upstream_ttft_ms": max(0, raw_ttft_ms - l1_ms - l2_ms),
                    "expr_and_gate_buffer_ms": max(0, visible_ttft_ms - raw_ttft_ms),
                },
                prompt_token_breakdown=assembled.prompt_token_breakdown,
                search_latency_ms=(web_ms if search_status != "not_requested" else 0),
                search_turn_ttft_ms=(
                    visible_ttft_ms if search_status not in ("not_requested", "disabled") else 0
                ),
            ),
        )
        await self._store.commit_turn(
            trace, assistant_stored, sync_fields, base_snapshot=pre_turn_snapshot
        )

        # Enqueue serial per-session FIFO async post-processing (skip on aborted turns)
        if not aborted:
            skipped_low_info = cfg.pipeline.async_post_processing.skip_low_info_turns and phatic
            self._post_turn_jobs.enqueue(
                session_id=session_id,
                card=card,
                lorebook=lorebook,
                turn_index=new_turn_index,
                user_input=strip_web_research_notes(model_input),
                final_output=final_body,
                skipped_low_info=skipped_low_info,
                skip_untrusted=route.intent == "meta_attack" or used_moderation_fallback,
                speaker_id=owner,
                speaker_name=group_context.speaker_name if group_context else "",
                current_time=current_time,
                speaker_policy=speaker_policy,
                is_group=is_group,
                group_context=group_context,
            )

        yield StreamEvent(event="trace_complete", data=trace.model_dump(mode="json"))

    async def _record_async_failure(self, session_id: str, turn_index: int, error_type: str) -> None:
        await self._store.increment_metric("async_failed", 1)
        db_file = getattr(self._store, "db_file_path", None)
        if db_file is not None:
            line = json.dumps(
                {"ts": utc_now().isoformat(), "session_id": session_id,
                 "turn_index": turn_index, "error_type": error_type},
                ensure_ascii=False,
            ) + "\n"
            log_path = Path(db_file).parent / "async_failures.jsonl"
            await asyncio.to_thread(self._append_line_sync, log_path, line)

    @staticmethod
    def _append_line_sync(path: Path, line: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    async def rollback_session(self, session_id: str, target_turn: int) -> CharacterState:
        """Roll back session messages/traces strictly after target_turn."""
        with self.reserve_session(session_id):
            return await self._rollback(session_id, target_turn)

    async def _rollback(self, session_id: str, target_turn: int) -> CharacterState:
        # Drain background jobs first so all <=target post-turn writes & checkpoints are committed.
        await self.async_queue.drain_session(session_id)
        current = await self._store.get_state(session_id)
        if not 0 <= target_turn <= current.turn_count:
            raise ValueError("目标轮次超出当前会话范围")
        if current.turn_count == target_turn:
            return current
        next_trace = await self._store.get_trace_by_turn(session_id, target_turn + 1)
        if not next_trace or not next_trace.memory_journal:
            raise SessionConflictError("历史轮缺少可逆记忆日志，无法安全回退")
        fallback_restored = (
            CharacterState.model_validate(next_trace.state_snapshot)
            if next_trace.state_snapshot else None
        )
        result = await self._store.rollback_to_turn(
            session_id, target_turn, restored_state=fallback_restored
        )
        self.async_queue.discard_history(session_id)
        return result

    async def regenerate_last_turn(
        self,
        *,
        session_id: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
        disconnected: asyncio.Event | None = None,
        pre_reserved: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        async def _run() -> AsyncIterator[StreamEvent]:
            state = await self._store.get_state(session_id)
            last_trace = await self._store.get_trace_by_turn(session_id, state.turn_count)
            if last_trace is None:
                return
            await self._rollback(session_id, state.turn_count - 1)
            async for evt in self._run_turn_inner(
                session_id=session_id, user_input=last_trace.user_input,
                group_context=last_trace.group_context,
                is_disconnected=is_disconnected, now=None, disconnected=disconnected,
            ):
                yield evt

        if pre_reserved:
            try:
                async for evt in _run():
                    yield evt
            finally:
                self.release_session(session_id)
            return
        with self.reserve_session(session_id):
            async for evt in _run():
                yield evt
