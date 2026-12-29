"""Top-level pure-engine TurnOrchestrator composing Layers 1 -> 2 -> 3 -> 4."""

from __future__ import annotations

import asyncio
import functools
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
from backend.engine.layer1_perception.group_address import (
    decide_participation,
    early_silence_reason,
    group_notes,
    is_group_social_candidate,
    should_skip_group_turn_early,
)
from backend.engine.layer1_perception.group_focus import group_focus
from backend.engine.layer1_perception.group_motives import banter_kind, verified_motive
from backend.engine.layer1_perception.lane_router import LaneRouter
from backend.engine.layer1_perception.pre_gate import PreGate
from backend.engine.layer1_perception.private_image import (
    resolve_private_image,
    strip_image_vocative,
)
from backend.engine.layer1_perception.private_voice import private_frame
from backend.engine.layer1_perception.public_history import mask_public_sources, public_history
from backend.engine.layer1_perception.reply_willingness import ReplyWillingnessGate
from backend.engine.layer1_perception.research_followup import followup_action, image_statuses
from backend.engine.layer1_perception.speaker_scope import speaker_scope
from backend.engine.layer1_perception.time_delta import TimeDeltaHook
from backend.engine.layer1_perception.understanding import (
    bypass_short_chat,
    interpret,
    select_topic,
)
from backend.engine.layer1_perception.work_dialogue import WorkTurn, resolve_work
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
from backend.engine.layer2_context_rag.evidence_routes import (
    evidence_routes,
    gated_scenes,
    visual_audit,
)
from backend.engine.layer2_context_rag.grounding import (
    decide,
    image_hints,
    private_image_memory,
    review_action,
)
from backend.engine.layer2_context_rag.group_public_memory import GroupPublicMemoryRetriever
from backend.engine.layer2_context_rag.lorebook import (
    LorebookRetriever,
    compute_lore_vector_scores,
)
from backend.engine.layer2_context_rag.opener_cues import (
    _normalize_opener_key as _normalize_opener_key,
)
from backend.engine.layer2_context_rag.opener_cues import (
    select_opener_cues as select_opener_cues,
)
from backend.engine.layer2_context_rag.prompt_window import project_window
from backend.engine.layer2_context_rag.public_anchor import select_linked_public_texts
from backend.engine.layer2_context_rag.public_facets import PublicFacets, public_facets
from backend.engine.layer2_context_rag.relationship_retriever import (
    RelationshipRetriever,
    filter_canon_hits_for_relationship_query,
)
from backend.engine.layer2_context_rag.research import prepare_web
from backend.engine.layer2_context_rag.style_retriever import StyleExemplarRetriever
from backend.engine.layer2_context_rag.turn_planning import (
    alternate,
    check_claim,
    event_question,
    followup_retrieval_query,
    public_question,
)
from backend.engine.layer2_context_rag.voice_anchor_selector import select_voice_anchors
from backend.engine.layer2_context_rag.voice_guidance import VoiceGuidanceEngine
from backend.engine.layer2_context_rag.web_retriever import (
    EXACT_VERBATIM_RE,
    definition_subject,
    split_user_question_and_quote,
    strip_web_research_notes,
    without_image_research,
)
from backend.engine.layer2_context_rag.world_canon_retriever import WorldCanonRetriever
from backend.engine.layer3_agent_loop.dialogue_runner import DialogueRunner
from backend.engine.layer3_agent_loop.reply_plan import (
    apply_facets,
    apply_reaction,
    group_cues,
    plan_reply,
)
from backend.engine.layer4_post_gate import group_clarify
from backend.engine.layer4_post_gate.answer_review import AnswerReview
from backend.engine.layer4_post_gate.bubble_splitter import BubbleStream
from backend.engine.layer4_post_gate.conversation import fold_replies
from backend.engine.layer4_post_gate.evidence_gate import (
    build_evidence_ledger,
    delivery_notes,
    sync_delivery,
)
from backend.engine.layer4_post_gate.group_memory_extractor import GroupMemoryExtractor
from backend.engine.layer4_post_gate.post_turn_analyzer import PostTurnAnalyzer
from backend.engine.layer4_post_gate.post_turn_job import PostTurnJobRunner
from backend.engine.layer4_post_gate.reply_review import ReplyReview
from backend.engine.layer4_post_gate.research_followup import image_trace
from backend.engine.layer4_post_gate.session_queue import PerSessionAsyncQueue
from backend.engine.replay import ReplayRequest, replay_turn, request_hash
from backend.engine.shared.audience import VerifiedAudience
from backend.engine.shared.dates import resolved_dates
from backend.engine.shared.delivery import DeliveryProtocol, PendingTurn, SettlementProtocol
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
from backend.engine.shared.turn_budget import TurnDeadline, current_budget
from backend.engine.turn_research import ResearchTurn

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


def _split_expr_and_body(line: str, default_expr: str = "neutral") -> tuple[str, str]:
    m = _EXPR_PREFIX_RE.match(line.strip())
    if m:
        return m.group(1), line.strip()[m.end() :]
    return default_expr, line.strip()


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
        context: ContextOrchestrator | None = None,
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
        self._preview: list[tuple[PendingTurn, str]] | None = None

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
        self._context = context or ContextOrchestrator(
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
        verified_audience: VerifiedAudience | None = None,
        pre_reserved: bool = False,
        attachments: list[ImageEvidence] | None = None,
        overrides: TurnDebugOverrides | None = None,
        delivery: DeliveryProtocol | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if not pre_reserved:
            self.acquire_session(session_id)
        try:
            async for evt in self._run_turn_inner(
                session_id=session_id,
                user_input=user_input,
                is_disconnected=is_disconnected,
                now=now,
                disconnected=disconnected,
                group_context=group_context,
                speaker_policy=speaker_policy, verified_audience=verified_audience,
                attachments=attachments, overrides=overrides, delivery=delivery,
            ):
                yield evt
        finally:
            self.release_session(session_id)

    async def _expand_retrieval_query(
        self, query: str, card_name: str, ecfg: Any, model: str, deadline: TurnDeadline | None = None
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
            timeout = deadline.require(ecfg.timeout_seconds) if deadline else ecfg.timeout_seconds
            raw = await asyncio.wait_for(
                self._llm.complete_json(
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    model=model,
                    temperature=0.0,
                    max_tokens=ecfg.max_tokens,
                    timeout_seconds=timeout,
                ),
                timeout=timeout,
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

    _followup_retrieval_query = staticmethod(followup_retrieval_query)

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
        verified_audience: VerifiedAudience | None = None,
        attachments: list[ImageEvidence] | None = None,
        overrides: TurnDebugOverrides | None = None,
        delivery: DeliveryProtocol | None = None,
    ) -> AsyncIterator[StreamEvent]:
        bubbles = BubbleStream(self._assets.get_config().pipeline.output_bubbles)
        async for event in self._generate(
            session_id=session_id, user_input=user_input, is_disconnected=is_disconnected,
            now=now, disconnected=disconnected, group_context=group_context, bubbles=bubbles,
            speaker_policy=speaker_policy, verified_audience=verified_audience,
            attachments=attachments, overrides=overrides, delivery=delivery,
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
        verified_audience: VerifiedAudience | None = None,
        attachments: list[ImageEvidence] | None = None,
        overrides: TurnDebugOverrides | None = None,
        delivery: DeliveryProtocol | None = None,
    ) -> AsyncIterator[StreamEvent]:
        ov = overrides or TurnDebugOverrides()
        t_start = time.perf_counter()
        current_time = self._time_delta.local_time(now or utc_now())
        cfg = self._assets.get_config()
        deadline = current_budget(cfg.pipeline.turn_budget)
        state = await self._store.get_state(session_id)
        card: CharacterCard = self._assets.get_character_card(state.character_id)
        lorebook = self._assets.get_lorebook(state.character_id)
        relationships_pack = self._assets.get_relationships(state.character_id)
        pre_turn_snapshot = state.model_dump(mode="json")
        owner = group_context.memory_owner if group_context else "default"
        if group_context and group_context.mode == "group":
            group_context, revoked, hidden_quote = await mask_public_sources(self._store, card.id, group_context)
            if revoked:
                yield StreamEvent(
                    event="reply_skipped",
                    data={"reason": "source_revoked", "silence_reason": "source_revoked", "should_reply": False},
                )
                return
            if hidden_quote:
                user_input = user_input.partition("[被引用的原消息内容")[0].partition("[图片内容识别")[0].strip()
                attachments = [im for im in attachments or [] if im.origin == "current"]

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
        is_group = group_context is not None and group_context.mode == "group"
        phatic = self._pre_gate.is_low_info_turn(model_input, group=is_group)
        td_info, td_sync_patch = self._time_delta.evaluate(
            card=card, state=state, now=current_time
        )
        # Apply Time-Delta preview to working copy so prompt sees updated mood/scene immediately
        working_state = state.model_copy(deep=True)
        if speaker_policy and speaker_policy.shared_relationship_read_only:
            working_state.affection, working_state.relationship_stage = speaker_policy.relationship_view(
                state.affection, state.relationship_stage)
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
        if group_context and group_context.social and not (is_group and v6.enabled and v6.group_social_enabled):
            group_context = group_context.model_copy(update={"social": None})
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
                willingness_payload["silence_reason"] = early_silence_reason(willingness.reason)
                yield StreamEvent(event="reply_skipped", data=willingness_payload)
                return

        route = self._router.route(
            pre_gate=pre_res,
            time_delta=td_info,
            embedding_top1_cosine=top1_cosine,
        )
        if is_group and hasattr(self._store, "speaker_turn_count"):
            # The public view and lifetime per-speaker count are queried independently.
            opt = cfg.pipeline
            limit = max(2 * opt.context_budget.voice_guidance.opener_window,
                        2 * opt.conversation.history_turns, opt.understanding.history_for_llm,
                        2 * opt.context_budget.lorebook.context_scan_depth, opt.group_chat.native_history_max_messages)
            history = await self._store.get_recent_messages(session_id, limit=limit)
        else:
            history = await self._store.get_messages(
                session_id, from_turn=0 if is_group else working_state.active_window_start_turn)
        speaker_familiarity_note = ""
        if not is_group:
            history = [m for m in history if m.speaker_id == owner]
        elif group_context is not None:
            group_context, speaker_familiarity_note = await public_history(
                self._store, cfg, group_context, history, session_id, card.name, owner, speaker_policy,
            )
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
        prior_image = None
        prior_issue: dict[str, str] = {}
        if conv_active and conv_cfg.followups and not is_group and not phatic:
            if not fresh_image and not quote_context and "[被引用的原消息内容" not in model_input:
                prior_image = await resolve_private_image(
                    self._store, session_id, working_state.turn_count, typed_question, history, current_time, cfg,
                    audit=prior_issue,
                )
            if fresh_image or prior_image:
                typed_question = strip_image_vocative(typed_question, cfg.gates)
        original_group = group_context
        scope = speaker_scope(typed_question, pre_res.sanitized_input,
                              group_context if conv_active and not fresh_image else None, cfg)
        if group_context and scope.match:
            group_context = scope.view(group_context)
            quote_context = ""
        topic_ctx = TopicContext()
        topic_group = None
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

            bypass = bypass_short_chat(
                typed_question, topic_ctx, cfg, group=is_group, quoted=bool(quote_context),
                image=bool(fresh_image or prior_image),
            )
            if v6.enabled and not phatic and not ov.dry_run_only and not bypass:
                private_image = None if is_group else attachments[0] if attachments else prior_image
                understood, match = await asyncio.gather(
                    interpret(self._llm, card.name, typed_question, topic_ctx, cfg,
                              work=profile.work, quote=quote_context, images=attachments if is_group else None,
                              visual=private_image.parts.subject if private_image else "", deadline=deadline),
                    match_local(),
                )
            else:
                if bypass and v6.enabled and not phatic and not ov.dry_run_only:
                    understood.status = "short_chat"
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
            if prior_image:
                conversation.followup = conversation.referential = True
                conversation.intent = "followup"
                conversation.topic = ""
                topic_ctx.inherited = False
            elif topic_ctx.inherited and not fresh_image:
                conversation.topic = topic_ctx.topic[:conv_cfg.topic_chars]
                conversation.followup = True
                if conversation.intent == "ordinary":
                    conversation.intent = "followup"
        focus = group_focus(typed_question, group_context if conv_active and not fresh_image else None, cfg, scope)
        if focus.indices:
            topic_ctx.preferred = list(dict.fromkeys([*focus.indices, *topic_ctx.preferred]))
        work = WorkTurn()
        if conv_active and not (fresh_image or prior_image or scope.match or pre_res.deflect_in_character
                                or route.intent == "meta_attack" or focus.summary or focus.time_topic):
            work = resolve_work(typed_question, topic_group, topic_ctx, lorebook, cfg,
                                quote=quote_context, cross_day=td_info.cross_day)
        understanding_plan = work.bind(understood.plan, topic_ctx)
        usable = understanding_plan if understanding_plan and understanding_plan.confidence != "low" else None
        if usable and (focus.emotion or focus.target or focus.correction or focus.summary):
            # Preserve participation, never let a stale rewrite change the current referent.
            usable = usable.model_copy(update={"query": "", "terms": [], "topic": ""})
        social = group_context.social if is_group and group_context else None
        motive = verified_motive(
            group_context, typed_question, profile, cfg, current_time,
            blocked=bool(fresh_image or quote_context or scope.match),
        ) if group_context and social and conv_active else ""
        if (social_candidate and willingness_payload and group_context and query_vector and self._embed
                and social is None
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
        if group_context and willingness_payload and not decide_participation(
            group_context, willingness_payload, understood, social_candidate, cfg, current_time, motive=motive,
            banter=banter_kind(group_context, typed_question, profile, cfg) if motive else "",
        ):
            if v6.telemetry and group_context.social:
                willingness_payload["understanding_usage"] = understood.usage
            yield StreamEvent(event="reply_skipped", data=willingness_payload)
            return
        if usable and usable.intent == "memory" and ov.read_episodic and not phatic and not is_group:
            route.need_episodic_rag = True
        if usable and usable.intent == "correction":
            conversation.correction = True
            conversation.intent = "correction"
        lookup_plan = usable or (understanding_plan if understanding_plan and understanding_plan.knowledge_gap else None)
        facets = public_facets(typed_question, cfg) if conv_active and not fresh_image else PublicFacets()
        planned_question, web_hint = public_question(typed_question, topic_ctx, lookup_plan, group_context, cfg)
        action = await followup_action(
            self._store, session_id, working_state.turn_count, typed_question, group_context, current_time, cfg,
        ) if conv_active and not fresh_image and not phatic and not ov.dry_run_only else ""
        if action == "retry_event" and web_hint not in {"private", "local_event", "needs_entity"}:
            planned_question = typed_question
        if fresh_image and re.fullmatch(cfg.gates.reaction_quote_review, typed_question):
            planned_question, web_hint = "", "image_review"
        if focus.target or focus.summary or focus.emotion or (action and action != "retry_event"):
            planned_question, web_hint = "", "private"
        everyday = bool(social and social.reason == "everyday" and social_candidate and motive)
        if prior_image or prior_issue or everyday or work.local:
            planned_question, web_hint = "", "private"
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
            private_reference=prior_image,
            recent=group_context.recent_images if group_context else None,
        )
        image_turn = bool(evidence_ledger.images or prior_issue or (group_context and group_context.image_reference_missing))
        if conv_active:
            evidence_ledger.decision = decide(
                conversation, evidence_ledger, world_pack, cfg.gates, question=typed_question, quote=quote_context,
                titles=v6.visual_titles,
            )
        decision = evidence_ledger.decision
        understanding_topic = (
            f"{understanding_plan.topic} {understanding_plan.query}".strip()
            if understanding_plan is not None
            else ""
        )
        shopping_only = (
            conversation.shopping
            and not quote_context
            and conversation.intent != "followup"
            and not topic_ctx.inherited
            and (not understanding_topic or bool(re.search(cfg.gates.price_context, understanding_topic)))
        )
        skip_story = conv_active and (
            everyday or conversation.ambiguous or conversation.intent == "invitation"
            or (conversation.supplement and shopping_only)
            or ((image_turn or shopping_only) and not re.search(
                cfg.pipeline.context_budget.canon_story_rag.canon_query_intent, typed_question
            ) and not re.search(cfg.gates.story_request, typed_question))
        )
        if not ov.force_canon_ids and not decision.focus and (
            focus.summary or focus.target or focus.time_topic or focus.emotion
            or (focus.numeric and focus.indices and not re.search(cfg.gates.story_request, typed_question))
        ):
            skip_story = True
        query = route.rag_query_rewrite or model_input
        if focus.target or focus.emotion or focus.correction or focus.summary:
            query = typed_question
            route.rag_query_rewrite = ""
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
        if scope.match or everyday:
            route.need_episodic_rag = False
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
        if focus.target or focus.emotion or focus.correction:
            local_query = typed_question
        if work.title:
            local_query = f"{typed_question} {work.title} 第{work.ordinal}首单曲"
            route.need_lorebook = True
        same_query = local_query == pre_res.sanitized_input and not (focus.focused or quote_context)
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
        projected_public = bool(facets.active and web_hint == "public_info" and not image_turn)
        if (web_hint == "public_info" and not ov.force_canon_ids
                and (projected_public or (topic_ctx.domain and topic_ctx.domain not in v6.local_domains)
                     or (not topic_ctx.domain and re.fullmatch(cfg.gates.web_latin_term, definition_subject(planned_question, cfg))))):
            skip_story = True
        evidence = evidence_routes(
            typed_question, cfg, conversation, suppressed=skip_story, social=everyday, image=image_turn,
            forced=bool(ov.force_canon_ids), public=projected_public,
        )
        if evidence.typed_only:
            local_query = f"{focus_query} {typed_question}".strip()
            same_query = False
        want_canon = evidence.story and ov.read_canon and should_retrieve_canon(
            config=canon_cfg,
            has_retriever=self._canon_retriever is not None,
            deflect_in_character=pre_res.deflect_in_character,
            is_meta_attack=(route.intent == "meta_attack"),
            phatic=phatic,
        )
        @functools.cache
        def load_episodes() -> list[CanonEpisode]:
            # Scene gating and parent linking must use the same snapshot, fetched only on demand.
            return self._assets.get_canon_episodes(card.id).episodes

        # Keep scoped prior text local: never forward it to web/LLM query expansion.
        event_match = None
        if want_canon and conv_active and conv_cfg.event_recall and profile.events and not ov.force_canon_ids:
            event_match = retrieve_event(
                profile, route_question, conversation.topic, load_episodes(),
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
                deadline=deadline,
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
        vec_lore_entries = [
            e
            for e in lorebook.entries
            if e.enabled and (e.vectorized or lore_cfg.vector_fallback_enabled)
        ]
        want_lore_vec = bool(
            not phatic
            and evidence.lore
            and route.need_lorebook
            and ov.read_lorebook
            and self._embed is not None
            and vec_lore_entries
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

        # Lorebook literal/secondary/scan-depth + optional vectorized/fallback activation (pack-only content).
        lore_vec_scores: dict[str, float] = {}
        if want_lore_vec and self._embed is not None:
            cache_key = card.id + ":" + str(
                hash(
                    tuple(
                        (e.id, e.title, tuple(e.triggers[:12]), e.content[:160])
                        for e in vec_lore_entries
                    )
                )
            )
            entry_vectors = self._lore_vec_cache.get(cache_key)
            if entry_vectors is None:
                texts = [
                    f"{e.title}。{'、'.join(e.triggers[:12])}。{e.content[:160]}"
                    for e in vec_lore_entries
                ]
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
        self_name_explicit = bool(
            card.name and (card.name in typed_question or card.name in quote_context)
        )
        scrubbed_local_query = (
            local_query.replace(f"{card.name}的", "").replace(card.name, "").strip()
            if (card.name and not self_name_explicit and card.name in local_query)
            else local_query
        )
        lore_query = scrubbed_local_query or typed_question
        read_lore = bool(route.need_lorebook and ov.read_lorebook and evidence.lore)
        if read_lore:
            lore_hits = (
                quick_lore
                if same_query and quick_lore is not None and not lore_vec_scores and not lore_ctx_texts and lore_query == local_query
                else self._lorebook.retrieve(
                    lorebook=lorebook,
                    state=working_state,
                    query=lore_query,
                    direct_text=typed_question if is_group else "",
                    context_texts=None if evidence.typed_only else lore_ctx_texts,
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
        identity_query = " ".join(decision.focus if decision.excluded_images else [*decision.focus, *decision.candidates])
        world_query = (identity_query or typed_question) if evidence.identity_only else (scrubbed_local_query or typed_question)
        world_searched = bool(world_enabled and world_query.strip() and world_pack.entities)
        if not world_searched:
            world_selection = WorldCanonSelection()
        else:
            if self._embed is not None and wc_cfg.vector_supplement_enabled and not evidence.identity_only:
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
                identity_only=evidence.identity_only,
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
                except Exception:
                    # Guided selection is strictly best-effort: fall back to local retrieval.
                    pass
            if lore_hits and canon_cfg.lore_story_link_enabled:
                linked = resolve_lore_linked_episodes(
                    lore_hits=lore_hits,
                    episodes=load_episodes(),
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

        linked_texts = select_linked_public_texts(
            understanding_plan=understanding_plan,
            topic_history=topic_ctx.history,
            history=history,
            is_group=is_group,
        )
        ws_cfg = cfg.pipeline.web_search
        search = ResearchTurn(
            cfg=cfg, provider=self._web_search, external=self._external_research,
            today=current_time.date(), deadline=deadline, decision=decision,
            typed=typed_question, question=planned_question, hint=web_hint,
            safety_text=model_input.split("[被引用的原消息内容")[0], phatic=phatic,
            deflected=pre_res.deflect_in_character or route.intent == "meta_attack",
            sampled=bool(group_context and group_context.sampled and not group_context.mentioned_bot),
            image=image_turn, projected=projected_public, action=action, evidence_route=evidence.reason,
            knowledge_gap=bool(understanding_plan and understanding_plan.knowledge_gap),
            quote_text=quote_context,
            character_name=card.name,
            understanding_plan=understanding_plan,
            linked_texts=linked_texts,
            group_context=group_context,
        )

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
            run_search=search.parallel,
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
            load_all_episodes=load_episodes,
        )
        rag_metrics = merge_hybrid_metrics(
            rag_metrics,
            hybrid_metrics,
            episodic_hits=episodic_hits,
            exclude_memory_ids=ov.exclude_memory_ids,
        )
        canon_scene_hits: list[CanonSceneHit] = []
        canon_line_hits: list[CanonLineHit] = []
        if want_canon and evidence.scenes and self._canon_retriever is not None:
            scene_fn = getattr(self._canon_retriever, "retrieve_scene_evidence", None)
            if callable(scene_fn):
                alias_terms: list[tuple[str, str]] = []
                try:
                    alias_terms = _build_world_alias_pairs(self._assets.get_world_canon())
                except Exception:
                    alias_terms = []
                try:
                    scene_cfg = cfg.pipeline.context_budget.canon_scene_rag
                    canon_scene_hits, canon_line_hits = scene_fn(
                        character_id=card.id,
                        state=working_state,
                        query=canon_query if evidence.reason == "legacy" else typed_question,
                        config=scene_cfg if evidence.lines else scene_cfg.model_copy(update={"line_lookup_enabled": False}),
                        picked_episode_ids=[ep.id for ep in canon_hits],
                        alias_terms=alias_terms,
                    )
                except Exception:
                    canon_scene_hits, canon_line_hits = [], []
                if canon_scene_hits or canon_line_hits:
                    canon_scene_hits, canon_line_hits = gated_scenes(
                        canon_scene_hits, canon_line_hits if evidence.lines else [],
                        load_episodes(), working_state, cfg,
                    )

        # Scene hits carry episode_id: attach parent episode summaries as factual anchors
        # (cheap lookup, no extra retrieval) so outcome-level conclusions survive even when
        # the episode-level ranker missed them. Anchors first => budget trimming keeps them.
        canon_hits, canon_scene_hits, canon_line_hits = _link_scene_parent_episodes(
            canon_hits=canon_hits,
            canon_scene_hits=canon_scene_hits,
            canon_line_hits=canon_line_hits,
            event_match_active=event_match is not None,
            load_all_episodes=load_episodes,
        )

        rag_metrics.canon_story_hits = canon_hit_traces
        rag_metrics.canon_scene_hits = canon_scene_hits
        rag_metrics.canon_line_hits = canon_line_hits
        final_cids = {ep.id for ep in canon_hits}
        for row in canon_pool_diag:
            row["injected_final"] = row["episode_id"] in final_cids
        rag_metrics.canon_top_candidates = canon_pool_diag
        skip_reason = ("群聊日常接话" if everyday else "指代不明确" if conversation.ambiguous else
                       "未来邀请" if conversation.intent == "invitation" else "本轮聚焦物品或图片")
        rag_metrics.retrieval_status = {
            "canon": {
                "searched": bool(want_canon),
                "reason": (
                    ("本轮只核对档案" if evidence.reason == "typed_profile" else "私人互动") if evidence.typed_only
                    else skip_reason if skip_story else
                    "已关闭剧情读取开关" if not ov.read_canon
                    else "跳过（寒暄/偏转/攻击或未启用）" if not want_canon
                    else f"已检索，最终注入 {len(canon_hits)} 条"
                ),
                "scene_hits": len(canon_scene_hits),
                "line_hits": len(canon_line_hits),
                "route": evidence.reason, "expanded": typed_question != canon_query,
                "scene_allowed": bool(want_canon and evidence.scenes),
                "line_allowed": bool(want_canon and evidence.lines),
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
                    else "仅核对公开身份" if evidence.identity_only else "已检索"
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

        search_status, search_sources = await search.complete(
            search_status, search_sources, world_pack, lore_hits, world_selection, canon_hits,
            local_event=bool(event_match and event_match.route), correction=conversation.correction, semantic=semantic,
        )
        web_ms, research_result = search.elapsed_ms, search.outcome
        search_query_used, search_entity = search.query, search.entity
        search_mode, search_reason = search.mode, search.reason
        research_searched = search_status == "researched" and research_result.brief.searched
        research_summary = research_result.brief.summary[:ws_cfg.research_brief_max_chars] if research_searched else ""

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
                private_reference=prior_image,
                recent=group_context.recent_images if group_context else None,
                search_status=search_status, web_research_used=research_searched,
                web_sources_count=len(search_sources), search_entity=search_entity,
            )
            if conv_active:
                decision = decide(
                    conversation, evidence_ledger, world_pack, cfg.gates, question=typed_question,
                    web=research_summary or (" ".join(hit.snippet for hit in search_sources)
                                             if search_status == "ok" else ""), quote=quote_context, titles=v6.visual_titles,
                )
                evidence_ledger.decision = decision
        observations: list[str] = []
        if conv_active and not ov.dry_run_only and not action:
            action = review_action(typed_question, world_pack, cfg.gates, evidence_ledger, group_context, conv_cfg,
                                   speech_act=usable.speech_act if usable else "")
        if not action and research_result.rounds and definition_subject(typed_question, cfg):
            action = "term_lookup"
        image_available = evidence_ledger.image_research_used
        image_observations, image_labels = image_hints(evidence_ledger)
        web = prepare_web(evidence_ledger, research_result, search_sources, research_summary)
        notes = delivery_notes(evidence_ledger, search_status)
        research_audit: dict[str, Any] = {
            "followup": action, "choice": facets.choice, "benefits": facets.benefits,
            "term_protected": bool(facets.literal),
            "image_statuses": image_statuses(evidence_ledger, cfg),
            "mode": search_mode, "reason": search_reason, "status": search_status,
            "attempted": web.attempted, "searched": web.searched,
            "quality": web.quality, "query": research_result.query or search_query_used,
            "rounds": research_result.rounds, "delivered": False,
            "available": bool(web.observation),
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
        spack = self._style_store.get_pack(card.id) if self._style_store is not None else None
        canon_lines = [ex.zh_exemplar for ex in spack.exemplars if ex.enabled] if spack else []
        opener_avoid, opener_streak = select_opener_cues(
            history, canon_lines=canon_lines, catchphrases=card.speech_style.catchphrases,
            room=group_context.recent_messages if is_group and group_context else None,
            window=vg_cfg.opener_window, min_count=vg_cfg.opener_min_count,
            excess_factor=vg_cfg.opener_excess_factor, excess_margin=vg_cfg.opener_excess_margin,
        )

        assemble_history = [] if is_group else history
        native_group_history = bool(is_group and cfg.pipeline.group_chat.native_history_enabled)
        picked_anchors: list[VoiceAnchor] = []
        bucket = ""
        anchor_cfg = cfg.pipeline.context_budget.voice_anchor_rag
        voice_audit: dict[str, Any] = {}
        reading = None
        if (anchor_cfg.enabled and anchor_cfg.private_attunement and anchor_cfg.private_rhythm
                and not is_group and not rewrite_enabled and not pre_res.deflect_in_character
                and route.intent != "meta_attack" and not fresh_image and not quote_context):
            reading = private_frame(typed_question, history, owner, cfg.gates, conv_cfg, cross_day=td_info.cross_day)
        if anchor_cfg.enabled and not pre_res.deflect_in_character and route.intent != "meta_attack":
            bucket, picked_anchors = select_voice_anchors(
                pack=self._assets.get_voice_anchors(card.id), query=typed_question,
                turn_count=working_state.turn_count, cfg=anchor_cfg,
                action=action, group=group_context, owner=is_owner_speaker,
                group_social_enabled=v6.enabled and v6.group_social_enabled and v6.group_voice_filter_enabled,
                private_rules=cfg.gates.private_voice, audit=voice_audit, reading=reading,
                verified_private=bool(verified_audience and verified_audience.allows_private_register(
                    working_state.session_id, speaker_policy)),
                recent_replies=[_split_expr_and_body(m.content)[1] for m in history[-vg_cfg.opener_window:]
                                if m.role == "assistant" and not m.aborted] if not is_group else [],
            )
            if work.title or work.task.kind or work.local:
                bucket, picked_anchors = "grounded_response", []
                voice_audit["reason"] = "specific_request"
            research_audit["voice_bucket"] = bucket
        private_rhythm = bool(anchor_cfg.private_rhythm and voice_audit and not is_group and not rewrite_enabled)
        private_intent = voice_audit.get("intent", "") if private_rhythm else ""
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
            and (not focus.focused or (focus.memory_query and not (focus.identity and lore_hits)))
            and not pre_res.deflect_in_character
            and route.intent != "meta_attack"
        ):
            recent_query = " ".join(
                m.content for m in group_context.recent_messages[-3:] if not m.is_bot
            )
            group_public_memories = await self._group_public_memory.retrieve(
                character_id=card.id,
                group_scope=group_context.group_scope,
                query_text=focus.memory_query if focus.focused
                else f"{model_input} {recent_query}",
                focused=focus.focused,
                now=current_time,
            )

        clarify = bool(is_group and group_context and v6.group_social_enabled and group_clarify.clarify_required(
            typed_question, quote_context or group_context.reply_to_excerpt, usable, cfg.gates,
            supported=bool(event_match or action or image_turn or web.observation or lore_hits or canon_hits
                           or (world_selection and world_selection.facts)),
        ))
        reply_plan = ReplyPlan()
        if conv_active:
            if decision.local_candidate:
                decision.is_self_candidate = any(
                    e.name_zh == decision.local_candidate and
                    (e.id == self_eid if self_eid else e.character_id == card.id) for e in world_pack.entities
                )
            growth = cfg.pipeline.relationship_growth
            progress = working_state.affection_gate_meta.by_speaker.get(owner)
            reply_plan = plan_reply(
                typed_question, conversation, profile, event_match, conv_cfg, cfg.gates, decision=decision,
                group_chat=is_group,
                ledger_visual=" ".join(im.visual for im in evidence_ledger.images),
                trusted=bool(growth.enabled and progress and progress.trust > 0),
                private_intent=private_intent, private_serious=private_rhythm and voice_audit.get("serious", False),
                private_cross_day=private_rhythm and td_info.cross_day, private_chat=private_rhythm, reading=reading,
                familiar=working_state.relationship_stage in {"friend", "close", "intimate"}
                and working_state.affection > 0 and (not is_group or is_owner_speaker),
            )
            if is_group and group_context and v6.enabled and v6.group_social_enabled:
                reply_plan.cues.extend(group_notes(
                    group_context, typed_question, profile, cfg, current_time, topic_ctx, motive=motive, phatic=phatic,
                ))
            if is_group and conv_cfg.rhythm and willingness_payload and not action and not clarify:
                if willingness_payload["participation"] == "react":
                    direct = group_context and (group_context.mentioned_bot or (social and social.target == "self"))
                    if not (group_context and group_context.interaction_target):
                        reply_plan.cues.append("直接回对方这句话，讲你自己的反应。" if direct else
                                               "你在旁边顺口接一句。只说自己有把握、有兴趣的一点，别代别人回答。")
                    bubbles.config = bubbles.config.model_copy(update={"max_bubbles": 1})
            if is_group and conv_cfg.rhythm and not image_turn and (
                conversation.supplement or (reply_plan.mode == "brief" and (
                    conversation.shopping or conversation.repeated_multiline or conversation.repeated_question
                ))
            ) and not re.search(cfg.gates.multi_bubble_request, typed_question):
                bubbles.config = bubbles.config.model_copy(update={"max_bubbles": 1})

        if prior_image:
            reply_plan.interpretation = (
                "追问刚才那张图。旧图说明（非本轮重新观察）：" + prior_image.parts.subject[:300]
            )
        elif prior_issue:
            reply_plan.cues.append({
                "expired": "之前图片的说明已过期，请对方重新发图，别凭旧猜测认人。",
                "multiple": "之前收到多张图，问清指的是哪张，别自行挑一张认人。",
                "unavailable": "之前收到过图，但没有可用的画面说明。请对方补一张清晰裁图，别猜名字。",
            }[prior_issue["reference"]])
        elif usable and usable.query and usable.intent in {"followup", "correction", "public", "canon"}:
            reply_plan.interpretation = usable.query
        if conv_active:
            mute_bucket = rewrite_enabled or private_intent not in ("", "praise")
            apply_reaction(reply_plan, action, "" if mute_bucket else bucket, group_context, cfg.gates)
            apply_facets(reply_plan, facets)
        reply_plan.preferred_history = topic_ctx.preferred
        prompt_group = group_context
        if group_context and focus.focused:
            reply_plan.cues.extend(group_cues(focus, current_time.strftime("%Y-%m-%d %H:%M"), action))
            prompt_group = focus.for_prompt(group_context, cfg.pipeline.temporal_hook.timezone)
        if v6.enabled and conv_active and not phatic:
            if not action and web_hint == "needs_entity" and not image_turn and not event_match and not conversation.topic:
                reply_plan.cues.append("缺少指代对象时确认一句，别编对象或假装忘了。")
            if v6.expression and is_group and not action and not clarify and not image_turn and (
                not re.search(cfg.gates.conversation_detail, typed_question) and reply_plan.mode != "brief"
            ):
                reply_plan.cues.append("随口聊天说到有意思的地方就停，有具体问题再讲清楚。")
            if topic_ctx.domain and topic_ctx.inherited and not action:
                reply_plan.cues.append(f"注意这句在接续{topic_ctx.domain}话题，旁边的闲聊可忽略。")
            if clarify:
                reply_plan.cues.append("引用中的疑问本身不能证明答案。只追问一个能辨认对象的细节，别断言它叫什么。")
            elif usable and usable.intent == "clarify" and not event_match and not action and not web.attempted and not image_turn:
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
                if decision.identity != "none":
                    reply_plan.cues.append("以当前图和明确引用为准，区分旧图。只凭发色、转述或相似周边不能确认身份。")
                elif group_context and group_context.recent_images:
                    reply_plan.cues.append("区分当前图与引用的旧图。可以用上次读到的细节，别说刚重看了。")
        verbatim_ask = bool(
            EXACT_VERBATIM_RE.search(typed_question)
            or (
                conversation.intent == "followup"
                and understanding_plan is not None
                and EXACT_VERBATIM_RE.search(understanding_plan.query or "")
            )
        )
        reply_plan.cues.extend(work.cues)
        reaction = card.speech_style.reaction_cues.get(work.task.reaction, "")
        if reaction and not work.task.kind and not work.title and not re.search(cfg.pipeline.routing.long_form_request_regex, typed_question):
            reply_plan.cues.append(reaction)
            voice_audit["reaction"] = work.task.reaction
        if verbatim_ask and not work.local and not canon_line_hits and not evidence_ledger.has_web_research:
            reply_plan.cues.append(
                "没有核实原文就别编，片段不等于作品名。可以确认对方指哪部作品，不要虚构忘词的经历。"
            )

        long_form = bool(re.search(cfg.pipeline.routing.long_form_request_regex, typed_question))
        window = project_window(
            cfg, typed_question, prompt_group, current_time, plan=reply_plan, focus=focus,
            reader=usable, override=ov.max_total_tokens_override, long_form=long_form,
            image_count=len(attachments or []) + len(prompt_group.recent_images if prompt_group else []),
            deep_private=bool(
                (usable and usable.intent == "memory") or prior_image
                or (conversation.followup and (episodic_hits or conversation.correction))
                or route.execution_path in {"deep_inline", "deep_tool"}
            ),
        )

        def assemble(feedback: str = "") -> AssembledPrompt:
            result = self._context.assemble(
                card=card, state=working_state, history=assemble_history,
                user_input=typed_question if scope.match else model_input,
                time_delta=td_info, time_delta_text=td_text, execution_path=route.execution_path,
                lorebook_hits=lore_hits, episodic_hits=episodic_hits, canon_hits=canon_hits,
                canon_scene_hits=canon_scene_hits, canon_line_hits=canon_line_hits,
                relationship_hits=rel_hits,
                fuzzy_relationship_hits=fuzzy_rel_hits,
                supplement_relationship_hits=sup_rel_hits,
                style_hits=[] if do_two_stage else style_hits,
                voice_plan=None if do_two_stage else voice_plan, group_context=window.group,
                group_public_memories=group_public_memories,
                speaker_policy=speaker_policy, verified_audience=verified_audience,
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
                evidence_note=notes[False, False], reply_plan=reply_plan,
                image_observations=image_observations, image_evidence_note=notes[False, True],
                image_web_evidence_note=notes[True, True],
                web_observation=web.observation, web_evidence_note=notes[True, False],
                max_total_tokens_override=window.limit,
            )
            rag_metrics.retrieval_status["context_window"] = window.record(result.group_message_indices)
            if focus.focused:
                rag_metrics.retrieval_status["group_focus"] = focus.trace(result.group_message_indices)
            sync_delivery(evidence_ledger, result.image_delivered_ids, image_labels, result.web_delivered)
            evidence_ledger.web_state = web.state(result.web_delivered)
            research_audit["state"] = evidence_ledger.web_state
            research_audit["drop_reason"] = "budget" if evidence_ledger.web_state == "not_delivered" else ""
            research_audit["delivered"] = result.web_delivered
            research_audit["group_messages_kept"] = result.group_messages_kept
            rag_metrics.retrieval_status["voice"] = {
                "register": result.voice_register, "selected": [a.id for a in picked_anchors],
                **voice_audit, "retained": result.used_voice_anchor_ids, "bucket": bucket,
                "tokens": result.estimated_tokens, "limit": window.limit,
                "trimmed": [x for x in result.trimmed_items if x.startswith("voice_anchor:")],
                "drop_reason": "budget" if len(picked_anchors) > len(result.used_voice_anchor_ids) else "",
            }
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
                "knowledge_gap": bool(understanding_plan and understanding_plan.knowledge_gap),
                "query": usable.query if usable else "", "domain": topic_ctx.domain,
                "topic": topic_ctx.topic, "threads": topic_ctx.active, "resolved_work": work.title,
                "task": work.task.kind, "task_inherited": work.task.inherited, "task_source": work.task.source,
                "preferred": topic_ctx.preferred, "web_hint": web_hint,
                "speech_act": usable.speech_act if usable else "",
                "local_retry": local_retry, "local_query": canon_query[:120] if want_canon else "",
                "evidence": assessment.model_dump(), "usage": understood.usage,
                **({"target": social.target if social else "unknown", "reason": social.reason if social else "",
                    "model_target": understanding_plan.target if understanding_plan else "unknown",
                    "social_hold": understanding_plan.social_hold if understanding_plan else "",
                    "silence_reason": str(willingness_payload.get("silence_reason", "")) if willingness_payload else "",
                    "clarify_required": clarify, "motive": social.motive if social and motive else ""}
                   if is_group and v6.group_social_enabled else {}),
            }
        if conv_active:
            rag_metrics.retrieval_status["conversation"] = {
                "mode": reply_plan.mode,
                "topic_inherited": bool(conversation.topic or prior_image),
                "intent": conversation.intent,
                "semantic_score": conversation.semantic_score,
                "semantic_match": semantic,
                "focus": decision.focus,
                "ambiguous": conversation.ambiguous,
                "pending": conversation.pending,
                "identity": decision.identity,
                "candidates": decision.candidates,
                "image_origins": [im.origin for im in evidence_ledger.images],
                "image_checks": decision.image_checks,
                "conflicts": decision.conflicts,
                "sources": decision.sources,
                "repeated_hedge": conversation.repeated_hedge,
                "supplement": conversation.supplement,
                "shopping": conversation.shopping,
                "story_suppressed": not evidence.story,
                "visual": {**visual_audit(evidence_ledger, prior_expired=bool(
                    prior_issue or (group_context and group_context.image_reference_missing))), **prior_issue},
                "image_reference": bool(prior_image or (group_context and group_context.recent_images)),
                **({"image_memory": private_image_memory(attachments, prior_image, working_state.turn_count + 1)}
                   if not is_group and image_turn else {}),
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
                group_context=original_group if scope.match else group_context,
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
                **image_trace(evidence_ledger, image_available, len(image_observations), assembled.image_delivered_ids),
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

        preceding = ""
        if action == "finish_echo" and group_context:
            preceding = " ".join(m.content.partition("（引用：")[0] for m in group_context.recent_messages[-2:])
        temperature = ov.temperature_override
        if temperature is None and private_rhythm and not long_form:
            temperature = anchor_cfg.private_temperature
        review = ReplyReview(
            cfg=cfg, ledger=evidence_ledger, state=conversation, active=conv_active,
            answer=AnswerReview(typed_question, facets, action, cfg.gates, preceding),
            focus=focus, kept=assembled.group_message_indices, observation=web.observation,
            expected=(assessment.expected or "unknown")
            if v6.enabled and event_match and event_match.route and event_match.result else "",
            prior_claim=topic_ctx.prior_claim, clarify=clarify,
            private_deliverable=private_intent == "deliverable" and not pre_res.deflect_in_character,
            group_quote=group_context.reply_to_excerpt if is_group and group_context else None,
            work_task=work.task.kind, work_title=work.title, work_resumed=work.task.inherited,
            guard_scene=bool(work.task.reaction or work.cues) and not work.title,
            acting=work.task.reaction == "play",
        )
        if conversation.intent == "invitation":
            review.trusted = assembled.ephemeral_tail.partition("<trusted_canon_context>")[2].partition(
                "</trusted_canon_context>"
            )[0]
        check_stream = review.check_stream
        visible_draft = ""
        withheld = False
        async for st_event in run_dialogue_stage(
            deadline=deadline,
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
            temperature_override=temperature,
        ):
            if check_stream and st_event.event in {"token", "message_replace"}:
                if st_event.event == "message_replace":
                    visible_draft = str(st_event.data["final_text"])
                else:
                    visible_draft += str(st_event.data["delta"])
                if review.withhold(visible_draft):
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
        # Streaming safety owns hard failures. Never expose those drafts to a softer repair.
        if used_fallback or used_moderation_fallback or last_gate_metrics.replaced_output is not None:
            if withheld and final_body.strip():
                yield StreamEvent(event="message_replace", data={"final_text": final_body, "reason": "hard"})
            review.decision = "hard"
        elif not aborted and final_body.strip():
            review.kept = assembled.group_message_indices
            review.observations.extend(stage_outcome.quality_observations)
            final_body = review.finish(final_body)
            if withheld and (work.task.kind or work.title):
                visible_ttft_ms = max(1, int((time.perf_counter() - t_start) * 1000))
            if review.hits or withheld or review.decision == "repair":
                used_fallback = review.decision == "replace"
                yield StreamEvent(
                    event="message_replace",
                    data={"final_text": final_body, "reason": "evidence_violation" if review.hits else
                          "format_repair" if review.decision == "repair" else "review_clear"},
                )
        evidence_hits = review.hits
        review_ms = review.elapsed_ns / 1_000_000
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
        if temperature is not None:
            sampling["temperature"] = float(temperature)
        model = cfg.pipeline.models.dialogue_generator
        trace = TurnTrace(
            group_context=original_group if scope.match else group_context,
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
            search_query_sent=search_query_used,
            search_sources=search_sources,
            has_image=evidence_ledger.has_image,
            image_ids=list(evidence_ledger.image_ids),
            has_quote=evidence_ledger.has_quote,
            has_web_research=evidence_ledger.has_web_research,
            image_research_used=evidence_ledger.image_research_used,
            **image_trace(evidence_ledger, image_available, len(image_observations), assembled.image_delivered_ids, final_body),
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
                passed=not (violations or evidence_hits or used_fallback or used_moderation_fallback),
                decision=review.decision,
                observations=review.observations,
                review_ms=round(review_ms, 3),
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
                layer3=max(0, l3_l4_ms - round(review_ms)),
                layer4_sync=round(review_ms),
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
        pending = PendingTurn(
            trace, sync_fields, strip_web_research_notes(model_input),
            cfg.pipeline.async_post_processing.skip_low_info_turns and phatic,
            route.intent == "meta_attack" or used_moderation_fallback,
        )
        if self._preview is not None:
            if not aborted and not used_fallback and not used_moderation_fallback:
                self._preview.append((pending, assistant_stored))
            return
        if delivery is not None:
            if aborted or not await delivery.deliver(pending):
                yield StreamEvent(event="error", data={"code": "delivery_unconfirmed", "persisted": False})
                return
            assistant_stored = f"[expr:{final_expr}]{trace.final_output}"
        await self._store.commit_turn(
            trace, assistant_stored, sync_fields, base_snapshot=pre_turn_snapshot
        )

        if delivery is not None:
            delivery.committed()
        if not aborted:
            self.resume_post_turn(pending, delivery)

        yield StreamEvent(event="trace_complete", data=trace.model_dump(mode="json"))

    def resume_post_turn(self, turn: PendingTurn, delivery: SettlementProtocol | None = None) -> None:
        char = turn.trace.character_id
        self._post_turn_jobs.enqueue(
            card=self._assets.get_character_card(char), lorebook=self._assets.get_lorebook(char),
            done=delivery.settled if delivery else None,
            interrupted=delivery.interrupted if delivery else None,
            **turn.jobs(delivery.current if delivery else lambda: True),
        )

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

    async def regenerable_trace(self, session_id: str) -> TurnTrace:
        """Only replay plain local text until identity and evidence can be re-authorized."""
        state = await self._store.get_state(session_id)
        trace = await self._store.get_trace_by_turn(session_id, state.turn_count)
        if (not trace or not trace.memory_journal or trace.turn_index != state.turn_count
                or state.turn_count < 1 or not trace.user_input.strip()
                or trace.session_id != session_id or trace.character_id != state.character_id):
            raise SessionConflictError("没有可安全重生成的历史轮次")
        if (trace.delivery_key or trace.speaker_policy is not None or trace.group_scope or trace.has_image or trace.image_ids
                or trace.has_quote or (trace.group_context and trace.group_context != GroupContext())):
            raise SessionConflictError("无法重新核验发言人授权、群上下文或附件，已拒绝重生成并保留原轮")
        return trace

    async def regenerate_last_turn(
        self,
        *,
        session_id: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
        disconnected: asyncio.Event | None = None,
        pre_reserved: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        async def _run() -> AsyncIterator[StreamEvent]:
            await self.drain_session_jobs(session_id)
            last_trace = await self.regenerable_trace(session_id)
            before = await self._store.get_state(session_id)
            preview = getattr(self._store, "preview_session", None)
            replace = getattr(self._store, "replace_turn", None)
            if not preview or not replace or (self._mem is not None and self._mem is not self._store):
                raise SessionConflictError("存储不支持隔离重生成，原轮已保留")
            async with preview(session_id) as scratch:
                clone = TurnOrchestrator(
                    assets=self._assets, store=scratch, llm_client=self._llm,
                    memory_store=scratch if self._mem is not None else None,
                    embedding_provider=self._embed, canon_store=self._canon_store, style_store=self._style_store,
                    voice_store=self._voice_store, style_rewrite_override=self._style_rewrite_override,
                    web_search=self._web_search, external_research=self._external_research, context=self._context,
                )
                clone._preview = []
                try:
                    await clone._rollback(session_id, last_trace.turn_index - 1)
                    events = [ev async for ev in clone._run_turn_inner(
                        session_id=session_id, user_input=last_trace.user_input,
                        group_context=last_trace.group_context, is_disconnected=is_disconnected,
                        now=None, disconnected=disconnected)]
                finally:
                    await clone.shutdown()
                if (not clone._preview or (disconnected and disconnected.is_set())
                        or (is_disconnected and await is_disconnected())):
                    yield StreamEvent(event="error", data={"code": "regenerate_failed", "persisted": False})
                    return
                turn, text = clone._preview[0]
            await replace(before, last_trace, turn.trace, text, turn.sync)
            self.async_queue.discard_history(session_id)
            self.resume_post_turn(turn)
            for ev in events:
                yield ev
            yield StreamEvent(event="trace_complete", data=turn.trace.model_dump(mode="json"))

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
