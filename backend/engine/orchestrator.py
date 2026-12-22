"""Top-level pure-engine TurnOrchestrator composing Layers 1 -> 2 -> 3 -> 4."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from backend.engine.layer1_perception.lane_router import LaneRouter
from backend.engine.layer1_perception.pre_gate import PreGate
from backend.engine.layer1_perception.reply_willingness import ReplyWillingnessGate
from backend.engine.layer1_perception.time_delta import TimeDeltaHook
from backend.engine.layer2_context_rag.canon_retriever import CanonStoryRetriever
from backend.engine.layer2_context_rag.context_orchestrator import (
    AssembledPrompt,
    ContextOrchestrator,
    _render_cultural_voice_rule,
    strip_thought_tags,
)
from backend.engine.layer2_context_rag.episodic_retriever import HybridEpisodicRetriever
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.layer2_context_rag.relationship_retriever import (
    RelationshipRetriever,
    filter_canon_hits_for_relationship_query,
)
from backend.engine.layer2_context_rag.style_retriever import StyleExemplarRetriever
from backend.engine.layer2_context_rag.voice_guidance import VoiceGuidanceEngine
from backend.engine.layer2_context_rag.web_retriever import lookup_public
from backend.engine.layer3_agent_loop.dialogue_runner import DialogueRunner, until_disconnect
from backend.engine.layer3_agent_loop.tool_planner import plan_tools
from backend.engine.layer3_agent_loop.voice_rewriter import build_rewrite_messages
from backend.engine.layer4_post_gate.bubble_splitter import BubbleStream
from backend.engine.layer4_post_gate.post_turn_analyzer import PostTurnAnalyzer
from backend.engine.layer4_post_gate.session_queue import PerSessionAsyncQueue
from backend.engine.layer4_post_gate.streaming_gate import StreamingBufferGate
from backend.engine.replay import ReplayRequest, replay_turn, request_hash
from backend.engine.shared.dates import resolved_dates
from backend.engine.shared.errors import ContentModerationError, SessionConflictError
from backend.engine.shared.models import (
    AgentLoopTrace,
    CacheMetrics,
    CanonEpisode,
    CanonHitTrace,
    CharacterCard,
    CharacterState,
    EpisodicMemory,
    GroupContext,
    LatencyMetrics,
    Lorebook,
    MemorySnippet,
    Milestone,
    PostGateMetrics,
    RagRetrievalMetrics,
    RelationshipEntry,
    StreamEvent,
    StreamingGateMetrics,
    StyleExemplar,
    StyleHitTrace,
    TurnTrace,
    UserProfileSlot,
    VoiceGuidancePlan,
    utc_now,
)
from backend.engine.shared.protocols import (
    AssetProviderProtocol,
    CanonStoreProtocol,
    EmbeddingProviderProtocol,
    EpisodicRetrieverProtocol,
    LLMClientProtocol,
    MemoryStoreProtocol,
    SessionStoreProtocol,
    StyleExemplarStoreProtocol,
    ToolPlannerProtocol,
    VoiceModelStoreProtocol,
    WebSearchProtocol,
)

_EXPR_PREFIX_RE = re.compile(r"^\[expr:([a-z_]+)\]\s*")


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


class TurnOrchestrator:
    """Character-agnostic vertical slice orchestrator (Phase 1A)."""

    def __init__(
        self,
        *,
        assets: AssetProviderProtocol,
        store: SessionStoreProtocol,
        llm_client: LLMClientProtocol,
        episodic_retriever: EpisodicRetrieverProtocol | None = None,
        memory_store: MemoryStoreProtocol | None = None,
        embedding_provider: EmbeddingProviderProtocol | None = None,
        canon_store: CanonStoreProtocol | None = None,
        style_store: StyleExemplarStoreProtocol | None = None,
        voice_store: VoiceModelStoreProtocol | None = None,
        style_rewrite_override: bool | None = None,
        async_queue: PerSessionAsyncQueue | None = None,
        web_search: WebSearchProtocol | None = None,
    ) -> None:
        self._assets = assets
        self._store = store
        self._llm = llm_client
        self._episodic = episodic_retriever
        self._mem = memory_store
        self._embed = embedding_provider
        self._canon_store = canon_store
        self._style_store = style_store
        self._voice_store = voice_store
        self._style_rewrite_override = style_rewrite_override
        self._web_search = web_search
        self.async_queue = async_queue or PerSessionAsyncQueue(
            idle_seconds=assets.get_config().pipeline.async_post_processing.idle_worker_seconds
        )
        self._active_sessions: set[str] = set()

        cfg = assets.get_config()
        self._pre_gate = PreGate(cfg)
        self._time_delta = TimeDeltaHook(cfg.pipeline.temporal_hook)
        self._willingness = ReplyWillingnessGate(cfg.pipeline.group_chat)
        self._router = LaneRouter(cfg)
        self._lorebook = LorebookRetriever(cfg.pipeline.context_budget.lorebook)
        self._relationships = RelationshipRetriever(cfg.pipeline.context_budget.relationships)
        self._canon_retriever: CanonStoryRetriever | None = (
            CanonStoryRetriever(
                config=cfg.pipeline.context_budget.canon_story_rag,
                canon_store=canon_store,
                embedding_provider=embedding_provider,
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
        self._dialogue = DialogueRunner(llm_client)

    def reload_config(self) -> None:
        cfg = self._assets.reload()
        self._pre_gate.update_config(cfg)
        self._time_delta.update_config(cfg.pipeline.temporal_hook)
        self._willingness.update_config(cfg.pipeline.group_chat)
        self._router.update_config(cfg)
        self._lorebook.update_config(cfg.pipeline.context_budget.lorebook)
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
        )
        if self._hybrid_rag is not None:
            self._hybrid_rag.update_config(cfg.pipeline.context_budget.episodic_rag)
        if self._post_analyzer is not None:
            self._post_analyzer.update_config(
                cfg, self._assets.get_prompt_template("post_turn_analyzer")
            )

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

    @contextmanager
    def reserve_session(self, session_id: str) -> Iterator[None]:
        if session_id in self._active_sessions:
            raise SessionConflictError("会话正在处理其他操作")
        self._active_sessions.add(session_id)
        try:
            yield
        finally:
            self._active_sessions.discard(session_id)

    async def run_turn_stream(
        self,
        *,
        session_id: str,
        user_input: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
        now: datetime | None = None,
        disconnected: asyncio.Event | None = None,
        group_context: GroupContext | None = None,
    ) -> AsyncIterator[StreamEvent]:
        with self.reserve_session(session_id):
            async for evt in self._run_turn_inner(
                session_id=session_id,
                user_input=user_input,
                is_disconnected=is_disconnected,
                now=now,
                disconnected=disconnected,
                group_context=group_context,
            ):
                yield evt

    async def _run_turn_inner(
        self,
        *,
        session_id: str,
        user_input: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None,
        now: datetime | None,
        disconnected: asyncio.Event | None,
        group_context: GroupContext | None = None,
    ) -> AsyncIterator[StreamEvent]:
        bubbles = BubbleStream(self._assets.get_config().pipeline.output_bubbles)
        async for event in self._generate(
            session_id=session_id, user_input=user_input, is_disconnected=is_disconnected,
            now=now, disconnected=disconnected, group_context=group_context, bubbles=bubbles,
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
    ) -> AsyncIterator[StreamEvent]:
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
        phatic = self._pre_gate.is_low_info_turn(pre_res.sanitized_input)
        td_info, td_sync_patch = self._time_delta.evaluate(
            card=card, state=state, now=current_time
        )
        # Apply Time-Delta preview to working copy so prompt sees updated mood/scene immediately
        working_state = state.model_copy(deep=True)
        if owner != "default":
            working_state.rolling_summary = ""
            working_state.next_turn_anchor = ""
        if "mood" in td_sync_patch:
            working_state.mood = td_sync_patch["mood"]
        if "scene" in td_sync_patch:
            working_state.scene = working_state.scene.model_validate(td_sync_patch["scene"])
        if cfg.pipeline.temporal_hook.enabled:
            working_state.scene.time_of_day = td_info.local_time_of_day

        # Layer 1 optional ~15ms local vector pre-escalation (computed ONCE, reused in Layer 2!)
        query_vector: list[float] | None = None
        vec_candidates: list[tuple[EpisodicMemory, float]] | None = None
        top1_cosine: float | None = None
        if (
            self._mem is not None
            and self._embed is not None
            and cfg.pipeline.routing.local_embedding_escalation.enabled
            and not pre_res.deflect_in_character
            and not phatic
        ):
            query_vector = await self._embed.embed_query(pre_res.sanitized_input)
            vec_candidates = await self._mem.search_episodic_vectors(
                card.id, session_id, query_vector, top_k=30, now=current_time, speaker_id=owner
            )
            if vec_candidates:
                top1_cosine = vec_candidates[0][1]

        # Layer 1 Group-Chat Reply Willingness Gate (only active in mode="group")
        willingness_payload: dict[str, Any] | None = None
        quick_lore = None
        quick_rel = None
        if group_context is not None and group_context.mode == "group":
            quick_lore = self._lorebook.retrieve(
                lorebook=lorebook, state=working_state, query=pre_res.sanitized_input
            )
            quick_rel = self._relationships.retrieve_with_hints(
                pack=relationships_pack, state=working_state, query=pre_res.sanitized_input
            )
            decision = self._willingness.evaluate(
                card=card,
                text=pre_res.sanitized_input,
                group_context=group_context,
                lorebook_hit_count=len(quick_lore) + len(quick_rel[0]),
                embedding_top1_cosine=top1_cosine,
                now=current_time,
            )
            willingness_payload = decision.model_dump(mode="json")
            if not decision.should_reply:
                yield StreamEvent(event="reply_skipped", data=willingness_payload)
                return

        route = self._router.route(
            pre_gate=pre_res,
            time_delta=td_info,
            embedding_top1_cosine=top1_cosine,
        )
        history = await self._store.get_messages(
            session_id, from_turn=working_state.active_window_start_turn
        )
        history = [m for m in history if m.speaker_id == owner]
        if phatic:
            route.need_episodic_rag = False
        else:
            route = await self._router.refine(
                route, text=pre_res.sanitized_input, history=history, client=self._llm,
                template=self._assets.get_prompt_template("router"),
            )
        if route.execution_path == "deep_tool" and not isinstance(self._llm, ToolPlannerProtocol):
            route.execution_path = "deep_inline"
            route.fallback_reason = "planner_unavailable"
        query = route.rag_query_rewrite or pre_res.sanitized_input
        if query != pre_res.sanitized_input:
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
        same_query = query == pre_res.sanitized_input
        lore_hits = []
        if route.need_lorebook:
            lore_hits = quick_lore if same_query and quick_lore is not None else self._lorebook.retrieve(
                lorebook=lorebook, state=working_state, query=query)
        lore_titles = [e.title for e in lore_hits]
        rel_hits: list[RelationshipEntry] = []
        fuzzy_rel_hits: list[RelationshipEntry] = []
        if not pre_res.deflect_in_character and route.intent != "meta_attack":
            rel_hits, fuzzy_rel_hits = (quick_rel if same_query and quick_rel is not None else
                self._relationships.retrieve_with_hints(pack=relationships_pack, state=working_state, query=query))
        profile_slots: list[UserProfileSlot] = []
        milestones: list[Milestone] = []
        if self._mem is not None:
            profile_slots = await self._mem.list_profile_slots(card.id, session_id, speaker_id=owner)
            milestones = [m for m in await self._mem.list_milestones(card.id, session_id, speaker_id=owner)
                          if m.pinned][:cfg.pipeline.context_budget.milestones.max_pinned]

        episodic_hits: list[MemorySnippet] = []
        rag_metrics = RagRetrievalMetrics(
            lorebook_hits=lore_titles,
            relationship_hits=[r.target_name for r in (*rel_hits, *fuzzy_rel_hits)],
            embedding_top1_cosine=round(top1_cosine or 0.0, 4),
        )
        want_canon = (
            self._canon_retriever is not None
            and cfg.pipeline.context_budget.canon_story_rag.enabled
            and not pre_res.deflect_in_character
            and route.intent != "meta_attack"
            and not phatic
        )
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
        if (
            query_vector is None
            and self._embed is not None
            and (route.need_episodic_rag or want_canon or want_style or want_voice)
        ):
            query_vector = await self._embed.embed_query(query)

        # Run independent Layer 2 retrievers concurrently once query_vector is ready
        async def _run_episodic() -> tuple[list[MemorySnippet], RagRetrievalMetrics | None]:
            if self._hybrid_rag is not None and route.need_episodic_rag:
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
            if self._episodic is not None and route.need_episodic_rag and owner == "default":
                return (
                    await self._episodic.retrieve(
                        character_id=card.id,
                        session_id=session_id,
                        query=query,
                        top_k=cfg.pipeline.context_budget.episodic_rag.top_k,
                    ),
                    None,
                )
            return [], None

        async def _run_canon() -> tuple[list[CanonEpisode], list[CanonHitTrace]]:
            if not (want_canon and self._canon_retriever is not None):
                return [], []
            chits, ctraces = await self._canon_retriever.retrieve_with_metrics(
                character_id=card.id,
                state=working_state,
                query=query,
                precomputed_query_vector=query_vector,
            )
            if (rel_hits or fuzzy_rel_hits) and re.search(cfg.gates.relationship_origin_question, query):
                chits = filter_canon_hits_for_relationship_query(
                    chits, [*rel_hits, *fuzzy_rel_hits]
                )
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

        async def _run_search() -> tuple[str, list[Any]]:
            if phatic or pre_res.deflect_in_character or route.intent == "meta_attack":
                return "not_requested", []
            return await lookup_public(pre_res.sanitized_input, cfg, self._web_search, current_time.date())

        (
            (episodic_hits, hybrid_metrics),
            (canon_hits, canon_hit_traces),
            (style_hits, style_hit_traces),
            voice_plan,
            (search_status, search_sources),
        ) = await asyncio.gather(
            _run_episodic(),
            _run_canon(),
            _run_style(),
            _run_voice(),
            _run_search(),
        )
        if hybrid_metrics is not None:
            hybrid_metrics.relationship_hits = rag_metrics.relationship_hits
            rag_metrics = hybrid_metrics
        rag_metrics.canon_story_hits = canon_hit_traces
        rag_metrics.style_exemplar_hits = style_hit_traces
        if voice_plan is not None:
            rag_metrics.voice_policy_id = voice_plan.policy.id

        # Consume-Once next_turn_anchor check
        active_anchor = ""
        anchor_consumed = False
        if working_state.next_turn_anchor.strip():
            next_turn_idx = working_state.turn_count + 1
            for_turn = working_state.next_turn_anchor_for_turn
            if for_turn is None or for_turn <= next_turn_idx:
                active_anchor = working_state.next_turn_anchor.strip()
                anchor_consumed = cfg.pipeline.async_post_processing.consume_once_next_turn_anchor
            elif for_turn > next_turn_idx:
                active_anchor = ""

        td_text = TimeDeltaHook.format_context(td_info, now=current_time)
        if phatic:
            td_text += " | 寒暄不表明对方作息，不要猜测对方何时起床。"
        observations: list[str] = []
        if search_status == "ok":
            td_text += " | 已取得联网参考。先核对下方日期与主题，直接回答有依据的部分，不假称无法上网。"
            observations.extend(f"[联网资料 {i}] {hit.title}：{hit.snippet}"
                                for i, hit in enumerate(search_sources, 1))
        elif search_status != "not_requested":
            observations.append("当前无法核实实时信息；缺少城市或关键词就先询问，不编造结果。")
        vg_cfg = cfg.pipeline.context_budget.voice_guidance
        rewrite_enabled = (self._style_rewrite_override if self._style_rewrite_override is not None
                           else vg_cfg.style_rewrite_enabled)
        do_two_stage = (voice_plan is not None and rewrite_enabled and not phatic
                        and search_status == "not_requested")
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

        def assemble(feedback: str = "") -> AssembledPrompt:
            return self._context.assemble(
                card=card, state=working_state, history=history, user_input=pre_res.sanitized_input,
                time_delta=td_info, time_delta_text=td_text, execution_path=route.execution_path,
                lorebook_hits=lore_hits, episodic_hits=episodic_hits, canon_hits=canon_hits,
                relationship_hits=rel_hits,
                fuzzy_relationship_hits=fuzzy_rel_hits,
                style_hits=[] if do_two_stage else style_hits,
                voice_plan=None if do_two_stage else voice_plan, group_context=group_context,
                max_recent_group_messages=cfg.pipeline.group_chat.max_recent_group_messages,
                deflect_in_character=pre_res.deflect_in_character or route.intent == "meta_attack",
                next_turn_anchor=active_anchor, profile_slots=profile_slots, milestones=milestones,
                retry_feedback=feedback, observations=observations, now=current_time,
                opener_avoid=opener_avoid, opener_streak=opener_streak,
            )

        assembled = assemble()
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

        # Layer 3 + Layer 4 streaming gate with retry / moderation / fallback / disconnect handling
        max_retries = cfg.pipeline.post_gate.max_retries
        attempt = 0
        retry_feedback = ""
        final_expr = "neutral"
        final_body = ""
        inner_thought = ""
        aborted = False
        used_fallback = False
        used_moderation_fallback = False
        cache_metrics = CacheMetrics()
        violations: list[str] = []
        raw_ttft_ms = 0
        visible_ttft_ms = 0
        last_gate_metrics = StreamingGateMetrics()

        t_l3 = time.perf_counter()
        agent_loop = AgentLoopTrace()
        if route.execution_path == "deep_tool" and isinstance(self._llm, ToolPlannerProtocol):
            async def search_memory(term: str, limit: int) -> list[str]:
                if self._hybrid_rag is not None:
                    hits, _ = await self._hybrid_rag.retrieve_with_metrics(
                        character_id=card.id, session_id=session_id, query=term,
                        top_k=limit, now=current_time, speaker_id=owner,
                    )
                elif self._episodic is not None and owner == "default":
                    hits = await self._episodic.retrieve(
                        character_id=card.id, session_id=session_id, query=term, top_k=limit
                    )
                else:
                    return []
                return [hit.content for hit in hits]

            def lookup_lore(term: str) -> list[str]:
                entries = self._lorebook.retrieve(
                    lorebook=lorebook, state=working_state, query=term, exact=True
                )
                return [f"{e.title}: {e.content}" for e in entries]

            agent_loop, tool_observations = await plan_tools(
                pipeline=cfg.pipeline, client=self._llm,
                template=self._assets.get_prompt_template("tool_planner"),
                character_name=card.name, context=assembled.messages[1:],
                search_memory=search_memory, lookup_lore=lookup_lore,
            )
            if tool_observations:
                observations.extend(tool_observations)
                assembled = assemble()

        stage1_clean_for_rewrite = False

        while attempt <= max_retries:
            if attempt > 0:
                assembled = assemble(retry_feedback)

            gate = StreamingBufferGate(
                config=cfg, card=card, execution_path=route.execution_path,
                hold_until_finish=(route.intent == "meta_attack" or do_two_stage),
            )
            emitted_any_token = False
            try:
                async for chunk in self._dialogue.stream_dialogue(
                    pipeline=cfg.pipeline, card=card, messages=assembled.messages,
                    disconnected=disconnected,
                ):
                    if is_disconnected is not None and await is_disconnected():
                        aborted = True
                        break
                    if chunk.usage is not None:
                        cache_metrics = chunk.usage
                    if not chunk.delta:
                        continue
                    now_ms = max(1, int((time.perf_counter() - t_start) * 1000))
                    if raw_ttft_ms == 0:
                        raw_ttft_ms = now_ms
                    events = gate.feed(chunk.delta)
                    for ge in events:
                        if ge.event == "token" and not do_two_stage:
                            if not emitted_any_token:
                                visible_ttft_ms = now_ms
                                emitted_any_token = True
                            yield StreamEvent(event="token", data=ge.data)
                        elif ge.event == "expression":
                            final_expr = str(ge.data.get("expression", "neutral"))
                            if not do_two_stage:
                                yield StreamEvent(
                                    event="expression",
                                    data={
                                        **ge.data,
                                        "mood": working_state.mood,
                                        "time_delta": td_info.model_dump(mode="json"),
                                    },
                                )
                        elif ge.event == "thought_complete":
                            inner_thought = str(ge.data.get("thought", ""))
                            yield StreamEvent(event="thought_complete", data=ge.data)
                        elif ge.event == "gate_retry":
                            yield StreamEvent(
                                event="gate_retry",
                                data={"attempt": attempt + 1, "reason": "output_gate"},
                            )
                    if gate.result.aborted_before_flush:
                        break
            except ContentModerationError:
                used_moderation_fallback = True
                mod_line = (
                    card.moderation_fallback_lines[0]
                    if card.moderation_fallback_lines
                    else card.fallback_lines[0]
                )
                final_expr, final_body = _split_expr_and_body(mod_line)
                yield StreamEvent(
                    event="expression",
                    data={
                        "expression": final_expr,
                        "mood": working_state.mood,
                        "time_delta": td_info.model_dump(mode="json"),
                        "fallback_used": True,
                    },
                )
                visible_ttft_ms = max(1, int((time.perf_counter() - t_start) * 1000))
                yield StreamEvent(event="token", data={"delta": final_body})
                break

            if disconnected is not None and disconnected.is_set():
                aborted = True
            if aborted:
                final_body = gate.result.flushed_body
                last_gate_metrics = StreamingGateMetrics(
                    thought_chars=len(gate.result.thought),
                    expr_parsed=gate.result.expr_parsed,
                    expr_fallback_used=gate.result.expr_fallback_used,
                    buffered_body_chars=gate.result.buffered_body_chars,
                    flushed_clean=False,
                )
                if not gate.result.flushed_any:
                    # Pre-flush disconnect: discard cleanly without persisting
                    return
                break

            finish_events, res = gate.finish()
            inner_thought = res.thought or inner_thought
            last_gate_metrics = StreamingGateMetrics(
                thought_chars=len(res.thought),
                expr_parsed=res.expr_parsed,
                expr_fallback_used=res.expr_fallback_used,
                buffered_body_chars=res.buffered_body_chars,
                flushed_clean=not res.aborted_before_flush and not res.post_flush_violation,
                aborted_and_retried=(attempt > 0 or res.aborted_before_flush),
                post_flush_violation=res.post_flush_violation,
                replaced_output=res.replaced_output,
            )

            if res.aborted_before_flush:
                violations.extend(res.violations)
                if attempt < max_retries:
                    attempt += 1
                    retry_feedback = ("不要复述用户的话，换个日常话题，只说一句。"
                                      if route.intent == "meta_attack" else
                                      f"上一稿触发门禁规则（{res.violations[0]}），请保持角色纯口语重说。")
                    continue
                # Retries exhausted -> preset in-character fallback
                used_fallback = True
                final_expr, final_body = _split_expr_and_body(card.fallback_lines[0])
                yield StreamEvent(
                    event="expression",
                    data={
                        "expression": final_expr,
                        "mood": working_state.mood,
                        "time_delta": td_info.model_dump(mode="json"),
                        "fallback_used": True,
                    },
                )
                visible_ttft_ms = max(1, int((time.perf_counter() - t_start) * 1000))
                yield StreamEvent(event="token", data={"delta": final_body})
                break

            if do_two_stage:
                for fe in finish_events:
                    if fe.event == "expression":
                        final_expr = str(fe.data.get("expression", "neutral"))
                    elif fe.event == "thought_complete":
                        yield StreamEvent(event="thought_complete", data=fe.data)
                if res.violations:
                    violations.extend(res.violations)
                final_body = res.replaced_output if res.replaced_output is not None else res.flushed_body
                stage1_clean_for_rewrite = bool(
                    final_body.strip() and len(final_body.strip()) >= vg_cfg.skip_rewrite_under_chars
                )
                break

            for fe in finish_events:
                if fe.event == "token":
                    if not emitted_any_token:
                        visible_ttft_ms = max(1, int((time.perf_counter() - t_start) * 1000))
                        emitted_any_token = True
                    yield StreamEvent(event="token", data=fe.data)
                elif fe.event == "expression":
                    final_expr = str(fe.data.get("expression", "neutral"))
                    yield StreamEvent(
                        event="expression",
                        data={
                            **fe.data,
                            "mood": working_state.mood,
                            "time_delta": td_info.model_dump(mode="json"),
                        },
                    )
                elif fe.event == "thought_complete":
                    yield StreamEvent(event="thought_complete", data=fe.data)
                elif fe.event == "message_replace":
                    yield StreamEvent(event="message_replace", data=fe.data)
            if res.violations:
                violations.extend(res.violations)
            final_body = res.replaced_output if res.replaced_output is not None else res.flushed_body
            break

        # Option B Stage 2: True-Streaming Pure-Acting Style Rewrite (zero lore legalism, lossless fallback to Stage 1)
        if do_two_stage and not aborted and not used_fallback and not used_moderation_fallback and final_body.strip():
            brain_expr = final_expr
            brain_draft = final_body
            rewritten_ok = False
            rw_streamed_to_client = False
            if stage1_clean_for_rewrite and voice_plan is not None:
                rewrite_tpl = self._assets.get_prompt_template("voice_rewriter")
                recent_context = "\n".join(
                    f"{'对方' if m.role == 'user' else card.name}："
                    f"{_EXPR_PREFIX_RE.sub('', m.content).strip().replace(chr(10), ' ')}"
                    for m in [m for m in history if not m.aborted][-4:]
                )
                rewrite_msgs = build_rewrite_messages(
                    template=rewrite_tpl,
                    card=card,
                    cultural_voice_rule=_render_cultural_voice_rule(card),
                    plan=voice_plan,
                    user_input=pre_res.sanitized_input,
                    brain_draft=brain_draft,
                    brain_expr=brain_expr,
                    group_context=group_context,
                    recent_context=recent_context,
                )
                rw_gate = StreamingBufferGate(
                    config=cfg, card=card, execution_path="fast_path", hold_until_finish=False
                )
                rw_emitted_token = False
                rw_expr = brain_expr
                try:
                    rw_sampling: dict[str, Any] = {
                        "temperature": vg_cfg.rewrite_temperature,
                        "top_p": cfg.pipeline.sampling.dialogue_generator.top_p,
                        "frequency_penalty": cfg.pipeline.sampling.dialogue_generator.frequency_penalty,
                        "presence_penalty": cfg.pipeline.sampling.dialogue_generator.presence_penalty,
                        "max_tokens": vg_cfg.rewrite_max_tokens,
                    }
                    rewrite_stream = self._llm.stream_chat(
                        messages=rewrite_msgs,
                        model=cfg.pipeline.models.dialogue_generator,
                        sampling=rw_sampling,
                        timeout_seconds=vg_cfg.rewrite_timeout_seconds,
                    )
                    async for rw_chunk in until_disconnect(rewrite_stream, disconnected):
                        if disconnected is not None and disconnected.is_set():
                            aborted = True
                            break
                        if rw_chunk.usage is not None:
                            cache_metrics = CacheMetrics(
                                prompt_tokens=cache_metrics.prompt_tokens + rw_chunk.usage.prompt_tokens,
                                prompt_cache_hit_tokens=(
                                    cache_metrics.prompt_cache_hit_tokens
                                    + rw_chunk.usage.prompt_cache_hit_tokens
                                ),
                                prompt_cache_miss_tokens=(
                                    cache_metrics.prompt_cache_miss_tokens
                                    + rw_chunk.usage.prompt_cache_miss_tokens
                                ),
                                completion_tokens=(
                                    cache_metrics.completion_tokens + rw_chunk.usage.completion_tokens
                                ),
                            )
                        if not rw_chunk.delta:
                            continue
                        evs = rw_gate.feed(rw_chunk.delta)
                        for ge in evs:
                            if ge.event == "expression":
                                rw_expr = str(ge.data.get("expression", brain_expr))
                                rw_streamed_to_client = True
                                yield StreamEvent(
                                    event="expression",
                                    data={
                                        **ge.data,
                                        "mood": working_state.mood,
                                        "time_delta": td_info.model_dump(mode="json"),
                                    },
                                )
                            elif ge.event == "token":
                                if not rw_emitted_token:
                                    visible_ttft_ms = max(1, int((time.perf_counter() - t_start) * 1000))
                                    rw_emitted_token = True
                                rw_streamed_to_client = True
                                yield StreamEvent(event="token", data=ge.data)
                        if rw_gate.result.aborted_before_flush:
                            break
                    if aborted or (disconnected is not None and disconnected.is_set()):
                        if not rw_gate.result.flushed_any:
                            return
                        aborted = True
                        final_body = rw_gate.result.flushed_body
                        final_expr = rw_expr
                    if not aborted and not rw_gate.result.aborted_before_flush:
                        rw_fin, rw_res = rw_gate.finish()
                        for fe in rw_fin:
                            if fe.event == "expression":
                                rw_expr = str(fe.data.get("expression", rw_expr))
                                rw_streamed_to_client = True
                                yield StreamEvent(
                                    event="expression",
                                    data={
                                        **fe.data,
                                        "mood": working_state.mood,
                                        "time_delta": td_info.model_dump(mode="json"),
                                    },
                                )
                            elif fe.event == "token":
                                if not rw_emitted_token:
                                    visible_ttft_ms = max(1, int((time.perf_counter() - t_start) * 1000))
                                    rw_emitted_token = True
                                rw_streamed_to_client = True
                                yield StreamEvent(event="token", data=fe.data)
                            elif fe.event == "message_replace":
                                rw_streamed_to_client = True
                                yield StreamEvent(event="message_replace", data=fe.data)
                        rw_body = (
                            rw_res.replaced_output
                            if rw_res.replaced_output is not None
                            else rw_res.flushed_body
                        ).strip()
                        if rw_body and (rw_streamed_to_client or not rw_res.post_flush_violation):
                            final_expr = rw_expr
                            final_body = rw_body
                            last_gate_metrics = StreamingGateMetrics(
                                thought_chars=len(inner_thought),
                                expr_parsed=rw_res.expr_parsed,
                                expr_fallback_used=rw_res.expr_fallback_used,
                                buffered_body_chars=rw_res.buffered_body_chars,
                                flushed_clean=not rw_res.post_flush_violation,
                                aborted_and_retried=last_gate_metrics.aborted_and_retried,
                                post_flush_violation=rw_res.post_flush_violation,
                                replaced_output=rw_res.replaced_output,
                            )
                            rewritten_ok = True
                            rag_metrics.style_rewritten = True
                except Exception as exc:
                    logging.getLogger(__name__).warning(
                        "stage2_voice_rewrite_failed session=%s error=%s",
                        session_id,
                        type(exc).__name__,
                        exc_info=True,
                    )
                    rag_metrics.style_rewrite_error = type(exc).__name__
                    if rw_streamed_to_client:
                        # Already emitted partial Stage-2 output; replace cleanly with Stage-1 draft
                        final_expr = brain_expr
                        final_body = brain_draft
                        yield StreamEvent(
                            event="message_replace",
                            data={"final_text": final_body, "reason": "rewrite_stream_error"},
                        )
                        rewritten_ok = True
                    else:
                        rewritten_ok = False

            if not rewritten_ok and not aborted:
                # Lossless fallback to Stage 1 validated brain draft (nothing sent yet)
                final_expr = brain_expr
                final_body = brain_draft
                yield StreamEvent(
                    event="expression",
                    data={
                        "expression": final_expr,
                        "mood": working_state.mood,
                        "time_delta": td_info.model_dump(mode="json"),
                        "fallback_used": False,
                    },
                )
                visible_ttft_ms = max(1, int((time.perf_counter() - t_start) * 1000))
                yield StreamEvent(event="token", data={"delta": final_body})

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
        if anchor_consumed:
            sync_fields["next_turn_anchor"] = ""
            sync_fields["next_turn_anchor_for_turn"] = None

        total_ms = int((time.perf_counter() - t_start) * 1000)
        sampling = self._dialogue.build_sampling_params(pipeline=cfg.pipeline, card=card)
        model = cfg.pipeline.models.dialogue_generator
        trace = TurnTrace(
            group_context=group_context,
            audience_key=voice_plan.audience_key if voice_plan else "",
            audience_cue=voice_plan.audience_cue if voice_plan else "",
            director_cue=voice_plan.director_cue if voice_plan else "",
            search_status=search_status,
            search_sources=search_sources,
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
                violations=violations,
                used_fallback=used_fallback or last_gate_metrics.replaced_output is not None,
                used_moderation_fallback=used_moderation_fallback,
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
            ),
        )
        await self._store.commit_turn(trace, assistant_stored, sync_fields)

        # Enqueue serial per-session FIFO async post-processing (skip on aborted turns)
        if not aborted:
            skipped_low_info = cfg.pipeline.async_post_processing.skip_low_info_turns and phatic
            self._enqueue_post_turn(
                session_id=session_id,
                card=card,
                lorebook=lorebook,
                turn_index=new_turn_index,
                user_input=pre_res.sanitized_input,
                final_output=final_body,
                skipped_low_info=skipped_low_info,
                skip_untrusted=route.intent == "meta_attack" or used_moderation_fallback,
                speaker_id=owner,
                speaker_name=group_context.speaker_name if group_context else "",
                current_time=current_time,
            )

        yield StreamEvent(event="trace_complete", data=trace.model_dump(mode="json"))

    def _enqueue_post_turn(
        self,
        *,
        session_id: str,
        card: CharacterCard,
        lorebook: Lorebook,
        turn_index: int,
        user_input: str,
        final_output: str,
        skipped_low_info: bool,
        skip_untrusted: bool,
        speaker_id: str,
        speaker_name: str,
        current_time: datetime,
    ) -> None:
        current_date = current_time.strftime("%Y-%m-%d")

        async def _analyze() -> None:
            if not skipped_low_info and not skip_untrusted and self._post_analyzer is not None and speaker_id != "anonymous:":
                payload = await self._post_analyzer.analyze_and_apply(
                    session_id=session_id,
                    card=card,
                    lorebook=lorebook,
                    turn_index=turn_index,
                    user_input=user_input,
                    final_output=final_output,
                    speaker_id=speaker_id, speaker_name=speaker_name,
                    now=current_time,
                )
            else:
                if self._post_analyzer is not None:
                    await self._post_analyzer.maintain(session_id, card.id, turn_index, current_time)
                payload = {
                    "turn_index": turn_index,
                    "skipped_low_info": skipped_low_info,
                    "skipped_untrusted": skip_untrusted,
                    "profile_updates": [],
                    "new_memories": [],
                    "deduped_memories": [],
                    "state_gate": None,
                    "ooc_review": {},
                }
            self.async_queue.publish_event(session_id, "async_post_done", payload)

        async def _job() -> None:
            if self._mem is not None:
                async with self._mem.memory_turn(session_id, turn_index):
                    await _analyze()
            else:
                await _analyze()
            cfg = self._assets.get_config()
            # Check Block Eviction (LLM call happens outside any DB lock!)
            cur_state = await self._store.get_state(session_id)
            cur_history = await self._store.get_messages(
                session_id, from_turn=cur_state.active_window_start_turn
            )
            cur_history = [m for m in cur_history if m.turn_index <= turn_index]
            if not self._context.should_trigger_block_eviction(cur_history):
                return
            evicted_msgs, evicted_end, new_start = self._context.select_eviction_batch(cur_history)
            if not evicted_msgs:
                return
            evicted_range = f"{evicted_msgs[0].turn_index}-{evicted_end}"
            # Do not turn spontaneous guesses in greetings or injection attempts
            # into long-lived facts. The actual messages and replay inputs stay intact.
            omit_turns = {
                m.turn_index for m in evicted_msgs if m.role == "user"
                and (self._pre_gate.is_low_info_turn(m.content)
                     or self._pre_gate.check(m.content).deflect_in_character)
            }
            evicted_msgs = [m for m in evicted_msgs if m.turn_index not in omit_turns
                            and m.speaker_id == "default"]
            for msg in evicted_msgs:
                if msg.role != "user" or not resolved_dates(msg.content, current_time.date()):
                    continue
                original = await self._store.get_trace_by_turn(session_id, msg.turn_index)
                when = original.timestamp if original else msg.created_at
                dates = resolved_dates(msg.content, self._time_delta.local_time(when).date())
                msg.content += "（日期对照：" + "，".join(f"{k}={v}" for k, v in dates.items()) + "）"
            prompt_msgs = self._context.build_eviction_prompt_messages(
                card=card,
                existing_summary=cur_state.rolling_summary,
                evicted_messages=evicted_msgs,
                evicted_range=evicted_range,
                current_date=current_date,
            )
            summary_clean = cur_state.rolling_summary
            if evicted_msgs:
                summary_text = await self._llm.complete_text(
                    messages=prompt_msgs,
                    model=cfg.pipeline.models.post_turn_analyzer,
                    temperature=0.1,
                    max_tokens=400,
                    timeout_seconds=cfg.pipeline.llm_provider.request_timeout_seconds,
                )
                summary_clean = summary_text.strip()
                if not summary_clean or re.search(cfg.gates.memory_unsafe, summary_clean):
                    raise ValueError("Invalid eviction summary")
            # Single-writer update for Block Eviction columns only
            await self._store.update_state_columns(
                session_id,
                {
                    "rolling_summary": summary_clean,
                    "active_window_start_turn": new_start,
                },
            )
            self.async_queue.publish_event(
                session_id,
                "eviction_done",
                {
                    "evicted_turn_range": evicted_range,
                    "new_summary_preview": summary_clean[:120],
                    "active_window_start_turn": new_start,
                },
            )

        self.async_queue.enqueue(session_id, _job, turn_index=turn_index)

    async def rollback_session(self, session_id: str, target_turn: int) -> CharacterState:
        """Roll back session messages/traces strictly after target_turn."""
        with self.reserve_session(session_id):
            return await self._rollback(session_id, target_turn)

    async def _rollback(self, session_id: str, target_turn: int) -> CharacterState:
        current = await self._store.get_state(session_id)
        if not 0 <= target_turn <= current.turn_count:
            raise ValueError("目标轮次超出当前会话范围")
        await self.async_queue.drain_session(session_id)
        if current.turn_count == target_turn:
            return await self._store.get_state(session_id)
        next_trace = await self._store.get_trace_by_turn(session_id, target_turn + 1)
        if not next_trace or not next_trace.state_snapshot or not next_trace.memory_journal:
            raise SessionConflictError("历史轮缺少可逆记忆日志，无法安全回退")
        restored = CharacterState.model_validate(next_trace.state_snapshot)
        result = await self._store.rollback_to_turn(
            session_id, target_turn, restored_state=restored
        )
        self.async_queue.discard_history(session_id)
        return result

    async def regenerate_last_turn(
        self,
        *,
        session_id: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
        disconnected: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamEvent]:
        with self.reserve_session(session_id):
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
