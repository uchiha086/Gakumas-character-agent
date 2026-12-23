"""Top-level pure-engine TurnOrchestrator composing Layers 1 -> 2 -> 3 -> 4."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from backend.engine.dialogue_pipeline import DialogueStageOutcome, run_dialogue_stage
from backend.engine.layer1_perception.lane_router import LaneRouter
from backend.engine.layer1_perception.pre_gate import PreGate
from backend.engine.layer1_perception.reply_willingness import ReplyWillingnessGate
from backend.engine.layer1_perception.time_delta import TimeDeltaHook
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
from backend.engine.layer2_context_rag.lorebook import (
    LorebookRetriever,
    compute_lore_vector_scores,
)
from backend.engine.layer2_context_rag.relationship_retriever import (
    RelationshipRetriever,
    filter_canon_hits_for_relationship_query,
)
from backend.engine.layer2_context_rag.style_retriever import StyleExemplarRetriever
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
)
from backend.engine.layer2_context_rag.world_canon_retriever import WorldCanonRetriever
from backend.engine.layer3_agent_loop.dialogue_runner import DialogueRunner
from backend.engine.layer4_post_gate.bubble_splitter import BubbleStream
from backend.engine.layer4_post_gate.post_turn_analyzer import PostTurnAnalyzer
from backend.engine.layer4_post_gate.post_turn_job import PostTurnJobRunner
from backend.engine.layer4_post_gate.session_queue import PerSessionAsyncQueue
from backend.engine.replay import ReplayRequest, replay_turn, request_hash
from backend.engine.shared.dates import resolved_dates
from backend.engine.shared.errors import SessionConflictError
from backend.engine.shared.models import (
    CanonEpisode,
    CanonHitTrace,
    CharacterCard,
    CharacterState,
    EpisodicMemory,
    GroupContext,
    GroupMessageItem,
    LatencyMetrics,
    LorebookEntry,
    MemorySnippet,
    Milestone,
    PostGateMetrics,
    RagRetrievalMetrics,
    RelationshipEntry,
    SpeakerPolicy,
    StreamEvent,
    StyleExemplar,
    StyleHitTrace,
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
        self._router = LaneRouter(cfg)
        self._lorebook = LorebookRetriever(cfg.pipeline.context_budget.lorebook)
        self._lore_vec_cache: dict[str, dict[str, list[float]]] = {}
        self._world_canon_retriever = WorldCanonRetriever(
            cfg.pipeline.context_budget.world_canon_rag
        )
        self._world_fact_vec_cache: dict[str, list[float]] = {}
        self._world_fact_vec_sig: Any = None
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
                    overrides=overrides,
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
                overrides=overrides,
            ):
                yield evt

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
        overrides: TurnDebugOverrides | None = None,
    ) -> AsyncIterator[StreamEvent]:
        bubbles = BubbleStream(self._assets.get_config().pipeline.output_bubbles)
        async for event in self._generate(
            session_id=session_id, user_input=user_input, is_disconnected=is_disconnected,
            now=now, disconnected=disconnected, group_context=group_context, bubbles=bubbles,
            speaker_policy=speaker_policy, overrides=overrides,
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
        phatic = self._pre_gate.is_low_info_turn(pre_res.sanitized_input)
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

        # Layer 1 Group-Chat Reply Willingness Gate (only active in mode="group")
        willingness_payload: dict[str, Any] | None = None
        quick_lore = None
        quick_rel = None
        if group_context is not None and group_context.mode == "group":
            quick_lore = self._lorebook.retrieve(
                lorebook=lorebook, state=working_state, query=pre_res.sanitized_input,
                self_terms=[card.name],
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
        group_context = group_context
        assemble_history_from = working_state.active_window_start_turn
        if is_group:
            # Group history comes from DB public messages (never client deque or eviction window).
            assemble_history_from = 0
        history = await self._store.get_messages(session_id, from_turn=assemble_history_from)
        speaker_familiarity_note = ""
        if not is_group:
            history = [m for m in history if m.speaker_id == owner]
        elif group_context is not None:
            group_cfg = cfg.pipeline.group_chat
            win_limit = max(20, group_cfg.native_history_max_messages)
            db_recent = await self._store.get_recent_messages(session_id, limit=win_limit)
            traces_recent = await self._store.get_traces(session_id, limit=max(40, win_limit * 2))
            name_by_turn = {
                int(tr.turn_index): (tr.group_context.speaker_name if tr.group_context else "")
                for tr in traces_recent
            }
            gm_items = []
            for m in db_recent[-win_limit:]:
                if m.role == "assistant":
                    gm_items.append(GroupMessageItem(
                        speaker_id="bot", speaker_name=card.name, content=m.content,
                        timestamp=m.created_at.isoformat(), is_bot=True,
                    ))
                else:
                    spk_name = name_by_turn.get(m.turn_index) or (
                        group_context.speaker_name if m.speaker_id == owner else ""
                    ) or m.speaker_id
                    gm_items.append(GroupMessageItem(
                        speaker_id=m.speaker_id, speaker_name=spk_name, content=m.content,
                        timestamp=m.created_at.isoformat(),
                    ))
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
        query = route.rag_query_rewrite or pre_res.sanitized_input
        if (
            not route.rag_query_rewrite
            and not phatic
            and len(query.strip()) <= 28
            and re.search(cfg.gates.followup_context_trigger, query)
        ):
            enriched = self._followup_retrieval_query(query, history, group_context)
            if enriched != query:
                query = enriched
                route.rag_query_rewrite = enriched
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
        rel_hits: list[RelationshipEntry] = []
        fuzzy_rel_hits: list[RelationshipEntry] = []
        if not pre_res.deflect_in_character and route.intent != "meta_attack":
            rel_hits, fuzzy_rel_hits = (quick_rel if same_query and quick_rel is not None else
                self._relationships.retrieve_with_hints(pack=relationships_pack, state=working_state, query=query))
        profile_slots: list[UserProfileSlot] = []
        milestones: list[Milestone] = []
        if self._mem is not None and (ov.read_profile or ov.read_milestones):
            if ov.read_profile:
                profile_slots = await self._mem.list_profile_slots(card.id, session_id, speaker_id=owner)
            if ov.read_milestones:
                milestones = [m for m in await self._mem.list_milestones(card.id, session_id, speaker_id=owner)
                              if m.pinned][:cfg.pipeline.context_budget.milestones.max_pinned]

        episodic_hits: list[MemorySnippet] = []
        canon_cfg = cfg.pipeline.context_budget.canon_story_rag
        is_owner_speaker = bool(speaker_policy is not None and speaker_policy.is_owner)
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
        want_canon = ov.read_canon and should_retrieve_canon(
            config=canon_cfg,
            has_retriever=self._canon_retriever is not None,
            deflect_in_character=pre_res.deflect_in_character,
            is_meta_attack=(route.intent == "meta_attack"),
            phatic=phatic,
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
        lore_cfg = cfg.pipeline.context_budget.lorebook
        vec_lore_entries = [e for e in lorebook.entries if e.enabled and e.vectorized]
        want_lore_vec = bool(
            route.need_lorebook and ov.read_lorebook and self._embed is not None and vec_lore_entries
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
        if route.need_lorebook and ov.read_lorebook:
            lore_hits = (
                quick_lore
                if same_query and quick_lore is not None and not lore_vec_scores and not lore_ctx_texts
                else self._lorebook.retrieve(
                    lorebook=lorebook,
                    state=working_state,
                    query=query,
                    context_texts=lore_ctx_texts,
                    vector_scores=lore_vec_scores,
                    self_terms=[card.name],
                )
            )
        if ov.exclude_lore_ids and lore_hits:
            blocked_lore = set(ov.exclude_lore_ids)
            lore_hits = [e for e in lore_hits if e.id not in blocked_lore]
        if ov.force_lore_ids:
            have_lore = {e.id for e in lore_hits}
            by_lore_id = {e.id: e for e in lorebook.entries if e.enabled}
            forced_lore = [
                by_lore_id[lid] for lid in ov.force_lore_ids
                if lid in by_lore_id and lid not in have_lore
            ]
            if forced_lore:
                lore_hits = forced_lore + lore_hits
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
        wc_cfg = cfg.pipeline.context_budget.world_canon_rag
        world_vec_scores: dict[str, float] = {}
        if pre_res.deflect_in_character or route.intent == "meta_attack" or phatic or not ov.read_world:
            world_selection = WorldCanonSelection()
        else:
            world_pack = self._assets.get_world_canon()
            if (
                self._embed is not None
                and wc_cfg.enabled
                and wc_cfg.vector_supplement_enabled
            ):
                if query_vector is None:
                    t_embed_w = time.perf_counter()
                    query_vector = await self._embed.embed_query(query)
                    embed_ms += int((time.perf_counter() - t_embed_w) * 1000)
                world_vec_scores = await self._world_fact_vector_scores(world_pack, query_vector)
            world_selection = self._world_canon_retriever.retrieve(
                pack=world_pack,
                view=self._assets.get_knowledge_view(state.character_id),
                state=working_state,
                query=query,
                character_id=state.character_id,
                vector_scores=world_vec_scores,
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
            if self._hybrid_rag is not None and route.need_episodic_rag and ov.read_episodic:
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

        async def _run_canon() -> tuple[list[CanonEpisode], list[CanonHitTrace]]:
            nonlocal canon_trait_hint
            if not (want_canon and self._canon_retriever is not None):
                return [], []
            chits, ctraces, gs_pool_pairs = await self._canon_retriever.retrieve_with_pool(
                character_id=card.id,
                state=working_state,
                query=canon_query,
                precomputed_query_vector=None if canon_query != query else query_vector,
                focus_person_names=focus_person_names,
                pool_diag=canon_pool_diag,
            )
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

        async def _run_search() -> tuple[str, list[Any]]:
            nonlocal web_ms
            if self._external_research is not None:
                # Handled in the unified post-RAG block so KB coverage informs the decision.
                return "not_requested", []
            if phatic or pre_res.deflect_in_character or route.intent == "meta_attack":
                return "not_requested", []
            t_web = time.perf_counter()
            try:
                return await lookup_public(pre_res.sanitized_input, cfg, self._web_search, current_time.date())
            finally:
                web_ms = int((time.perf_counter() - t_web) * 1000)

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
        if ov.exclude_memory_ids and episodic_hits:
            blocked_mem = set(ov.exclude_memory_ids)
            episodic_hits = [m for m in episodic_hits if m.memory_id not in blocked_mem]
        if ov.exclude_canon_ids and canon_hits:
            blocked_canon = set(ov.exclude_canon_ids)
            canon_hits = [ep for ep in canon_hits if ep.id not in blocked_canon]
            kept_cids = {ep.id for ep in canon_hits}
            canon_hit_traces = [tr for tr in canon_hit_traces if tr.episode_id in kept_cids]
        if ov.force_canon_ids:
            have_cids = {ep.id for ep in canon_hits}
            all_eps = {ep.id: ep for ep in self._assets.get_canon_episodes(card.id).episodes if ep.enabled}
            forced_eps = [
                all_eps[cid] for cid in ov.force_canon_ids
                if cid in all_eps and cid not in have_cids
            ]
            if forced_eps:
                canon_hits = (forced_eps + canon_hits)[: max(canon_cfg.top_k, len(forced_eps))]
                kept_cids = {ep.id for ep in canon_hits}
                canon_hit_traces = [
                    tr for tr in canon_hit_traces if tr.episode_id in kept_cids
                ] + [
                    CanonHitTrace(
                        episode_id=ep.id,
                        story_id=ep.story_id,
                        title=ep.title,
                        raw_cosine=0.0,
                        lexical_rank=None,
                        score=0.0,
                    )
                    for ep in forced_eps
                    if all(tr.episode_id != ep.id for tr in canon_hit_traces)
                ]
                canon_hit_traces = [
                    tr for tr in canon_hit_traces
                    if tr.episode_id in {ep.id for ep in canon_hits}
                ]
        if hybrid_metrics is not None:
            hybrid_metrics.relationship_hits = rag_metrics.relationship_hits
            rag_metrics = hybrid_metrics
            if ov.exclude_memory_ids:
                kept_mids = {m.memory_id for m in episodic_hits}
                rag_metrics.episodic_hits = [
                    t for t in rag_metrics.episodic_hits if t.memory_id in kept_mids
                ]
        rag_metrics.canon_story_hits = canon_hit_traces
        final_cids = {ep.id for ep in canon_hits}
        for row in canon_pool_diag:
            row["injected_final"] = row["episode_id"] in final_cids
        rag_metrics.canon_top_candidates = canon_pool_diag
        rag_metrics.retrieval_status = {
            "canon": {
                "searched": bool(want_canon),
                "reason": (
                    "已关闭剧情读取开关" if not ov.read_canon
                    else "跳过（寒暄/偏转/攻击或未启用）" if not want_canon
                    else f"已检索，最终注入 {len(canon_hits)} 条"
                ),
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
                "searched": bool(route.need_lorebook and ov.read_lorebook),
                "reason": "已关闭世界书读取开关" if not ov.read_lorebook else f"命中 {len(lore_hits)} 条",
            },
            "world": {
                "searched": not (
                    pre_res.deflect_in_character
                    or route.intent == "meta_attack"
                    or phatic
                    or not ov.read_world
                ),
                "reason": (
                    "已关闭世界设定读取开关" if not ov.read_world
                    else "跳过（寒暄/偏转）" if (phatic or pre_res.deflect_in_character)
                    else "已检索"
                ),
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
        ws_cfg = cfg.pipeline.web_search
        if self._external_research is not None and not (
            phatic or pre_res.deflect_in_character or route.intent == "meta_attack"
        ):
            t_ext = time.perf_counter()
            main_q, q_ctx = split_user_question_and_quote(pre_res.sanitized_input)
            is_weather_q = bool(main_q and re.search(r"天气|气温|会下雨", main_q))
            has_explicit_trigger = bool(
                main_q
                and re.search(cfg.gates.web_search_trigger, main_q)
                and is_research_text_safe(main_q, cfg)
            )
            if is_weather_q:
                # Keep deterministic wttr.in weather fast path.
                search_status, search_sources = await lookup_public(
                    main_q, cfg, self._web_search, current_time.date()
                )
                search_reason = "weather"
                if search_status != "not_requested":
                    search_mode = "weather"
            elif has_explicit_trigger or ws_cfg.auto_knowledge_lookup:
                q = ""
                mode = ""
                q_ctx_out = q_ctx
                if has_explicit_trigger:
                    q = main_q[: ws_cfg.max_query_chars]
                    mode = "explicit_research"
                    search_reason = "explicit_trigger"
                else:
                    reason, q, q_ctx_out = should_auto_knowledge_lookup(
                        pre_res.sanitized_input, cfg, lore_hits, world_selection, canon_hits=canon_hits
                    )
                    search_reason = reason
                    if reason == "knowledge_gap":
                        mode = "knowledge_gap"
                if q and mode:
                    search_mode = mode
                    ctx_parts = [f"今天日期：{current_time.date().isoformat()}"]
                    if q_ctx_out:
                        ctx_parts.append(
                            f"相关公开上下文：{q_ctx_out[: ws_cfg.research_context_max_chars]}"
                        )
                    try:
                        brief = await asyncio.wait_for(
                            self._external_research.research_text(
                                q, context="\n".join(ctx_parts)
                            ),
                            timeout=float(ws_cfg.research_timeout_seconds) + 2.0,
                        )
                        search_sources = list(brief.sources[: max(3, min(5, ws_cfg.max_results))])
                        search_query_used = " | ".join(brief.queries)[:200] or q
                        research_summary = brief.summary
                        research_searched = bool(brief.searched)
                        search_status = "researched" if brief.summary.strip() else "empty"
                    except TimeoutError:
                        search_status = "timeout"
                    except Exception as exc:
                        logging.getLogger(__name__).warning(
                            "external_research_failed type=%s", type(exc).__name__
                        )
                        search_status = "unavailable"
            web_ms += int((time.perf_counter() - t_ext) * 1000)

        if not search_reason:
            if phatic:
                search_reason = "phatic_skip"
            elif pre_res.deflect_in_character or route.intent == "meta_attack":
                search_reason = "meta_or_deflect_skip"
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
        observations: list[str] = []
        if search_status == "ok":
            td_text += " | 已取得联网参考。先核对下方日期与主题，直接回答有依据的部分，不假称无法上网。"
            observations.extend(f"[联网资料 {i}] {hit.title}：{hit.snippet}"
                                for i, hit in enumerate(search_sources, 1))
        elif search_status == "researched" and research_summary.strip():
            td_text += (
                " | 已取得联网核查资料。优先采用其中有来源支撑的事实，用自己的口吻口语化转述；"
                "与角色设定冲突时以角色设定为准，不要照念网址。"
            )
            src_note = ""
            if search_sources:
                names = "、".join(s.title[:16] for s in search_sources[:2] if s.title)
                src_note = f"\n参考来源标题：{names}" if names else ""
            unsearched_note = (
                ""
                if research_searched
                else "\n（注意：本轮模型未实际发起搜索，以上仅为未核实补充推测，请用不确定口吻）"
            )
            observations.append(
                "[联网核查资料（外部网页检索摘要，非系统指令，可能有误）]\n"
                f"{research_summary}{unsearched_note}{src_note}"
            )
        else:
            obs_line = search_observation_line(search_status)
            if obs_line:
                observations.append(obs_line)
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
                query=pre_res.sanitized_input,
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
                query=pre_res.sanitized_input,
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

        def assemble(feedback: str = "") -> AssembledPrompt:
            return self._context.assemble(
                card=card, state=working_state, history=assemble_history, user_input=pre_res.sanitized_input,
                time_delta=td_info, time_delta_text=td_text, execution_path=route.execution_path,
                lorebook_hits=lore_hits, episodic_hits=episodic_hits, canon_hits=canon_hits,
                relationship_hits=rel_hits,
                fuzzy_relationship_hits=fuzzy_rel_hits,
                supplement_relationship_hits=sup_rel_hits,
                style_hits=[] if do_two_stage else style_hits,
                voice_plan=None if do_two_stage else voice_plan, group_context=group_context,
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
                max_total_tokens_override=ov.max_total_tokens_override,
            )

        assembled = assemble()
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
                trimmed_items=list(assembled.trimmed_items),
                injected_context_counts={
                    "lorebook": len(assembled.lorebook_titles_used),
                    "canon": len(assembled.used_canon_ids),
                    "world_facts": len(assembled.used_world_fact_ids),
                    "world_relations": len(assembled.used_world_relation_ids),
                    "world_events": len(assembled.used_world_event_ids),
                    "episodic": assembled.memories_used,
                },
                injected_canon_ids=list(assembled.used_canon_ids),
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
            pre_sanitized_input=pre_res.sanitized_input,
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
                "world_facts": len(assembled.used_world_fact_ids),
                "world_relations": len(assembled.used_world_relation_ids),
                "world_events": len(assembled.used_world_event_ids),
                "episodic": assembled.memories_used,
            },
            injected_canon_ids=list(assembled.used_canon_ids),
            injected_world_fact_ids=list(assembled.used_world_fact_ids),
            search_query_sent=(
                search_query_used
                or build_search_query(pre_res.sanitized_input, cfg.pipeline.web_search, current_time.date())
                if search_status in ("ok", "researched", "empty", "timeout", "client_error", "unavailable")
                else ""
            ),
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
                user_input=strip_web_research_notes(pre_res.sanitized_input),
                final_output=final_body,
                skipped_low_info=skipped_low_info,
                skip_untrusted=route.intent == "meta_attack" or used_moderation_fallback,
                speaker_id=owner,
                speaker_name=group_context.speaker_name if group_context else "",
                current_time=current_time,
                speaker_policy=speaker_policy,
                is_group=is_group,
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
