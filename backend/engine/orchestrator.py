"""Top-level pure-engine TurnOrchestrator composing Layers 1 -> 2 -> 3 -> 4."""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime
from typing import Any

from backend.engine.layer1_perception.lane_router import LaneRouter
from backend.engine.layer1_perception.pre_gate import PreGate
from backend.engine.layer1_perception.time_delta import TimeDeltaHook
from backend.engine.layer2_context_rag.context_orchestrator import (
    ContextOrchestrator,
    strip_thought_tags,
)
from backend.engine.layer2_context_rag.episodic_retriever import HybridEpisodicRetriever
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.layer3_agent_loop.dialogue_runner import DialogueRunner
from backend.engine.layer4_post_gate.post_turn_analyzer import PostTurnAnalyzer
from backend.engine.layer4_post_gate.session_queue import PerSessionAsyncQueue
from backend.engine.layer4_post_gate.streaming_gate import StreamingBufferGate
from backend.engine.shared.errors import ContentModerationError, SessionConflictError
from backend.engine.shared.models import (
    CacheMetrics,
    CharacterCard,
    CharacterState,
    EpisodicMemory,
    LatencyMetrics,
    Lorebook,
    MemorySnippet,
    Milestone,
    PostGateMetrics,
    RagRetrievalMetrics,
    StreamEvent,
    StreamingGateMetrics,
    TurnTrace,
    UserProfileSlot,
    utc_now,
)
from backend.engine.shared.protocols import (
    AssetProviderProtocol,
    EmbeddingProviderProtocol,
    EpisodicRetrieverProtocol,
    LLMClientProtocol,
    MemoryStoreProtocol,
    SessionStoreProtocol,
)

_EXPR_PREFIX_RE = re.compile(r"^\[expr:([a-z_]+)\]\s*")


def _split_expr_and_body(line: str, default_expr: str = "neutral") -> tuple[str, str]:
    m = _EXPR_PREFIX_RE.match(line.strip())
    if m:
        return m.group(1), line.strip()[m.end() :]
    return default_expr, line.strip()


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
        async_queue: PerSessionAsyncQueue | None = None,
    ) -> None:
        self._assets = assets
        self._store = store
        self._llm = llm_client
        self._episodic = episodic_retriever
        self._mem = memory_store
        self._embed = embedding_provider
        self.async_queue = async_queue or PerSessionAsyncQueue()
        self._active_sessions: set[str] = set()

        cfg = assets.get_config()
        self._pre_gate = PreGate(cfg)
        self._time_delta = TimeDeltaHook(cfg.pipeline.temporal_hook)
        self._router = LaneRouter(cfg)
        self._lorebook = LorebookRetriever(cfg.pipeline.context_budget.lorebook)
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
        self._router.update_config(cfg)
        self._lorebook.update_config(cfg.pipeline.context_budget.lorebook)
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

    async def shutdown(self) -> None:
        timeout = (
            self._assets.get_config().pipeline.async_post_processing.graceful_shutdown_timeout_seconds
        )
        await self.async_queue.shutdown(timeout_seconds=timeout)

    async def run_turn_stream(
        self,
        *,
        session_id: str,
        user_input: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
        now: datetime | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if session_id in self._active_sessions:
            raise SessionConflictError(f"Session '{session_id}' already has an active turn.")
        self._active_sessions.add(session_id)
        try:
            async for evt in self._run_turn_inner(
                session_id=session_id,
                user_input=user_input,
                is_disconnected=is_disconnected,
                now=now,
            ):
                yield evt
        finally:
            self._active_sessions.discard(session_id)

    async def _run_turn_inner(
        self,
        *,
        session_id: str,
        user_input: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None,
        now: datetime | None,
    ) -> AsyncIterator[StreamEvent]:
        t_start = time.perf_counter()
        current_time = now or utc_now()
        cfg = self._assets.get_config()
        state = await self._store.get_state(session_id)
        card: CharacterCard = self._assets.get_character_card(state.character_id)
        lorebook = self._assets.get_lorebook(state.character_id)
        pre_turn_snapshot = state.model_dump(mode="json")

        # Layer 1: Pre-Gate, Time-Delta Hook, Lane Router
        t_l1 = time.perf_counter()
        pre_res = self._pre_gate.check(user_input)
        td_info, td_sync_patch = self._time_delta.evaluate(
            card=card, state=state, now=current_time
        )
        # Apply Time-Delta preview to working copy so prompt sees updated mood/scene immediately
        working_state = state.model_copy(deep=True)
        if "mood" in td_sync_patch:
            working_state.mood = td_sync_patch["mood"]
        if "scene" in td_sync_patch:
            working_state.scene = working_state.scene.model_validate(td_sync_patch["scene"])

        # Layer 1 optional ~15ms local vector pre-escalation (computed ONCE, reused in Layer 2!)
        query_vector: list[float] | None = None
        vec_candidates: list[tuple[EpisodicMemory, float]] | None = None
        top1_cosine: float | None = None
        if (
            self._mem is not None
            and self._embed is not None
            and cfg.pipeline.routing.local_embedding_escalation.enabled
            and not pre_res.deflect_in_character
        ):
            query_vector = await self._embed.embed_query(pre_res.sanitized_input)
            vec_candidates = await self._mem.search_episodic_vectors(
                card.id, session_id, query_vector, top_k=30
            )
            if vec_candidates:
                top1_cosine = vec_candidates[0][1]

        route = self._router.route(
            pre_gate=pre_res,
            time_delta=td_info,
            embedding_top1_cosine=top1_cosine,
        )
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
        history = await self._store.get_messages(
            session_id, from_turn=working_state.active_window_start_turn
        )
        lore_hits = (
            self._lorebook.retrieve(
                lorebook=lorebook, state=working_state, query=pre_res.sanitized_input
            )
            if route.need_lorebook
            else []
        )
        lore_titles = [e.title for e in lore_hits]
        profile_slots: list[UserProfileSlot] = []
        milestones: list[Milestone] = []
        if self._mem is not None:
            profile_slots = await self._mem.list_profile_slots(card.id, session_id)
            milestones = await self._mem.list_milestones(card.id, session_id)

        episodic_hits: list[MemorySnippet] = []
        rag_metrics = RagRetrievalMetrics(
            lorebook_hits=lore_titles,
            embedding_top1_cosine=round(top1_cosine or 0.0, 4),
        )
        if self._hybrid_rag is not None and route.need_episodic_rag:
            episodic_hits, rag_metrics = await self._hybrid_rag.retrieve_with_metrics(
                character_id=card.id,
                session_id=session_id,
                query=pre_res.sanitized_input,
                top_k=cfg.pipeline.context_budget.episodic_rag.top_k,
                lorebook_hits=lore_titles,
                precomputed_query_vector=query_vector,
                precomputed_vector_candidates=vec_candidates,
                now=current_time,
            )
        elif self._episodic is not None and route.need_episodic_rag:
            episodic_hits = await self._episodic.retrieve(
                character_id=card.id,
                session_id=session_id,
                query=pre_res.sanitized_input,
                top_k=cfg.pipeline.context_budget.episodic_rag.top_k,
            )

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
        assembled = self._context.assemble(
            card=card,
            state=working_state,
            history=history,
            user_input=pre_res.sanitized_input,
            time_delta=td_info,
            time_delta_text=td_text,
            execution_path=route.execution_path,
            lorebook_hits=lore_hits,
            episodic_hits=episodic_hits,
            deflect_in_character=pre_res.deflect_in_character,
            next_turn_anchor=active_anchor,
            profile_slots=profile_slots,
            milestones=milestones,
            now=current_time,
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
        while attempt <= max_retries:
            if attempt > 0:
                assembled = self._context.assemble(
                    card=card,
                    state=working_state,
                    history=history,
                    user_input=pre_res.sanitized_input,
                    time_delta=td_info,
                    time_delta_text=td_text,
                    execution_path=route.execution_path,
                    lorebook_hits=lore_hits,
                    episodic_hits=episodic_hits,
                    deflect_in_character=pre_res.deflect_in_character,
                    next_turn_anchor=active_anchor,
                    profile_slots=profile_slots,
                    milestones=milestones,
                    retry_feedback=retry_feedback,
                    now=current_time,
                )

            gate = StreamingBufferGate(
                config=cfg, card=card, execution_path=route.execution_path
            )
            emitted_any_token = False
            try:
                async for chunk in self._dialogue.stream_dialogue(
                    pipeline=cfg.pipeline, card=card, messages=assembled.messages
                ):
                    if is_disconnected is not None and await is_disconnected():
                        aborted = True
                        break
                    if chunk.usage is not None:
                        cache_metrics = chunk.usage
                    if not chunk.delta:
                        continue
                    now_ms = int((time.perf_counter() - t_l3) * 1000)
                    if raw_ttft_ms == 0:
                        raw_ttft_ms = now_ms
                    events = gate.feed(chunk.delta)
                    for ge in events:
                        if ge.event == "token":
                            if not emitted_any_token:
                                visible_ttft_ms = now_ms
                                emitted_any_token = True
                            yield StreamEvent(event="token", data=ge.data)
                        elif ge.event == "expression":
                            final_expr = str(ge.data.get("expression", "neutral"))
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
                                data={"attempt": attempt + 1, **ge.data},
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
                yield StreamEvent(event="token", data={"delta": final_body})
                break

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
                    retry_feedback = f"上一稿触发门禁规则（{res.violations[0]}），请保持角色纯口语重说。"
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
                yield StreamEvent(event="token", data={"delta": final_body})
                break

            for fe in finish_events:
                if fe.event == "token":
                    if not emitted_any_token:
                        visible_ttft_ms = int((time.perf_counter() - t_l3) * 1000)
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

        l3_l4_ms = int((time.perf_counter() - t_l3) * 1000)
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

        await self._store.append_turn_messages(
            session_id,
            turn_index=new_turn_index,
            user_content=pre_res.sanitized_input,
            assistant_content=assistant_stored,
            aborted=aborted,
        )
        await self._store.update_state_columns(session_id, sync_fields)

        total_ms = int((time.perf_counter() - t_start) * 1000)
        trace = TurnTrace(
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
                used_fallback=used_fallback,
                used_moderation_fallback=used_moderation_fallback,
            ),
            cache_metrics=cache_metrics,
            final_output=final_body,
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
        await self._store.save_trace(trace)

        # Enqueue serial per-session FIFO async post-processing (skip on aborted turns)
        if not aborted:
            skipped_low_info = (
                cfg.pipeline.async_post_processing.skip_low_info_turns
                and self._pre_gate.is_low_info_turn(pre_res.sanitized_input)
            )
            self._enqueue_post_turn(
                session_id=session_id,
                card=card,
                lorebook=lorebook,
                turn_index=new_turn_index,
                user_input=pre_res.sanitized_input,
                final_output=final_body,
                skipped_low_info=skipped_low_info,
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
        current_time: datetime,
    ) -> None:
        current_date = current_time.strftime("%Y-%m-%d")

        async def _job() -> None:
            cfg = self._assets.get_config()
            if not skipped_low_info and self._post_analyzer is not None:
                payload = await self._post_analyzer.analyze_and_apply(
                    session_id=session_id,
                    card=card,
                    lorebook=lorebook,
                    turn_index=turn_index,
                    user_input=user_input,
                    final_output=final_output,
                    now=current_time,
                )
            else:
                payload = {
                    "turn_index": turn_index,
                    "skipped_low_info": skipped_low_info,
                    "profile_updates": [],
                    "new_memories": [],
                    "deduped_memories": [],
                    "state_gate": None,
                    "ooc_review": {},
                }
            self.async_queue.publish_event(session_id, "async_post_done", payload)
            # Check Block Eviction (LLM call happens outside any DB lock!)
            cur_state = await self._store.get_state(session_id)
            cur_history = await self._store.get_messages(
                session_id, from_turn=cur_state.active_window_start_turn
            )
            if not self._context.should_trigger_block_eviction(cur_history):
                return
            evicted_msgs, evicted_end, new_start = self._context.select_eviction_batch(cur_history)
            if not evicted_msgs:
                return
            evicted_range = f"{evicted_msgs[0].turn_index}-{evicted_end}"
            prompt_msgs = self._context.build_eviction_prompt_messages(
                card=card,
                existing_summary=cur_state.rolling_summary,
                evicted_messages=evicted_msgs,
                evicted_range=evicted_range,
                current_date=current_date,
            )
            summary_text = await self._llm.complete_text(
                messages=prompt_msgs,
                model=cfg.pipeline.models.post_turn_analyzer,
                temperature=0.1,
                max_tokens=400,
                timeout_seconds=cfg.pipeline.llm_provider.request_timeout_seconds,
            )
            summary_clean = summary_text.strip()
            if not summary_clean:
                return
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

        self.async_queue.enqueue(session_id, _job)

    async def rollback_session(self, session_id: str, target_turn: int) -> CharacterState:
        """Roll back session messages/traces strictly after target_turn."""
        if target_turn < 0:
            target_turn = 0
        await self.async_queue.drain_session(session_id)
        restored: CharacterState | None = None
        if target_turn == 0:
            cur = await self._store.get_state(session_id)
            restored = self._assets.get_initial_state(cur.character_id, session_id)
        else:
            next_trace = await self._store.get_trace_by_turn(session_id, target_turn + 1)
            if next_trace and next_trace.state_snapshot:
                restored = CharacterState.model_validate(next_trace.state_snapshot)
                restored.turn_count = target_turn
        return await self._store.rollback_to_turn(
            session_id, target_turn, restored_state=restored
        )

    async def regenerate_last_turn(
        self,
        *,
        session_id: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        state = await self._store.get_state(session_id)
        if state.turn_count <= 0:
            return
        last_trace = await self._store.get_trace_by_turn(session_id, state.turn_count)
        if last_trace is None:
            return
        await self.rollback_session(session_id, state.turn_count - 1)
        async for evt in self.run_turn_stream(
            session_id=session_id,
            user_input=last_trace.user_input,
            is_disconnected=is_disconnected,
        ):
            yield evt
