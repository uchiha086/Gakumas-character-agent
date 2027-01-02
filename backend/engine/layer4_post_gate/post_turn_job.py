"""Layer 4 per-turn async post-processing job: PostTurnAnalyzer + Block Eviction summary.

Runs strictly on the per-session FIFO queue. LLM calls and embeddings happen outside any DB lock;
only final column updates and memory batches acquire the store's short write lock.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from datetime import datetime
from typing import Any

from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer4_post_gate.group_memory_extractor import GroupMemoryExtractor
from backend.engine.layer4_post_gate.post_turn_analyzer import PostTurnAnalyzer
from backend.engine.layer4_post_gate.session_queue import PerSessionAsyncQueue
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.dates import resolved_dates
from backend.engine.shared.delivery import StaleDelivery, check_authorization, write_authorized
from backend.engine.shared.models import CharacterCard, GroupContext, Lorebook, SpeakerPolicy
from backend.engine.shared.protocols import (
    LLMClientProtocol,
    MemoryStoreProtocol,
    SessionStoreProtocol,
)

logger = logging.getLogger(__name__)


class PostTurnJobRunner:
    def __init__(
        self,
        *,
        session_store: SessionStoreProtocol,
        memory_store: MemoryStoreProtocol | None,
        llm_client: LLMClientProtocol,
        context: ContextOrchestrator,
        post_analyzer: PostTurnAnalyzer | None,
        queue: PerSessionAsyncQueue,
        get_config: Callable[[], RuntimeConfig],
        should_omit_user_text: Callable[[str], bool],
        local_time_fn: Callable[[datetime], datetime],
        group_memory_extractor: GroupMemoryExtractor | None = None,
    ) -> None:
        self._store = session_store
        self._mem = memory_store
        self._llm = llm_client
        self._context = context
        self._post_analyzer = post_analyzer
        self._queue = queue
        self._get_config = get_config
        self._should_omit_user_text = should_omit_user_text
        self._local_time_fn = local_time_fn
        self._group_memory_extractor = group_memory_extractor

    def enqueue(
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
        is_group: bool = False,
        speaker_policy: SpeakerPolicy | None = None,
        group_context: GroupContext | None = None,
        delivery_key: str = "",
        current: Callable[[], bool] = lambda: True,
        done: Callable[[], None] | None = None,
        interrupted: Callable[[], None] | None = None,
    ) -> None:
        current_date = current_time.strftime("%Y-%m-%d")

        async def _analyze() -> dict[str, Any]:
            if (
                not skipped_low_info
                and not skip_untrusted
                and self._post_analyzer is not None
                and speaker_id != "anonymous:"
            ):
                for _attempt in range(2):
                    try:
                        payload = await self._post_analyzer.analyze_and_apply(
                            session_id=session_id,
                            card=card,
                            lorebook=lorebook,
                            turn_index=turn_index,
                            user_input=user_input,
                            final_output=final_output,
                            speaker_id=speaker_id,
                            speaker_name=speaker_name,
                            now=current_time,
                            speaker_policy=speaker_policy,
                        )
                        break
                    except Exception as exc:
                        if _attempt == 0 and type(exc).__name__ in {"APIConnectionError", "APITimeoutError", "TimeoutError"}:
                            await asyncio.sleep(1.0)
                            continue
                        raise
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
                await self._store.record_gate(session_id, turn_index, {
                    "status": "skipped", "applied_affection_delta": 0,
                    "clamped_reason": "low_info" if skipped_low_info else "analysis_unavailable",
                })
            await self._store.save_state_checkpoint(session_id, turn_index)
            self._queue.publish_event(session_id, "async_post_done", payload)
            return payload

        async def _process(already_analyzed: bool, public_done: bool = False) -> None:
            # apply_analysis manages its own tight memory_turn batch; skipped paths still
            # run TTL maintenance writes and need journal tags for undo/rollback.
            skips_llm = (
                skipped_low_info
                or skip_untrusted
                or self._post_analyzer is None
                or speaker_id == "anonymous:"
            )
            if already_analyzed:
                pass
            elif skips_llm and self._mem is not None:
                async with self._mem.memory_turn(session_id, turn_index):
                    await _analyze()
            else:
                await _analyze()
            if is_group:
                if (
                    not public_done and self._group_memory_extractor is not None
                    and group_context is not None
                    and not skipped_low_info
                    and not skip_untrusted
                    and speaker_id != "anonymous:"
                ):
                    try:
                        await self._group_memory_extractor.extract_and_store(
                            card=card,
                            group_context=group_context,
                            user_input=user_input,
                            now=current_time,
                            delivery=(session_id, turn_index, delivery_key) if delivery_key else None,
                        )
                    except Exception:
                        if delivery_key:
                            raise
                        # Group memory is best-effort; a failure must never fail the post-turn job.
                        logger.warning(
                            "group public memory post-turn failed session=%s turn=%s",
                            session_id,
                            turn_index,
                            exc_info=True,
                        )
                # Group rooms keep rolling summary/window untouched; tail uses DB recent public messages.
                await self._store.save_state_checkpoint(session_id, turn_index)
                return
            cfg = self._get_config()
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
                m.turn_index for m in evicted_msgs
                if m.role == "user" and self._should_omit_user_text(m.content)
            }
            # Group sessions summarize public group messages from every speaker (private memory
            # never enters summary); non-group sessions only summarize the session owner's turns.
            evicted_msgs = [
                m for m in evicted_msgs
                if m.turn_index not in omit_turns and (is_group or m.speaker_id == "default")
            ]
            for msg in evicted_msgs:
                if msg.role != "user" or not resolved_dates(msg.content, current_time.date()):
                    continue
                original = await self._store.get_trace_by_turn(session_id, msg.turn_index)
                when = original.timestamp if original else msg.created_at
                dates = resolved_dates(msg.content, self._local_time_fn(when).date())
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
                    temperature=cfg.pipeline.sampling.json_slots.temperature,
                    max_tokens=400,
                    timeout_seconds=cfg.pipeline.llm_provider.request_timeout_seconds,
                )
                summary_clean = summary_text.strip()
                if not summary_clean or re.search(cfg.gates.memory_unsafe, summary_clean):
                    raise ValueError("Invalid eviction summary")
            # Single-writer update for Block Eviction columns only
            fields = {"rolling_summary": summary_clean, "active_window_start_turn": new_start}
            batch = getattr(self._store, "batch_write", None)
            finish = getattr(self._store, "finish_delivery", None)
            if delivery_key and batch and finish:
                async with batch(session_id):
                    await self._store.update_state_columns(session_id, fields)
                    await self._store.save_state_checkpoint(session_id, turn_index)
                    await finish(session_id, turn_index, delivery_key)
            else:
                await self._store.update_state_columns(session_id, fields)
                await self._store.save_state_checkpoint(session_id, turn_index)
            self._queue.publish_event(
                session_id,
                "eviction_done",
                {
                    "evicted_turn_range": evicted_range,
                    "new_summary_preview": summary_clean[:120],
                    "active_window_start_turn": new_start,
                },
            )

        async def _job() -> None:
            if not delivery_key:
                await _process(False)
                return
            token = write_authorized.set(current)
            try:
                check_authorization()
                trace = await self._store.get_trace_by_turn(session_id, turn_index)
                if not trace or trace.delivery_key != delivery_key:
                    raise StaleDelivery
                if "finished" not in trace.delivery_phases:
                    await _process(trace.state_gate is not None, "public" in trace.delivery_phases)
                    check_authorization()
                    finish = getattr(self._store, "finish_delivery", None)
                    if finish:
                        await finish(session_id, turn_index, delivery_key)
            except StaleDelivery:
                pass
            except BaseException:
                if interrupted:
                    interrupted()
                raise
            finally:
                write_authorized.reset(token)
            if done:
                done()

        self._queue.enqueue(session_id, _job, turn_index=turn_index)


__all__ = ["PostTurnJobRunner"]
