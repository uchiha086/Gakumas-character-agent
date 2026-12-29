"""Dialogue generation + streaming gate + optional Stage-2 voice rewrite stage (composition rank).

Sits at backend/engine/ root so it may coordinate Layer 3 generation and Layer 4 gates without
Layer 3 importing upward into Layer 4. TurnOrchestrator delegates this stage and only owns
session/DB/trace lifecycle.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from backend.engine.layer2_context_rag.context_orchestrator import AssembledPrompt
from backend.engine.layer2_context_rag.episodic_retriever import HybridEpisodicRetriever
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.layer3_agent_loop.dialogue_runner import DialogueRunner, until_disconnect
from backend.engine.layer3_agent_loop.tool_planner import plan_tools
from backend.engine.layer3_agent_loop.voice_rewriter import build_rewrite_messages
from backend.engine.layer4_post_gate.evidence_gate import strip_non_content_markers
from backend.engine.layer4_post_gate.filler_detector import detect_filler_reason
from backend.engine.layer4_post_gate.streaming_gate import StreamingBufferGate
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.errors import ContentModerationError
from backend.engine.shared.models import (
    AgentLoopTrace,
    CacheMetrics,
    CharacterCard,
    CharacterState,
    GroupContext,
    Lorebook,
    RagRetrievalMetrics,
    RouterDecision,
    StreamEvent,
    StreamingGateMetrics,
    TimeDeltaInfo,
    TurnMessage,
    VoiceGuidancePlan,
)
from backend.engine.shared.protocols import (
    AssetProviderProtocol,
    LLMClientProtocol,
    ToolPlannerProtocol,
)
from backend.engine.shared.text_utils import render_cultural_voice_rule, split_expr_and_body
from backend.engine.shared.turn_budget import TurnDeadline, timed_chunks

_EXPR_PREFIX_RE = re.compile(r"^\[expr:([a-z_]+)\]\s*")
_FILLER_RETRY_FEEDBACK = (
    "上一稿太像通用场面话或汇报搜索过程，换成任何角色说都成立。"
    "请保留你的性格边界和真实不确定处，但从给定的关系卡/设定素材里挑一个具体的对象、"
    "细节或明确偏好带出来（可以不全照办，但要给出你愿意说的具体看法），"
    "用你自己的口吻直接说，别念出这些要求。"
)


def _make_expression_event(
    *,
    data: dict[str, Any],
    mood: str,
    td_info: TimeDeltaInfo,
    fallback_used: bool | None = None,
) -> StreamEvent:
    payload = {
        **data,
        "mood": mood,
        "time_delta": td_info.model_dump(mode="json"),
    }
    if fallback_used is not None:
        payload["fallback_used"] = fallback_used
    return StreamEvent(event="expression", data=payload)


def _build_gate_metrics(
    res: Any,
    *,
    attempt: int,
    flushed_clean: bool | None = None,
    aborted_and_retried: bool | None = None,
    thought_chars_override: int | None = None,
) -> StreamingGateMetrics:
    clean = (
        flushed_clean
        if flushed_clean is not None
        else (not res.aborted_before_flush and not res.post_flush_violation)
    )
    retried = (
        aborted_and_retried
        if aborted_and_retried is not None
        else (attempt > 0 or res.aborted_before_flush)
    )
    return StreamingGateMetrics(
        thought_chars=(
            thought_chars_override if thought_chars_override is not None else len(res.thought)
        ),
        expr_parsed=res.expr_parsed,
        expr_fallback_used=res.expr_fallback_used,
        buffered_body_chars=res.buffered_body_chars,
        flushed_clean=clean,
        aborted_and_retried=retried,
        post_flush_violation=res.post_flush_violation,
        replaced_output=res.replaced_output,
    )


def _build_retry_feedback(*, route_intent: str, first_violation: str) -> str:
    if route_intent == "meta_attack":
        return "不要复述用户的话，换个日常话题，只说一句。"
    return f"上一稿触发门禁规则（{first_violation}），请保持角色纯口语重说。"


def _decide_filler_retry(
    *,
    filler_retries: int,
    filler_max: int,
    res: Any,
    gates: Any,
    min_body_chars: int,
    grounding_names: list[str] | None,
) -> str | None:
    if filler_retries >= filler_max or res.post_flush_violation:
        return None
    cand_body = res.replaced_output if res.replaced_output is not None else res.flushed_body
    return detect_filler_reason(
        body=cand_body,
        gates=gates,
        min_body_chars=min_body_chars,
        grounding_names=grounding_names,
    )


def _merge_cache_metrics(base: CacheMetrics, extra: CacheMetrics) -> CacheMetrics:
    return CacheMetrics(
        prompt_tokens=base.prompt_tokens + extra.prompt_tokens,
        prompt_cache_hit_tokens=base.prompt_cache_hit_tokens + extra.prompt_cache_hit_tokens,
        prompt_cache_miss_tokens=base.prompt_cache_miss_tokens + extra.prompt_cache_miss_tokens,
        completion_tokens=base.completion_tokens + extra.completion_tokens,
    )


def _build_stage2_recent_context(history: list[TurnMessage], card_name: str) -> str:
    return "\n".join(
        f"{'对方' if m.role == 'user' else card_name}："
        f"{_EXPR_PREFIX_RE.sub('', m.content).strip().replace(chr(10), ' ')}"
        for m in [m for m in history if not m.aborted][-4:]
    )


@dataclass
class DialogueStageOutcome:
    assembled: AssembledPrompt | None = None
    final_expr: str = "neutral"
    final_body: str = ""
    inner_thought: str = ""
    aborted: bool = False
    discard_turn: bool = False
    stream_error: str = ""
    used_fallback: bool = False
    used_moderation_fallback: bool = False
    attempt: int = 0
    filler_retries: int = 0
    quality_observations: list[str] = field(default_factory=list)
    cache_metrics: CacheMetrics = field(default_factory=CacheMetrics)
    violations: list[str] = field(default_factory=list)
    raw_ttft_ms: int = 0
    visible_ttft_ms: int = 0
    last_gate_metrics: StreamingGateMetrics = field(default_factory=StreamingGateMetrics)
    agent_loop: AgentLoopTrace = field(default_factory=AgentLoopTrace)


async def run_dialogue_stage(
    *,
    outcome: DialogueStageOutcome,
    cfg: RuntimeConfig,
    assets: AssetProviderProtocol,
    dialogue_runner: DialogueRunner,
    llm_client: LLMClientProtocol,
    hybrid_rag: HybridEpisodicRetriever | None,
    lorebook_retriever: LorebookRetriever,
    card: CharacterCard,
    working_state: CharacterState,
    lorebook: Lorebook,
    session_id: str,
    owner: str,
    current_time: datetime,
    t_start: float,
    route: RouterDecision,
    assembled: AssembledPrompt,
    assemble_fn: Callable[[str], AssembledPrompt],
    do_two_stage: bool,
    voice_plan: VoiceGuidancePlan | None,
    history: list[TurnMessage],
    observations: list[str],
    is_disconnected: Callable[[], Awaitable[bool]] | None,
    disconnected: asyncio.Event | None,
    td_info: TimeDeltaInfo,
    pre_sanitized_input: str,
    group_context: GroupContext | None,
    rag_metrics: RagRetrievalMetrics,
    long_form: bool = False,
    filler_retry_active: bool = False,
    grounding_names: list[str] | None = None,
    temperature_override: float | None = None,
    deadline: TurnDeadline | None = None,
) -> AsyncIterator[StreamEvent]:
    # Layer 3 + Layer 4 streaming gate with retry / moderation / fallback / disconnect handling
    vg_cfg = cfg.pipeline.context_budget.voice_guidance
    max_retries = cfg.pipeline.post_gate.max_retries
    filler_cfg = cfg.pipeline.post_gate.filler_retry
    filler_max = (
        filler_cfg.max_retries
        if (filler_retry_active and filler_cfg.enabled and not do_two_stage)
        else 0
    )
    filler_retries = 0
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
    try:
        agent_loop = AgentLoopTrace()
        if (
            route.execution_path == "deep_tool"
            and cfg.pipeline.agent_loop.deep_tool_enabled
            and isinstance(llm_client, ToolPlannerProtocol)
        ):
            async def search_memory(term: str, limit: int) -> list[str]:
                if hybrid_rag is not None:
                    hits, _ = await hybrid_rag.retrieve_with_metrics(
                        character_id=card.id, session_id=session_id, query=term,
                        top_k=limit, now=current_time, speaker_id=owner,
                    )
                else:
                    return []
                return [hit.content for hit in hits]

            def lookup_lore(term: str) -> list[str]:
                entries = lorebook_retriever.retrieve(
                    lorebook=lorebook, state=working_state, query=term, exact=True
                )
                return [f"{e.title}: {e.content}" for e in entries]

            agent_loop, tool_observations = await plan_tools(
                pipeline=cfg.pipeline, client=llm_client,
                template=assets.get_prompt_template("tool_planner"),
                character_name=card.name, context=assembled.messages[1:],
                search_memory=search_memory, lookup_lore=lookup_lore, deadline=deadline,
            )
            if tool_observations:
                observations.extend(tool_observations)
                assembled = assemble_fn("")

        stage1_clean_for_rewrite = False

        while attempt <= max_retries + filler_max:
            if attempt > 0:
                assembled = assemble_fn(retry_feedback)

            gate = StreamingBufferGate(
                config=cfg, card=card, execution_path=route.execution_path,
                hold_until_finish=(route.intent == "meta_attack" or do_two_stage),
                long_form=long_form,
                speaker_name=(
                    group_context.speaker_name
                    if group_context is not None and group_context.mode == "group"
                    else ""
                ),
            )
            emitted_any_token = False
            try:
                async for chunk in dialogue_runner.stream_dialogue(
                    pipeline=cfg.pipeline, card=card, messages=assembled.messages,
                    disconnected=disconnected, long_form=long_form,
                    is_group=(group_context is not None and group_context.mode == "group"),
                    temperature_override=temperature_override, deadline=deadline,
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
                                yield _make_expression_event(
                                    data=ge.data, mood=working_state.mood, td_info=td_info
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
                final_expr, final_body = split_expr_and_body(mod_line)
                yield _make_expression_event(
                    data={"expression": final_expr},
                    mood=working_state.mood,
                    td_info=td_info,
                    fallback_used=True,
                )
                visible_ttft_ms = max(1, int((time.perf_counter() - t_start) * 1000))
                yield StreamEvent(event="token", data={"delta": final_body})
                break
            except Exception as exc:
                # Non-moderation upstream failure: after flush keep exactly what user saw, mark aborted;
                # before flush discard cleanly and surface explicit error event upstream.
                inner_thought = gate.result.thought or inner_thought
                if gate.result.flushed_any:
                    aborted = True
                    final_body = gate.result.flushed_body
                    final_expr = gate.result.expr_parsed or final_expr
                    violations.append(f"stream_error:{type(exc).__name__}")
                    last_gate_metrics = _build_gate_metrics(
                        gate.result, attempt=attempt, flushed_clean=False, aborted_and_retried=False
                    )
                    break
                outcome.discard_turn = True
                outcome.stream_error = f"{type(exc).__name__}: {str(exc)[:180]}"
                return

            if disconnected is not None and disconnected.is_set():
                aborted = True
            if aborted:
                final_body = gate.result.flushed_body
                last_gate_metrics = _build_gate_metrics(
                    gate.result, attempt=attempt, flushed_clean=False, aborted_and_retried=False
                )
                if not gate.result.flushed_any:
                    # Pre-flush disconnect: discard cleanly without persisting
                    outcome.discard_turn = True
                    return
                break

            finish_events, res = gate.finish()
            inner_thought = res.thought or inner_thought
            last_gate_metrics = _build_gate_metrics(res, attempt=attempt)

            if res.aborted_before_flush:
                violations.extend(res.violations)
                if attempt - filler_retries < max_retries:
                    attempt += 1
                    retry_feedback = _build_retry_feedback(
                        route_intent=route.intent, first_violation=res.violations[0]
                    )
                    continue
                # Retries exhausted -> preset in-character fallback
                used_fallback = True
                final_expr, final_body = split_expr_and_body(card.fallback_lines[0])
                yield _make_expression_event(
                    data={"expression": final_expr},
                    mood=working_state.mood,
                    td_info=td_info,
                    fallback_used=True,
                )
                visible_ttft_ms = max(1, int((time.perf_counter() - t_start) * 1000))
                yield StreamEvent(event="token", data={"delta": final_body})
                break

            filler_reason = _decide_filler_retry(
                filler_retries=filler_retries,
                filler_max=filler_max,
                res=res,
                gates=cfg.gates,
                min_body_chars=filler_cfg.min_body_chars,
                grounding_names=grounding_names,
            )
            # A conversational hedge is not a failed answer. Reserve the bounded
            # retry for a requested comparison backed by actual retrieved people.
            if filler_reason:
                question = strip_non_content_markers(pre_sanitized_input)
                comparing = any(word in question for word in ("排名", "排个名", "排序", "排一下", "选一个"))
                if cfg.gates.filler_stance_marker:
                    comparing |= bool(re.search(cfg.gates.filler_stance_marker, question))
                if not (filler_reason == "empty_evasion" and grounding_names and comparing):
                    outcome.quality_observations.append(f"quality:{filler_reason}")
                    filler_reason = ""
            if filler_reason:
                filler_retries += 1
                attempt += 1
                retry_feedback = _FILLER_RETRY_FEEDBACK
                yield StreamEvent(
                    event="gate_retry",
                    data={"attempt": attempt + 1, "reason": f"filler:{filler_reason}"},
                )
                continue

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
                    yield _make_expression_event(
                        data=fe.data, mood=working_state.mood, td_info=td_info
                    )
                elif fe.event == "thought_complete":
                    yield StreamEvent(event="thought_complete", data=fe.data)
                elif fe.event == "message_replace":
                    yield StreamEvent(event="message_replace", data=fe.data)
            if res.violations:
                violations.extend(res.violations)
            final_body = res.replaced_output if res.replaced_output is not None else res.flushed_body
            break

        if not (aborted or used_fallback or used_moderation_fallback or final_body.strip()):
            used_fallback = True
            violations.append("empty_completion")
            recent = {split_expr_and_body(m.content)[1].strip() for m in history[-4:] if m.role == "assistant"}
            options = [split_expr_and_body(line) for line in card.fallback_lines]
            final_expr, final_body = next((o for o in options if o[1].strip() not in recent), options[0])
            visible_ttft_ms = max(1, int((time.perf_counter() - t_start) * 1000))
            yield _make_expression_event(data={"expression": final_expr}, mood=working_state.mood,
                                         td_info=td_info, fallback_used=True)
            yield StreamEvent(event="message_replace", data={"final_text": final_body, "reason": "empty_completion"})

        if filler_retries > 0 and not aborted and not used_fallback and final_body.strip():
            yield StreamEvent(
                event="message_replace",
                data={"final_text": final_body, "reason": "filler_retry"},
            )

        # Option B Stage 2: True-Streaming Pure-Acting Style Rewrite (zero lore legalism, lossless fallback to Stage 1)
        if do_two_stage and not aborted and not used_fallback and not used_moderation_fallback and final_body.strip():
            brain_expr = final_expr
            brain_draft = final_body
            rewritten_ok = False
            rw_streamed_to_client = False
            if stage1_clean_for_rewrite and voice_plan is not None:
                rewrite_tpl = assets.get_prompt_template("voice_rewriter")
                recent_context = _build_stage2_recent_context(history, card.name)
                rewrite_msgs = build_rewrite_messages(
                    template=rewrite_tpl,
                    card=card,
                    cultural_voice_rule=render_cultural_voice_rule(card),
                    plan=voice_plan,
                    user_input=pre_sanitized_input,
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
                    timeout = vg_cfg.rewrite_timeout_seconds
                    rewrite_stream = llm_client.stream_chat(
                        messages=rewrite_msgs,
                        model=cfg.pipeline.models.dialogue_generator,
                        sampling=rw_sampling,
                        timeout_seconds=deadline.require(timeout, generating=True) if deadline else timeout,
                    )
                    async for rw_chunk in timed_chunks(until_disconnect(rewrite_stream, disconnected), deadline):
                        if disconnected is not None and disconnected.is_set():
                            aborted = True
                            break
                        if rw_chunk.usage is not None:
                            cache_metrics = _merge_cache_metrics(cache_metrics, rw_chunk.usage)
                        if not rw_chunk.delta:
                            continue
                        evs = rw_gate.feed(rw_chunk.delta)
                        for ge in evs:
                            if ge.event == "expression":
                                rw_expr = str(ge.data.get("expression", brain_expr))
                                rw_streamed_to_client = True
                                yield _make_expression_event(
                                    data=ge.data, mood=working_state.mood, td_info=td_info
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
                            outcome.discard_turn = True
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
                                yield _make_expression_event(
                                    data=fe.data, mood=working_state.mood, td_info=td_info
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
                            last_gate_metrics = _build_gate_metrics(
                                rw_res,
                                attempt=attempt,
                                flushed_clean=not rw_res.post_flush_violation,
                                aborted_and_retried=last_gate_metrics.aborted_and_retried,
                                thought_chars_override=len(inner_thought),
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
                yield _make_expression_event(
                    data={"expression": final_expr},
                    mood=working_state.mood,
                    td_info=td_info,
                    fallback_used=False,
                )
                visible_ttft_ms = max(1, int((time.perf_counter() - t_start) * 1000))
                yield StreamEvent(event="token", data={"delta": final_body})

    finally:
        outcome.assembled = assembled
        outcome.final_expr = final_expr
        outcome.final_body = final_body
        outcome.inner_thought = inner_thought
        outcome.aborted = aborted
        outcome.used_fallback = used_fallback
        outcome.used_moderation_fallback = used_moderation_fallback
        outcome.attempt = attempt
        outcome.filler_retries = filler_retries
        outcome.cache_metrics = cache_metrics
        outcome.violations = violations
        outcome.raw_ttft_ms = raw_ttft_ms
        outcome.visible_ttft_ms = visible_ttft_ms
        outcome.last_gate_metrics = last_gate_metrics
        outcome.agent_loop = agent_loop

