"""Rebuild the final generation request without entering the live turn pipeline."""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from backend.engine.layer2_context_rag.context_orchestrator import (
    ContextOrchestrator,
    wrap_rolling_summary,
)
from backend.engine.layer3_agent_loop.dialogue_runner import DialogueRunner
from backend.engine.layer3_agent_loop.voice_rewriter import build_rewrite_messages
from backend.engine.layer4_post_gate.streaming_gate import StreamingBufferGate
from backend.engine.shared.errors import ContentModerationError
from backend.engine.shared.models import CharacterState, LlmChunk, VoiceGuidancePlan
from backend.engine.shared.protocols import (
    AssetProviderProtocol,
    LLMClientProtocol,
    SessionStoreProtocol,
    VoiceModelStoreProtocol,
)
from backend.engine.shared.text_utils import render_cultural_voice_rule, strip_thought_tags


class ReplayVariant(BaseModel, extra="forbid"):
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    system_append: str = Field(default="", max_length=2000)


class ReplayRequest(BaseModel, extra="forbid"):
    session_id: str
    turn_index: int = Field(ge=1)
    trace_id: str | None = None
    variant: ReplayVariant | None = None


class ReplayMismatch(Exception):
    pass


class ReplayUnavailable(Exception):
    pass


def request_hash(messages: list[dict[str, str]], model: str, sampling: dict[str, Any]) -> str:
    payload = json.dumps([messages, model, sampling], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


async def replay_turn(
    request: ReplayRequest, *, store: SessionStoreProtocol, assets: AssetProviderProtocol,
    context: ContextOrchestrator, client: LLMClientProtocol,
    voice_store: VoiceModelStoreProtocol | None = None,
) -> dict[str, Any]:
    trace = await store.get_trace_by_turn(request.session_id, request.turn_index)
    if trace is None:
        raise LookupError("找不到该轮 Trace")
    if request.trace_id is not None and trace.trace_id != request.trace_id:
        raise ReplayMismatch("该轮已被替换，请刷新 Trace")
    if not trace.state_snapshot or not trace.ephemeral_tail or trace.aborted:
        raise ReplayMismatch("该轮已中断或缺少完整快照")
    try:
        state = CharacterState.model_validate(trace.state_snapshot)
    except ValidationError as exc:
        raise ReplayMismatch("状态快照格式不完整") from exc
    if (state.session_id != request.session_id or state.character_id != trace.character_id
            or state.turn_count + 1 != trace.turn_index):
        raise ReplayMismatch("会话状态与轮次不匹配")
    cfg = assets.get_config()
    card = assets.get_character_card(trace.character_id)
    system, digest = context.build_static_system_prompt(card)
    if digest != trace.system_prompt_hash:
        raise ReplayMismatch("角色或系统提示词已变更，无法忠实重建")
    messages = [{"role": "system", "content": system}]
    if state.rolling_summary.strip() and not (trace.group_context and trace.group_context.mode == "group"):
        messages.append({"role": "system", "content": wrap_rolling_summary(state.rolling_summary)})
    ids = trace.history_turn_ids
    if ids:
        history = await store.get_messages(request.session_id, from_turn=ids[0])
        selected = [m for m in history if m.turn_index in ids and not m.aborted]
        expected = [(i, role) for i in ids for role in ("user", "assistant")]
        if (ids != sorted(set(ids)) or ids[-1] >= trace.turn_index
                or [(m.turn_index, m.role) for m in selected] != expected):
            raise ReplayMismatch("快照引用的历史轮次不完整")
        for m in selected:
            text = m.content if m.role == "user" else strip_thought_tags(m.content)
            messages.append({"role": m.role, "content": text})
    messages.append({"role": "user", "content": trace.ephemeral_tail})
    model = trace.dialogue_model or cfg.pipeline.models.dialogue_generator
    sampling = trace.sampling or DialogueRunner(client).build_sampling_params(
        pipeline=cfg.pipeline, card=card
    )
    if trace.request_hash and request_hash(messages, model, sampling) != trace.request_hash:
        raise ReplayMismatch("请求校验失败，历史或生成参数已变化")

    async def generate(variant: ReplayVariant) -> dict[str, Any]:
        params = {**sampling, **variant.model_dump(exclude_none=True, exclude={"system_append"})}
        prompt = [dict(m) for m in messages]
        if variant.system_append.strip():
            prompt[0]["content"] += "\n" + variant.system_append.strip()
        gate = StreamingBufferGate(config=cfg, card=card, execution_path=trace.execution_path,
                                   hold_until_finish=trace.router_decision.get("intent") == "meta_attack")
        start = time.perf_counter()
        try:
            async for raw in client.stream_chat(
                messages=prompt, model=model, sampling=params,
                timeout_seconds=cfg.pipeline.llm_provider.request_timeout_seconds,
            ):
                chunk = raw if isinstance(raw, LlmChunk) else LlmChunk.model_validate(raw)
                if chunk.delta:
                    gate.feed(chunk.delta)
                    if gate.result.aborted_before_flush:
                        break
            _, result = gate.finish()
            if result.aborted_before_flush or (result.post_flush_violation and result.replaced_output is None):
                output = card.fallback_lines[0]
                status = "blocked"
            elif result.replaced_output is not None:
                output = result.replaced_output
                status = "replaced"
            else:
                output = result.flushed_body
                status = "passed"
        except ContentModerationError:
            output = (card.moderation_fallback_lines or card.fallback_lines)[0]
            status = "moderated"
        except Exception as exc:
            raise ReplayUnavailable("模型重放请求失败，请检查模型配置与连接") from exc
        if status in ("blocked", "moderated"):
            output = re.sub(r"^\[expr:[a-z_]+\]\s*", "", output)
        rewritten = False
        if (
            status == "passed"
            and trace.rag_retrieval.style_rewritten
            and voice_store is not None
            and output.strip()
        ):
            try:
                await voice_store.ensure_indexed(trace.character_id)
                pack = voice_store.get_pack(trace.character_id)
                active_pols = [p for p in pack.policies if p.enabled]
                if active_pols:
                    target_pol = next(
                        (p for p in active_pols if p.id == trace.rag_retrieval.voice_policy_id),
                        next((p for p in active_pols if p.is_fallback), active_pols[0]),
                    )
                    vg_cfg = cfg.pipeline.context_budget.voice_guidance
                    aud_key = trace.audience_key or next(iter(pack.audience_registers.keys()), "")
                    aud_reg = pack.audience_registers.get(aud_key)
                    plan = VoiceGuidancePlan(
                        policy=target_pol,
                        audience_key=aud_key,
                        audience_cue=trace.audience_cue or (aud_reg.style_cue if aud_reg is not None else ""),
                        director_cue=trace.director_cue or (
                            f"情境：{target_pol.label}\n"
                            f"节奏目标：{target_pol.target_sentences}\n"
                            f"演技拍子：{' → '.join(target_pol.acting_beats)}"
                        ),
                        demo_pairs=target_pol.dialogue_pairs[: vg_cfg.max_demo_pairs],
                        contrastive_examples=target_pol.contrastive_examples[:2],
                        voice_fingerprint=pack.voice_fingerprint,
                    )
                    rw_msgs = build_rewrite_messages(
                        template=assets.get_prompt_template("voice_rewriter"),
                        card=card,
                        cultural_voice_rule=render_cultural_voice_rule(card),
                        plan=plan,
                        user_input=trace.user_input,
                        brain_draft=output,
                        brain_expr=result.expr_parsed or "neutral",
                        group_context=trace.group_context,
                    )
                    rw_params = {
                        **params,
                        "temperature": vg_cfg.rewrite_temperature,
                        "max_tokens": vg_cfg.rewrite_max_tokens,
                    }
                    rw_gate = StreamingBufferGate(config=cfg, card=card, execution_path="fast_path")
                    async for rw_raw in client.stream_chat(
                        messages=rw_msgs,
                        model=model,
                        sampling=rw_params,
                        timeout_seconds=vg_cfg.rewrite_timeout_seconds,
                    ):
                        rw_chunk = rw_raw if isinstance(rw_raw, LlmChunk) else LlmChunk.model_validate(rw_raw)
                        if rw_chunk.delta:
                            rw_gate.feed(rw_chunk.delta)
                            if rw_gate.result.aborted_before_flush:
                                break
                    if not rw_gate.result.aborted_before_flush:
                        _, rw_res = rw_gate.finish()
                        rw_body = (
                            rw_res.replaced_output
                            if rw_res.replaced_output is not None
                            else rw_res.flushed_body
                        ).strip()
                        if rw_body and not rw_res.post_flush_violation:
                            output = rw_body
                            rewritten = True
            except Exception:
                # Lossless fallback to Stage-1 replay draft
                rewritten = False
        return {"output": output, "gate": status, "sampling": params,
                "style_rewritten": rewritten,
                "elapsed_ms": round((time.perf_counter() - start) * 1000)}

    return {
        "trace_id": trace.trace_id, "original": trace.final_output, "model": model,
        "warning": "" if trace.request_hash else "旧 Trace 缺少校验值，按当前可用参数近似重放。",
        "a": await generate(ReplayVariant()),
        "b": await generate(request.variant) if request.variant is not None else None,
    }
