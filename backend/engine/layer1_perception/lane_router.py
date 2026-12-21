"""Deterministic routing with a bounded gray-zone classifier."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    ExecutionPath,
    PreGateResult,
    RouterDecision,
    TimeDeltaInfo,
    TurnMessage,
)
from backend.engine.shared.protocols import LLMClientProtocol


class GrayDecision(BaseModel, extra="forbid", strict=True):
    execution_path: ExecutionPath
    intent: Literal["casual_chat", "memory_recall", "world_query", "emotional_event", "meta_attack"]
    user_emotion: Literal["neutral", "happy", "sad", "angry", "teasing", "anxious"]
    need_episodic_rag: bool
    need_lorebook: bool
    rag_query_rewrite: str = Field(max_length=256)


class LaneRouter:
    def __init__(self, config: RuntimeConfig) -> None:
        self._config = config
        self._recall_patterns: list[re.Pattern[str]] = []
        self._emotion_patterns: list[re.Pattern[str]] = []
        self._compile(config)

    def _compile(self, config: RuntimeConfig) -> None:
        self._config = config
        triggers = config.gates.fast_path_escalation_triggers
        self._recall_patterns = [re.compile(p) for p in triggers.memory_recall_patterns]
        self._emotion_patterns = [re.compile(p) for p in triggers.emotional_event_patterns]
        self._ambiguous = [re.compile(p) for p in triggers.ambiguous_reference_patterns]
        self._multi_hop = [re.compile(p) for p in triggers.multi_hop_patterns]

    def update_config(self, config: RuntimeConfig) -> None:
        self._compile(config)

    def route(
        self,
        *,
        pre_gate: PreGateResult,
        time_delta: TimeDeltaInfo,
        embedding_top1_cosine: float | None = None,
    ) -> RouterDecision:
        text = pre_gate.sanitized_input
        if pre_gate.deflect_in_character:
            return RouterDecision(
                execution_path="deep_inline",
                intent="meta_attack",
                escalated_by="pre_gate",
                need_episodic_rag=False,
                need_lorebook=False,
            )

        long_gap_seconds = self._config.pipeline.routing.long_gap_escalation_hours * 3600.0
        if time_delta.elapsed_seconds >= long_gap_seconds:
            return RouterDecision(
                execution_path="deep_inline",
                intent="long_gap_reunion",
                escalated_by="rule",
                need_episodic_rag=True,
                need_lorebook=True,
            )

        if any(p.search(text) for p in self._recall_patterns):
            return RouterDecision(
                execution_path="deep_inline",
                intent="memory_recall",
                escalated_by="rule",
                need_episodic_rag=True,
                need_lorebook=True,
            )

        if any(p.search(text) for p in self._emotion_patterns):
            return RouterDecision(
                execution_path="deep_inline",
                intent="emotional_event",
                escalated_by="rule",
                need_episodic_rag=False,
                need_lorebook=True,
            )

        # Layer 1 ~15ms local fastembed pre-escalation (reused directly in Layer 2)
        esc = self._config.pipeline.routing.local_embedding_escalation
        if (
            esc.enabled
            and embedding_top1_cosine is not None
            and embedding_top1_cosine >= esc.memory_top1_threshold
        ):
            return RouterDecision(
                execution_path="deep_inline",
                intent="memory_recall",
                escalated_by="local_embedding",
                need_episodic_rag=True,
                need_lorebook=True,
            )

        min_len = self._config.pipeline.routing.min_message_chars_for_deep_check
        if len(text) >= min_len:
            return RouterDecision(
                execution_path="deep_inline",
                intent="complex_message",
                escalated_by="rule",
                need_episodic_rag=True,
                need_lorebook=True,
            )

        return RouterDecision(
            execution_path="fast_path",
            intent="casual_chat",
            escalated_by="default",
            need_episodic_rag=False,
            need_lorebook=True,
        )

    async def refine(
        self, fallback: RouterDecision, *, text: str, history: list[TurnMessage],
        client: LLMClientProtocol, template: str,
    ) -> RouterDecision:
        pipeline = self._config.pipeline
        routing = pipeline.routing
        multi = fallback.escalated_by != "pre_gate" and any(p.search(text) for p in self._multi_hop)
        if not routing.router_llm_gray_zone_only or not (
            multi or fallback.intent == "complex_message"
            or (fallback.escalated_by == "default" and any(p.search(text) for p in self._ambiguous))
        ):
            return fallback

        loop = pipeline.agent_loop
        enabled = loop.deep_tool_enabled and loop.use_native_function_calling and bool(loop.allowed_tools)
        recent = [m for m in history if not m.aborted][-4:]
        data = {"recent_history": [{"role": m.role, "content": m.content} for m in recent],
                "user_input": text, "deflect_in_character": False}
        system = template.split("## 系统指令")[-1].replace("{{DEEP_TOOL_ENABLED}}", str(enabled).lower())
        if multi:
            system += "\n本轮需关联多条证据。改写先定位第一跳的实体，勿猜名字。"
            fallback.execution_path = "deep_inline"
            fallback.need_episodic_rag = True
        try:
            raw = await asyncio.wait_for(client.complete_json(
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
                model=pipeline.models.router, temperature=pipeline.sampling.json_slots.temperature,
                max_tokens=routing.router_max_tokens, timeout_seconds=routing.router_timeout_seconds,
            ), timeout=routing.router_timeout_seconds)
            result = GrayDecision.model_validate_json(raw)
        except asyncio.TimeoutError:
            fallback.fallback_reason = "router_timeout"
            return fallback
        except ValidationError:
            fallback.fallback_reason = "invalid_router_json"
            return fallback
        except Exception:
            fallback.fallback_reason = "router_unavailable"
            return fallback

        route = RouterDecision(**result.model_dump(), escalated_by="router_llm")
        if multi and route.intent == "memory_recall":
            route.execution_path = "deep_tool" if enabled else "deep_inline"
            route.need_episodic_rag = True
        if route.intent == "meta_attack":
            route.execution_path = "deep_inline"
            route.need_episodic_rag = route.need_lorebook = False
        if route.execution_path == "deep_tool" and (
            not enabled or route.intent not in ("memory_recall", "world_query")
        ):
            route.execution_path = "deep_inline"
            route.fallback_reason = "tools_not_allowed"
        route.rag_query_rewrite = route.rag_query_rewrite.strip() if (
            route.need_episodic_rag or route.need_lorebook
        ) else ""
        return route
