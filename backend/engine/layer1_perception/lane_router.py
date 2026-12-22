"""Pure local retrieval-profile router (R1: zero foreground LLM calls, single generation lane)."""

from __future__ import annotations

import re
from typing import Literal

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    ExecutionPath,
    PreGateResult,
    RouterDecision,
    TimeDeltaInfo,
)


class LaneRouter:
    """Local lexical/rule router: decides retrieval_profile lite/full and retrieval flags.

    Generation format is unified across lanes (single `[expr:...]` + text, no `<thought>`),
    so `execution_path` stays `fast_path` unless frozen experimental `deep_tool` is explicitly
    enabled and a local memory/multi-hop retrieval rule matches.
    """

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
        # embedding_top1_cosine kept only for signature back-compat; never escalates format in R1.
        _ = embedding_top1_cosine
        text = pre_gate.sanitized_input
        loop = self._config.pipeline.agent_loop
        tools_enabled = (
            loop.deep_tool_enabled
            and loop.use_native_function_calling
            and bool(loop.allowed_tools)
        )
        multi_hop = any(p.search(text) for p in self._multi_hop)

        if pre_gate.deflect_in_character:
            return RouterDecision(
                execution_path="fast_path",
                intent="meta_attack",
                escalated_by="pre_gate",
                need_episodic_rag=False,
                need_lorebook=False,
                retrieval_profile="lite",
            )

        recall_hit = any(p.search(text) for p in self._recall_patterns)
        emotion_hit = any(p.search(text) for p in self._emotion_patterns)
        ambiguous_hit = any(p.search(text) for p in self._ambiguous)
        min_len = self._config.pipeline.routing.min_message_chars_for_deep_check
        long_gap_seconds = self._config.pipeline.routing.long_gap_escalation_hours * 3600.0
        long_gap = time_delta.elapsed_seconds >= long_gap_seconds

        profile: Literal["lite", "full"]
        if recall_hit:
            intent, escalated_by = "memory_recall", "rule"
            need_ep, need_lore = True, True
            profile = "full"
        elif emotion_hit:
            intent, escalated_by = "emotional_event", "rule"
            need_ep, need_lore = True, True
            profile = "lite"
        elif ambiguous_hit or len(text) >= min_len or long_gap:
            intent = "complex_message" if len(text) >= min_len else "context_reference"
            escalated_by = "rule"
            need_ep, need_lore = True, True
            profile = "full"
        else:
            # Non-phatic casual turns still check local episodic memory (admission by strict cosine
            # floor), since L1 top1-cosine pre-embedding was removed in R1.
            intent, escalated_by = "casual_chat", "default"
            need_ep, need_lore = True, True
            profile = "lite"

        # deep_tool stays frozen OFF by default; when explicitly enabled, local full retrieval
        # profiles or multi-hop rules may still route into the bounded tool planner without LLM router.
        exec_path: ExecutionPath = (
            "deep_tool" if (tools_enabled and (need_ep or multi_hop)) else "fast_path"
        )
        return RouterDecision(
            execution_path=exec_path,
            intent=intent,
            escalated_by=escalated_by,
            need_episodic_rag=need_ep,
            need_lorebook=need_lore,
            retrieval_profile=profile,
        )
