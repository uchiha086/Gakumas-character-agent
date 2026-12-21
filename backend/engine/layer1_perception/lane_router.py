"""Phase 1A deterministic 2-lane router (fast_path / deep_inline)."""

from __future__ import annotations

import re

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import PreGateResult, RouterDecision, TimeDeltaInfo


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

        min_len = self._config.gates.fast_path_escalation_triggers.min_message_chars_for_deep_check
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
