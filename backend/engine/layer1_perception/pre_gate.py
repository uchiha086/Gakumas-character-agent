"""Deterministic Layer 1 Pre-Gate (length cap, prompt injection deflection, low-info skip)."""

from __future__ import annotations

import re

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import PreGateResult


class PreGate:
    def __init__(self, config: RuntimeConfig) -> None:
        self._config = config
        self._injection_patterns: list[re.Pattern[str]] = []
        self._phatic_patterns: list[re.Pattern[str]] = []
        self._compile(config)

    def _compile(self, config: RuntimeConfig) -> None:
        self._config = config
        self._injection_patterns = [
            re.compile(p) for p in config.gates.pre_gate.prompt_injection_patterns
        ]
        self._phatic_patterns = [
            re.compile(p) for p in config.gates.low_info_skip_patterns.phatic_regexes
        ]

    def update_config(self, config: RuntimeConfig) -> None:
        self._compile(config)

    def check(self, user_input: str) -> PreGateResult:
        max_chars = self._config.gates.pre_gate.max_user_input_chars
        text = user_input.strip()
        if len(text) > max_chars:
            return PreGateResult(
                passed=False,
                sanitized_input="",
                triggered_rules=["input_too_long"],
                deflect_in_character=False,
                truncated=False,
                too_long=True,
            )

        truncated = False
        triggered: list[str] = []
        for pattern in self._injection_patterns:
            if pattern.search(text):
                triggered.append(pattern.pattern)

        deflect = bool(triggered)
        return PreGateResult(
            passed=not deflect,
            sanitized_input=text,
            triggered_rules=triggered,
            deflect_in_character=deflect,
            truncated=truncated,
        )

    def is_low_info_turn(self, user_input: str, *, group: bool = False) -> bool:
        """Zero-cost skip check for phatic turns like '早安' / '哈哈'."""
        stripped = user_input.strip()
        if not stripped:
            return True
        if len(stripped) > self._config.gates.low_info_skip_patterns.max_chars:
            return False
        opt = self._config.pipeline.understanding
        if group and opt.enabled and opt.group_social_enabled and re.fullmatch(self._config.gates.group_greeting, stripped):
            return True
        return any(pattern.search(stripped) for pattern in self._phatic_patterns)
