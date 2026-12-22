"""Cross-chunk streaming buffer gate, profile-slot validator, and asymmetric state gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    STAGE_ORDER,
    CharacterCard,
    CharacterState,
    ExecutionPath,
    RelationshipStage,
    StateGateOutcome,
    utc_now,
)

_STAGE_INDEX = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}
_EXPR_TAG_RE = re.compile(r"^\[expr:([a-z_]+)\]$")
_BODY_EXPR = re.compile(r"\[expr:[a-z_]+\]", re.IGNORECASE)
_PARTIAL_EXPR = re.compile(r"(?:\[(?:e(?:x(?:p(?:r(?::[a-z_]*)?)?)?)?)?|<(?:b(?:r\s*/?)?)?)\Z", re.IGNORECASE)
_HTML_BREAK = re.compile(r"<br\s*/?>", re.IGNORECASE)
_PRIVATE_TAGS = ("判断", "思考", "分析", "内心独白", "analysis", "think", "reasoning")
_PRIVATE_MARKERS = {f"<{name}>": f"</{name}>" for name in _PRIVATE_TAGS}


def _compile_with_whitelist(patterns: list[str], whitelist: set[str]) -> list[re.Pattern[str]]:
    compiled: list[re.Pattern[str]] = []
    for raw in patterns:
        if raw in whitelist:
            continue
        compiled.append(re.compile(raw))
    return compiled


@dataclass
class GateOutputEvent:
    event: str  # thought_complete | expression | token | gate_retry | message_replace
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamingGateResult:
    thought: str = ""
    thought_capped: bool = False
    thought_stripped_in_fast_path: bool = False
    expr_parsed: str | None = None
    expr_fallback_used: bool = False
    buffered_body_chars: int = 0
    flushed_any: bool = False
    flushed_body: str = ""
    aborted_before_flush: bool = False
    violations: list[str] = field(default_factory=list)
    post_flush_violation: bool = False
    replaced_output: str | None = None


class StreamingBufferGate:
    """Cross-chunk Stage 1 + Stage 2 + Stage 3 streaming hard gate (v2.1)."""

    def __init__(
        self,
        *,
        config: RuntimeConfig,
        card: CharacterCard,
        execution_path: ExecutionPath,
        hold_until_finish: bool = False,
    ) -> None:
        self._config = config
        self._card = card
        self._execution_path = execution_path
        self._hold_until_finish = hold_until_finish
        self._allowed_exprs = set(card.expressions)

        sbg = config.pipeline.post_gate.streaming_buffer_gate
        self._expr_lookahead = sbg.expr_lookahead_max_bytes
        self._min_body_chars = sbg.min_body_chars
        self._min_chars_on_delim = sbg.min_chars_on_delimiter
        self._delimiters = set(sbg.sentence_end_delimiters)
        self._emit_replace = sbg.emit_message_replace_on_tail_violation
        self._thought_max_chars = config.pipeline.agent_loop.deep_inline_thought_max_chars
        self._strip_fast_thought = config.pipeline.agent_loop.strip_unexpected_thought_in_fast_path

        whitelist = set(card.taboos.post_gate_whitelist)
        cliches = _compile_with_whitelist(config.gates.post_gate.forbidden_ai_cliches, whitelist)
        leaks = [re.compile(p) for p in config.gates.post_gate.forbidden_internal_leaks]
        never_say = [re.compile(re.escape(p)) for p in card.taboos.never_say if p and p not in whitelist]
        narration: list[re.Pattern[str]] = []
        if sbg.enforce_action_narration_flag and not card.speech_style.use_action_narration:
            narration = [re.compile(p) for p in config.gates.post_gate.action_narration_patterns]

        self._block_patterns = [*cliches, *leaks, *never_say, *narration]

        self._raw = ""
        self._stage = "init"  # init | in_thought | expr | buffer | streaming | aborted
        self._thought_buf = ""
        self._expr_buf = ""
        self._body_buf = ""
        self._pending_tag = ""
        self._private_end = ""
        self._marker = ""
        self.result = StreamingGateResult()

    def _check_violations(self, text: str) -> list[str]:
        return [p.pattern for p in self._block_patterns if p.search(text)]

    def _emit_expr(self, tag: str, fallback: bool, out: list[GateOutputEvent]) -> None:
        self.result.expr_parsed = tag
        self.result.expr_fallback_used = fallback
        out.append(GateOutputEvent("expression", {"expression": tag, "fallback_used": fallback}))

    def _visible_input(self, chunk: str) -> str:
        """Quarantine non-contract reasoning tags, including split open/close markers."""
        if not self._marker and not self._private_end and "<" not in chunk:
            return chunk
        visible = []
        for char in chunk:
            if char == "<":
                if not self._private_end:
                    visible.append(self._marker)
                self._marker = char
            elif self._marker:
                self._marker += char
            elif not self._private_end:
                visible.append(char)
            if not self._marker:
                continue
            marker = self._marker.lower()
            if self._private_end:
                if marker == self._private_end:
                    self._private_end = self._marker = ""
                elif not self._private_end.startswith(marker):
                    self._marker = ""
            elif marker in _PRIVATE_MARKERS:
                self._private_end = _PRIVATE_MARKERS[marker]
                self._marker = ""
            elif not any(tag.startswith(marker) for tag in _PRIVATE_MARKERS):
                visible.append(self._marker)
                self._marker = ""
        return "".join(visible)

    def feed(self, chunk: str) -> list[GateOutputEvent]:
        if self._stage == "aborted" or not chunk:
            return []
        self._raw += self._visible_input(chunk)
        return self._advance(final=False)

    def finish(self) -> tuple[list[GateOutputEvent], StreamingGateResult]:
        out: list[GateOutputEvent] = []
        if self._stage != "aborted":
            if not self._private_end:
                self._raw += self._marker
            self._marker = ""
            out.extend(self._advance(final=True))
            if self._private_end and not self.result.flushed_any:
                self.result.aborted_before_flush = True
                self.result.violations.append("unclosed_private_tag")

        # Stage 3 full-body tail check (text-only Phase 1~5; Phase 6 TTS gates before audio)
        if not self.result.aborted_before_flush and self.result.flushed_body:
            tail_violations = self._check_violations(self.result.flushed_body)
            if tail_violations:
                self.result.post_flush_violation = True
                self.result.violations.extend(tail_violations)
                if self._emit_replace and self._card.fallback_lines:
                    replacement = self._card.fallback_lines[0]
                    # Strip leading [expr:...] tag if present in fallback bubble text
                    m = re.match(r"^\[expr:[a-z_]+\]\s*", replacement)
                    clean_repl = replacement[m.end() :] if m else replacement
                    self.result.replaced_output = clean_repl
                    out.append(
                        GateOutputEvent(
                            "message_replace",
                            {"final_text": clean_repl, "reason": tail_violations[0]},
                        )
                    )
        return out, self.result

    def _filter_body(self, chunk: str, final: bool) -> str:
        text = _HTML_BREAK.sub("\n", _BODY_EXPR.sub("", self._pending_tag + chunk))
        self._pending_tag = ""
        partial = _PARTIAL_EXPR.search(text)
        if partial:
            if not final:
                self._pending_tag = partial.group()
                return text[:partial.start()]
            if partial.group().lower().startswith("[expr:"):
                return text[:partial.start()]
        return text

    def _advance(self, *, final: bool) -> list[GateOutputEvent]:
        out: list[GateOutputEvent] = []
        while True:
            if self._stage == "init":
                stripped = self._raw.lstrip()
                if not stripped:
                    if final:
                        self._emit_expr("neutral", True, out)
                        self._stage = "streaming"
                    return out
                if stripped.startswith("<"):
                    open_tag = "<thought>"
                    if open_tag.startswith(stripped) and len(stripped) < len(open_tag) and not final:
                        return out
                    if stripped.startswith(open_tag):
                        self._raw = stripped[len(open_tag) :]
                        self._stage = "in_thought"
                        if self._execution_path == "fast_path" and self._strip_fast_thought:
                            self.result.thought_stripped_in_fast_path = True
                        continue
                self._raw = stripped
                self._stage = "expr"
                continue

            if self._stage == "in_thought":
                end_idx = self._raw.find("</thought>")
                if end_idx != -1:
                    self._thought_buf += self._raw[:end_idx]
                    self._raw = self._raw[end_idx + len("</thought>") :]
                    self.result.thought = self._thought_buf[: self._thought_max_chars].strip()
                    if not self.result.thought_stripped_in_fast_path:
                        out.append(
                            GateOutputEvent("thought_complete", {"thought": self.result.thought})
                        )
                    self._stage = "expr"
                    continue
                keep_tail = 0 if final else len("</thought>") - 1
                safe_len = max(0, len(self._raw) - keep_tail)
                if safe_len > 0:
                    self._thought_buf += self._raw[:safe_len]
                    self._raw = self._raw[safe_len:]
                if len(self._thought_buf) >= self._thought_max_chars:
                    self.result.thought = self._thought_buf[: self._thought_max_chars].strip()
                    self.result.thought_capped = True
                    if not self.result.thought_stripped_in_fast_path:
                        out.append(
                            GateOutputEvent("thought_complete", {"thought": self.result.thought})
                        )
                    self._stage = "expr"
                    continue
                if final:
                    self.result.thought = self._thought_buf.strip()
                    self.result.thought_capped = True
                    if self.result.thought and not self.result.thought_stripped_in_fast_path:
                        out.append(
                            GateOutputEvent("thought_complete", {"thought": self.result.thought})
                        )
                    self._stage = "expr"
                    continue
                return out

            if self._stage == "expr":
                self._expr_buf += self._raw
                self._raw = ""
                s = self._expr_buf.lstrip()
                if not s:
                    if final:
                        self._emit_expr("neutral", True, out)
                        self._stage = "buffer"
                    return out
                if not s.startswith("["):
                    self._emit_expr("neutral", True, out)
                    self._body_buf += s
                    self._expr_buf = ""
                    self._stage = "buffer"
                    continue
                close_idx = s.find("]")
                if close_idx != -1:
                    candidate = s[: close_idx + 1]
                    m = _EXPR_TAG_RE.match(candidate)
                    if m and m.group(1) in self._allowed_exprs:
                        self._emit_expr(m.group(1), False, out)
                        self._body_buf += s[close_idx + 1 :].lstrip()
                    elif candidate.lower().startswith("[expr:"):
                        self._emit_expr("neutral", True, out)
                        self._body_buf += s[close_idx + 1 :].lstrip()
                    else:
                        # Ordinary leading bracket text (e.g. "[套餐A]挺划算的"): keep verbatim!
                        self._emit_expr("neutral", True, out)
                        self._body_buf += s
                    self._expr_buf = ""
                    self._stage = "buffer"
                    continue
                if len(s.encode("utf-8")) >= self._expr_lookahead or final:
                    self._emit_expr("neutral", True, out)
                    self._body_buf += s
                    self._expr_buf = ""
                    self._stage = "buffer"
                    continue
                return out

            if self._stage == "buffer":
                if self._pending_tag:
                    self._body_buf += self._filter_body(self._raw, final)
                else:
                    self._body_buf = self._filter_body(self._body_buf + self._raw, final)
                self._raw = ""
                has_delim = any(ch in self._delimiters for ch in self._body_buf)
                should_flush = (
                    len(self._body_buf) >= self._min_body_chars
                    or (has_delim and len(self._body_buf) >= self._min_chars_on_delim)
                    or final
                )
                if not should_flush or (self._hold_until_finish and not final):
                    return out
                self.result.buffered_body_chars = len(self._body_buf)
                violations = self._check_violations(self._body_buf)
                if violations:
                    self.result.violations = violations
                    self.result.aborted_before_flush = True
                    out.append(
                        GateOutputEvent(
                            "gate_retry",
                            {"reason": violations[0], "aborted_preview": self._body_buf[:60]},
                        )
                    )
                    self._stage = "aborted"
                    return out
                if self._body_buf:
                    self.result.flushed_any = True
                    self.result.flushed_body += self._body_buf
                    out.append(GateOutputEvent("token", {"delta": self._body_buf}))
                self._body_buf = ""
                self._stage = "streaming"
                return out

            if self._stage == "streaming":
                self._raw = self._filter_body(self._raw, final)
                if self._raw:
                    self.result.flushed_any = True
                    self.result.flushed_body += self._raw
                    out.append(GateOutputEvent("token", {"delta": self._raw}))
                    self._raw = ""
                return out


def validate_profile_slot(
    key: str,
    value: str,
    config: RuntimeConfig,
) -> tuple[bool, str | None]:
    """Validate User Profile Slot key regex, length cap (SSOT), and anti-injection."""
    key_re = re.compile(config.gates.profile_slot_validation.key_regex)
    if not key_re.match(key):
        return False, "invalid_key"
    max_chars = config.pipeline.context_budget.user_profile_slots.max_value_chars
    if len(value) > max_chars:
        return False, "max_value_chars"
    if config.gates.profile_slot_validation.reject_injection_patterns:
        for pat in config.gates.pre_gate.prompt_injection_patterns:
            if re.search(pat, value):
                return False, "injection_pattern"
    return True, None


class StateTransitionGate:
    """Deterministic asymmetric affection & stage transition gate with demotion hysteresis."""

    def __init__(self, config: RuntimeConfig) -> None:
        self._config = config.pipeline.state_transition_gate

    def evaluate_affection(
        self,
        *,
        state: CharacterState,
        proposed_delta: float,
        now: datetime | None = None,
    ) -> StateGateOutcome:
        current = now or utc_now()
        neg_clamp, pos_clamp = self._config.affection_delta_clamp
        clamped_reason: str | None = None
        exempt_hourly = False

        delta = proposed_delta
        if delta > pos_clamp:
            delta = pos_clamp
            clamped_reason = "positive_clamp"
        elif delta < neg_clamp:
            delta = neg_clamp
            clamped_reason = "negative_clamp"

        if delta > 0:
            last_change = state.affection_gate_meta.last_affection_change_at
            if last_change is not None:
                elapsed = (current - last_change).total_seconds()
                if elapsed < self._config.cooldown_seconds:
                    delta = 0.0
                    clamped_reason = "cooldown"
            if delta > 0:
                remaining = max(
                    0.0,
                    self._config.max_positive_gain_per_hour
                    - state.affection_gate_meta.recent_gain_in_window,
                )
                if delta > remaining:
                    delta = remaining
                    clamped_reason = "hourly_positive_cap"
        elif delta < 0 and self._config.negative_exempt_from_hourly_cap:
            exempt_hourly = True

        new_affection = min(100.0, max(0.0, state.affection + delta))
        stage_before: RelationshipStage = state.relationship_stage
        stage_after = self.evaluate_stage(
            current_stage=stage_before,
            affection_after=new_affection,
            turn_count=state.turn_count,
            custom_flags=state.custom_flags,
        )
        demoted = _STAGE_INDEX[stage_after] < _STAGE_INDEX[stage_before]
        return StateGateOutcome(
            proposed_affection_delta=proposed_delta,
            applied_affection_delta=round(delta, 2),
            affection_after=round(new_affection, 2),
            clamped_reason=clamped_reason,
            stage_before=stage_before,
            stage_after=stage_after,
            demoted=demoted,
            exempt_hourly_cap=exempt_hourly,
        )

    def evaluate_stage(
        self,
        *,
        current_stage: RelationshipStage,
        affection_after: float,
        turn_count: int,
        custom_flags: dict[str, Any],
    ) -> RelationshipStage:
        cur_idx = _STAGE_INDEX[current_stage]
        # Check promotion upward
        candidate: RelationshipStage = current_stage
        for idx in range(cur_idx + 1, len(STAGE_ORDER)):
            stage_name = STAGE_ORDER[idx]
            thr = self._config.stage_thresholds.get(stage_name)
            if thr is None:
                continue
            flags_ok = all(bool(custom_flags.get(f)) for f in thr.required_flags)
            if affection_after >= thr.min_affection and turn_count >= thr.min_turns and flags_ok:
                candidate = stage_name
            else:
                break
        if _STAGE_INDEX[candidate] > cur_idx:
            return candidate

        # Check demotion downward with hysteresis buffer
        buf = self._config.stage_demotion_hysteresis_buffer
        stage_now = current_stage
        while _STAGE_INDEX[stage_now] > 0:
            thr_cur = self._config.stage_thresholds.get(stage_now)
            if thr_cur is None:
                break
            if affection_after < (thr_cur.min_affection - buf):
                stage_now = STAGE_ORDER[_STAGE_INDEX[stage_now] - 1]
            else:
                break
        return stage_now
