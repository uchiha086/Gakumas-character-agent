"""Layer 4 deterministic state transition and profile-slot hard gates."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    STAGE_ORDER,
    CharacterState,
    RelationshipStage,
    StateGateOutcome,
    utc_now,
)

_STAGE_INDEX = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}


def canonicalize_profile_key(
    key: str, aliases: Mapping[str, list[str]] | None = None
) -> str:
    """Map common English/Chinese aliases to canonical key BEFORE key_regex validation.

    Case-sensitive for ASCII so mixed-case keys like 'user.FavoriteDrink' still fail key_regex.
    """
    k = key.strip()
    if not aliases:
        return k
    if k in aliases:
        return k
    for canon, vals in aliases.items():
        if canon == k or k in vals:
            return canon
    return k


def validate_profile_slot(
    key: str,
    value: str,
    config: RuntimeConfig,
) -> tuple[bool, str | None]:
    """Validate User Profile Slot key regex, length cap (SSOT), and anti-injection."""
    slot_cfg = config.pipeline.context_budget.user_profile_slots
    canon_key = canonicalize_profile_key(key, slot_cfg.canonical_aliases)
    key_re = re.compile(config.gates.profile_slot_validation.key_regex)
    if not key_re.match(canon_key):
        return False, "invalid_key"
    max_chars = slot_cfg.max_value_chars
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

    def settle_affection(
        self, *, state: CharacterState, proposed_delta: float, now: datetime | None = None,
    ) -> StateGateOutcome:
        """Account for the level bounds after the existing asymmetric clamp."""
        outcome = self.evaluate_affection(state=state, proposed_delta=proposed_delta, now=now)
        actual = round(outcome.affection_after - state.affection, 2)
        return outcome.model_copy(update={
            "limited_delta": outcome.applied_affection_delta,
            "applied_affection_delta": actual,
            "clamped_reason": (
                "level_limit" if outcome.applied_affection_delta != actual else outcome.clamped_reason
            ),
        })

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

        new_affection = min(
            float(self._config.affection_max),
            max(float(self._config.affection_min), state.affection + delta),
        )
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
