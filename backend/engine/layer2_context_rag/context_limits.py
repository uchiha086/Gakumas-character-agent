"""Dynamic context token budget tier selection (Layer 2 pure policy)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.engine.shared.config import RuntimeConfig


def choose_context_limit(
    cfg: RuntimeConfig,
    *,
    override: int | None = None,
    long_form: bool = False,
    summary: bool = False,
    complex_group: bool = False,
    deep_private: bool = False,
    image_count: int = 0,
) -> tuple[int, str]:
    """Select the effective context token budget and tier label for a turn.

    Priority:
      1. Positive explicit `override` -> `(override, "override")`.
      2. When `context_budget.dynamic_enabled` is False -> `(max_total_tokens, "standard")`.
      3. `long_form` or `summary` -> `(long_total_tokens, "long")`.
      4. `complex_group`, `deep_private`, or multi-image (`image_count >= 2`)
         -> `(enhanced_total_tokens, "enhanced")`.
      5. Default -> `(max_total_tokens, "standard")`.
    """
    if override is not None and not isinstance(override, bool) and override > 0:
        return int(override), "override"

    budget = cfg.pipeline.context_budget
    standard = budget.max_total_tokens
    if not budget.dynamic_enabled:
        return standard, "standard"

    enhanced = max(standard, budget.enhanced_total_tokens)
    long_limit = max(enhanced, budget.long_total_tokens)

    if long_form or summary:
        return long_limit, "long"
    if complex_group or deep_private or image_count >= 2:
        return enhanced, "enhanced"
    return standard, "standard"
