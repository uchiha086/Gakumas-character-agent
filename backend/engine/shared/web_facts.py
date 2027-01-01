"""Per-turn public evidence. Values are ephemeral, never copied into diagnostics."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FactField:
    name: str
    status: str
    values: list[str] = field(default_factory=list)
    source_ids: list[int] = field(default_factory=list)
    scope: str = ""


@dataclass
class WebAssessment:
    fields: list[FactField] = field(default_factory=list)

    @property
    def coverage(self) -> str:
        statuses = {item.status for item in self.fields}
        if not statuses:
            return "not_checked"
        if statuses == {"supported"}:
            return "full"
        if "supported" in statuses:
            return "partial"
        return next((k for k in ("conflict", "stale", "missing") if k in statuses), "unknown")
