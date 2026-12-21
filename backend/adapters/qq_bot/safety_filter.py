"""Secondary output safety filter tailored for QQ Bot platform compliance."""

from __future__ import annotations

import re
from pathlib import Path

_BUILTIN_LEAK_PATTERNS: tuple[str, ...] = (
    r"\[SYSTEM_ANCHOR\]",
    r"\[INNER_MONOLOGUE\]",
    r"\[ROUTER_DECISION\]",
    r"<untrusted_memory_data",
    r"</untrusted_memory_data>",
    r"DEEPSEEK_API_KEY",
    r"QQ_BOT_SECRET",
    r"system\s+prompt",
    r"系统提示词",
)


class QQPlatformSafetyFilter:
    """Deterministic pre-send safety gate with reloadable external word list."""

    def __init__(self, words_file: str | Path | None = None) -> None:
        self._words_file = Path(words_file) if words_file else None
        self._rules: list[tuple[str, re.Pattern[str]]] = []
        self.reload()

    @property
    def rule_count(self) -> int:
        return len(self._rules)

    def reload(self) -> int:
        rules: list[tuple[str, re.Pattern[str]]] = [
            (f"builtin:{pat}", re.compile(pat, flags=re.IGNORECASE))
            for pat in _BUILTIN_LEAK_PATTERNS
        ]
        if self._words_file is not None and self._words_file.is_file():
            for raw in self._words_file.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("re:"):
                    expr = line[3:].strip()
                    if expr:
                        rules.append((f"file:{expr}", re.compile(expr, flags=re.IGNORECASE)))
                else:
                    rules.append((f"file:{line}", re.compile(re.escape(line), flags=re.IGNORECASE)))
        self._rules = rules
        return len(self._rules)

    def check(self, text: str) -> tuple[bool, str | None]:
        """Return (blocked, matched_rule_label)."""
        for label, pattern in self._rules:
            if pattern.search(text):
                return True, label
        return False, None
