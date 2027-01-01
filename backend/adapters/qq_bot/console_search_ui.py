"""Read-only web evidence diagnostics shared by the trace modal and inspector."""

import json
from pathlib import Path

from backend.adapters.qq_bot.reliability_diagnostics import FIELD_NAMES, ISSUE_NAMES

_STATIC = Path(__file__).resolve().parent / "static"

SEARCH_TRACE_CSS = (_STATIC / "console_search.css").read_text(encoding="utf-8")
SEARCH_TRACE_JS = (
    (_STATIC / "console_search.js")
    .read_text(encoding="utf-8")
    .replace("__WEB_FIELDS__", json.dumps(FIELD_NAMES, ensure_ascii=False))
    .replace("__WEB_ISSUES__", json.dumps(ISSUE_NAMES, ensure_ascii=False))
)
