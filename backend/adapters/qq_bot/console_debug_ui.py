"""HTML/CSS/JS fragment loader for the console debug & ops toolkit."""

from pathlib import Path

from backend.adapters.qq_bot.console_search_ui import SEARCH_TRACE_CSS, SEARCH_TRACE_JS

_STATIC = Path(__file__).resolve().parent / "static"

DEBUG_NAV_BUTTONS = (_STATIC / "console_debug_nav.html").read_text(encoding="utf-8")
DEBUG_CSS = SEARCH_TRACE_CSS + (_STATIC / "console_debug.css").read_text(encoding="utf-8")
DEBUG_TABS_HTML = (_STATIC / "console_debug_tabs.html").read_text(encoding="utf-8")
DEBUG_MODAL_HTML = (_STATIC / "console_debug_modal.html").read_text(encoding="utf-8")
DEBUG_JS = SEARCH_TRACE_JS + (_STATIC / "console_debug.js").read_text(encoding="utf-8")
