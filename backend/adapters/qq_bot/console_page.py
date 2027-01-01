"""Single HTML shell for the QQ console and its legacy workshop bookmark."""

from __future__ import annotations

from functools import lru_cache
from html import escape
from pathlib import Path

from fastapi.responses import HTMLResponse

from backend.adapters.qq_bot.console_debug_ui import (
    DEBUG_CSS,
    DEBUG_JS,
    DEBUG_MODAL_HTML,
    DEBUG_NAV_BUTTONS,
    DEBUG_TABS_HTML,
)
from backend.adapters.qq_bot.console_llm_ui import LLM_SETTINGS_HTML, LLM_SETTINGS_JS
from backend.adapters.qq_bot.console_ui_html import CONSOLE_HTML

UI_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Cross-Origin-Resource-Policy": "same-origin",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}
_POLICY = (
    "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' blob: data:; object-src 'none'; frame-ancestors 'none'; "
    "base-uri 'none'; form-action 'self'"
)


@lru_cache(maxsize=16)
def _read_static(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def console_page(mode_label: str, template: str = CONSOLE_HTML) -> HTMLResponse:
    """Compose static resources only. No user content, bot state or media in this response."""
    folder = Path(__file__).parent
    parts = {
        "/*__CONSOLE_THEME__*/": _read_static(folder / "console_theme.css"),
        "/*__DEBUG_CSS__*/": DEBUG_CSS + "\n" + _read_static(folder / "console_debug.css"),
        "__DEBUG_NAV__": DEBUG_NAV_BUTTONS,
        "<!--__DEBUG_TABS__-->": (
            DEBUG_TABS_HTML.replace("<!--__LLM_SETTINGS_HTML__-->", LLM_SETTINGS_HTML)
            + "\n"
            + DEBUG_MODAL_HTML
        ),
        "/*__DEBUG_JS__*/": DEBUG_JS + "\n" + LLM_SETTINGS_JS,
        "/*__CONSOLE_SHELL__*/": _read_static(folder / "console_shell.js"),
        "__MODE__": escape(mode_label),
    }
    html = template
    for slot, value in parts.items():
        html = html.replace(slot, value, 1)
    return HTMLResponse(html, headers={**UI_HEADERS, "Content-Security-Policy": _POLICY})
