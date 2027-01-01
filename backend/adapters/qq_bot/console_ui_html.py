"""Standalone HTML/CSS/JS asset loader for the QQ Bot debug console (B8b)."""

from pathlib import Path

from backend.adapters.qq_bot.console_ui_silence import (
    SILENCE_DECISIONS_JS,
    SILENCE_LABELS_JS,
)

_HERE = Path(__file__).resolve().parent
_STATIC = _HERE / "static"

_CONSOLE_HTML_TEMPLATE = (_STATIC / "console_main.html").read_text(encoding="utf-8")

CONSOLE_HTML = (
    _CONSOLE_HTML_TEMPLATE.replace(
        "/*__REPLY_SETTINGS_JS__*/",
        (_HERE / "console_reply_settings.js").read_text(encoding="utf-8"),
        1,
    )
    .replace("/*__SILENCE_LABELS_JS__*/", SILENCE_LABELS_JS, 1)
    .replace("/*__SILENCE_DECISIONS_JS__*/", SILENCE_DECISIONS_JS, 1)
)
