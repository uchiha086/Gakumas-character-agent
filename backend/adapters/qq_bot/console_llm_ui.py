"""HTML/JS fragment loader for the QQ console LLM provider & routing settings."""

from pathlib import Path

_STATIC = Path(__file__).resolve().parent / "static"

LLM_SETTINGS_HTML = (_STATIC / "console_llm.html").read_text(encoding="utf-8")
LLM_SETTINGS_JS = (_STATIC / "console_llm.js").read_text(encoding="utf-8")
