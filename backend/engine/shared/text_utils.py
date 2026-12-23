"""Shared pure text/persona prompt helpers (rank 0, no cross-layer coupling)."""

from __future__ import annotations

import re
from collections.abc import Mapping

from backend.engine.shared.models import CharacterCard, Continuity

_MANGA_GR_RE = re.compile(r"GOLD\s*RUSH|ゴールドラッシュ|犬束|花岡\s*ミヤビ|花冈雅|静紅|静红", re.I)
_FOUR_KOMA_RE = re.compile(r"四格|四コマ|4コマ|4koma|官方漫画四格", re.I)
_COLLAB_RE = re.compile(r"765\s*(?:Pro|プロ)|天海春香|如月千早|コラボ|联动曲", re.I)

THOUGHT_RE = re.compile(r"<thought>.*?</thought>", flags=re.DOTALL)
_EXPR_PREFIX_RE = re.compile(r"^\[expr:([a-z_]+)\]\s*")


def split_expr_and_body(line: str, default_expr: str = "neutral") -> tuple[str, str]:
    m = _EXPR_PREFIX_RE.match(line.strip())
    if m:
        return m.group(1), line.strip()[m.end() :]
    return default_expr, line.strip()


def strip_thought_tags(text: str) -> str:
    return THOUGHT_RE.sub("", text).strip()


def render_output_language_rule(card: CharacterCard) -> str:
    if card.output_language == "zh":
        return "必须全程使用自然中文口语输出（兼容日系角色设定与双语专名，严禁整句漂移为日语）。"
    if card.output_language == "ja":
        return "Use natural Japanese for replies."
    return "Use natural English for replies."


def detect_allowed_continuities(
    query: str, custom_flags: Mapping[str, object] | None = None
) -> set[Continuity]:
    """Allowed media continuities for a query. Game main is always on; parallel media require explicit cues."""
    allowed: set[Continuity] = {"game_main"}
    flags = custom_flags or {}
    if _MANGA_GR_RE.search(query) or flags.get("manga_gold_rush_context"):
        allowed.add("manga_gold_rush")
    if _FOUR_KOMA_RE.search(query):
        allowed.add("four_koma")
    if _COLLAB_RE.search(query):
        allowed.add("collab")
    return allowed


def render_cultural_voice_rule(card: CharacterCard) -> str:
    if card.source_culture == "ja" and card.output_language == "zh":
        return (
            "保持日本动画官方简体中文化的清亮口语感与自然轻重语气，用「真是的」「……什么的」「诶——」等自然节奏表达情绪；"
            "听得懂日常中文语境里的玩笑与梗并顺着语境接话，避免生硬翻译腔或堆砌粗鄙方言；"
            "对方说日文短句或玩日语梗时自然接住，不把对方当成在上外语课。"
        )
    return "保持与角色世界观及来源文化一致的自然口语与日常常识，避免违和的跨文化俚语。"
