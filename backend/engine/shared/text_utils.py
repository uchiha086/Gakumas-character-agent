"""Shared pure text/persona prompt helpers (rank 0, no cross-layer coupling)."""

from __future__ import annotations

import re

from backend.engine.shared.models import CharacterCard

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


def render_cultural_voice_rule(card: CharacterCard) -> str:
    if card.source_culture == "ja" and card.output_language == "zh":
        return (
            "保持纯正日本动画/轻小说官方中文化口语感与角色所处日系日常常识"
            "（日元、便利店、自动贩卖机、电车、商店街、前后辈或上下级称谓与敬语感）；"
            "善用自然日式中文口语节奏（如「真是的」「……什么的」「太狡猾了吧」「诶——」「总觉得……」「～呢/～嘛/～哟/♪」）；"
            "严禁混入中国大陆方言、市井俚语或国内网络热梗"
            "（如「咋了/啥/好歹/词儿/咱/菜鸟/抓包/翻旧账/老实交代/打工人/摆烂/摸鱼/微信/外卖红包」）；"
            "角色设定本就生活在日本语境中，能自然听懂用户偶发的日文短句、拟声词或台词梗，"
            "直接用自然中文顺着语境接话，绝不要把用户说日语当成「在学外语/上语法课」。"
        )
    return "保持与角色世界观及来源文化一致的自然口语与日常常识，避免违和的跨文化俚语。"
