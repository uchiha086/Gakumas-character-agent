"""Shared pure text/persona prompt helpers (rank 0, no cross-layer coupling)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping

from backend.engine.shared.models import CharacterCard, Continuity

# Common JP/Traditional Kanji -> Simplified Chinese glyph normalization for matching.
CJK_VARIANT_TABLE = str.maketrans(
    {
        "鈴": "铃", "澤": "泽", "広": "广", "廣": "广", "雲": "云", "會": "会",
        "長": "长", "學": "学", "園": "园", "撫": "抚", "藍": "蓝", "輩": "辈",
        "醬": "酱", "實": "实", "実": "实", "櫻": "樱", "桜": "樱", "國": "国",
        "島": "岛", "愛": "爱", "華": "华", "麗": "丽", "優": "优", "陽": "阳",
        "風": "风", "東": "东", "龍": "龙", "亞": "亚", "紗": "纱", "凜": "凛",
        "蒼": "苍", "蓮": "莲", "響": "响", "遙": "遥", "結": "结", "繪": "绘",
        "織": "织", "眞": "真", "來": "来", "師": "师", "車": "车", "電": "电",
        "葉": "叶", "門": "门", "開": "开", "關": "关", "問": "问", "間": "间",
        "飛": "飞", "鳥": "鸟", "鳴": "鸣", "銀": "银", "鐵": "铁", "鏡": "镜",
        "聲": "声", "聽": "听", "語": "语", "話": "话", "說": "说", "讀": "读",
        "見": "见", "觀": "观", "親": "亲", "覺": "觉", "頭": "头", "顔": "颜",
        "題": "题", "飯": "饭", "館": "馆", "駅": "站", "姫": "姬", "倉": "仓",
        "篠": "筱", "緒": "绪", "黒": "黑", "紅": "红",
    }
)

_OWNER_FILLER_PREFIXES = (
    "那你知道", "你知不知道", "你知道", "请问", "告诉我", "跟我说说", "说说",
    "我想知道", "想问下", "问下", "话说", "所以", "那",
)
_SELF_PRONOUN_OWNERS = frozenset(
    {"你", "你们", "您", "你自己", "你们自己", "大家", "人家"}
)
_POSSESSIVE_OWNER_RE = re.compile(r"([0-9a-z\u4e00-\u9fff]{1,12})的")
_WS_STRIP_RE = re.compile(r"\s+")


def normalize_cjk_glyphs(text: str) -> str:
    return text.translate(CJK_VARIANT_TABLE)


def _owner_key(text: str) -> str:
    return _WS_STRIP_RE.sub("", normalize_cjk_glyphs(unicodedata.normalize("NFKC", text))).casefold()


def find_nonself_possessive_owners(
    text: str, self_terms: Iterable[str] = ()
) -> list[str]:
    """Return explicit non-self owners in possessive phrases like `黑井的三围` / `王芳的生日`.

    Self pronouns, short 1-char chunks (`你的`/`我的`) and any phrase overlapping
    `self_terms` are excluded, so callers never mistake a third party's attribute for self.
    """
    q = _owner_key(text)
    s_terms = {_owner_key(t) for t in self_terms if _owner_key(t)}
    owners: list[str] = []
    for m in _POSSESSIVE_OWNER_RE.finditer(q):
        chunk = m.group(1)
        changed = True
        while changed:
            changed = False
            for pref in _OWNER_FILLER_PREFIXES:
                if chunk.startswith(pref) and len(chunk) > len(pref):
                    chunk = chunk[len(pref) :]
                    changed = True
                    break
        if len(chunk) < 2 or chunk in _SELF_PRONOUN_OWNERS:
            continue
        if any((st in chunk or chunk in st) for st in s_terms):
            continue
        if chunk not in owners:
            owners.append(chunk)
    return owners

_MANGA_GR_RE = re.compile(r"GOLD\s*RUSH|ゴールドラッシュ|犬束|花岡\s*ミヤビ|花冈雅|静紅|静红", re.I)
_FOUR_KOMA_RE = re.compile(r"四格|四コマ|4コマ|4koma|官方漫画四格", re.I)
_COLLAB_RE = re.compile(r"765\s*(?:Pro|プロ)|天海春香|如月千早|コラボ|联动曲", re.I)

THOUGHT_RE = re.compile(r"<thought>.*?</thought>", flags=re.DOTALL)
_EXPR_PREFIX_RE = re.compile(r"^\[expr:([a-z_]+)\]\s*")
_DEICTIC_RE = re.compile(
    r"(?:这个|那个|这张|那张|这只|那只|这首|那首|它|她他|上面那|前面那|刚才那|刚刚那|最新那张|同款)"
)


def enrich_query_with_entity(query: str, entity_hint: str) -> str:
    """Attach a same-turn concrete entity hint to an outgoing search query."""
    hint = (entity_hint or "").strip()
    text = (query or "").strip()
    if not hint:
        return text
    if _DEICTIC_RE.search(text):
        return _DEICTIC_RE.sub(hint, text, count=1)
    return text


def has_unresolved_deictic(user_input: str, *, entity_hint: str = "") -> bool:
    """True when the typed question uses a pronoun but no concrete anchor exists."""
    if entity_hint.strip():
        return False
    main = user_input or ""
    main = re.sub(r"\[图片内容识别[^\]]*\].*?(?=\n{2,}\[|\Z)", " ", main, flags=re.DOTALL)
    main = re.sub(r"\[被引用的原消息内容[^\]]*\].*?(?=\n{2,}\[|\Z)", " ", main, flags=re.DOTALL)
    main = re.sub(r"\[联网检索参考\].*?(?:\[/联网检索参考\]|\Z)", " ", main, flags=re.DOTALL)
    return bool(_DEICTIC_RE.search(main))


def split_expr_and_body(line: str, default_expr: str = "neutral") -> tuple[str, str]:
    m = _EXPR_PREFIX_RE.match(line.strip())
    if m:
        return m.group(1), line.strip()[m.end() :]
    return default_expr, line.strip()


def strip_thought_tags(text: str) -> str:
    return THOUGHT_RE.sub("", text).strip()


def render_output_language_rule(card: CharacterCard, *, bilingual: bool = False) -> str:
    if bilingual and card.output_language == "zh" and card.source_culture == "ja":
        return (
            "默认用自然中文交流。日语是你的母语，问候、道谢、被逗或惊喜时可自然冒出一句短日语，"
            "随后直接用中文说想说的话。对方用日语或明确要求时可用日语回应。要求纯中文或代写时按要求。"
        )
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
