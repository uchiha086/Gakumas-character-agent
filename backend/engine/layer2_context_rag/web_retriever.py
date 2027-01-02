"""One bounded lookup; private memory and rewritten queries never leave the engine.

Also owns pure query construction (timezone-aware YYYY-MM-DD resolution via resolved_dates,
keyword cap for privacy) so adapters and Trace audit share one exact query string.
"""
from __future__ import annotations

import asyncio
import logging
import re
import unicodedata
from datetime import date

from backend.engine.shared.config import RuntimeConfig, WebSearchConfig
from backend.engine.shared.dates import resolved_dates
from backend.engine.shared.errors import SearchClientError
from backend.engine.shared.models import (
    CanonEpisode,
    LorebookEntry,
    SearchHit,
    WorldCanonSelection,
)
from backend.engine.shared.protocols import WebSearchProtocol
from backend.engine.shared.turn_budget import TurnDeadline

_ADDRESS_PREFIX_RE = re.compile(
    r"^(?:宝宝|宝贝|亲爱的|老婆|老公|哥哥|姐姐|妹妹|弟弟|主人)[，,、:：\s]?"
)
_CMD_PREFIX_RE = re.compile(
    r"^(?:请|可以|能不能|麻烦)?(?:帮我|给我)?(?:联网|上网)?(?:查一下|搜一下|查查|搜索一下|查询|查|搜)?"
)
_WEATHER_CITY_RE = re.compile(
    r"(?:^|查一下|搜一下|查查|查|看看)([\u4e00-\u9fffA-Za-z\s·-]{2,40}?)"
    r"(?:今天|明天|后天|现在)?(?:的)?(?:天气|气温|会下雨)"
)
_CITY_STRIP_LEAD_RE = re.compile(
    r"^(?:帮我|请|联网|上网|搜一下|查一下|查查|查询|查|看看|今天|明天|后天|现在)+"
)
_PLACEHOLDER_CITIES = frozenset({"这边", "这里", "当地", "现在", "城市", "我们"})


def extract_weather_city(text: str) -> str:
    """Extract clean city name (supports English/Chinese, spaces, hyphens, middle dot); '' if unknown."""
    s = _ADDRESS_PREFIX_RE.sub("", text.strip())
    # Drop @-mention tokens and leading command/filler words ("帮我查一下 @小明 说的南京...天气")
    s = re.sub(r"@[^\s]+", " ", s)
    s = s.strip(" ，,：:、")
    s = _CMD_PREFIX_RE.sub("", s).strip(" ，,：:、")
    s = re.sub(r"^(?:说的|说|提到)+", "", s).strip(" ，,：:、")
    m = _WEATHER_CITY_RE.search(s)
    raw = m.group(1) if m else ""
    name = _CITY_STRIP_LEAD_RE.sub("", raw).strip(" \t，,。:：·-")
    name = re.sub(r"^(?:的|是)", "", name).strip(" \t，,。:：·-")
    if not name or name in _PLACEHOLDER_CITIES or len(name) < 2 or len(name) > 40:
        return ""
    if re.search(r"会|下|有|多|冷|热|几|度", name):
        return ""
    return name


def search_observation_line(status: str) -> str:
    """Character-agnostic tail guidance for non-ok web lookup statuses (empty string for ok/not_requested)."""
    if status in ("ok", "researched", "not_requested", "skipped", "disabled"):
        return ""
    if status == "not_delivered":
        return "可用资料未送达，不要声称知道内容；仅根据实际可见的本地信息回答。"
    if status == "needs_detail":
        return "联网查询还缺明确的城市或关键词：先用自然口吻问一句要查哪个地方/什么内容，不要编造结果。"
    if status == "needs_entity":
        return (
            "对方用了“这个/那个/刚才那张”等指代，但本轮没有可定位的图片、引用或最近对象："
            "不要自行搜索或替换成别的实体，先用自然口吻问一句“你说的是哪个/刚才那个吗”。"
        )
    if status in ("timeout", "unavailable", "client_error"):
        return (
            "本轮联网只是临时查询失败（稍后可重试）：自然口语说“刚才没查出来/网不太好没查到”，"
            "不要说成自己一直查不到、没有查询能力，也不要编造任何天气或实时数字。给一步补救，比如稍后再试。"
        )
    return "本轮联网未查到可用实时资料：自然说明暂时没查到确切结果，不编造数字。"


_LYRIC_CONT_RE = re.compile(r"下一句|上一句|后半句|前一句|接下[来去]|歌词|歌詞|原词|唱两句|唱几句")


def build_search_query(
    text: str, settings: WebSearchConfig, today: date, cfg: RuntimeConfig | None = None,
) -> str:
    """Build the exact outbound query (nickname stripped, absolute dates, keyword cap)."""
    q = lookup_text(text, cfg) if cfg else text.strip()
    if not cfg or not re.fullmatch(cfg.gates.web_definition, q):
        q = _ADDRESS_PREFIX_RE.sub("", q)
    q = _CMD_PREFIX_RE.sub("", q).strip(" ：:，。？?!")
    q = re.sub(r"[，,](?:我想知道|我想问|告诉我)", " ", q).strip(" ，,。？?!")
    if re.search(r"天气|气温|会下雨", q) and not _LYRIC_CONT_RE.search(q):
        q = re.sub(r"(怎么样|如何|吗|呢)$", "", q).strip(" ，,？?")
        cap = min(settings.max_query_chars, settings.external_query_max_chars - 12)
        city = extract_weather_city(q)
        base = (f"{city} 天气" if city else q[: max(4, cap)])
        dates = list(resolved_dates(q, today).values())
        target_iso = dates[0] if dates else today.isoformat()
        if target_iso not in base:
            base = f"{base} {target_iso}"
        return base[: settings.external_query_max_chars]
    cap = min(settings.max_query_chars, settings.external_query_max_chars)
    return q[:cap]


def explicit_lookup(text: str, cfg: RuntimeConfig) -> bool:
    return bool(re.search(cfg.gates.web_search_trigger, text) or re.search(cfg.gates.web_explicit, text))


async def lookup_public(
    text: str, cfg: RuntimeConfig, provider: WebSearchProtocol | None, today: date,
    *, deadline: TurnDeadline | None = None, requested: bool = False,
) -> tuple[str, list[SearchHit]]:
    settings, gates = cfg.pipeline.web_search, cfg.gates
    if not requested and not explicit_lookup(text, cfg):
        return "not_requested", []
    if not settings.enabled or provider is None:
        return "disabled", []
    if (len(text) > settings.max_query_chars or re.search(gates.web_search_exclude, text)
            or re.search(gates.web_search_sensitive, text)):
        return "skipped", []
    query = build_search_query(text, settings, today, cfg)
    if not query or re.fullmatch(r"(今天|明天|现在)?(的)?(天气|气温|会下雨)(怎么样|如何|吗)?", query):
        return "needs_detail", []
    if re.search("天气|气温|会下雨", query) and not _LYRIC_CONT_RE.search(query) and not extract_weather_city(query):
        return "needs_detail", []
    try:
        timeout = deadline.require(settings.timeout_seconds) if deadline else settings.timeout_seconds
        results = await asyncio.wait_for(
            provider.search(query, limit=settings.max_results), timeout
        )
    except TimeoutError:
        return "timeout", []
    except SearchClientError as exc:
        logging.getLogger(__name__).warning("web_lookup_client_error type=%s", type(exc).__name__)
        return "client_error", []
    except Exception as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        logging.getLogger(__name__).warning(
            "web_lookup_failed type=%s status_code=%s", type(exc).__name__, status_code
        )
        return "unavailable", []
    hits = [r.model_copy(update={"snippet": r.snippet[:settings.max_snippet_chars]})
            for r in results[:settings.max_results]]
    return ("ok" if hits else "empty"), hits


# --- Knowledge-gap pre-research helpers (pure stdlib; private memory never leaves engine) ---

_QQ_FACE_RE = re.compile(r"<faceType=[^>]*>", re.IGNORECASE)
_QQ_AT_TAG_RE = re.compile(r"<@[^>]+>")
_RESEARCH_NOTE_RE = re.compile(r"\[联网检索参考\].*?(?:\[/联网检索参考\]|$)", re.DOTALL)
_SECTION_HEADING_RE = re.compile(r"^\[[^\]\n]{4,}\][^\n]*$", re.MULTILINE)
_STOPWORD_PHRASES: tuple[str, ...] = (
    "请帮我查一下", "帮我查一下", "帮我查", "告诉我", "想知道", "我想知道", "请问一下", "请问",
    "是什么", "是啥", "这啥", "是谁", "叫什么", "什么意思", "为什么", "为啥", "怎么", "怎么样",
    "多少", "几号", "哪天", "什么时候", "在哪", "哪个", "哪些", "有没有", "是不是", "真的假的",
    "能不能", "可以", "能不能帮我", "一下", "这个", "那个", "这张图", "这个图", "图片", "图里",
)
_GENERIC_KB_TERMS = frozenset({"角色", "人物", "剧情", "设定", "官方", "世界", "学园", "游戏", "偶像"})


def strip_web_research_notes(text: str) -> str:
    """Remove [联网检索参考] blocks before post-turn memory extraction."""
    return _RESEARCH_NOTE_RE.sub(" ", text or "").strip()


def without_image_research(text: str) -> str:
    """Keep the visual description, excluding external hints from user history and RAG."""
    if "[图片内容识别" not in text or "[联网检索参考]" not in text:
        return text
    clean = strip_web_research_notes(text)
    clean = clean.replace("图片检索线索=有（仅线索，非本轮网页搜索）；", "").replace(
        "图片检索线索=有（仅线索，非本轮网页搜索）。", "")
    return re.sub(r"(?m)^- (?:对方随消息附带的图片|被引用消息里的图片)\d+（图片检索线索[^\n]*$", "", clean)


def split_user_question_and_quote(text: str) -> tuple[str, str]:
    """Return (typed question, quote/image context text).

    Image captions are also split off the typed question and returned as context so a
    caption attached to a question does not silently disable that question.
    """
    clean = strip_web_research_notes(text)
    clean = re.sub(
        r"\[图片内容识别[^\]]*\].*?(?=\n{2,}\[|\Z)", " ", clean, flags=re.DOTALL
    )
    clean = re.sub(
        r"\[本轮证据摘要（系统事实）\].*?(?=\n{2,}\[|\Z)", " ", clean, flags=re.DOTALL
    )
    clean = _QQ_FACE_RE.sub(" ", clean)
    clean = _QQ_AT_TAG_RE.sub(" ", clean)
    paras = clean.split("\n\n")
    main = " ".join(paras[0].split()).strip(" \t\r\n")
    # Strip a leading "@昵称 " prefix only when separated by whitespace (never eats Chinese question).
    main = re.sub(r"^@[^\s]{1,24}\s+", "", main).strip()
    rest = "\n".join(paras[1:]).strip()
    qctx = _SECTION_HEADING_RE.sub("", rest)
    qctx = _QQ_FACE_RE.sub(" ", qctx)
    qctx = _QQ_AT_TAG_RE.sub(" ", qctx)
    qctx = " ".join(qctx.split()).strip()
    return main, qctx


def _salient_bigrams(text: str) -> set[str]:
    s = unicodedata.normalize("NFKC", text or "").lower()
    for w in _STOPWORD_PHRASES:
        s = s.replace(w.lower(), " ")
    out: set[str] = set()
    for run in re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{2,}", s):
        if run[0].isascii():
            out.add(run)
            if len(run) >= 4:
                out.update(run[i : i + 2] for i in range(len(run) - 1))
        else:
            out.update(run[i : i + 2] for i in range(len(run) - 1))
    return out


EXACT_VERBATIM_RE = re.compile(
    r"歌词|歌詞|第一句|下一句|后一句|开头.{0,4}(?:句|词)|原句|原文|台词原文"
    r"|怎么唱|唱.{0,3}(?:几句|两句|一下|一遍)|接.{0,2}(?:下来|着).{0,3}(?:是什么|是啥|怎么唱)"
)
_NEGATIVE_KB_RE = re.compile(r"(?:绝不|不要|不可|勿|切勿).{0,8}(?:编造|默写|杜撰)|未(?:提供|给出|收录|记载)")
_VERBATIM_ASK_RE = re.compile(r"知道吗|记得吗|会唱吗|能唱吗|是什么|是啥|唱|背|念|说一下|告诉我")


def is_kb_covered(
    question: str,
    lore_hits: list[LorebookEntry],
    world_selection: WorldCanonSelection | None,
    min_shared_bigrams: int = 2,
    canon_hits: list[CanonEpisode] | None = None,
    *,
    verbatim_override: bool = False,
) -> bool:
    """Conservative KB coverage: entity/title hit AND content bigram overlap on asked detail."""
    q_bg = _salient_bigrams(question)
    if len(q_bg) < min_shared_bigrams:
        return False

    verbatim = verbatim_override or bool(EXACT_VERBATIM_RE.search(question))
    for e in lore_hits:
        terms = [t for t in [e.title, *e.triggers] if t and len(t) >= 2 and t not in _GENERIC_KB_TERMS]
        if not any(t in question for t in terms):
            continue
        if verbatim:
            if _NEGATIVE_KB_RE.search(e.content):
                continue
            has_verbatim_content = any(
                k in e.content for k in ("歌词", "歌詞", "原句", "原文")
            ) and any(m in e.content for m in ("「", "『", "：", ":"))
            if not has_verbatim_content:
                continue
        e_bg = _salient_bigrams(f"{e.title} {e.content}")
        if len(q_bg & e_bg) >= min_shared_bigrams:
            return True

    if world_selection is not None:
        mentioned_entity_ids: set[str] = set()
        for ent in world_selection.context_entities:
            names = [ent.name_zh, ent.name_ja, *ent.aliases, *ent.speaker_names]
            if any(n and len(n) >= 2 and n in question for n in names):
                mentioned_entity_ids.add(ent.id)
        for f in world_selection.facts:
            if verbatim and not any(k in f.fact_text for k in ("歌词", "歌詞", "原句", "原文")):
                continue
            kw_hit = any(k and len(k) >= 2 and k in question for k in f.keywords)
            if f.subject_entity_id not in mentioned_entity_ids and not kw_hit:
                continue
            f_bg = _salient_bigrams(f"{f.fact_text} {' '.join(f.keywords)}")
            if len(q_bg & f_bg) >= min_shared_bigrams:
                return True
    for ep in canon_hits or []:
        if verbatim and not any(
            k in f"{ep.title} {ep.summary}" for k in ("歌词", "歌詞", "原句", "原文")
        ):
            continue
        ep_bg = _salient_bigrams(f"{ep.title} {ep.summary} {' '.join(ep.keywords)}")
        if len(q_bg & ep_bg) >= min_shared_bigrams:
            return True
    return False


def is_research_text_safe(text: str, cfg: RuntimeConfig) -> bool:
    settings, gates = cfg.pipeline.web_search, cfg.gates
    if not text or len(text) > settings.max_query_chars:
        return False
    return not bool(
        re.search(gates.web_search_sensitive, text) or re.search(gates.web_search_exclude, text)
    )


def lookup_text(question: str, cfg: RuntimeConfig) -> str:
    """Remove a vocative only at the boundary of a question, never from a quoted term."""
    gates = cfg.gates
    raw = question.strip()
    clean = re.sub(gates.web_call_prefix, "", raw)
    clean = re.sub(gates.v6_address, "", clean).strip()
    if clean != raw and re.fullmatch(gates.web_definition, raw):
        match = re.fullmatch(gates.web_definition, clean)
        if not match or len((match[1] or match[2]).strip()) < 2:
            return raw
    candidate = re.sub(gates.web_call_suffix, "", clean).strip()
    # "什么是 宝宝" asks for the word itself. Do not discard its sole subject.
    if candidate != clean and (not candidate or (
        re.fullmatch(gates.web_definition, clean) and not re.fullmatch(gates.web_definition, candidate)
    )):
        return clean
    return candidate


def definition_subject(question: str, cfg: RuntimeConfig) -> str:
    if re.search(cfg.gates.web_current_intent, question):
        return ""
    match = re.fullmatch(cfg.gates.web_definition, lookup_text(question, cfg))
    if not match:
        return ""
    subject = (match[1] or match[2]).strip()
    if (len(subject) < 2 or subject.isdecimal() or re.fullmatch(cfg.gates.web_empty_subject, subject)
            or re.search(cfg.gates.web_gap_private, subject)):
        return ""
    return subject


def should_auto_knowledge_lookup(
    text: str,
    cfg: RuntimeConfig,
    lore_hits: list[LorebookEntry],
    world_selection: WorldCanonSelection | None,
    canon_hits: list[CanonEpisode] | None = None,
    *,
    semantic: str = "",
    knowledge_gap: bool = False,
    raw_typed: str = "",
    search_kind: str = "",
) -> tuple[str, str, str]:
    """Decide whether an external knowledge-gap lookup is warranted; returns (reason, q, context)."""
    settings = cfg.pipeline.web_search
    gates = cfg.gates
    if not settings.enabled or not settings.auto_knowledge_lookup:
        return "disabled", "", ""
    main, _ = split_user_question_and_quote(text)
    typed_check = split_user_question_and_quote(raw_typed)[0] if raw_typed else main
    if not main or len(main) < 2 or len(main) > settings.max_query_chars:
        return "length_or_empty", "", ""
    if len(main) < 3 and not re.search(r"是谁|是什么|啥意思|什么意思", main):
        return "length_or_empty", "", ""
    if (
        re.search(gates.web_search_exclude, main)
        or re.search(gates.web_personal_skip, main)
        or re.search(gates.web_subjective, main)
        or re.search(gates.web_search_exclude, typed_check)
        or re.search(gates.web_personal_skip, typed_check)
        or re.search(gates.web_subjective, typed_check)
    ):
        return "excluded", "", ""
    if re.search(gates.web_search_sensitive, main) or re.search(
        gates.web_search_sensitive, typed_check
    ):
        return "sensitive", "", ""
    current = bool(re.search(gates.web_current_intent, main)) or semantic == "current_info"
    definition = definition_subject(main, cfg)
    if not current and re.fullmatch(gates.web_definition, main) and not definition:
        if not (knowledge_gap and re.search(r"是谁|是什么|啥意思|什么意思", main)):
            return "too_vague", "", ""
    has_intent = (
        bool(definition)
        or current
        or semantic == "public_info"
        or knowledge_gap
        or search_kind in {"lyrics", "fact", "term", "current_event"}
        or bool(re.search(gates.web_question_intent, main))
        or bool(EXACT_VERBATIM_RE.search(main) and _VERBATIM_ASK_RE.search(main))
        or bool(EXACT_VERBATIM_RE.search(typed_check) and _VERBATIM_ASK_RE.search(typed_check))
        or main.rstrip().endswith(("?", "？"))
    )
    if not has_intent:
        return "no_intent", "", ""
    filler_re = r"(?:真的|真的假的|是吗|对吧|对不对|为什么|为啥|然后呢|后来呢|那怎么办)[吗呢啊呀吧~～!！?？\s]*"
    if (
        re.fullmatch(filler_re, typed_check.strip())
        or re.fullmatch(filler_re, main.strip())
        or (
            not definition
            and not (knowledge_gap and re.search(r"是谁|是什么|啥意思|什么意思", main))
            and len(_salient_bigrams(main)) < settings.min_salient_bigrams_for_lookup
        )
    ):
        return "too_vague", "", ""
    if not current and is_kb_covered(
        typed_check, lore_hits, world_selection, settings.kb_min_shared_bigrams,
        canon_hits=canon_hits,
        verbatim_override=bool(search_kind == "lyrics" or EXACT_VERBATIM_RE.search(main)),
    ):
        return "kb_covered", "", ""
    return (
        "knowledge_gap",
        main[: settings.max_query_chars],
        "",  # Raw quotes and neighbouring group chatter are never outbound context.
    )
