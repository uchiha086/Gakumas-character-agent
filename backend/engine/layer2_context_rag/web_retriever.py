"""One bounded lookup; private memory and rewritten queries never leave the engine.

Also owns pure query construction (timezone-aware YYYY-MM-DD resolution via resolved_dates,
keyword cap for privacy) so adapters and Trace audit share one exact query string.
"""
from __future__ import annotations

import asyncio
import logging
import re
from datetime import date

from backend.engine.shared.config import RuntimeConfig, WebSearchConfig
from backend.engine.shared.dates import resolved_dates
from backend.engine.shared.errors import SearchClientError
from backend.engine.shared.models import SearchHit
from backend.engine.shared.protocols import WebSearchProtocol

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
    if status in ("ok", "not_requested"):
        return ""
    if status == "needs_detail":
        return "联网查询还缺明确的城市或关键词：先用自然口吻问一句要查哪个地方/什么内容，不要编造结果。"
    if status in ("timeout", "unavailable", "client_error"):
        return (
            "本轮联网只是临时查询失败（稍后可重试）：自然口语说“刚才没查出来/网不太好没查到”，"
            "不要说成自己一直查不到、没有查询能力，也不要编造任何天气或实时数字。"
        )
    return "本轮联网未查到可用实时资料：自然说明暂时没查到确切结果，不编造数字。"


def build_search_query(text: str, settings: WebSearchConfig, today: date) -> str:
    """Build the exact outbound query (nickname stripped, absolute dates, keyword cap)."""
    q = _ADDRESS_PREFIX_RE.sub("", text.strip())
    q = _CMD_PREFIX_RE.sub("", q).strip(" ：:，。？?!")
    q = re.sub(r"[，,](?:我想知道|我想问|告诉我)", " ", q).strip(" ，,。？?!")
    if re.search(r"天气|气温|会下雨", q):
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


async def lookup_public(
    text: str, cfg: RuntimeConfig, provider: WebSearchProtocol | None, today: date
) -> tuple[str, list[SearchHit]]:
    settings, gates = cfg.pipeline.web_search, cfg.gates
    match = re.search(gates.web_search_trigger, text)
    if not match:
        return "not_requested", []
    if not settings.enabled or provider is None:
        return "disabled", []
    if (len(text) > settings.max_query_chars or re.search(gates.web_search_exclude, text)
            or re.search(gates.web_search_sensitive, text)):
        return "skipped", []
    query = build_search_query(text, settings, today)
    if not query or re.fullmatch(r"(今天|明天|现在)?(的)?(天气|气温|会下雨)(怎么样|如何|吗)?", query):
        return "needs_detail", []
    if re.search("天气|气温|会下雨", query) and not extract_weather_city(query):
        return "needs_detail", []
    try:
        results = await asyncio.wait_for(
            provider.search(query, limit=settings.max_results), settings.timeout_seconds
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
