"""One bounded lookup; private memory and rewritten queries never leave the engine."""
from __future__ import annotations

import asyncio
import logging
import re
from datetime import date

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.errors import SearchClientError
from backend.engine.shared.models import SearchHit
from backend.engine.shared.protocols import WebSearchProtocol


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
    query = re.sub(r"^(?:宝宝|宝贝|亲爱的|老婆|老公|哥哥|姐姐|妹妹|弟弟|主人)[，,、:：\s]?", "", text)
    query = re.sub(r"^(?:请|可以|能不能|麻烦)?(?:帮我)?(?:联网|上网)?(?:查一下|搜一下|查查|搜索一下|查询|查|搜)",
                   "", query).strip(" ：:，。？?!")
    query = re.sub(r"[，,、:：\s]?(?:宝宝|宝贝|亲爱的|老婆|老公|哥哥|姐姐|妹妹|弟弟|主人)$", "", query).strip(" ：:，。？?!")
    if not query or re.fullmatch(r"(今天|明天|现在)?(的)?(天气|气温|会下雨)(怎么样|如何|吗)?", query):
        return "needs_detail", []
    if re.search("天气|气温|会下雨", query):
        query = f"{query} {today.isoformat()}"
    try:
        results = await asyncio.wait_for(
            provider.search(query, limit=settings.max_results), settings.timeout_seconds
        )
    except asyncio.TimeoutError:
        return "timeout", []
    except SearchClientError as exc:
        logging.getLogger(__name__).warning("web_lookup_client_error type=%s", type(exc).__name__)
        return "client_error", []
    except Exception as exc:
        logging.getLogger(__name__).warning("web_lookup_failed type=%s", type(exc).__name__)
        return "unavailable", []
    hits = [r.model_copy(update={"snippet": r.snippet[:settings.max_snippet_chars]})
            for r in results[:settings.max_results]]
    return ("ok" if hits else "empty"), hits
