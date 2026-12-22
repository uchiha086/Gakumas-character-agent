"""Keyless public search. Only fixed HTTPS endpoints; never visit returned links."""
from __future__ import annotations

import logging
import re
from datetime import date, timedelta
from html import unescape
from urllib.parse import quote, urlsplit

import httpx
from defusedxml import ElementTree

from backend.engine.shared.errors import SearchClientError
from backend.engine.shared.models import SearchHit


def _plain(text: str) -> str:
    return " ".join(re.sub(r"<[^>]*>", " ", unescape(text)).split())


def _build_client() -> httpx.AsyncClient:
    """Malformed proxy env (e.g. NO_PROXY '[::1]' crashes httpx URL parsing) -> direct client."""
    try:
        return httpx.AsyncClient(timeout=5, follow_redirects=False)
    except httpx.InvalidURL:
        logging.getLogger(__name__).warning("web_search_proxy_env_invalid_fallback_direct")
        return httpx.AsyncClient(timeout=5, follow_redirects=False, trust_env=False)


class PublicSearch:
    async def search(self, query: str, *, limit: int) -> list[SearchHit]:
        try:
            return await self._search(query, limit=limit)
        except httpx.InvalidURL as exc:
            raise SearchClientError(str(exc)) from exc

    async def _search(self, query: str, *, limit: int) -> list[SearchHit]:
        async with _build_client() as client:
            city = re.search(
                r"(?:^|查一下|搜一下|查查|查|看看|今天|明天)([\u4e00-\u9fffA-Za-z]{2,12}?)"
                r"(?:今天|明天|现在)?(?:的)?(?:天气|气温|会下雨)", query
            )
            if city:
                name = re.sub(r"^(?:帮我|请|联网|搜一下|查一下|查查|查询|查|看看|今天|明天|现在)+",
                              "", city[1])
                if not name or name in {"这边", "这里", "当地", "现在"}:
                    return []
                url = "https://wttr.in/" + quote(name, safe="")
                resp = await client.get(url, params={"format": "j1", "lang": "zh-cn"})
                resp.raise_for_status()
                data = resp.json()
                place = data["nearest_area"][0]["areaName"][0]["value"]
                date_match = re.search(r"\d{4}-\d{2}-\d{2}", query)
                target = (date.fromisoformat(date_match[0]) if date_match else date.today()) + timedelta(
                    days=int("明天" in query))
                day = next((w for w in data["weather"] if w["date"] == target.isoformat()), None)
                if day is None:
                    return []
                conditions = data["current_condition"][0]
                rain = max(int(h["chanceofrain"]) for h in day["hourly"])
                desc = (f"{place} {day['date']} {day['mintempC']}～{day['maxtempC']}°C，"
                        f"分时降雨概率最高 {rain}%")
                if target.isoformat() in conditions.get("localObsDateTime", ""):
                    desc += f"，观测 {conditions['localObsDateTime']} {conditions['temp_C']}°C"
                return [SearchHit(title=f"{name} · wttr.in", url=url, snippet=desc)]
            response = await client.get("https://www.bing.com/search",
                                        params={"q": query, "format": "rss", "cc": "cn"})
            response.raise_for_status()
            hits: list[SearchHit] = []
            for item in ElementTree.fromstring(response.content).iter("item"):
                link = item.findtext("link", "").strip()
                parts = urlsplit(link)
                if not parts.hostname or parts.scheme not in {"http", "https"}:
                    continue
                title = _plain(item.findtext("title", ""))[:120]
                snippet = _plain(item.findtext("description", ""))
                if title and snippet and all(hit.url != link for hit in hits):
                    hits.append(SearchHit(title=title, url=link[:1000], snippet=snippet))
                if len(hits) >= limit:
                    break
            return hits
