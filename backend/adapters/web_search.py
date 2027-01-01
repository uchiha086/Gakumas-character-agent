"""Configurable web search adapters (keyless public fallback + HTTPS JSON ApiSearchProvider).

Holds a persistent httpx.AsyncClient pool per instance (closed via aclose() in app lifespan).
Relative dates are resolved to YYYY-MM-DD upstream in web_retriever; never uses date.today().
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
from datetime import date
from html import unescape
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from defusedxml import ElementTree

from backend.adapters.public_snippets import duckduckgo_snippets
from backend.adapters.song_index import SongIndex
from backend.engine.layer2_context_rag.public_search import related_snippet
from backend.engine.layer2_context_rag.web_retriever import extract_weather_city
from backend.engine.shared.config import WebSearchConfig
from backend.engine.shared.errors import SearchClientError
from backend.engine.shared.models import SearchHit

logger = logging.getLogger(__name__)


def _plain(text: str) -> str:
    return " ".join(re.sub(r"<[^>]*>", " ", unescape(text)).split())


def _build_client(timeout: float = 5.0) -> httpx.AsyncClient:
    """Malformed proxy env (e.g. NO_PROXY '[::1]' crashes httpx URL parsing) -> direct client."""
    try:
        return httpx.AsyncClient(timeout=timeout, follow_redirects=False)
    except httpx.InvalidURL:
        logger.warning("web_search_proxy_env_invalid_fallback_direct")
        return httpx.AsyncClient(timeout=timeout, follow_redirects=False, trust_env=False)


class PublicSearch:
    """Keyless Bing RSS + wttr.in. OpenCode-only mode also checks DuckDuckGo."""

    def __init__(
        self,
        timeout_seconds: float = 5.0,
        client: httpx.AsyncClient | None = None,
        *,
        cache_ttl_seconds: float = 0.0,
        opencode_only: bool = False,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._client = client
        self._songs = SongIndex(timeout_seconds, cache_ttl_seconds)
        self._opencode_only = opencode_only

    async def song_index(self, artist: str, utaten_id: str, jlyric_id: str) -> list[SearchHit]:
        try:
            return await self._songs.search(self._get_client(), artist, utaten_id, jlyric_id)
        except httpx.InvalidURL as exc:
            raise SearchClientError("Invalid artist directory client") from exc

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            # Public keyless lookups use direct egress: malformed host NO_PROXY (e.g. IPv6 "[::1]")
            # crashes httpx lazily on request with trust_env=True, and local proxy tunnels drop wttr.in.
            try:
                self._client = httpx.AsyncClient(
                    timeout=self._timeout_seconds, follow_redirects=False, trust_env=False
                )
            except httpx.InvalidURL:
                self._client = _build_client(self._timeout_seconds)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def search(self, query: str, *, limit: int) -> list[SearchHit]:
        try:
            client = self._get_client()
            return await self._search(client, query, limit=limit)
        except httpx.InvalidURL as exc:
            raise SearchClientError(str(exc)) from exc

    async def _search(self, client: httpx.AsyncClient, query: str, *, limit: int) -> list[SearchHit]:
        city = extract_weather_city(query)
        if city and re.search(r"天气|气温|会下雨", query):
            url = "https://wttr.in/" + quote(city, safe="")
            # Two short attempts (<= 3.3s combined) absorb transient wttr.in 5xx/connect hiccups
            # without exceeding lookup_public's outer timeout or the weather P95 budget.
            resp: httpx.Response | None = None
            for attempt, attempt_timeout in ((1, 2.2), (2, 1.1)):
                try:
                    candidate = await client.get(
                        url,
                        params={"format": "j1", "lang": "zh-cn"},
                        timeout=min(self._timeout_seconds, attempt_timeout),
                    )
                    candidate.raise_for_status()
                    resp = candidate
                    break
                except Exception as exc:
                    status_code = getattr(getattr(exc, "response", None), "status_code", None)
                    # Never retry deterministic 4xx (except 429); anyio.EndOfStream etc. retried once.
                    if (
                        status_code is not None
                        and 400 <= status_code < 500
                        and status_code != 429
                    ):
                        raise
                    if attempt == 2:
                        raise
                    logger.warning(
                        "wttr_in_transient_retry type=%s status_code=%s",
                        type(exc).__name__,
                        status_code,
                    )
            if resp is None:
                return []
            data = resp.json()
            areas = data.get("nearest_area") or []
            area_names = areas[0].get("areaName") or [] if areas and isinstance(areas[0], dict) else []
            place = area_names[0].get("value", city) if area_names and isinstance(area_names[0], dict) else city
            date_match = re.search(r"\d{4}-\d{2}-\d{2}", query)
            if not date_match:
                return []
            base_day = date.fromisoformat(date_match[0])
            # build_search_query already appends the resolved target YYYY-MM-DD via resolved_dates.
            target = base_day
            day = next((w for w in (data.get("weather") or []) if w.get("date") == target.isoformat()), None)
            if day is None:
                return []
            cur_list = data.get("current_condition") or []
            conditions = cur_list[0] if cur_list and isinstance(cur_list[0], dict) else {}
            rain = max(
                (int(h.get("chanceofrain", 0) or 0) for h in (day.get("hourly") or []) if isinstance(h, dict)),
                default=0,
            )
            desc = (
                f"{place} {day['date']} {day.get('mintempC', '')}～{day.get('maxtempC', '')}°C，"
                f"分时降雨概率最高 {rain}%"
            )
            if str(conditions.get("localObsDateTime", "")) and base_day.isoformat() in conditions.get("localObsDateTime", ""):
                desc += f"，观测 {conditions['localObsDateTime']} {conditions.get('temp_C', '')}°C"
            return [SearchHit(title=f"{city} · wttr.in", url=url, snippet=desc)]
        if re.search(r"天气|气温|会下雨", query):
            # Weather intent with placeholder/absent city: do not guess geolocation.
            return []

        if self._opencode_only:
            return await self._combined_search(client, query, limit)
        return await self._bing(client, query, limit)

    async def _combined_search(
        self, client: httpx.AsyncClient, query: str, limit: int,
    ) -> list[SearchHit]:
        # Both channels filter unrelated results before returning. Keep the first useful page
        # and cancel the other transport, including when the outer turn budget expires.
        tasks = [
            asyncio.create_task(duckduckgo_snippets(client, query, limit)),
            asyncio.create_task(self._bing(client, query, limit)),
        ]
        searched = timed_out = False
        try:
            for response in asyncio.as_completed(tasks, timeout=self._timeout_seconds):
                try:
                    hits = await response
                except (TimeoutError, httpx.TimeoutException):
                    timed_out = True
                except Exception as exc:
                    logger.warning("keyless_search_failed type=%s", type(exc).__name__)
                else:
                    if hits:
                        return hits
                    searched = True
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        if searched:
            return []
        if timed_out:
            raise TimeoutError("Public search timed out")
        raise SearchClientError("Public search unavailable")

    async def _bing(
        self, client: httpx.AsyncClient, query: str, limit: int, *, prefilter: bool = True,
    ) -> list[SearchHit]:
        endpoint = "https://www.bing.com/search" if prefilter else "https://cn.bing.com/search"
        market = {"cc": "cn"} if prefilter else {"mkt": "zh-CN"}
        response = await client.get(endpoint, params={"q": query, "format": "rss", **market})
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
                hit = SearchHit(title=title, url=link[:1000], snippet=snippet)
                if not prefilter or not self._opencode_only or related_snippet(query, hit):
                    hits.append(hit)
            if len(hits) >= limit:
                break
        return hits


class ApiSearchProvider:
    """Configurable HTTPS JSON search provider (OpenAI/Tavily/Bing-like generic JSON shape)."""

    def __init__(
        self,
        settings: WebSearchConfig,
        *,
        client: httpx.AsyncClient | None = None,
        fallback: PublicSearch | None = None,
    ) -> None:
        self._settings = settings
        self._timeout_seconds = settings.timeout_seconds
        self._client = client
        self._fallback = fallback

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = _build_client(self._timeout_seconds)
        return self._client

    async def aclose(self) -> None:
        try:
            if self._client is not None:
                await self._client.aclose()
        finally:
            self._client = None
            if self._fallback is not None:
                await self._fallback.aclose()

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self._settings.api_key_env:
            key = os.environ.get(self._settings.api_key_env, "").strip()
            if key:
                headers[self._settings.api_key_header] = f"{self._settings.api_key_prefix}{key}"
        return headers

    async def search(self, query: str, *, limit: int) -> list[SearchHit]:
        try:
            hits = await self._call_api(query, limit=limit)
            if hits or self._fallback is None:
                return hits
        except (httpx.HTTPError, SearchClientError, ValueError) as exc:
            if self._fallback is None:
                raise SearchClientError(f"{type(exc).__name__}: {exc}") from exc
            logger.warning("api_search_fallback_public type=%s", type(exc).__name__)
        return await self._fallback.search(query, limit=limit)

    async def _call_api(self, query: str, *, limit: int) -> list[SearchHit]:
        if not self._settings.endpoint:
            raise SearchClientError("web_search.provider='api' requires web_search.endpoint")
        client = self._get_client()
        headers = self._headers()
        if self._settings.http_method.upper() == "POST":
            body: dict[str, Any] = {
                self._settings.query_field: query,
                "max_results": limit,
                "limit": limit,
            }
            resp = await client.post(self._settings.endpoint, json=body, headers=headers)
        else:
            resp = await client.get(
                self._settings.endpoint,
                params={self._settings.query_field: query, "limit": limit},
                headers=headers,
            )
        resp.raise_for_status()
        data = resp.json()
        items: Any = data
        if self._settings.results_path:
            for part in self._settings.results_path.split("."):
                if not part:
                    continue
                items = items.get(part, []) if isinstance(items, dict) else []
        if not isinstance(items, list):
            return []
        hits: list[SearchHit] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            title = _plain(str(it.get("title", "") or it.get("name", "")))[:120]
            url = str(it.get("url", "") or it.get("link", ""))[:1000]
            snippet_raw = str(
                it.get(self._settings.snippet_field)
                or it.get("snippet")
                or it.get("content")
                or it.get("description")
                or ""
            )
            snippet = _plain(snippet_raw)[: self._settings.max_snippet_chars]
            if title and snippet and url:
                hits.append(SearchHit(title=title, url=url, snippet=snippet))
            if len(hits) >= limit:
                break
        return hits
