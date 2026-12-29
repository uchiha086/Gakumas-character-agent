"""Per-instance channels for the explicit search modes. No model or conversation data here."""

from __future__ import annotations

import asyncio
import copy
import re
import time
from collections import OrderedDict
from datetime import date

import httpx

from backend.adapters.ds_web_api import DeepSeekToolError, DeepSeekWebAPI, safe_page_url
from backend.adapters.public_snippets import duckduckgo_snippets
from backend.adapters.web_search import PublicSearch
from backend.engine.shared.config import WebSearchConfig
from backend.engine.shared.fusion import SearchBatch
from backend.engine.shared.models import SearchHit


class FusionSearch(PublicSearch):
    """Keep the official credential completely separate from public HTTP clients."""

    def __init__(
        self, ws: WebSearchConfig, *, api_key: str = "", public_client: httpx.AsyncClient | None = None,
        official: DeepSeekWebAPI | None = None,
    ) -> None:
        super().__init__(ws.timeout_seconds, client=public_client, opencode_only=True,
                         cache_ttl_seconds=ws.research_cache_ttl_seconds)
        self._settings = ws.model_copy(deep=True)
        self._opt = self._settings.fusion
        self._closed = False
        self._owns_public = public_client is None
        self._official = None
        if ws._strategy in {"official", "fusion", "deep"}:
            self._official = official or (DeepSeekWebAPI(
                api_key, timeout_seconds=ws.fusion.per_channel_seconds,
            ) if api_key else None)
        self._cache: OrderedDict[tuple[str, str, int], tuple[float, SearchBatch]] = OrderedDict()
        self._failures = 0
        self._until = 0.0
        self._probing = False

    async def aclose(self) -> None:
        self._closed = True
        self._cache.clear()
        if self._official:
            await self._official.aclose()
        if self._owns_public:
            await super().aclose()

    async def search(self, query: str, *, limit: int) -> list[SearchHit]:
        if self._closed:
            return []
        if re.search("天气|气温|会下雨", query):
            return await super().search(query, limit=limit)
        from backend.engine.layer2_context_rag.fusion_research import investigate

        result = await investigate(query, self._settings, self, today=date.today())
        return result.brief.sources[:limit]

    async def read(self, url: str) -> tuple[str, str]:
        clean = safe_page_url(url)
        if not clean:
            return "unsafe_url", ""
        page = await self.lookup("fetch", clean, limit=1)
        return "cached" if page.cached and page.status == "ok" else page.status, page.bodies.get(clean, "")

    async def lookup(self, channel: str, query: str, *, limit: int) -> SearchBatch:
        if self._closed or not self._settings.enabled:
            return SearchBatch("disabled")
        paid = channel in {"deepseek", "fetch"}
        if paid and self._official is None:
            return SearchBatch("no_key")
        if not paid and self._settings._strategy == "official":
            return SearchBatch("disabled")
        limit = min(self._opt.candidates, max(1, limit))
        key = (channel, query, limit)
        now = time.monotonic()
        entry = self._cache.get(key)
        if entry and entry[0] > now:
            self._cache.move_to_end(key)
            cached = copy.deepcopy(entry[1])
            cached.cached = True
            return cached
        probe = paid and bool(self._until)
        if probe and (self._until > now or self._probing):
            return SearchBatch("circuit_open")
        if probe:
            self._probing = True
        try:
            async with asyncio.timeout(self._opt.per_channel_seconds):
                batch = await self._lookup(channel, query, limit)
        except (TimeoutError, httpx.TimeoutException):
            batch = SearchBatch("timeout")
        except DeepSeekToolError as exc:
            batch = SearchBatch(exc.code)
        except Exception:
            batch = SearchBatch("unavailable")
        finally:
            if probe:
                self._probing = False
        if paid:
            if batch.status in {"auth", "quota", "rate_limit"}:
                self._until = time.monotonic() + self._opt.cooldown_seconds
            elif batch.status in {"network", "unavailable", "timeout", "bad_payload"}:
                self._failures += 1
                if probe or self._failures >= self._opt.circuit_failures:
                    self._until = time.monotonic() + self._opt.cooldown_seconds
            elif batch.status in {"ok", "empty"} and (probe or not self._until):
                self._failures = 0
                self._until = 0
        ttl = self._settings.research_cache_ttl_seconds
        # A blocked or missing page should not be re-fetched on every follow-up. Keep
        # this short and URL-local. A timeout or gateway failure is not a dead page.
        unavailable_page = channel == "fetch" and batch.status in {"not_found", "policy"}
        if unavailable_page:
            ttl = min(ttl, self._opt.cooldown_seconds)
        if (batch.status == "ok" or unavailable_page) and self._opt.cache_entries and ttl:
            self._cache[key] = (time.monotonic() + ttl, copy.deepcopy(batch))
            self._cache.move_to_end(key)
            while len(self._cache) > self._opt.cache_entries:
                self._cache.popitem(last=False)
        return batch

    async def _lookup(self, channel: str, query: str, limit: int) -> SearchBatch:
        if channel == "deepseek" and self._official:
            raw = await self._official.search(query, limit=limit, need_content=True)
        elif channel == "fetch" and self._official:
            content = await self._official.fetch(query)
            return SearchBatch("ok" if content else "empty", bodies={query: content})
        elif channel == "bing":
            raw = await self._bing(self._get_client(), query, limit, prefilter=False)
        elif channel == "duckduckgo":
            raw = await duckduckgo_snippets(self._get_client(), query, limit, prefilter=False)
        else:
            return SearchBatch("disabled")
        hits: list[SearchHit] = []
        bodies: dict[str, str] = {}
        for item in raw:
            url = safe_page_url(item.url)
            if not url:
                continue
            hits.append(SearchHit(url=url, title=item.title[:160], snippet=item.snippet[:1000]))
            if content := getattr(item, "content", ""):
                bodies[url] = content
        return SearchBatch("ok" if hits else "empty", hits, bodies)
