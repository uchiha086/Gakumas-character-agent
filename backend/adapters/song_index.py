"""Read public artist directories only. Song links are identifiers, never fetch targets."""
from __future__ import annotations

import asyncio
import re
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from html.parser import HTMLParser

import httpx

from backend.engine.shared.errors import SearchClientError
from backend.engine.shared.models import SearchHit

_SOURCES = {
    "UtaTen": ("https://utaten.com", "の歌詞一覧｜歌詞検索サイト【UtaTen】"),
    "J-Lyric": ("https://j-lyric.net", " 歌詞リスト"),
}
_MAX_BYTES = 512 * 1024
_MAX_ENTRIES = 64


class SongIndexHits(list[SearchHit]):
    """An empty or partially refreshed response must not be counted as a cache-only hit."""

    cache_hit = False


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


class _Directory(HTMLParser):
    """Accept only direct title anchors in a matching artist's song list."""

    def __init__(self, site: str, artist_id: str) -> None:
        super().__init__()
        self.site = site
        self.path = re.compile(r"/lyric/[a-z]{2}[0-9]{8}/" if site == "UtaTen"
                               else rf"/artist/{artist_id}/l[0-9a-f]{{6}}\.html")
        self.in_title = self.in_row = False
        self.titles: list[str] = []
        self.link = ""
        self.name = ""
        self.hits: dict[str, SearchHit] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.link = ""  # reject embedded markup inside a title link
        if tag == "title":
            self.in_title = True
            self.titles.append("")
        if tag == "p":
            marker = "searchResult__title" if self.site == "UtaTen" else "ttl"
            self.in_row = marker in (dict(attrs).get("class") or "").split()
        if tag == "a" and self.in_row:
            path = dict(attrs).get("href") or ""
            if self.path.fullmatch(path):
                self.link = _SOURCES[self.site][0] + path
                self.name = ""

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.titles[-1] += data
        elif self.link:
            self.name += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
        if tag == "p":
            self.in_row = False
        if tag == "a" and self.link:
            title = self.name.strip()
            if 0 < len(title) <= 120 and not re.search(r"[<>\x00-\x1f]|://", title):
                self.hits[self.link] = SearchHit(title=title, url=self.link, snippet=self.site)
        self.link = ""

    def verified(self, artist: str) -> tuple[SearchHit, ...]:
        expected = _normalize(artist + _SOURCES[self.site][1])
        if len(self.titles) != 1 or _normalize(self.titles[0]) != expected:
            return ()
        return tuple(self.hits.values())


@dataclass
class _Pending:
    task: asyncio.Task[tuple[SearchHit, ...]]
    waiters: int = 0


class SongIndex:
    """Successful lists expire independently so one outage cannot poison the other cache."""

    def __init__(self, timeout: float, ttl: float) -> None:
        self.timeout, self.ttl = timeout, ttl
        self.cache: OrderedDict[tuple[str, str], tuple[float, tuple[SearchHit, ...]]] = OrderedDict()
        self._pending: dict[tuple[str, str], _Pending] = {}

    async def _read(
        self, client: httpx.AsyncClient, artist: str, site: str, artist_id: str,
    ) -> tuple[tuple[SearchHit, ...], bool]:
        path = (f"/artist/lyric/{artist_id}?sort=release_date_asc" if site == "UtaTen"
                else f"/artist/{artist_id}/")
        url = _SOURCES[site][0] + path
        key = (url, artist)
        cached = self.cache.pop(key, None)
        if cached and time.monotonic() < cached[0]:
            self.cache[key] = cached
            return cached[1], True
        # A cancelled caller must not cancel the same directory fetch used by another chat.
        pending = self._pending.get(key)
        if pending is None:
            pending = _Pending(asyncio.create_task(self._fetch(client, key, site, artist_id)))
            self._pending[key] = pending
        pending.waiters += 1
        try:
            return await asyncio.shield(pending.task), False
        finally:
            pending.waiters -= 1
            if not pending.waiters:
                del self._pending[key]
                if not pending.task.done():
                    pending.task.cancel()
                    await asyncio.gather(pending.task, return_exceptions=True)

    async def _fetch(
        self, client: httpx.AsyncClient, key: tuple[str, str], site: str, artist_id: str,
    ) -> tuple[SearchHit, ...]:
        url, artist = key
        # Leave room for the outer turn deadline to return results from the faster directory.
        async with asyncio.timeout(self.timeout * 0.9):
            async with client.stream("GET", url, follow_redirects=False) as response:
                response.raise_for_status()
                if response.status_code != 200 or str(response.url) != url:
                    return ()
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > _MAX_BYTES:
                        return ()
                    body.extend(chunk)
        page = _Directory(site, artist_id)
        page.feed(body.decode("utf-8"))
        page.close()
        hits = page.verified(artist)
        if hits and self.ttl > 0:
            self.cache[key] = time.monotonic() + self.ttl, hits
            if len(self.cache) > _MAX_ENTRIES:
                self.cache.popitem(last=False)
        return hits

    async def search(
        self, client: httpx.AsyncClient, artist: str, utaten_id: str, jlyric_id: str,
    ) -> SongIndexHits:
        results = SongIndexHits()
        if (not isinstance(artist, str) or not artist.strip() or len(artist) > 96
                or not isinstance(utaten_id, str) or not isinstance(jlyric_id, str)
                or not re.fullmatch(r"[1-9][0-9]{0,8}", utaten_id)
                or not re.fullmatch(r"a[0-9a-f]{6}", jlyric_id)):
            return results
        pages = await asyncio.gather(
            self._read(client, artist, "UtaTen", utaten_id),
            self._read(client, artist, "J-Lyric", jlyric_id),
            return_exceptions=True,
        )
        cached = 0
        failures = 0
        for page in pages:
            if isinstance(page, (TimeoutError, httpx.HTTPError, UnicodeError, ValueError)):
                failures += 1
            elif isinstance(page, BaseException):
                raise page
            else:
                hits, reused = page
                cached += int(reused)
                results.extend(hit.model_copy() for hit in hits)
        if failures == len(pages):
            raise SearchClientError("Artist directories unavailable")
        results.cache_hit = cached == len(pages)
        return results
