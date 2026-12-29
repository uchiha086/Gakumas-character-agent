"""Only synthetic directory pages and HTTP transports, never lyrics or song downloads."""
from __future__ import annotations

import asyncio

import httpx
import pytest
from backend.adapters.search_factory import build_web_search
from backend.adapters.song_index import SongIndexHits
from backend.adapters.web_search import ApiSearchProvider, PublicSearch
from backend.engine.shared.config import WebSearchConfig
from backend.engine.shared.errors import SearchClientError

_ARTIST = "架空歌手(役名)"
_ARGS = (_ARTIST, "12345", "a012abc")
_A = "https://utaten.com/artist/lyric/12345?sort=release_date_asc"
_B = "https://j-lyric.net/artist/a012abc/"
_PAGES = {
    _A: f"""<title>{_ARTIST}の歌詞一覧｜歌詞検索サイト【UtaTen】</title>
        <a href="/lyric/aa11111111/">Other list</a>
        <p class="searchResult__title"><h3><a href="/lyric/hw24060101/">Title A</a></h3></p>
        <p class="searchResult__title"><h3><a href="/lyric/hw24060102/">Title B!</a></h3></p>
        <p class="searchResult__title"><a href="//other.test/lyric/ab01234567/">Invalid host</a></p>
        <p class="searchResult__title"><a href="/lyric/ab01234567/?redirect=1">Invalid path</a></p>
        <script>do not retain any body text</script>""",
    _B: f"""<title>{_ARTIST} 歌詞リスト</title>
        <p class="ttl"><a href="/artist/a012abc/l060abc.html">Title A</a></p>
        <p class="ttl"><a href="/artist/a012abc/l060abd.html">Title B！</a></p>
        <p class="ttl"><a href="/artist/a111111/l000000.html">Wrong artist</a></p>
        <p class="ttl"><a href="/artist/a012abc/l123456.html"><i>Invalid markup</i></a></p>
        <p class="ttl"><a href="/artist/a012abc/l234567.html">&lt;html&gt;</a></p>""",
}


def test_factory_ttl_and_api_boundary():
    cfg = WebSearchConfig(research_cache_ttl_seconds=54)
    search = build_web_search(cfg)
    assert isinstance(search, PublicSearch)
    assert search._songs.ttl == 54
    cfg.provider = "api"
    other = build_web_search(cfg)
    assert isinstance(other, ApiSearchProvider) and not hasattr(other, "song_index")
    cfg.enabled = False
    assert build_web_search(cfg) is None


@pytest.mark.asyncio
async def test_index_only_returns_checked_directory_metadata_and_caches_copies():
    requests = []

    def respond(request: httpx.Request):
        assert request.method == "GET" and not request.content
        requests.append(str(request.url))
        return httpx.Response(200, text=_PAGES[str(request.url)])

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        public = PublicSearch(client=client, cache_ttl_seconds=600)
        hits = await public.song_index(*_ARGS)
        assert isinstance(hits, SongIndexHits) and not hits.cache_hit
        assert [(h.title, h.url, h.snippet) for h in hits] == [
            ("Title A", "https://utaten.com/lyric/hw24060101/", "UtaTen"),
            ("Title B!", "https://utaten.com/lyric/hw24060102/", "UtaTen"),
            ("Title A", "https://j-lyric.net/artist/a012abc/l060abc.html", "J-Lyric"),
            ("Title B！", "https://j-lyric.net/artist/a012abc/l060abd.html", "J-Lyric"),
        ]
        hits[0].title = "caller mutation"
        cached = await public.song_index(*_ARGS)
        assert isinstance(cached, SongIndexHits) and cached.cache_hit
        assert cached[0].title == "Title A"
        assert sorted(requests) == sorted(_PAGES)
        # A substring of a verified artist name does not qualify, even with the same IDs.
        assert not await public.song_index("架空歌手", "12345", "a012abc")
        assert not await public.song_index("架空歌手", "12345", "a012abc")
        assert len(requests) == 6


@pytest.mark.asyncio
async def test_four_chats_share_requests_even_when_first_caller_cancels():
    opened, release = asyncio.Event(), asyncio.Event()
    requests = []

    async def respond(request: httpx.Request):
        requests.append(str(request.url))
        if len(requests) == 2:
            opened.set()
        await release.wait()
        return httpx.Response(200, text=_PAGES[str(request.url)])

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        search = PublicSearch(client=client, cache_ttl_seconds=60)
        tasks = [asyncio.create_task(search.song_index(*_ARGS)) for _ in range(4)]
        await asyncio.wait_for(opened.wait(), timeout=1)
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        release.set()
        lists = await asyncio.gather(*tasks[1:])
        assert all(isinstance(v, SongIndexHits) and not v.cache_hit and len(v) == 4 for v in lists)
        lists[0][0].title = "mutation"
        assert lists[1][0].title == "Title A"
        cached = await search.song_index(*_ARGS)
        assert isinstance(cached, SongIndexHits) and cached.cache_hit
        assert sorted(requests) == sorted(_PAGES)
        assert not search._songs._pending


@pytest.mark.asyncio
async def test_last_cancellation_drains_both_transports_and_allows_retry():
    opened = asyncio.Event()
    requests, closed = [], []

    async def respond(request: httpx.Request):
        url = str(request.url)
        requests.append(url)
        if len(requests) <= 2:
            if len(requests) == 2:
                opened.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                closed.append(url)
        return httpx.Response(200, text=_PAGES[url])

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        search = PublicSearch(client=client, cache_ttl_seconds=60)
        tasks = [asyncio.create_task(search.song_index(*_ARGS)) for _ in range(2)]
        await asyncio.wait_for(opened.wait(), timeout=1)
        for task in tasks:
            task.cancel()
        stopped = await asyncio.gather(*tasks, return_exceptions=True)
        assert all(isinstance(exc, asyncio.CancelledError) for exc in stopped)
        assert not search._songs._pending and not search._songs.cache
        assert sorted(closed) == sorted(_PAGES)
        assert len(await search.song_index(*_ARGS)) == 4 and len(requests) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [
    ("", "12345", "a012abc"), (_ARTIST, "123/45", "a012abc"),
    (_ARTIST, 12345, "a012abc"), (_ARTIST, "12345", "a012abc#"),
    (_ARTIST, "１２３４５", "a012abc"), (_ARTIST, "12345", None),
])
async def test_invalid_artist_keys_send_nothing(args):
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda _: pytest.fail("unexpected request")
    )) as client:
        assert not await PublicSearch(client=client).song_index(*args)


@pytest.mark.asyncio
async def test_timeout_retains_the_other_directory_and_retries_only_failed_source():
    requests = []

    async def respond(request: httpx.Request):
        url = str(request.url)
        requests.append(url)
        if url == _A and requests.count(url) == 1:
            await asyncio.Event().wait()
        return httpx.Response(200, text=_PAGES[url])

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        search = PublicSearch(client=client, timeout_seconds=0.1, cache_ttl_seconds=100)
        partial = await search.song_index(*_ARGS)
        assert isinstance(partial, SongIndexHits) and not partial.cache_hit
        assert [h.snippet for h in partial] == ["J-Lyric", "J-Lyric"]
        fresh = await search.song_index(*_ARGS)
        assert isinstance(fresh, SongIndexHits) and not fresh.cache_hit and len(fresh) == 4
        assert requests.count(_A) == 2 and requests.count(_B) == 1


@pytest.mark.asyncio
async def test_no_redirects_or_error_cache_and_zero_ttl():
    requests = []

    def respond(request: httpx.Request):
        url = str(request.url)
        assert url in _PAGES
        requests.append(url)
        if len(requests) <= 2:
            return httpx.Response(302, headers={"Location": "https://elsewhere.invalid/"})
        return httpx.Response(200, text=_PAGES[url])

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), follow_redirects=True) as client:
        search = PublicSearch(client=client, cache_ttl_seconds=0)
        with pytest.raises(SearchClientError):
            await search.song_index(*_ARGS)
        for _ in range(2):
            assert len(await search.song_index(*_ARGS)) == 4
        assert len(requests) == 6
