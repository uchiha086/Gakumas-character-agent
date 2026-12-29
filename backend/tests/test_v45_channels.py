"""Exercise v4.5 channels, cache and circuit with real parsers and two isolated fake HTTP transports."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from backend.adapters.ds_web_api import DeepSeekWebAPI
from backend.adapters.fusion_search import FusionSearch
from backend.engine.shared.config import SearchStrategy, WebSearchConfig

pytestmark = pytest.mark.asyncio
_TOKEN = "mock-ds-1234"
_QUERY = "Python 编程语言"
_PAGE = "https://docs.python.org/3/"
_API = "api.deepseek.com"
_BING = "cn.bing.com"
_DDG = "html.duckduckgo.com"


class _Traffic:
    def __init__(self) -> None:
        self.clock = 50.0
        self.calls: list[httpx.Request] = []
        self.status: dict[str, int] = {}
        self.stalled: set[str] = set()
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled: set[str] = set()

    async def _record(self, req: httpx.Request) -> str:
        self.calls.append(req)
        host = req.url.host
        if host in self.stalled:
            self.started.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled.add(host)
                raise
        return host

    async def official(self, req: httpx.Request) -> httpx.Response:
        host = await self._record(req)
        if status := self.status.get(host):
            return httpx.Response(status, json={"error": {"message": _TOKEN}})
        if req.url.path.endswith("/fetch"):
            return httpx.Response(200, json={"content": "Python fetched **article**"})
        return httpx.Response(200, json={"type": "text", "results": [{
            "title": "Python docs", "url": _PAGE + "?utm_source=foo#frag",
            "snippet": "Python short", "summary": "Python search abstract", "content": "Python full text",
        }]})

    async def public(self, req: httpx.Request) -> httpx.Response:
        host = await self._record(req)
        if status := self.status.get(host):
            return httpx.Response(status, text="unavailable")
        if host == _DDG:
            contents = "".join(
                f'<a class="result__a" href="{u}">Python DDG</a>'
                f'<a class="result__snippet" href="{u}">DDG summary</a>'
                for u in ("https://duck.example.org/python?spm=foo", "http://127.0.0.1/private")
            )
            return httpx.Response(200, text=contents)
        xml = "".join(
            f"<item><title>Python Bing</title><link>{u}</link><description>Bing summary</description></item>"
            for u in ("https://bing.example.org/python?utm_medium=foo", "https://office.local/manual")
        )
        return httpx.Response(200, text=f"<rss><channel>{xml}</channel></rss>")

    @property
    def counts(self) -> Counter[str]:
        return Counter(req.url.host for req in self.calls)


@asynccontextmanager
async def channels(
    mode: SearchStrategy = "fusion", *, configured: bool = True, enabled: bool = True,
    cache_entries: int = 5, ttl: float = 20, timeout: float = 2,
) -> AsyncIterator[tuple[FusionSearch, _Traffic]]:
    traffic = _Traffic()
    cfg = WebSearchConfig(enabled=enabled, research_cache_ttl_seconds=ttl)
    cfg._strategy = mode
    cfg.fusion.per_channel_seconds = timeout
    cfg.fusion.candidates = 3
    cfg.fusion.cooldown_seconds = 30
    cfg.fusion.circuit_failures = 2
    cfg.fusion.cache_entries = cache_entries
    # Patch only the adapter clock. asyncio's scheduling and transport deadlines remain real.
    fake_clock = SimpleNamespace(monotonic=lambda: traffic.clock)
    with patch("backend.adapters.fusion_search.time", fake_clock):
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(traffic.public), trust_env=False) as public,
            httpx.AsyncClient(transport=httpx.MockTransport(traffic.official), trust_env=False) as official,
        ):
            ds = DeepSeekWebAPI(_TOKEN, client=official) if configured else None
            provider = FusionSearch(cfg, public_client=public, official=ds)
            try:
                yield provider, traffic
            finally:
                await provider.aclose()


@pytest.mark.parametrize("mode", ["fusion", "deep"])
async def test_channels_have_distinct_payloads_and_never_forward_auth_to_free_hosts(mode: SearchStrategy) -> None:
    async with channels(mode) as (api, traffic):
        ds, bing, ddg = await asyncio.gather(
            *(api.lookup(channel, _QUERY, limit=100) for channel in ("deepseek", "bing", "duckduckgo"))
        )
        assert ds.status == bing.status == ddg.status == "ok"
        assert ds.bodies == {_PAGE: "Python full text"}
        assert ds.hits[0].model_dump() == {
            "title": "Python docs", "url": _PAGE, "snippet": "Python search abstract",
        }
        assert not bing.bodies and not ddg.bodies
        assert [hit.url for hit in bing.hits] == ["https://bing.example.org/python"]
        assert [hit.url for hit in ddg.hits] == ["https://duck.example.org/python"]
        status, body = await api.read(ddg.hits[0].url)
        assert status == "ok" and "Python fetched" in body
        assert traffic.counts == {_API: 2, _BING: 1, _DDG: 1}
        for req in traffic.calls:
            assert req.url.scheme == "https"
            if req.url.host == _API:
                assert req.method == "POST" and req.headers["authorization"] == "Bearer " + _TOKEN
                expected = {
                    "/v1/tools/search": {
                        "type": "text", "count": 3, "query": _QUERY, "need_content": True,
                    },
                    "/v1/tools/fetch": {"url": ddg.hits[0].url},
                }
                assert json.loads(req.content) == expected[req.url.path]
            else:
                assert req.method == "GET" and req.url.params["q"] == _QUERY
                assert req.url.host in {_BING, _DDG} and not req.content
                assert "authorization" not in req.headers and "x-api-key" not in req.headers
                assert _TOKEN not in (str(req.url) + str(req.headers))


@pytest.mark.parametrize(("mode", "configured", "enabled", "ds_status", "public_status"), [
    ("free", True, True, "no_key", "ok"),
    ("official", True, True, "ok", "disabled"),
    ("official", False, True, "no_key", "disabled"),
    ("fusion", False, True, "no_key", "ok"),
    ("deep", False, True, "no_key", "ok"),
    ("fusion", True, False, "disabled", "disabled"),
])
async def test_modes_enforce_per_provider_access_prior_to_network(
    mode: SearchStrategy, configured: bool, enabled: bool, ds_status: str, public_status: str,
) -> None:
    async with channels(mode, configured=configured, enabled=enabled) as (api, traffic):
        assert (await api.lookup("deepseek", _QUERY, limit=2)).status == ds_status
        assert (await api.read(_PAGE))[0] == ds_status
        assert (await api.lookup("bing", _QUERY, limit=2)).status == public_status
        assert (await api.lookup("duckduckgo", _QUERY, limit=2)).status == public_status
        assert (await api.lookup("unsupported", _QUERY, limit=2)).status == "disabled"
        assert traffic.counts[_API] == (2 if ds_status == "ok" else 0)
        assert traffic.counts[_BING] == traffic.counts[_DDG] == int(public_status == "ok")


async def test_cache_keeps_queries_limits_bodies_channels_and_instances_isolated() -> None:
    async with channels(ttl=10) as (api, traffic):
        original = await api.lookup("deepseek", _QUERY, limit=100)
        original.hits[0].title = "modified"
        original.bodies.clear()
        copied = await api.lookup("deepseek", _QUERY, limit=3)
        assert copied.cached and copied.hits[0].title == "Python docs"
        assert copied.bodies == {_PAGE: "Python full text"}
        assert not (await api.lookup("deepseek", _QUERY, limit=2)).cached
        assert not (await api.lookup("deepseek", "Python history", limit=3)).cached
        assert not (await api.lookup("bing", _QUERY, limit=3)).cached
        assert traffic.counts == {_API: 3, _BING: 1}
        assert (await api.read(_PAGE + "?utm_source=bar"))[0] == "ok"
        assert (await api.read(_PAGE + "#section"))[0] == "cached"
        assert traffic.counts[_API] == 4
        traffic.clock += 10
        assert not (await api.lookup("deepseek", _QUERY, limit=3)).cached
        assert (await api.read(_PAGE))[0] == "ok"
        assert traffic.counts[_API] == 6
    async with channels() as (next_api, other):
        assert not (await next_api.lookup("deepseek", _QUERY, limit=3)).cached
        assert other.counts == {_API: 1}


@pytest.mark.parametrize(("code", "reason"), [(404, "not_found"), (403, "policy")])
async def test_unreadable_page_has_short_url_local_cooldown(code: int, reason: str) -> None:
    async with channels(ttl=600) as (api, traffic):
        traffic.status[_API] = code
        assert await api.read(_PAGE) == (reason, "")
        traffic.status.clear()
        assert await api.read(_PAGE + "#ignored") == (reason, "")
        assert traffic.counts[_API] == 1
        assert (await api.lookup("deepseek", _QUERY, limit=3)).status == "ok"
        traffic.clock += 30
        assert (await api.read(_PAGE))[0] == "ok"
        assert traffic.counts[_API] == 3


@pytest.mark.parametrize(("size", "ttl"), [(2, 0), (0, 15), (2, 15)])
async def test_cache_can_be_disabled_and_evicts_least_recently_used(size: int, ttl: int) -> None:
    async with channels(cache_entries=size, ttl=ttl) as (api, traffic):
        results = [await api.lookup("bing", q, limit=1) for q in ("One", "Two", "One", "Three", "Two")]
        assert [r.cached for r in results] == [False, False, bool(size and ttl), False, False]
        assert traffic.counts[_BING] == (4 if size and ttl else 5)


@pytest.mark.parametrize(("status", "reason"), [
    (401, "auth"), (402, "quota"), (429, "rate_limit"),
])
async def test_official_failure_opens_only_paid_circuit_then_a_single_probe(
    status: int, reason: str,
) -> None:
    async with channels() as (api, traffic):
        traffic.status[_API] = status
        failure = await api.lookup("deepseek", _QUERY, limit=2)
        assert failure.status == reason and _TOKEN not in repr(failure)
        traffic.clock += 29
        assert await api.read(_PAGE) == ("circuit_open", "")
        assert (await api.lookup("duckduckgo", _QUERY, limit=2)).status == "ok"
        assert traffic.counts == {_API: 1, _DDG: 1}
        traffic.clock += 1
        traffic.status.clear()
        traffic.stalled.add(_API)
        probe = asyncio.create_task(api.lookup("deepseek", _QUERY, limit=2))
        await asyncio.wait_for(traffic.started.wait(), 1)
        try:
            assert await api.read(_PAGE) == ("circuit_open", "")
            assert (await api.lookup("deepseek", "other", limit=1)).status == "circuit_open"
            assert traffic.counts[_API] == 2
        finally:
            traffic.release.set()
        recovered = await probe
        assert recovered.status == "ok" and not recovered.cached
        assert (await api.read(_PAGE))[0] == "ok" and traffic.counts[_API] == 3


async def test_transient_threshold_recovery_and_free_failure_are_independent() -> None:
    async with channels() as (api, traffic):
        traffic.status[_BING] = 502
        for _ in range(3):
            assert (await api.lookup("bing", _QUERY, limit=1)).status == "unavailable"
        traffic.status[_API] = 503
        assert (await api.lookup("deepseek", _QUERY, limit=2)).status == "unavailable"
        assert (await api.read(_PAGE))[0] == "unavailable"
        assert (await api.read(_PAGE))[0] == "circuit_open"
        traffic.clock += 30
        assert (await api.read(_PAGE))[0] == "unavailable"
        traffic.clock += 29
        assert (await api.lookup("deepseek", _QUERY, limit=2)).status == "circuit_open"
        traffic.clock += 1
        traffic.status.clear()
        assert (await api.read(_PAGE))[0] == "ok"
        assert (await api.lookup("bing", _QUERY, limit=1)).status == "ok"
        assert traffic.counts == {_API: 4, _BING: 4}


async def test_deadline_cancels_both_types_of_http_call_without_waiting_for_the_other() -> None:
    async with channels(timeout=0.08) as (api, traffic):
        traffic.stalled.update({_API, _DDG})
        async with asyncio.timeout(2):
            ds, ddg, bing = await asyncio.gather(
                api.lookup("deepseek", _QUERY, limit=2),
                api.lookup("duckduckgo", _QUERY, limit=2),
                api.lookup("bing", _QUERY, limit=2),
            )
        assert ds.status == ddg.status == "timeout" and bing.status == "ok"
        assert traffic.cancelled == {_API, _DDG}
        traffic.stalled.clear()
        assert (await api.lookup("deepseek", _QUERY, limit=2)).status == "ok"
        assert (await api.lookup("duckduckgo", _QUERY, limit=2)).status == "ok"
        assert traffic.counts == {_API: 2, _DDG: 2, _BING: 1}


async def test_cancelled_probe_releases_probe_slot_without_poisoning_cache() -> None:
    async with channels() as (api, traffic):
        traffic.status[_API] = 429
        assert (await api.read(_PAGE))[0] == "rate_limit"
        traffic.status.clear()
        traffic.clock += 30
        traffic.stalled.add(_API)
        probe = asyncio.create_task(api.read(_PAGE))
        await asyncio.wait_for(traffic.started.wait(), 1)
        probe.cancel()
        with pytest.raises(asyncio.CancelledError):
            await probe
        traffic.stalled.clear()
        assert (await api.read(_PAGE))[0] == "ok"
        assert traffic.counts == {_API: 3}


async def test_unsafe_fetch_targets_and_bad_paid_queries_spend_nothing() -> None:
    async with channels() as (api, traffic):
        assert await api.read("https://127.0.0.1/") == ("unsafe_url", "")
        assert await api.read("https://docs.python.org/?token=private") == ("unsafe_url", "")
        assert (await api.lookup("deepseek", "<@1234>", limit=1)).status == "unsafe_query"
        assert (await api.lookup("deepseek", "alice@example.org", limit=1)).status == "unsafe_query"
        assert not traffic.calls
        assert (await api.read(_PAGE))[0] == "ok"
        assert traffic.counts == {_API: 1}


async def test_replacing_mode_never_reactivates_a_retired_provider() -> None:
    traffic = _Traffic()
    cfg = WebSearchConfig()
    cfg._strategy = "fusion"
    cfg.fusion.candidates = 4
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(traffic.public), trust_env=False) as public,
        httpx.AsyncClient(transport=httpx.MockTransport(traffic.official), trust_env=False) as official,
    ):
        api = FusionSearch(cfg, public_client=public, official=DeepSeekWebAPI(_TOKEN, client=official))
        cfg._strategy = "free"
        cfg.fusion.candidates = 2
        assert (await api.lookup("deepseek", _QUERY, limit=6)).status == "ok"
        assert json.loads(traffic.calls[0].content)["count"] == 4
        assert (await api.lookup("bing", _QUERY, limit=2)).status == "ok"
        await api.aclose()
        assert not public.is_closed and not official.is_closed
        # A stale caller may neither read old cache entries nor initiate any new connection.
        with patch("backend.adapters.web_search.httpx.AsyncClient", side_effect=AssertionError):
            assert (await api.lookup("bing", _QUERY, limit=2)).status == "disabled"
            assert (await api.lookup("deepseek", _QUERY, limit=6)).status == "disabled"
            assert await api.read(_PAGE) == ("disabled", "")
            assert await api.search("南京天气", limit=2) == []
        assert traffic.counts == {_API: 1, _BING: 1}
