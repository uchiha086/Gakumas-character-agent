"""Regression: web search must survive malformed proxy env (NO_PROXY '[::1]' -> httpx InvalidURL).

Root cause recap: httpx 0.28.x crashes at client construction when NO_PROXY contains a
bracketed IPv6 entry like '[::1]'. PublicSearch must fall back to a direct (trust_env=False)
client instead of crashing, and lookup_public must surface a distinct 'client_error' status
so traces can tell 'client broke locally' apart from 'remote unavailable'.
"""
from __future__ import annotations

from datetime import date
from typing import Any

import httpx
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.web_search import PublicSearch, _build_client
from backend.engine.layer2_context_rag.web_retriever import lookup_public
from backend.engine.shared.errors import SearchClientError
from backend.engine.shared.models import SearchHit
from backend.tests.conftest import REPO_ROOT


@pytest.mark.asyncio
async def test_build_client_falls_back_to_direct_on_invalid_proxy_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_client = httpx.AsyncClient

    def flaky(**kwargs: Any) -> httpx.AsyncClient:
        if kwargs.get("trust_env", True):
            raise httpx.InvalidURL("Invalid port: ':1]'")
        return real_client(**kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", flaky)
    client = _build_client()
    try:
        assert client.trust_env is False
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_build_client_survives_malformed_no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    # Real-world reproduction env; must not raise regardless of installed httpx version.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,[::1],::1")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1,[::1],::1")
    client = _build_client()
    await client.aclose()


@pytest.mark.asyncio
async def test_public_search_wraps_invalid_url_as_search_client_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def always_invalid(**kwargs: Any) -> httpx.AsyncClient:
        raise httpx.InvalidURL("Invalid port: ':1]'")

    monkeypatch.setattr(httpx, "AsyncClient", always_invalid)
    with pytest.raises(SearchClientError):
        await PublicSearch().search("东京今天天气怎么样", limit=3)


@pytest.mark.asyncio
async def test_lookup_public_reports_client_error_distinctly() -> None:
    cfg = FileSystemAssetProvider(REPO_ROOT).get_config()

    class BrokenProvider:
        async def search(self, query: str, *, limit: int) -> list[SearchHit]:
            raise SearchClientError("Invalid port: ':1]'")

    status, hits = await lookup_public(
        "东京今天天气怎么样宝宝", cfg, BrokenProvider(), date(2026, 12, 23)
    )
    assert status == "client_error"
    assert hits == []


@pytest.mark.asyncio
async def test_lookup_public_strips_leading_address_term_before_search() -> None:
    # "宝宝南京…" must not geocode as city "宝宝南京" (wttr.in fuzzy-matches it to a random village).
    cfg = FileSystemAssetProvider(REPO_ROOT).get_config()
    seen: list[str] = []

    class CapturingProvider:
        async def search(self, query: str, *, limit: int) -> list[SearchHit]:
            seen.append(query)
            return [SearchHit(title="t", url="https://example.com", snippet="s")]

    status, _ = await lookup_public(
        "宝宝南京今天天气怎么样", cfg, CapturingProvider(), date(2026, 12, 23)
    )
    assert status == "ok"
    assert seen and seen[0].startswith("南京")


@pytest.mark.asyncio
async def test_lookup_public_strips_trailing_address_term_before_search() -> None:
    cfg = FileSystemAssetProvider(REPO_ROOT).get_config()
    seen: list[str] = []

    class CapturingProvider:
        async def search(self, query: str, *, limit: int) -> list[SearchHit]:
            seen.append(query)
            return [SearchHit(title="t", url="https://example.com", snippet="s")]

    status, _ = await lookup_public(
        "南京今天天气怎么样宝宝", cfg, CapturingProvider(), date(2026, 12, 23)
    )
    assert status == "ok"
    assert seen and "宝宝" not in seen[0] and seen[0].startswith("南京")


@pytest.mark.asyncio
async def test_lookup_public_blocks_email_but_allows_bare_at_mention() -> None:
    cfg = FileSystemAssetProvider(REPO_ROOT).get_config()

    class CapturingProvider:
        async def search(self, query: str, *, limit: int) -> list[SearchHit]:
            return [SearchHit(title="t", url="https://example.com", snippet="s")]

    email_status, _ = await lookup_public(
        "帮我查一下 test@example.com 的最新消息", cfg, CapturingProvider(), date(2026, 12, 23)
    )
    assert email_status == "skipped"

    at_status, _ = await lookup_public(
        "帮我查一下 @小明 说的南京今天天气怎么样", cfg, CapturingProvider(), date(2026, 12, 23)
    )
    assert at_status == "ok"
