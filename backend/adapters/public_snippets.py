"""Parse DuckDuckGo's HTML results. Never follow the result URLs."""
from __future__ import annotations

from html.parser import HTMLParser
from urllib.parse import parse_qs, urlsplit

import httpx

from backend.engine.layer2_context_rag.public_search import related_snippet
from backend.engine.shared.errors import SearchClientError
from backend.engine.shared.models import SearchHit


def _destination(href: str) -> str:
    try:
        link = urlsplit(href)
        if link.hostname in {"duckduckgo.com", "html.duckduckgo.com"} and link.path == "/l/":
            return parse_qs(link.query, max_num_fields=20).get("uddg", [""])[0]
        return href
    except ValueError:
        return ""


class _Results(HTMLParser):
    """Only associate a heading and snippet when both links identify the same destination."""

    def __init__(self) -> None:
        super().__init__()
        self.titles: dict[str, str] = {}
        self.hits: dict[str, SearchHit] = {}
        self.url = ""
        self.title = False
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        self.url = ""
        self.chunks.clear()
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        self.title = "result__a" in classes
        if self.title or "result__snippet" in classes:
            self.url = _destination(attributes.get("href") or "")

    def handle_data(self, data: str) -> None:
        if self.url:
            self.chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or not self.url:
            return
        url, self.url = self.url, ""
        text = " ".join("".join(self.chunks).split())
        if not text or len(url) > 1000:
            return
        if self.title:
            self.titles[url] = text[:120]
        elif url in self.titles:
            self.hits[url] = SearchHit(title=self.titles[url], url=url, snippet=text)


async def duckduckgo_snippets(
    client: httpx.AsyncClient, query: str, limit: int, *, prefilter: bool = True,
) -> list[SearchHit]:
    response = await client.get(
        "https://html.duckduckgo.com/html/", params={"q": query},
        headers={"User-Agent": "Gakumas-character-agent/1.0 (public reference lookup)"},
    )
    response.raise_for_status()
    if response.status_code != 200 or "anomaly-modal" in response.text:
        raise SearchClientError("Public search challenge")
    results = _Results()
    results.feed(response.text)
    results.close()
    return [hit for hit in results.hits.values() if not prefilter or related_snippet(query, hit)][:limit]
