"""No-network checks for the OpenCode-only public lookup route and its evidence boundary."""
from __future__ import annotations

import asyncio
import time
from datetime import date

import httpx
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.search_factory import build_external_research, build_web_search
from backend.adapters.web_search import ApiSearchProvider, PublicSearch
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.errors import SearchClientError
from backend.engine.shared.models import (
    FactDecision,
    LorebookEntry,
    ResearchBrief,
    RetrievalPlan,
    SearchHit,
    WorldCanonPack,
    WorldCanonSelection,
)
from backend.engine.shared.models_canon import SongIndexRef
from backend.engine.shared.turn_budget import TurnDeadline
from backend.engine.turn_research import ResearchTurn
from backend.tests.conftest import REPO_ROOT

ASSETS = FileSystemAssetProvider(REPO_ROOT)
FACT = SearchHit(title="水豚", url="https://example.org/capybara", snippet="卡皮巴拉是一种啮齿动物。")
SPAM = SearchHit(title="免费软件下载", url="https://example.org/spam", snippet="最新消息，免费下载。")
AD = SearchHit(title="卡皮巴拉 API", url="https://example.org/api", snippet="一个 Key 调用所有模型。")


@pytest.fixture
def cfg() -> RuntimeConfig:
    config = ASSETS.get_config().model_copy(deep=True)
    config.pipeline.llm_provider.opencode_only = True
    config.pipeline.web_search.enabled = True
    config.pipeline.web_search.auto_knowledge_lookup = True
    return config


class FakeProvider:
    def __init__(self, *hits: SearchHit) -> None:
        self.hits = list(hits)
        self.requests: list[str] = []
        self.research_calls = 0
        self.catalogue_calls = 0

    async def search(self, query: str, *, limit: int) -> list[SearchHit]:
        self.requests.append(query)
        return self.hits[:limit]

    async def research_text(self, question: str, *, context: str = "") -> ResearchBrief:
        self.research_calls += 1
        return ResearchBrief()

    async def song_index(self, artist: str, utaten_id: str, jlyric_id: str) -> list[SearchHit]:
        self.catalogue_calls += 1
        return [SearchHit(title="合成测试曲", url="https://utaten.com/lyric/ab12345678/", snippet="discard")]


def turn(cfg: RuntimeConfig, provider: FakeProvider, question: str) -> ResearchTurn:
    return ResearchTurn(
        cfg=cfg, provider=provider, external=provider, today=date(2027, 1, 1),
        deadline=TurnDeadline(time.monotonic() + 10, 2), decision=FactDecision(),
        typed=question, question=question, safety_text=question, hint="", phatic=False,
        deflected=False, sampled=False, image=False, projected=False, action="", evidence_route="",
    )


async def run(rt: ResearchTurn, *lore: LorebookEntry) -> tuple[str, list[SearchHit]]:
    status, hits = await rt.parallel()
    return await rt.complete(
        status, hits, WorldCanonPack(), list(lore), WorldCanonSelection(), [],
        local_event=False, correction=False, semantic="",
    )


def test_factory_bypasses_both_paid_routes(cfg: RuntimeConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = cfg.pipeline
    ws = pipe.web_search
    monkeypatch.setenv(pipe.llm_provider.api_key_env, "offline-placeholder")
    ws.provider = "api"
    ws.fallback_to_public = False
    assert build_external_research(pipe) is None
    assert isinstance(build_web_search(ws, opencode_only=True), PublicSearch)
    assert isinstance(build_web_search(ws), ApiSearchProvider)
    ws.enabled = False
    assert build_web_search(ws, opencode_only=True) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["", "帮我查一下", "我想知道"])
async def test_explicit_and_gap_queries_route_once_and_never_to_stale_client(
    cfg: RuntimeConfig, prefix: str,
) -> None:
    provider = FakeProvider(SPAM, FACT, AD)
    rt = turn(cfg, provider, f"{prefix}卡皮巴拉是什么？")
    explicit = prefix == "帮我查一下"
    status, hits = await rt.parallel()
    assert len(provider.requests) == int(explicit)
    assert await rt.complete(
        status, hits, WorldCanonPack(), [], WorldCanonSelection(), [],
        local_event=False, correction=False, semantic="",
    ) == ("ok", [FACT])
    assert rt.mode == ("public_search" if explicit else "knowledge_gap")
    assert provider.requests == ["卡皮巴拉"]
    assert rt.query == "卡皮巴拉" and rt.outcome.quality == "sourced"
    assert len(rt.outcome.rounds) == 1 and rt.outcome.rounds[0]["searched"] is True
    assert not provider.research_calls


@pytest.mark.asyncio
async def test_local_coverage_and_automatic_switch(cfg: RuntimeConfig) -> None:
    provider = FakeProvider(FACT)
    rt = turn(cfg, provider, "卡皮巴拉是什么？")
    rt.external = None
    entry = LorebookEntry(id="sample", title="卡皮巴拉", triggers=["卡皮巴拉"], content=FACT.snippet)
    assert await run(rt, entry) == ("not_requested", [])
    assert rt.reason == "kb_covered"
    cfg.pipeline.web_search.auto_knowledge_lookup = False
    assert await run(turn(cfg, provider, "卡皮巴拉是什么？")) == ("not_requested", [])
    assert not provider.requests
    assert await run(turn(cfg, provider, "帮我查一下卡皮巴拉")) == ("ok", [FACT])
    assert provider.requests == ["卡皮巴拉"] and not provider.research_calls


@pytest.mark.asyncio
async def test_implicit_without_external_and_failed_evidence(cfg: RuntimeConfig) -> None:
    provider = FakeProvider(SPAM)
    rt = turn(cfg, provider, "卡皮巴拉是什么？")
    rt.external = None
    rt.understanding_plan = RetrievalPlan(
        intent="public", search_kind="term", search_keywords=["卡皮巴拉", "模型编造的隐私"],
    )
    assert await run(rt) == ("empty", [])
    assert rt.outcome.quality == "off_topic" and rt.outcome.rounds[0]["matches"] == 0
    assert provider.requests == ["卡皮巴拉"]


@pytest.mark.asyncio
@pytest.mark.parametrize("question", [
    "帮我查一下群友的手机号", "查一下我同学小红", "帮我查一下 @某人 说的秘密",
    "帮我查一下 12345678", "别联网，卡皮巴拉是什么", "只用本地，卡皮巴拉是什么",
    "你想我吗？",
])
async def test_excluded_text_never_leaves(cfg: RuntimeConfig, question: str) -> None:
    provider = FakeProvider(FACT)
    rt = turn(cfg, provider, question)
    rt.knowledge_gap = True
    await run(rt)
    assert not provider.requests and not provider.research_calls and not provider.catalogue_calls
    assert not rt.query and not rt.outcome.rounds


@pytest.mark.asyncio
async def test_weather_and_catalogue_have_dedicated_routes(cfg: RuntimeConfig) -> None:
    weather = SearchHit(title="南京 · wttr.in", url="https://wttr.in/南京", snippet="南京 2027-01-02 7～12°C")
    provider = FakeProvider(weather)
    rt = turn(cfg, provider, "南京明天天气怎么样？")
    assert await run(rt) == ("ok", [weather])
    assert rt.mode == "weather" and provider.requests == ["南京 天气 2027-01-02"]
    cfg.pipeline.web_search.song_index_enabled = True
    song = turn(cfg, provider, "帮我查一下合成测试曲的歌词出处")
    song.lyrics = True
    song.index_title = "合成测试曲"
    song.song_index = SongIndexRef(artist="测试", utaten_id="42", jlyric_id="a123456")
    status, hits = await run(song)
    assert status == "ok" and song.mode == "song_index" and "discard" not in hits[0].snippet
    assert provider.catalogue_calls == 1 and not provider.research_calls and len(provider.requests) == 1


@pytest.mark.asyncio
async def test_mixed_mode_does_not_add_implicit_requests(cfg: RuntimeConfig) -> None:
    cfg.pipeline.llm_provider.opencode_only = False
    provider = FakeProvider(FACT)
    rt = turn(cfg, provider, "卡皮巴拉是什么？")
    rt.external = None
    assert await run(rt) == ("not_requested", [])
    assert not provider.requests


@pytest.mark.asyncio
async def test_out_of_budget_does_not_claim_a_search(cfg: RuntimeConfig) -> None:
    provider = FakeProvider(FACT)
    rt = turn(cfg, provider, "卡皮巴拉是什么？")
    rt.deadline = TurnDeadline(time.monotonic(), 1)
    assert await run(rt) == ("timeout", [])
    assert rt.outcome.quality == "budget" and not rt.outcome.rounds
    assert not provider.requests and not provider.research_calls


@pytest.mark.asyncio
async def test_both_providers_reject_or_timeout_without_claiming_success() -> None:
    def serve(req: httpx.Request) -> httpx.Response:
        if req.url.host == "html.duckduckgo.com":
            return httpx.Response(202, text="anomaly-modal")
        return httpx.Response(200, text="not an RSS document")

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        adapter = PublicSearch(client=client, opencode_only=True)
        with pytest.raises(SearchClientError):
            await adapter.search("卡皮巴拉", limit=1)


@pytest.mark.asyncio
async def test_duckduckgo_preserves_links_and_cancels_hung_source() -> None:
    requests: list[str] = []

    async def serve(req: httpx.Request) -> httpx.Response:
        requests.append(req.url.host)
        if req.url.host == "www.bing.com":
            await asyncio.sleep(5)
            return httpx.Response(503)
        assert req.url.params["q"] == "カピバラ"
        link = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fjp.example%2Ftest&amp;rut=1"
        return httpx.Response(200, text=f"""
          <a class="result__a" href="https://x.example/">无关结果</a>
          <a class="result__snippet" href="https://y.example/">カピバラ</a>
          <a class="result__a" href="{link}">カピバラ</a>
          <a class="result__snippet" href="{link}"><b>カピバラ</b>は動物です。</a>
        """)

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        adapter = PublicSearch(0.2, client=client, opencode_only=True)
        hits = await asyncio.wait_for(adapter.search("カピバラ", limit=2), timeout=1)
    assert set(requests) == {"html.duckduckgo.com", "www.bing.com"}
    assert len(hits) == 1 and hits[0].snippet == "カピバラは動物です。"
    assert hits[0].url == "https://jp.example/test"


@pytest.mark.asyncio
async def test_rss_drops_unrelated_and_credentialed_links_even_when_duckduckgo_fails() -> None:
    def serve(req: httpx.Request) -> httpx.Response:
        if req.url.host == "html.duckduckgo.com":
            return httpx.Response(503)
        return httpx.Response(200, text="""<rss><channel>
          <item><title>无关下载</title><description>降价</description><link>https://bad.example/</link></item>
          <item><title>卡皮巴拉</title><description>资料</description><link>https://x@y.example/</link></item>
          <item><title>水豚</title><description>卡皮巴拉是水豚</description><link>https://ok.example/</link></item>
        </channel></rss>""")

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        adapter = PublicSearch(client=client, opencode_only=True)
        hits = await adapter.search("卡皮巴拉", limit=1)
        assert [hit.url for hit in hits] == ["https://ok.example/"]
        legacy = PublicSearch(client=client)
        assert (await legacy.search("卡皮巴拉", limit=1))[0].url == "https://bad.example/"


@pytest.mark.asyncio
async def test_anchored_lyric_request_can_use_public_search(cfg: RuntimeConfig) -> None:
    hit = SearchHit(
        title="世界一可愛い私 歌詞",
        url="https://example.org/lyrics/w1",
        snippet="究極レベル！世界一じゃ足りない？神かわいい！",
    )
    provider = FakeProvider(hit)
    rt = turn(cfg, provider, "世界一可愛い私 歌詞")
    rt.lyrics = True
    status, hits = await run(rt)
    assert status == "ok" and [h.url for h in hits] == [hit.url]
    assert len(provider.requests) == 1 and "世界一可愛い私" in provider.requests[0]
    assert provider.research_calls == 0 and provider.catalogue_calls == 0
    assert rt.outcome.quality == "sourced"
