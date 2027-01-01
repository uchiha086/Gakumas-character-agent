"""R6-2 synthetic MoodGear pack + minimal 3-file character pack + R6-1 web audit tests."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import jsonschema
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.web_search import ApiSearchProvider, PublicSearch
from backend.engine.layer2_context_rag.web_retriever import build_search_query, extract_weather_city
from backend.engine.shared.models import SearchHit, StyleExemplar
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient


def test_synthetic_nonbuiltin_mood_gear_schema_and_model() -> None:
    schema = json.loads((REPO_ROOT / "schemas" / "style_exemplars.schema.json").read_text(encoding="utf-8"))
    pack = {
        "version": "1.0.0",
        "character_id": "synthetic_mecha_01",
        "split_policy": "train_only",
        "exemplars": [
            {
                "id": "st_ex_01",
                "story_id": "syn_01",
                "mood_gear": "cyber_punk_tsundere_overdrive",  # non-builtin gear string
                "situation": "嘴硬关心",
                "trigger_keywords": ["关心", "嘴硬"],
                "jp_source": "べ、別に心配なんかしてないけどね！",
                "zh_exemplar": "才、才不是担心你呢！",
                "split": "train",
                "enabled": True,
            }
        ],
    }
    jsonschema.validate(instance=pack, schema=schema)
    ex = StyleExemplar.model_validate(pack["exemplars"][0])
    assert ex.mood_gear == "cyber_punk_tsundere_overdrive"


@pytest.mark.asyncio
async def test_minimal_three_file_pack_arimura_mao_full_dm_turn(tmp_path: Path) -> None:
    import shutil

    from backend.app.main import create_app

    pack_dir = REPO_ROOT / "characters" / "arimura_mao"
    for full_file in ("canon_episodes.json", "canon_scenes.json", "style_exemplars.json", "voice_anchors.json"):
        assert (pack_dir / full_file).exists(), f"expected flagship file {full_file}"

    # Verify minimal 3-file pack runtime using an isolated copy of core files only.
    mini_root = tmp_path / "mini_root"
    mini_chars = mini_root / "characters" / "arimura_mao"
    mini_chars.mkdir(parents=True)
    for fn in ("character_card.json", "initial_state.json", "lorebook.json"):
        shutil.copy2(pack_dir / fn, mini_chars / fn)
    for sub in ("configs", "prompts", "schemas", "shared_canon"):
        shutil.copytree(REPO_ROOT / sub, mini_root / sub)

    from backend.tests.conftest import FakeEmbeddingProvider

    llm = ScriptedLLMClient(responses=[["[expr:smile]麻央在这儿呢，找我有什么事吗？"]])
    app = create_app(
        root=mini_root,
        db_path=tmp_path / "mao.db",
        llm_client=llm,
        embedding_provider=FakeEmbeddingProvider(),
        warmup_embeddings=False,
    )
    async with app.router.lifespan_context(app):
        store, orch, assets = app.state.store, app.state.orchestrator, app.state.assets
        state = assets.get_initial_state("arimura_mao", "mao_min_1")
        await store.create_session(state)
        events = [
            ev async for ev in orch.run_turn_stream(
                session_id="mao_min_1", user_input="麻央，今天排练顺利吗？"
            )
        ]
        traces = [e.data for e in events if e.event == "trace_complete"]
        assert len(traces) == 1
        assert traces[0]["final_output"].strip()
        assert traces[0]["rag_retrieval"].get("canon_story_hits") in (None, [])
        assert traces[0]["rag_retrieval"].get("style_exemplar_hits") in (None, [])
        rolled = await orch.rollback_session("mao_min_1", 0)
        assert rolled.turn_count == 0


def test_web_query_timezone_dates_privacy_cap_and_city_regex() -> None:
    settings = FileSystemAssetProvider(REPO_ROOT).get_config().pipeline.web_search
    today = date(2026, 12, 23)  # Wednesday
    q = build_search_query("宝宝，明天上海天气怎么样？", settings, today)
    assert q.startswith("上海") and "2026-12-24" in q and len(q) <= 60
    long_q = build_search_query("帮我查一下 " + "人工智能新闻" * 30, settings, today)
    assert len(long_q) <= 60
    assert extract_weather_city("New York City 明天天气怎么样") in ("New York City", "York City") or (
        extract_weather_city("涩谷区-中央 后天天气") == "涩谷区-中央"
    )


@pytest.mark.asyncio
async def test_public_search_persistent_pool_and_api_provider_fallback() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        rss = (
            '<?xml version="1.0"?><rss><channel>'
            '<item><title>科技新闻A</title><link>https://example.com/a</link><description>摘要A</description></item>'
            '</channel></rss>'
        )
        return httpx.Response(200, content=rss.encode("utf-8"))

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    ps = PublicSearch(client=client)
    r1 = await ps.search("科技 新闻", limit=3)
    r2 = await ps.search("科技 新闻", limit=3)
    assert r1 and r2 and len(calls) == 2
    assert ps._client is client  # persistent client reused, never recreated per request
    await ps.aclose()

    # ApiSearchProvider JSON endpoint + persistent client
    api_client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={"results": [{"title": "T1", "url": "https://example.com/1", "snippet": "S1"}]},
            )
        )
    )
    from backend.engine.shared.config import WebSearchConfig

    cfg_api = WebSearchConfig(provider="api", endpoint="https://api.example.com/search")
    ap = ApiSearchProvider(cfg_api, client=api_client, fallback=None)
    hits = await ap.search("关键词", limit=3)
    assert len(hits) == 1 and hits[0].title == "T1"
    await ap.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("local_day", [date(2026, 5, 18), date(2026, 6, 30), date(2026, 12, 31), date(2028, 2, 28)])
async def test_trace_search_query_sent_audit(tmp_path: Path, local_day: date) -> None:
    from backend.app.main import create_app

    class FakeSearch:
        def __init__(self) -> None:
            self.queries: list[str] = []

        async def search(self, query: str, *, limit: int) -> list[SearchHit]:
            self.queries.append(query)
            return [SearchHit(title="天气参考", url="https://example.com/w", snippet="上海晴 10度")]

    fake_web = FakeSearch()
    llm = ScriptedLLMClient(responses=[["[expr:happy]上海明天是晴天，放心出门吧！"]])
    app = create_app(db_path=tmp_path / "web_trace.db", llm_client=llm, web_search=fake_web, warmup_embeddings=False)
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(app.state.assets.get_initial_state("fujita_kotone", "ws1"))
        evs = [
            ev async for ev in app.state.orchestrator.run_turn_stream(
                session_id="ws1", user_input="联网查 上海明天天气怎么样",
                now=datetime.combine(local_day, datetime.min.time(), tzinfo=timezone(timedelta(hours=8)))
            )
        ]
        tr = next(e.data for e in evs if e.event == "trace_complete")
        assert fake_web.queries and tr["search_query_sent"] == fake_web.queries[0]
        assert (local_day + timedelta(days=1)).isoformat() in tr["search_query_sent"]
        assert tr["latency_ms"]["search_latency_ms"] >= 0
        assert tr["latency_ms"]["search_turn_ttft_ms"] > 0
