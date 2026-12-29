"""Synthetic-only v4.5 comparison. Isolated DB. No QQ transport. All paid HTTP attempts metered."""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import ssl
import time
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
from backend.adapters.ds_web_api import DeepSeekWebAPI
from backend.adapters.fusion_search import FusionSearch
from backend.adapters.llm_router_client import GO_PROVIDER, MultiProviderLLMClient
from backend.adapters.qq_bot.llm_provider_service import apply_stored_models, load_llm_provider_file
from backend.adapters.qq_bot.opencode_mode import require_go
from backend.adapters.search_factory import official_search_key
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.adapters.web_search import PublicSearch
from backend.engine.layer2_context_rag.fusion_research import focus_query, investigate
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import FactDecision

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/reviews/v45"
LIMITS = {"tools": 100, "model": 48}
CASES = {
    "tower": ["帮我查一下东京晴空塔有多高？", "那它是哪一年开放的？"],
    "animal": ["帮我查一下卡皮巴拉是什么？", "那它的原产地呢？"],
    "python": ["帮我查一下 Python 编程语言是谁发明的？", "那 Python 最早哪一年发布？"],
    "space": ["查一下日本的月球探测器 SLIM 是什么时候着陆的？", "它的着陆地点叫什么？"],
    "game": ["帮我查一下学园偶像大师的官方网站。", "那这款游戏是哪天上线的？"],
}
# Fixed, resolved public subjects isolate retrieval from the dialogue model's planner.
SUBJECTS = {
    "tower": "东京晴空塔", "animal": "卡皮巴拉", "python": "Python", "space": "SLIM",
    "game": "学园偶像大师",
}


class Meter:
    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY,kind TEXT,op TEXT,tag TEXT,code INT)")
        self.tag = "probe"

    def counts(self) -> dict[str, int]:
        return dict(self.db.execute("SELECT kind,COUNT(*) FROM attempts GROUP BY kind"))

    async def charge(self, request: httpx.Request) -> None:
        url = request.url
        if url.scheme != "https" or request.method != "POST" or url.port is not None:
            raise ValueError("Unapproved request")
        if url.host == "api.deepseek.com" and url.path in {"/v1/tools/search", "/v1/tools/fetch"}:
            kind, op = "tools", url.path.split("/")[-1]
        elif url.host == "opencode.ai" and url.path in {
            "/zen/go/v1/chat/completions", "/inference/go/v1/chat/completions",
        }:
            kind, op = "model", json.loads(request.content)["model"]
        else:
            raise ValueError("Unexpected paid endpoint")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.counts().get(kind, 0) >= LIMITS[kind]:
                raise ValueError("Budget exhausted")
            record = self.db.execute("INSERT INTO attempts(kind,op,tag) VALUES(?,?,?)", (kind, op, self.tag))
            request.extensions["v45_id"] = record.lastrowid

    async def record(self, response: httpx.Response) -> None:
        with self.db:
            self.db.execute("UPDATE attempts SET code=? WHERE id=?",
                            (response.status_code, response.request.extensions["v45_id"]))

    def http(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(trust_env=False, follow_redirects=False,
                                 event_hooks={"request": [self.charge], "response": [self.record]})


async def wait_for_gateway() -> None:
    """Don't consume a run on a failed DNS lookup. No HTTP or credentials during preflight."""
    for attempt in range(4):
        try:
            async with asyncio.timeout(10):
                _, stream = await asyncio.open_connection("opencode.ai", 443, ssl=ssl.create_default_context())
                stream.close()
                return
        except OSError:
            if attempt < 3:
                await asyncio.sleep(8)
    raise SystemExit("OpenCode gateway unreachable, no more attempts")


async def probe(api: DeepSeekWebAPI) -> None:
    start = time.monotonic()
    hits = await api.search("东京晴空塔 高度", limit=5, need_content=True)
    print("search", round(time.monotonic() - start, 2), [
        (urlsplit(h.url).hostname, h.title[:50], len(getattr(h, "content", ""))) for h in hits
    ], flush=True)
    if hits:
        page = await api.fetch(hits[0].url)
        print("fetch", urlsplit(hits[0].url).hostname, len(page), "634" in page, flush=True)


async def matrix(args: argparse.Namespace, meter: Meter, folder: Path, http: httpx.AsyncClient) -> None:
    """Compare identical follow-up keywords. Never call a chat model, even in deep mode."""
    if "auto" in args.modes:
        raise SystemExit("Use explicit v4.5 modes for --matrix")
    assets = FileSystemAssetProvider(ROOT)
    cfg = assets.get_config()
    ws = cfg.pipeline.web_search
    for mode in args.modes:
        path = folder / f"matrix_{mode}.json"
        if path.exists():
            raise SystemExit("This phase already has matrix results")
        rows = []
        ws._strategy = mode
        api = None if mode == "free" else DeepSeekWebAPI(
            official_search_key(), client=http, timeout_seconds=ws.fusion.per_channel_seconds,
        )
        web = FusionSearch(ws, official=api)
        try:
            for case in args.cases:
                meter.tag = f"{folder.name}/matrix/{case}/{mode}"
                query = focus_query(SUBJECTS[case], CASES[case][1], ws)
                result = await investigate(
                    query, ws, web, today=date.today(), cfg=cfg, pack=assets.get_world_canon(),
                    decision=FactDecision(),
                )
                rows.append(dict(case=case, query=query, status=result.status, rounds=result.rounds,
                                 sources=[s.model_dump() for s in result.brief.sources]))
                path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
                print(meter.tag, query, result.status, len(result.rounds), meter.counts(), flush=True)
        finally:
            await web.aclose()


async def play(
    mode: str, group: str, folder: Path, meter: Meter, api: DeepSeekWebAPI, model_http: httpx.AsyncClient,
) -> None:
    assets = FileSystemAssetProvider(ROOT)
    stored = load_llm_provider_file(ROOT / "data/qq_llm_provider.json")
    stored.opencode_only = True
    stored.search_strategy = mode  # type: ignore[assignment]
    pipe = assets.get_config().pipeline
    apply_stored_models(pipe, stored)
    model = MultiProviderLLMClient({GO_PROVIDER: require_go(stored)}, default_provider=GO_PROVIDER,
                                   http_client=model_http, max_retries=0, trust_env=False)
    web = (PublicSearch(pipe.web_search.timeout_seconds, opencode_only=True) if mode == "auto"
           else FusionSearch(pipe.web_search, official=api))
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    engine = TurnOrchestrator(assets=assets, store=store, llm_client=model, web_search=web)
    sid = "synthetic-" + group
    await store.create_session(assets.get_initial_state("fujita_kotone", sid))
    rows: list[dict[str, Any]] = []
    try:
        for i, text in enumerate(CASES[group]):
            if meter.counts().get("model", 0) + (3 if mode == "deep" else 2) > LIMITS["model"]:
                raise SystemExit("Insufficient model budget for next turn")
            await wait_for_gateway()
            meter.tag = f"{folder.name}/{group}/{mode}/{i}"
            start = time.monotonic()
            trace: dict[str, Any] = {}
            async for event in engine.run_turn_stream(session_id=sid, user_input=text):
                if event.event == "trace_complete":
                    trace = event.data
            await engine.drain_session_jobs(sid)
            audit = trace.get("rag_retrieval", {}).get("retrieval_status", {})
            research = audit.get("research", {})
            row = dict(question=text, answer=trace.get("final_output", ""), research=research,
                       reader=audit.get("understanding", {}).get("status"),
                       sources=[h["url"] for h in trace.get("search_sources", [])],
                       excerpts=[h.get("snippet", "") for h in trace.get("search_sources", [])],
                       elapsed=round(time.monotonic() - start, 2), requests=meter.counts())
            rows.append(row)
            (folder / f"{group}_{mode}.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8",
            )
            print(meter.tag, research.get("status"), research.get("query"), row["answer"][:150],
                  row["elapsed"], row["requests"], flush=True)
            if not row["answer"]:
                raise SystemExit("No reply, stopping to preserve the remaining budget")
    finally:
        await engine.shutdown()
        await store.close()
        await web.aclose()
        await model.close()


async def run(args: argparse.Namespace) -> None:
    load_dotenv_file(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    meter = Meter(OUT / "budget.sqlite")
    try:
        if args.show:
            print(meter.counts(), list(meter.db.execute(
                "SELECT op,code,COUNT(*) FROM attempts GROUP BY op,code")))
            return
        if not args.yes:
            raise SystemExit("No network without --yes")
        folder = OUT / args.phase
        folder.mkdir(exist_ok=True)
        async with meter.http() as tools_http:
            if args.probe:
                await probe(DeepSeekWebAPI(official_search_key(), client=tools_http, timeout_seconds=12))
                return
            if args.matrix:
                await matrix(args, meter, folder, tools_http)
                return
            for case in args.cases:
                for mode in args.modes:
                    if (folder / f"{case}_{mode}.json").exists():
                        raise SystemExit("This phase already has results")
                    async with meter.http() as model_http:
                        api = DeepSeekWebAPI(official_search_key(), client=tools_http, timeout_seconds=8)
                        await play(mode, case, folder, meter, api, model_http)
    finally:
        print("total", meter.counts(), flush=True)
        meter.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--phase", choices=["dev", "tune", "final", "retry"], default="dev")
    parser.add_argument("--modes", nargs="+", choices=["auto", "free", "official", "fusion", "deep"],
                        default=["auto", "fusion"])
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=["tower"])
    asyncio.run(run(parser.parse_args()))
