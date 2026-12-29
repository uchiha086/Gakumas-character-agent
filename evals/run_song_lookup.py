"""Sealed owner-private song-index probes. Dry by default. Never routes to QQ."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.qq_bot.audience import speaker_policy_for_actor, verified_qq_audience
from backend.adapters.qq_bot.session_router import QQIncomingMessage, build_session_id
from backend.adapters.search_factory import build_web_search
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import SearchHit
from backend.engine.shared.protocols import WebSearchProtocol

from evals.run_v43 import CID, ROOT, Budget, Client, LocalEmbeddings, assets_for, provider, save

OUT = ROOT / "data/reviews/song_lookup"
SEAL = "8db469752338ab1585e4505b82269025e07315fabf23c06c1d0d87e477b60dce"
KIMI = "opencode-go/kimi-k3.1-pro"
READER = "deepseek/deepseek-chat"
MAX_CALLS = 48


class OfflineDirectory:
    """Static synthetic directory for dry runs. Does not construct an HTTP client."""

    async def search(self, query: str, *, limit: int) -> list[SearchHit]:
        return []

    async def song_index(self, artist: str, utaten_id: str, jlyric_id: str) -> list[SearchHit]:
        return [
            SearchHit(title=title, url=f"https://utaten.com/lyric/{key}/", snippet="UtaTen")
            for title,key in (("世界一可愛い私","mi25021939"), ("Yellow Big Bang!", "hw24061208"))
        ]


class Meter(Budget):
    # The base class enforces these caps and duplicate tags atomically in SQLite.
    caps = {"pilot": 8, "final": 32, "check": 8}

    def charge(self, phase: str, tag: str, model: str, messages: Any) -> None:
        phase = phase.removeprefix("song_")
        if (phase not in self.caps or sum(self.caps.values()) != MAX_CALLS
                or (model, tag.split("/")[-1]) not in {(KIMI,"answer"), (READER,"read")}):
            raise ValueError("Unbudgeted song probe")
        super().charge(phase, tag, model, messages)


def cases(phase: str) -> dict[str, list[str]]:
    raw = (ROOT/"evals/datasets/song_lookup.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SEAL:
        raise ValueError("Unreviewed synthetic inputs")
    scripts = dict(json.loads(raw)[phase])
    if len(scripts)*8 != Meter.caps[phase] or any(len(qs) != 4 for qs in scripts.values()):
        raise ValueError("Script size changed")
    return scripts


def row(question: str, tr: dict[str, Any], live: bool) -> dict[str, Any]:
    if not tr or tr["aborted"] or not tr["final_output"].strip():
        return dict(question=question, answer="", failed=True, model=KIMI if live else "dry")
    audit = tr["rag_retrieval"]["retrieval_status"]
    if tr["dialogue_model"] != KIMI or audit["voice"]["register"] != "owner_private":
        raise RuntimeError("Wrong dialogue slot or audience")
    return dict(
        question=question, answer=tr["final_output"], model=tr["dialogue_model"] if live else "dry",
        reader=audit.get("understanding", {}), research=audit.get("research", {}),
        search_status=tr["search_status"], search_reason=tr["search_reason"],
        has_web_research=tr["has_web_research"], hits=tr["lorebook_hits"],
        search_sources=[{"title":s["title"], "url":s["url"]} for s in tr["search_sources"]],
        gate=tr["post_gate"], latency_ms=tr["latency_ms"], tokens=tr["cache_metrics"],
        config_hash=tr["config_hash"], request=tr["request_hash"],
    )


async def run(phase: str, *, live: bool = False, yes: bool = False, limit: int | None = None) -> None:
    if live and (not yes or limit != MAX_CALLS):
        raise ValueError("Paid probes require --live --yes --limit 48")
    scripts = cases(phase)
    folder = OUT if live else OUT/"dry"
    dest = folder/phase
    dest.mkdir(exist_ok=True, parents=True)
    budget = Meter(folder/"meter.db")
    model = None
    web: WebSearchProtocol | None = None
    try:
        assets = assets_for("D")
        pipe = assets.get_config().pipeline
        pipe.understanding.expressive_interaction = True
        pipe.web_search.song_index_enabled = True
        if live:
            if budget.db.execute("SELECT 1 FROM calls WHERE phase=?", (phase,)).fetchone():
                raise RuntimeError("This phase has already been charged. No replay.")
            web = build_web_search(pipe.web_search)
            if not web or not callable(getattr(web, "song_index", None)):
                raise RuntimeError("No online song index configured")
            model = provider(assets, budget)
        else:
            web = OfflineDirectory()
        embed = LocalEmbeddings(pipe.embeddings, base_dir=ROOT)
        await embed.warmup()
        tok = PerCharacterJiebaTokenizer()
        tok.load_character_terms(CID, [t for e in assets.get_lorebook(CID).entries for t in e.triggers])
        canon = InMemoryCanonStore(assets=assets, tokenizer=tok, embedding_provider=embed,
                                   cache_dir=ROOT/pipe.embeddings.local_cache_dir)
        save(dest/"manifest.json", dict(live=live, phase=phase, seal=SEAL, model=KIMI, reader=READER,
                                        cap=Meter.caps[phase], total_limit=MAX_CALLS))

        async def play(name: str, turns: list[str], target: Path) -> None:
            event = QQIncomingMessage(channel_type="c2c", msg_id=name, content=turns[0],
                                      user_openid="fictional_owner")
            sid = build_session_id(event, "per_user")
            proof = verified_qq_audience(event, session_id=sid, owner_lock=True, owner_match=True)
            policy = speaker_policy_for_actor(is_owner=True)
            # Avoid v4.3's special "final" shared-reader and retry branches.
            client = Client(model, budget, "song_"+phase)
            store = SQLiteSessionStore(":memory:", tokenizer=tok)
            await store.initialize()
            engine = TurnOrchestrator(assets=assets, store=store, llm_client=client,
                                      embedding_provider=embed, canon_store=canon, web_search=web)
            try:
                now = datetime(2026,12,29,9,30,tzinfo=UTC)
                state = assets.get_initial_state(CID, sid)
                state.last_interaction_at = now
                await store.create_session(state)
                rows = []
                for i,q in enumerate(turns,1):
                    client.calls = 0
                    client.tag = f"{name}/D/{i}"
                    tr: dict[str, Any] = {}
                    async for ev in engine.run_turn_stream(
                        session_id=sid, user_input=q, now=now+timedelta(seconds=40*i),
                        speaker_policy=policy, verified_audience=proof,
                    ):
                        if ev.event == "trace_complete":
                            tr = ev.data
                    await engine.drain_session_jobs(sid)
                    result = row(q, tr, live)
                    rows.append(result)
                    save(target,rows)
                    print(client.tag, result.get("reader",{}).get("task"),
                          result.get("search_status","failed"),result.get("gate",{}).get("decision"),flush=True)
            finally:
                await engine.shutdown()
                await store.close()

        results = await asyncio.gather(*(play(k,v,dest/f"{k}.json") for k,v in scripts.items()),
                                       return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
    finally:
        print("reserved",budget.db.execute("SELECT phase,count(*) FROM calls GROUP BY phase").fetchall(),
              "dispatched",budget.db.execute("SELECT count(*) FROM sent").fetchone()[0],flush=True)
        budget.db.close()
        if model:
            await model.close()
        if web and hasattr(web,"aclose"):
            await web.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=Meter.caps)
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--yes",action="store_true")
    parser.add_argument("--limit",type=int)
    asyncio.run(run(**vars(parser.parse_args())))
