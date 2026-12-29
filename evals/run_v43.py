"""Four isolated dialogue slots, synthetic private and group conversations. The only paid operations are recorded before dispatch."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sqlite3
from collections.abc import AsyncIterator
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.llm_router_client import MultiProviderLLMClient
from backend.adapters.qq_bot.audience import speaker_policy_for_actor, verified_qq_audience
from backend.adapters.qq_bot.llm_provider_service import (
    build_runtime_endpoints,
    load_llm_provider_file,
)
from backend.adapters.qq_bot.session_router import QQIncomingMessage, build_session_id
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import GroupContext, GroupMessageItem, LlmChunk
from openai import APIConnectionError

from evals.v4_c2c_cases import CID, ROOT
from evals.v4_c2c_replay import LocalEmbeddings, ReplayClient

OUT = ROOT / "data/reviews/v43_1229"
SEALED = "a0fd913fe0242af2d2a52a3bc000b2720510334662a9ea9403e3368aa4e785b6"
ARMS = dict(zip("ABCD", ("minimax-m4", "glm-5.3", "glm-5.4", "kimi-k3.1-pro"), strict=True))
CAPS = {"pre": 16, "post": 16, "final": 191, "judge": 13, "repair": 4}
Row = dict[str, Any]


def fixtures() -> dict[str, list[str]]:
    raw = (ROOT / "evals/datasets/v43_dialogues.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SEALED:
        raise ValueError("Unreviewed fixture")
    return dict(json.loads(raw))


def save(p: Path, obj: Any) -> None:
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def interjection(scene: str, turn: int) -> str:
    return "周六球赛改到操场了。" if (scene, turn) == ("q5", 3) else ""


def assets_for(arm: str) -> FileSystemAssetProvider:
    assets = FileSystemAssetProvider(ROOT)
    pipe = assets.get_config().pipeline
    pipe.understanding.expressive_interaction = False
    pipe.web_search.song_index_enabled = False
    pipe.models.dialogue_generator = "opencode-go/" + ARMS[arm]
    pipe.llm_provider.request_timeout_seconds = pipe.turn_budget.total_seconds
    pipe.group_chat.sampling.temperature = 0.95
    pipe.understanding.model = "deepseek/deepseek-chat"
    if not assets.get_voice_anchors(CID)._profile_pairs:
        raise RuntimeError("Profile not loaded")
    return assets


class Budget:
    caps = CAPS

    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path)
        self.readers: dict[str, asyncio.Task[tuple[str, dict[str, int]]]] = {}
        self.dispatch: ContextVar[str] = ContextVar("dispatch", default="")
        self.db.execute("CREATE TABLE IF NOT EXISTS sent(tag TEXT PRIMARY KEY, model TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS calls(tag TEXT PRIMARY KEY, phase TEXT, model TEXT, digest TEXT)")

    async def before_send(self, request: httpx.Request) -> None:
        if request.method == "GET" and request.url.path.endswith("/models"):
            return
        tag = self.dispatch.get()
        actual = json.loads(request.content)["model"]
        row = self.db.execute("SELECT model FROM calls WHERE tag=?", (tag,)).fetchone()
        if not row or row[0].split("/")[-1] != actual:
            raise ValueError("Unbudgeted model request")
        with self.db:
            self.db.execute("INSERT INTO sent VALUES (?,?)", (tag, actual))

    def charge(self, phase: str, tag: str, model: str, messages: Any) -> None:
        self.dispatch.set(f"{phase}/{tag}")
        digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            total, used = self.db.execute(
                "SELECT count(*),coalesce(sum(phase=?),0) FROM calls", (phase,)
            ).fetchone()
            if total >= 240 or used >= self.caps[phase]:
                raise ValueError("Paid ceiling reached")
            self.db.execute("INSERT INTO calls VALUES (?,?,?,?)", (f"{phase}/{tag}", phase, model, digest))


def provider(assets: FileSystemAssetProvider, budget: Budget) -> MultiProviderLLMClient:
    load_dotenv_file(ROOT)
    p = assets.get_config().pipeline.llm_provider
    settings = load_llm_provider_file(ROOT / "data/qq_llm_provider.json")
    routes, _ = build_runtime_endpoints(settings, default_base_url=p.base_url, env_key=os.environ[p.api_key_env])
    if not {"deepseek", "opencode-go"}.issubset(routes):
        raise RuntimeError("Missing model route")
    async def record(response: httpx.Response) -> None:
        if response.request.method == "POST":
            print("response", budget.dispatch.get(), response.status_code, flush=True)
            if response.status_code == 400:
                error = (await response.aread()).lower()
                print("parameter hints", [name for name in ("temperature", "maximum", "tokens", "frequency_penalty",
                      "messages", "role", "stream_options", "top_p") if name.encode() in error], flush=True)
    http = httpx.AsyncClient(trust_env=p.trust_env, limits=httpx.Limits(keepalive_expiry=110),
                             event_hooks={"request": [budget.before_send], "response": [record]})
    return MultiProviderLLMClient(routes, default_provider="opencode-go", max_retries=0, http_client=http)


async def ensure_connection(model: MultiProviderLLMClient) -> None:
    # Only the catalogue is read during a TLS outage. Keep successful connections warm.
    for attempt in range(10):
        try:
            catalogue = await model.list_models(timeout_seconds=7)
        except Exception as err:
            print("catalogue", type(err).__name__, flush=True)
            await asyncio.sleep(min(3 + attempt, 10))
            continue
        if not set(ARMS.values()).issubset(catalogue):
            raise ValueError("Provider catalogue mismatch")
        return
    raise RuntimeError("No upstream catalogue connection")


class Client(ReplayClient):
    def __init__(self, model: MultiProviderLLMClient | None, budget: Budget, phase: str) -> None:
        super().__init__()
        self.upstream, self.budget, self.phase, self.tag = model, budget, phase, ""

    async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        if not self.upstream:
            return await super().understand_json(**kwargs)
        model = self.upstream

        async def read() -> tuple[str, dict[str, int]]:
            self.budget.charge(self.phase, self.tag+"/read", kwargs["model"], kwargs["messages"])
            return await model.understand_json(**kwargs)

        if self.phase != "final":
            return await read()
        # Standardise the reader on the synthetic user-side script. Never lend an arm another model's replies.
        messages = kwargs["messages"]
        data = json.loads(messages[-1]["content"])
        data["history"] = [line for line in data.get("history", [])
                           if not line.split(" ", 1)[-1].startswith("自己")]
        messages[-1] = dict(messages[-1], content=json.dumps(data, ensure_ascii=False))
        key = json.dumps([kwargs["model"], kwargs["messages"]], sort_keys=True)
        if key not in self.budget.readers:
            self.budget.readers[key] = asyncio.create_task(read())
        return await asyncio.shield(self.budget.readers[key])

    async def stream_chat(self, **kwargs: Any) -> AsyncIterator[LlmChunk]:
        if not self.upstream:
            yield LlmChunk(delta="[expr:happy]今天的夸奖我收下啦。")
            return
        if kwargs["model"] != "opencode-go/" + ARMS[self.tag.split("/")[-2]]:
            raise RuntimeError("Wrong dialogue slot")
        self.budget.charge(self.phase, self.tag+"/answer", kwargs["model"], kwargs["messages"])
        try:
            async for part in self.upstream.stream_chat(**kwargs):
                self.calls += 1
                yield part
        except APIConnectionError as exc:
            print("transport", self.tag, type(exc.__cause__).__name__, flush=True)
            if self.phase != "final" or self.calls:
                raise
            await ensure_connection(self.upstream)
            self.budget.charge(self.phase, self.tag+"/retry", kwargs["model"], kwargs["messages"])
            async for part in self.upstream.stream_chat(**kwargs):
                yield part


async def play(name: str, arm: str, dest: Path, phase: str, assets: FileSystemAssetProvider,
               model: MultiProviderLLMClient | None, budget: Budget, embed: LocalEmbeddings, canon: InMemoryCanonStore,
               tokenizer: PerCharacterJiebaTokenizer, *, script: list[str] | None = None,
               before_review: list[str] | None = None) -> None:
    who, _, *turns = script or fixtures()[name]
    if dest.name.endswith("recheck"):
        turns = turns[:2]
    if phase in ("post", "repair"):
        turns = turns[:1]
    group = who == "group"
    ring: list[GroupMessageItem] = []
    owner = who == "owner"
    now = datetime(2026, 12, 29, 9, 30, tzinfo=UTC)
    event = QQIncomingMessage(channel_type="c2c", msg_id=name, content=turns[0], user_openid="fictional_"+who)
    sid = build_session_id(event, "per_user")
    proof = verified_qq_audience(event, session_id=sid, owner_lock=True, owner_match=owner)
    if group:
        sid, proof = "synthetic_" + name + arm, None
    policy = speaker_policy_for_actor(is_owner=owner)
    client = Client(model, budget, phase)
    store = SQLiteSessionStore(":memory:", tokenizer=tokenizer)
    await store.initialize()
    engine = TurnOrchestrator(assets=assets, store=store, llm_client=client, embedding_provider=embed, canon_store=canon)
    rows = []
    try:
        state = assets.get_initial_state(CID, sid)
        state.last_interaction_at = now
        await store.create_session(state)
        for i, q in enumerate(turns, 1):
            if before_review is not None:
                before_review.clear()
            client.calls = 0
            label = "recheck" if dest.name.endswith("recheck") else "v3"
            client.tag = f"{label}/{name}/{arm}/{i}" + ("-check" if phase == "post" else "")
            if model and script is None:
                await ensure_connection(model)
            tr: Row = {}
            if script is None and (public := interjection(name, i)):
                ring.append(GroupMessageItem(speaker_id="b", speaker_name="乙", content=public))
            room = GroupContext(mode="group", speaker_id="a", speaker_name="甲", group_name="同好会",
                                mentioned_bot=True, force_reply=True, recent_messages=ring) if group else None
            async for ev in engine.run_turn_stream(
                session_id=sid, user_input=q, now=now+timedelta(seconds=40*i), speaker_policy=policy,
                verified_audience=proof, group_context=room,
            ):
                if ev.event == "error":
                    print("error", client.tag, ev.data.get("code"), flush=True)
                if ev.event == "trace_complete":
                    tr = ev.data
            await engine.drain_session_jobs(sid)
            if not tr or tr["aborted"] or not tr["final_output"].strip():
                if (phase != "final" and script is None) or not model:
                    raise RuntimeError(f"{client.tag}: invalid response")
                rows.append(dict(question=q, answer="【未收到回复】", transport_failed=True,
                                 model="opencode-go/" + ARMS[arm], reader={}, elapsed=None,
                                 gate={"decision":"missing"}, voice={}, hits=[], tokens={}))
                ring.append(GroupMessageItem(speaker_id="a", speaker_name="甲", content=q))
                save(dest / f"{name}_{arm}.json", rows)
                continue
            ring.extend([GroupMessageItem(speaker_id="a", speaker_name="甲", content=q),
                         GroupMessageItem(speaker_id="bot", speaker_name="琴音", content=tr["final_output"],
                                          is_bot=True, authored_by_self=True)])
            audit = tr["rag_retrieval"]["retrieval_status"]
            assert audit["voice"]["register"] == ("group" if group else "owner_private" if owner else "private_default")
            assert not tr["has_web_research"]
            assert tr["dialogue_model"] == "opencode-go/" + ARMS[arm]
            rows.append(dict(question=q, answer=tr["final_output"], model=tr["dialogue_model"], sampling=tr["sampling"],
                             system=tr["system_prompt_hash"], request=tr["request_hash"], tokens=tr["cache_metrics"],
                             gate=tr["post_gate"], total=tr["latency_ms"]["total"],
                             reader=audit.get("understanding", {}), hits=tr["lorebook_hits"], voice=audit["voice"],
                             elapsed=tr["latency_ms"]["visible_ttft_ms"], search=tr["search_reason"]))
            if before_review and before_review[-1] != tr["final_output"]:
                rows[-1]["before_review"] = before_review[-1]
            save(dest / f"{name}_{arm}.json", rows)
        print("done", name, arm, flush=True)
    finally:
        await engine.shutdown()
        await store.close()


async def run(phase: str, live: bool, recheck: bool = False) -> None:
    if recheck and phase != "final":
        raise ValueError("Only recheck the dialogue comparison")
    folder = "recheck" if recheck else "accepted" if phase == "final" else phase
    dest = OUT / (folder if live else "dry_"+folder)
    dest.mkdir(exist_ok=True, parents=True)
    budget = Budget(OUT/("meter.db" if live else "dry.db"))
    arms = {a: assets_for(a) for a in ARMS}
    base = arms["D"]
    model = provider(base, budget) if live else None
    try:
        if model and phase != "judge":
            await ensure_connection(model)
        if phase == "judge":
            from evals.v43_ballot import judge
            await judge(dest, model, budget, "deepseek/deepseek-chat")
            return
        pipe = base.get_config().pipeline
        embed = LocalEmbeddings(pipe.embeddings, base_dir=ROOT)
        await embed.warmup()
        tokenizer = PerCharacterJiebaTokenizer()
        tokenizer.load_character_terms(CID, [t for e in base.get_lorebook(CID).entries for t in e.triggers])
        canon = InMemoryCanonStore(assets=base, tokenizer=tokenizer, embedding_provider=embed,
                                   cache_dir=ROOT / pipe.embeddings.local_cache_dir)
        files = [p for root in ("backend/engine","configs","prompts","characters/"+CID,"evals")
                 for p in (ROOT/root).rglob("*") if p.is_file() and p.suffix in (".py",".md",".yaml",".json")
                 and (root!="evals" or "v43" in p.name)]
        save(dest/"manifest.json", {"live": live, "arms": ARMS, "sealed": SEALED,
            "files": {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}})
        failed = False
        for name in fixtures():
            selected = {"pre": "dev1", "post": "dev2", "repair": "dev2"}.get(phase)
            if name != selected and (selected or not name.startswith("q")):
                continue
            if recheck and name != "q1":
                continue
            labels = ["B"] if recheck or phase == "repair" else list(ARMS)
            if live and phase == "final" and model:
                await ensure_connection(model)
            if live:
                labels = [a for a in labels if not (dest/f"{name}_{a}.json").exists()]
            results = await asyncio.gather(*(play(name,a,dest,phase,arms[a],model,budget,embed,canon,tokenizer)
                                             for a in labels), return_exceptions=True)
            if live and phase == "final" and labels:
                missing = sum(r.get("transport_failed", False) for a in labels
                              if (dest/f"{name}_{a}.json").exists()
                              for r in json.loads((dest/f"{name}_{a}.json").read_bytes()))
                if missing >= 5:
                    raise RuntimeError("Pause when connection is unstable")
            for a, res in zip(labels, results, strict=True):
                if isinstance(res, BaseException):
                    failed = True
                    print("failed", name, a, type(res).__name__, flush=True)
                    if not live:
                        raise res
        if live and failed:
            raise RuntimeError("Incomplete comparison")
    finally:
        if model:
            await model.close()
        print(budget.db.execute("SELECT phase,count(*) FROM calls GROUP BY phase").fetchall())
        budget.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=CAPS)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--recheck", action="store_true", help="Isolated GLM-5.3 probe within the same meter")
    args = parser.parse_args()
    if args.live and (not args.yes or args.limit != 240):
        parser.error("Requires --live --yes --limit 240 (shared ledger including judges)")
    asyncio.run(run(args.phase, args.live, args.recheck))
