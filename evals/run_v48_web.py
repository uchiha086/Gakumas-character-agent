"""Synthetic paired search evaluation. No credentials or network without --live --yes.

python -m evals.run_v48_web dev
python -m evals.run_v48_web test --suite both --limit 8
python -m evals.run_v48_web show
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sqlite3
import time
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
from backend.adapters.ds_web_api import DeepSeekWebAPI
from backend.adapters.fusion_search import FusionSearch
from backend.adapters.llm_router_client import GO_PROVIDER, MultiProviderLLMClient
from backend.adapters.qq_bot.audience import speaker_policy_for_actor
from backend.adapters.qq_bot.llm_provider_service import load_llm_provider_file
from backend.adapters.qq_bot.opencode_mode import GO_ROUTES, project_slots, require_go
from backend.adapters.search_factory import official_search_key
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import GroupContext, GroupMessageItem

from evals.v4_c2c_replay import ReplayClient
from evals.v48_cases import DEV, FROZEN, ONLINE, FrozenPages, Scene
from evals.v48_trials import (
    CASES,
    DEFAULT_ARMS,
    archive,
    check_arms,
    complete,
    csv,
    run_name,
    split,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/reviews/v48"
CID = "fujita_kotone"
ARMS = DEFAULT_ARMS
CAP = {"model": 1000, "tools": 300}
TAG: ContextVar[str] = ContextVar("evaluation_tag", default="")
PREFIX: ContextVar[str] = ContextVar("trial_prefix", default="")


def save(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


class Meter:
    """Commit before dispatch, including retries and failed requests. Shared across phases."""

    def __init__(self, path: Path, *, caps: dict[str, int] | None = None):
        self.db = sqlite3.connect(path, timeout=10)
        self.caps = {k: min(v, caps[k]) if caps else v for k, v in CAP.items()}
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY,kind TEXT,op TEXT,tag TEXT,code INT)"
        )
        self.exhausted = False

    def counts(self) -> dict[str, int]:
        return dict(self.db.execute("SELECT kind,COUNT(*) FROM attempts GROUP BY kind"))

    async def charge(self, request: httpx.Request, expected: str) -> None:
        url = request.url
        tag = TAG.get()
        if not tag or url.scheme != "https" or request.method != "POST" or url.port is not None:
            raise ValueError("Unauthorized request")
        if url.host == "api.deepseek.com" and url.path in {"/v1/tools/search", "/v1/tools/fetch"}:
            kind, op = "tools", url.path.split("/")[-1]
            if not re.match(r"^(?:run/[a-z0-9_-]{1,40}/)?test/L\d{2}/", tag):
                raise ValueError("Live tools outside the public suite")
        elif url.host == "opencode.ai" and url.path in {
            "/zen/go/v1/chat/completions",
            "/inference/go/v1/chat/completions",
        }:
            kind, op = "model", json.loads(request.content)["model"]
        else:
            raise ValueError("Unexpected endpoint")
        if kind != expected:
            raise ValueError("Cross-provider request")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.counts().get(kind, 0) >= self.caps[kind]:
                self.exhausted = True
                raise ValueError("Budget exhausted")
            row = self.db.execute("INSERT INTO attempts(kind,op,tag) VALUES(?,?,?)", (kind, op, tag))
            request.extensions["v48_id"] = row.lastrowid

    async def record(self, response: httpx.Response) -> None:
        with self.db:
            self.db.execute(
                "UPDATE attempts SET code=? WHERE id=?",
                (response.status_code, response.request.extensions["v48_id"]),
            )

    def client(self, kind: str) -> httpx.AsyncClient:
        async def debit(request: httpx.Request) -> None:
            await self.charge(request, kind)

        return httpx.AsyncClient(
            trust_env=False,
            follow_redirects=False,
            event_hooks={"request": [debit], "response": [self.record]},
        )


def scenes(args: argparse.Namespace) -> tuple[Scene, ...]:
    if args.scenes is not None:
        return tuple(CASES[n] for n in args.scenes)
    if args.phase == "dev":
        return DEV[: args.limit]
    n = args.limit
    if args.suite == "both":
        return FROZEN[:n] + ONLINE[: None if n is None else max(1, n // 2)]
    return (FROZEN if args.suite == "frozen" else ONLINE)[:n]


def provenance() -> dict[str, str]:
    paths = [
        p
        for folder in ("backend/engine", "backend/adapters", "configs", "prompts", "characters/" + CID)
        for p in (ROOT / folder).rglob("*")
        if p.is_file() and p.suffix in {".py", ".yaml", ".md", ".json"}
    ]
    paths.extend(
        [
            Path(__file__),
            ROOT / "evals/v48_cases.py",
            ROOT / "evals/v48_trials.py",
            ROOT / "shared_canon/world_canon.json",
        ]
    )
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def assets_for(arm: str) -> FileSystemAssetProvider:
    assets = FileSystemAssetProvider(ROOT, pipeline_overrides={"web_search": {"reliability_mode": arm}})
    pipe = assets.get_config().pipeline
    project_slots(pipe, GO_ROUTES, only=True)
    pipe.web_search._strategy = "fusion"
    if pipe.web_search.reliability_mode != arm:
        raise ValueError("Wrong reliability arm")
    return assets


async def play(
    scene: Scene,
    arm: str,
    assets: FileSystemAssetProvider,
    model: Any,
    official: DeepSeekWebAPI | None,
    dest: Path,
    meter: Meter,
    now: datetime,
) -> None:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    sid = "synthetic_" + scene.name
    state = assets.get_initial_state(CID, sid)
    state.last_interaction_at = now
    await store.create_session(state)
    web = (
        FusionSearch(assets.get_config().pipeline.web_search, official=official)
        if scene.online and official
        else FrozenPages(scene)
    )
    llm = model or ReplayClient()
    engine = TurnOrchestrator(assets=assets, store=store, llm_client=llm, web_search=web)
    rows: list[dict[str, Any]] = []
    history: list[GroupMessageItem] = []
    try:
        for i, question in enumerate(scene.turns):
            tag = f"{PREFIX.get() or dest.name}/{scene.name}/{arm}/{i}"
            TAG.set(tag)
            if not model:
                llm.calls = 0
            if meter.exhausted:
                raise RuntimeError("Budget exhausted")
            room = (
                GroupContext(
                    mode="group",
                    speaker_id="a",
                    speaker_name="甲",
                    group_name="同好会",
                    mentioned_bot=True,
                    force_reply=True,
                    recent_messages=list(history),
                    group_scope="synthetic",
                    trigger_message_id=str(i + 1),
                )
                if scene.group
                else None
            )
            stamp = now + timedelta(seconds=40 * i)
            started = time.monotonic()
            tr: dict[str, Any] = {}
            stream_error = ""
            async for event in engine.run_turn_stream(
                session_id=sid,
                user_input=question,
                now=stamp,
                group_context=room,
                speaker_policy=speaker_policy_for_actor(is_owner=False),
            ):
                if event.event == "trace_complete":
                    tr = event.data
                elif event.event == "error":
                    stream_error = event.data.get("code", "unknown")
            await engine.drain_session_jobs(sid)
            answer = tr.get("final_output", "")
            audit = tr.get("rag_retrieval", {}).get("retrieval_status", {})
            row = dict(
                question=question,
                answer=answer,
                error=stream_error,
                aborted=tr.get("aborted", False),
                model=tr.get("dialogue_model"),
                sampling=tr.get("sampling"),
                system=tr.get("system_prompt_hash"),
                reader=audit.get("understanding", {}).get("status"),
                voice=audit.get("voice", {}),
                research=audit.get("research", {}),
                sources=tr.get("search_sources", []),
                gate=tr.get("post_gate", {}),
                latency=tr.get("latency_ms", {}),
                usage=tr.get("cache_metrics", {}),
                ms=round((time.monotonic() - started) * 1000),
                totals=meter.counts(),
            )
            rows.append(row)
            save(dest / f"{scene.name}_{arm}.json", rows)
            print(tag, row["research"].get("status"), row["reader"], row["ms"], meter.counts(), flush=True)
            if not answer.strip() or tr.get("aborted") or stream_error or meter.exhausted:
                raise RuntimeError("Incomplete turn. Inspect the saved attempt before continuing.")
            history.extend(
                [
                    GroupMessageItem(
                        speaker_id="a",
                        speaker_name="甲",
                        content=question,
                        message_id=str(i + 1),
                        timestamp=stamp.isoformat(),
                    ),
                    GroupMessageItem(
                        speaker_id="bot",
                        speaker_name="琴音",
                        content=answer,
                        is_bot=True,
                        authored_by_self=True,
                        source="delivered",
                        timestamp=stamp.isoformat(),
                    ),
                ]
            )
    finally:
        await engine.shutdown()
        await store.close()
        await web.aclose()


async def compare(
    args: argparse.Namespace, dest: Path, model: Any, tools: httpx.AsyncClient, meter: Meter
) -> None:
    selected = scenes(args)
    arms = args.arms
    names = [s.name for s in selected]
    metadata = dict(
        live=bool(model),
        files=provenance(),
        scenes=names,
        arms=list(arms),
        models=GO_ROUTES,
        strategy="fusion",
        post_analyzer=False,
        run=args.run,
        partition=split(names, arms) if args.run else "legacy",
    )
    manifest = dest / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text("utf8")) != metadata:
            raise ValueError("Evaluation inputs changed. Do not combine different snapshots.")
    else:
        if any(dest.glob("*.json")):
            raise ValueError("Unidentified prior results in run directory")
        save(manifest, metadata)
    assets = {a: assets_for(a) for a in arms}
    prefix = f"run/{args.run}/{args.phase}" if args.run else args.phase
    clock_file = dest / "clock.json"
    if not clock_file.exists():
        save(clock_file, {"start": datetime.now(UTC).replace(microsecond=0).isoformat()})
    now = datetime.fromisoformat(json.loads(clock_file.read_bytes())["start"])
    lock = asyncio.Semaphore(args.jobs)
    stop = asyncio.Event()

    async def branch(scene: Scene, arm: str) -> None:
        path = dest / f"{scene.name}_{arm}.json"
        generator = GO_ROUTES["dialogue_generator"]
        if complete(path, scene, generator):
            print("reused", scene.name, arm, flush=True)
            return
        if (dest / "key.json").exists():
            raise ValueError("An exported blind set cannot be rewritten")
        if path.exists():
            archive(path, "prior_incomplete")
        for i in range(args.retries + 1):
            if meter.exhausted:
                raise RuntimeError("Budget exhausted")
            try:
                # FusionSearch closes its wrapper when each isolated session ends.
                # Only the metered HTTP transport may be shared across arms.
                api = (
                    DeepSeekWebAPI(official_search_key(), client=tools, timeout_seconds=4.5)
                    if (model and scene.online)
                    else None
                )
                await play(scene, arm, assets[arm], model, api, dest, meter, now)
                if not complete(path, scene, generator):
                    raise RuntimeError("Incomplete or fallback dialogue")
                return
            except Exception as exc:
                archive(path, type(exc).__name__)
                if meter.exhausted or i >= args.retries:
                    raise
                print("retry", scene.name, arm, type(exc).__name__, flush=True)
                await asyncio.sleep(1)

    async def pair(index: int, scene: Scene) -> None:
        async with lock:
            if stop.is_set():
                return
            token = PREFIX.set(prefix)
            try:
                first = index % len(arms)
                for arm in arms[first:] + arms[:first]:
                    await branch(scene, arm)
            except Exception:
                if meter.exhausted:
                    stop.set()
                raise
            finally:
                PREFIX.reset(token)

    results = await asyncio.gather(
        *(pair(i, scene) for i, scene in enumerate(selected)), return_exceptions=True
    )
    for result in results:
        if isinstance(result, BaseException):
            raise result


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["show", "dev", "test", "prepare", "judge", "score"])
    parser.add_argument("--suite", choices=["frozen", "online", "both"], default="both")
    parser.add_argument("--limit", type=int, choices=range(1, 25))
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--run", type=run_name, default=None)
    parser.add_argument("--arms", type=csv)
    parser.add_argument("--scenes", type=csv)
    parser.add_argument("--retries", type=int, choices=range(3), default=1)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--models", type=int, default=0)
    parser.add_argument("--tools", type=int, default=0)
    args = parser.parse_args(argv)
    if (args.arms or args.scenes) and not args.run:
        parser.error("--arms/--scenes require --run")
    if args.scenes and (args.limit is not None or args.suite != "both"):
        parser.error("--scenes cannot be combined with --limit or --suite")
    if args.phase not in {"dev", "test"} and (args.scenes or args.arms):
        parser.error("Panels use the run manifest. Specify --run only.")
    try:
        args.arms = check_arms(args.arms or ARMS)
        if args.run and args.phase in {"dev", "test"}:
            names = list(args.scenes) if args.scenes else [s.name for s in scenes(args)]
            partition = split(names, args.arms)
            if (args.phase == "dev") != (partition == "dev"):
                parser.error("Use dev only for D01/D02")
    except ValueError as exc:
        parser.error(str(exc))
    if args.live and args.phase in {"test", "dev", "judge"}:
        if not args.yes or (args.models, args.tools) not in {(200, 60), (CAP["model"], CAP["tools"])}:
            parser.error("Requires --live --yes --models 1000 --tools 300 (cumulative caps)")
    return args


async def run(args: argparse.Namespace) -> None:
    folder = BASE if args.live or args.phase == "show" else BASE / "dry"
    if args.live and not args.run and args.phase != "show":
        if args.phase == "score":
            print(json.loads((folder / "test/scores.json").read_bytes())["overall"])
            return
        raise ValueError("First live results are sealed. Choose --run for new trials.")
    dest = folder / "runs" / args.run if args.run else folder / ("dev" if args.phase == "dev" else "test")
    paid = args.live and args.phase in {"test", "dev", "judge"}
    if paid and not (folder / "budget.sqlite").is_file():
        raise ValueError("Missing shared cumulative budget database")
    dest.mkdir(exist_ok=True, parents=True)
    meter = Meter(
        folder / "budget.sqlite", caps={"model": args.models, "tools": args.tools} if paid else None
    )
    model = None
    try:
        if paid and (meter.counts().get("model", 0) < 188 or meter.counts().get("tools", 0) < 9):
            raise ValueError("Budget must include the original paid attempts")
        if args.phase == "show":
            print(list(meter.db.execute("SELECT op,code,COUNT(*) FROM attempts GROUP BY op,code")))
            return
        async with meter.client("model") as http, meter.client("tools") as tools:
            if args.live and args.phase in {"test", "dev", "judge"}:
                load_dotenv_file(ROOT)
                endpoint = require_go(load_llm_provider_file(ROOT / "data/qq_llm_provider.json"))
                model = MultiProviderLLMClient(
                    {GO_PROVIDER: endpoint},
                    default_provider=GO_PROVIDER,
                    http_client=http,
                    max_retries=0,
                    trust_env=False,
                )
            if args.phase in {"dev", "test"}:
                await compare(args, dest, model, tools, meter)
            else:
                from evals.v48_ballot import ballots

                await ballots(dest, args.phase, model, TAG, args.jobs, retries=args.retries)
    finally:
        if model:
            await model.close()
        print("cumulative", meter.counts(), flush=True)
        meter.db.close()


if __name__ == "__main__":
    asyncio.run(run(arguments()))
