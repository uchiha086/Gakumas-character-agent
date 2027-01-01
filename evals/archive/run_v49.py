"""Run from repo root with python -m evals.run_v49. One cumulative pre-dispatch ledger."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from evals.archive import v49_cases as cases

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/reviews/v49"
OLD = BASE / "baseline"
if __name__ == "__main__" and "old" in sys.argv:
    sys.path.insert(0, str(OLD))

from backend.engine.shared.models import GroupSocial, ImageEvidence  # noqa: E402 - load selected snapshot first
from evals import run_v48_web as v  # noqa: E402 - load selected snapshot first
from evals.v48_cases import Scene  # noqa: E402 - load selected snapshot first

TAG = v.TAG
CID = v.CID
GroupContext = v.GroupContext
GroupMessageItem = v.GroupMessageItem
save = v.save
NOW = datetime(2026, 12, 31, 4, tzinfo=UTC)


def check_old() -> None:
    raw = (OLD / "manifest.json").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "0bf1c83f1f06b2bb0b988e2205499b371a71b6af8691eae4765bb4eb84365ee7"
    )
    for name, expected in json.loads(raw).items():
        if hashlib.sha256((OLD / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Baseline changed")


async def vision(http: Any, endpoint: Any) -> None:
    from backend.adapters.llm_router_client import GO_VISION_MODEL
    from PIL import Image, ImageDraw

    for i in range(1, 9):
        path = BASE / f"image{i}.json"
        if path.exists():
            continue
        TAG.set(f"images/{i}")
        pic = Image.new("RGB", (480, 240), "white")
        draw = ImageDraw.Draw(pic)
        colors = ["red", "blue", "green", "orange", "purple", "black", "pink", "brown"]
        draw.ellipse((30, 30, 210, 210), fill=colors[i - 1])
        draw.polygon([(335, 30), (240, 210), (430, 210)], fill=colors[(i + 2) % 8])
        b = io.BytesIO()
        pic.save(b, format="JPEG")
        data = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
        t = time.monotonic()
        resp = await http.post(
            endpoint.base_url.rstrip("/") + "/chat/completions",
            headers={
                "x-opencode-session": "ses_"
                + hashlib.sha256(b"v49-synthetic-image").hexdigest()[:32],
                **endpoint.headers,
                "Authorization": "Bearer " + endpoint.api_key,
            },
            timeout=40,
            json={
                "model": GO_VISION_MODEL,
                "thinking": {"type": "disabled"},
                "max_tokens": 600,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "用中文简短描述图中物体的形状、颜色和位置。不要联想。",
                            },
                            {"type": "image_url", "image_url": {"url": data}},
                        ],
                    }
                ],
            },
        )
        if resp.status_code != 200:
            raise ValueError(f"vision HTTP {resp.status_code}")
        caption = resp.json()["choices"][0]["message"]["content"]
        if not caption:
            raise ValueError("No caption")
        save(path, dict(caption=caption, ms=round((time.monotonic() - t) * 1000)))
        print(i, caption[:60], flush=True)


async def play(
    scene: Scene,
    arm: str,
    assets: v.FileSystemAssetProvider,
    model: Any,
    official: v.DeepSeekWebAPI | None,
    dest: Path,
    meter: v.Meter,
    now: datetime,
) -> None:
    store = v.SQLiteSessionStore(":memory:")
    await store.initialize()
    sid = "synthetic_" + scene.name
    state = assets.get_initial_state(CID, sid)
    state.last_interaction_at = now
    await store.create_session(state)
    web = (
        v.FusionSearch(assets.get_config().pipeline.web_search, official=official)
        if scene.online and official
        else v.FrozenPages(scene)
    )
    llm = model or v.ReplayClient()
    engine = v.TurnOrchestrator(assets=assets, store=store, llm_client=llm, web_search=web)
    rows: list[dict[str, Any]] = []
    history: list[GroupMessageItem] = []
    n = int(scene.name[1:])
    silent = scene.name.startswith("S") and 17 <= n <= 24
    image = n <= 8 if scene.name.startswith("S") else scene.name.startswith("D") and n <= 2
    visual = json.loads((BASE / f"image{n}.json").read_bytes()) if image else {}
    if image:
        history.append(
            GroupMessageItem(
                speaker_id="b",
                speaker_name="乙",
                content="我上局排位只有278分",
                timestamp=(now - timedelta(seconds=8)).isoformat(),
            )
        )
    try:
        for i, question in enumerate(scene.turns):
            tag = f"{'test' if scene.online else dest.name}/{scene.name}/{arm}/{i}"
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
                    mentioned_bot=not silent and not (image and i == 0 and n <= 2),
                    social=GroupSocial(target="other", reason="addressed_other")
                    if silent
                    else None,
                    mentioned_names=["丙"] if silent else [],
                    force_reply=not silent,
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
            skip = ""
            async for event in engine.run_turn_stream(
                session_id=sid,
                user_input=question
                + ("\n[图片内容识别：" + visual["caption"] + "]" if image and i == 0 else ""),
                attachments=[ImageEvidence(visual=visual["caption"])] if image and i == 0 else None,
                now=stamp,
                group_context=room,
                speaker_policy=v.speaker_policy_for_actor(is_owner=n >= 25 and not scene.online),
            ):
                if event.event == "trace_complete":
                    tr = event.data
                elif event.event == "reply_skipped":
                    skip = event.data.get("reason") or "skipped"
                elif event.event == "error":
                    stream_error = event.data.get("code", "unknown")
            elapsed = round((time.monotonic() - started) * 1000)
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
                private_fast=audit.get("private_generation", {}).get("private_fast", False),
                voice=audit.get("voice", {}),
                research=audit.get("research", {}),
                sources=tr.get("search_sources", []),
                gate=tr.get("post_gate", {}),
                latency=tr.get("latency_ms", {}),
                usage=tr.get("cache_metrics", {}),
                ms=elapsed,
                skip=skip,
                visual=visual if not i else {},
                totals=meter.counts(),
            )
            rows.append(row)
            save(dest / f"{scene.name}_{arm}.json", rows)
            print(
                tag,
                row["research"].get("status"),
                row["reader"],
                row["ms"],
                meter.counts(),
                flush=True,
            )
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
            if not answer:
                history.pop()
    finally:
        await engine.shutdown()
        await store.close()
        await web.aclose()


async def run(args: argparse.Namespace) -> None:
    path = BASE / "budget.sqlite"
    if not args.yes or not path.exists():
        raise ValueError("Requires explicit --yes and existing shared ledger")
    meter = v.Meter(path)
    meter.caps = {"model": 1800, "tools": 240}
    v.load_dotenv_file(ROOT)
    endpoint = v.require_go(v.load_llm_provider_file(ROOT / "data/qq_llm_provider.json"))
    old = args.arm == "old"
    if old:
        check_old()
    assert (OLD in Path(sys.modules[v.TurnOrchestrator.__module__].__file__ or "").parents) == old
    async with meter.client("model") as http, meter.client("tools") as tools:
        model = v.MultiProviderLLMClient(
            {v.GO_PROVIDER: endpoint},
            default_provider=v.GO_PROVIDER,
            http_client=http,
            max_retries=0,
            trust_env=False,
        )
        try:
            if args.phase == "vision":
                await vision(http, endpoint)
                return
            if args.phase == "judge":
                from evals.archive.v49_score import judge

                await judge(model, BASE, args.jobs)
                return
            dest = BASE / args.phase if not args.repeat else BASE / args.repeat / args.phase
            dest.mkdir(exist_ok=True, parents=True)
            assets = v.FileSystemAssetProvider(OLD if old else ROOT)
            pipe = assets.get_config().pipeline
            v.project_slots(pipe, v.GO_ROUTES, only=True)
            pipe.web_search._strategy = "fusion"
            if args.arm in {"focus", "fast", "care"}:
                pipe.llm_provider.go_private_social_fast = args.arm in {"fast", "care"}
                pipe.llm_provider.go_private_social_cue = args.arm != "fast"
                pipe.understanding.room_voice = False
                pipe.understanding.precise_facets = False
            elif not old:
                pipe.understanding.room_voice = True
                pipe.understanding.precise_facets = True
            source, prefix = {
                "dev": (cases.DEV, "D"),
                "social": (cases.SOCIAL, "S"),
                "extra": (cases.EXTRA, "V"),
                "web": (cases.PUBLIC, "L"),
            }[args.phase]
            sem = asyncio.Semaphore(args.jobs)

            failed = asyncio.Event()

            async def one(n: int, line: str) -> None:
                async with sem:
                    name = f"{prefix}{n:02}"
                    scene = Scene(name, prefix != "L" and n <= 32, "", tuple(line.split("|")), "")
                    output = dest / f"{name}_{args.arm}.json"
                    if failed.is_set() or output.exists():
                        return
                    api = (
                        v.DeepSeekWebAPI(v.official_search_key(), client=tools, timeout_seconds=4.5)
                        if scene.online
                        else None
                    )
                    await play(scene, args.arm, assets, model, api, dest, meter, NOW)
                    if all(r.get("error") for r in json.loads(output.read_bytes())):
                        failed.set()

            await asyncio.gather(
                *(
                    one(i + 32 if prefix == "V" else i, s)
                    for i, s in enumerate(source.splitlines(), 1)
                    if args.start <= i <= args.end
                )
            )
        finally:
            await model.close()
            print("cumulative", meter.counts(), flush=True)
            meter.db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["vision", "dev", "social", "web", "judge", "extra"])
    p.add_argument("arm", choices=["old", "new", "focus", "fast", "care"])
    p.add_argument("--yes", action="store_true")
    p.add_argument("--repeat", choices=["second", "recovery", "validation"])
    p.add_argument("--jobs", type=int, choices=range(1, 6), default=2)
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--end", type=int, default=40)
    asyncio.run(run(p.parse_args()))
