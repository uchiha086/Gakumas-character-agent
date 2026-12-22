"""Repeatable V3 engine comparison / long session. Explicit --live enables model calls."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any

from backend.app.main import create_app
from backend.engine.shared.models import utc_now

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "evals/datasets/v3_chat.json"
SCENE = re.compile(r"我.{0,6}(?:正在|刚刚|刚|现在在|还在).{0,8}(?:排练|练习|练舞|巡寮|巡房|打工|走位|兼职)")
PULL = re.compile(r"学园|排练室|练习室|定期公演|制作人|刚练完|巡寮|刚下班的我")


def validate() -> dict[str, Any]:
    suite: dict[str, Any] = json.loads(CASES.read_text(encoding="utf8"))
    pack = ROOT / "characters" / suite["character_id"]
    ids = {row["id"] for name, key in (("relationships", "entries"), ("canon_episodes", "episodes"))
           for row in json.loads((pack / f"{name}.json").read_text(encoding="utf8"))[key]}
    if len(set(suite["open"])) < 30 or len(suite["long"]) != 80 or len(suite["canon"]) != 15:
        raise ValueError("V3 suite requires >=30 open, 80 consecutive and 15 canon prompts")
    for _, pattern, ref in suite["canon"]:
        re.compile(pattern)
        if ref not in ids:
            raise ValueError(f"Missing canon source: {ref}")
    for index, pattern in suite["long_checks"].items():
        if not 1 <= int(index) <= len(suite["long"]):
            raise ValueError(f"Invalid checkpoint: {index}")
        re.compile(pattern)
    return suite


async def run(suite: dict[str, Any], mode: str, output: Path, no_drain: bool = False) -> None:
    rows: list[dict[str, Any]] = []
    now = utc_now()
    output.parent.mkdir(parents=True, exist_ok=True)
    for label in (["A", "B"] if mode == "compare" else [mode]):
        app = create_app(db_path=":memory:", enable_style_rewrite=label == "B" if label in ("A","B") else None)
        engine, assets, store = app.state.orchestrator, app.state.assets, app.state.store
        cid = suite["character_id"]
        async with app.router.lifespan_context(app):
            if mode == "compare":
                cases = [(q, "", "") for q in suite["open"][:15]] + [tuple(c) for c in suite["canon"]]
            else:
                cases = [(q, "", "") for q in suite[mode]]
            for i, (text, pattern, ref) in enumerate(cases, 1):
                sid = "long" if mode == "long" else f"q{i}"
                if mode != "long" or i == 1:
                    state = assets.get_initial_state(cid, sid)
                    state.last_interaction_at = now
                    await store.create_session(state)
                start = time.perf_counter()
                ttft = None
                trace = None
                async for event in engine.run_turn_stream(session_id=sid, user_input=text, now=now):
                    if event.event == "bubble_chunk" and ttft is None:
                        ttft = round((time.perf_counter() - start) * 1000)
                    if event.event == "trace_complete":
                        trace = event.data
                if not trace:
                    raise RuntimeError(f"Missing trace {label}:{i}")
                # --no-drain: >=50% of turns fire next turn immediately without waiting for background jobs.
                should_drain = (mode != "long") or (not no_drain) or i == 1 or (i % 4 == 0)
                if should_drain:
                    await engine.async_queue.drain_session(sid, timeout=60)
                state = await store.get_state(sid)
                answer = trace["final_output"]
                events = engine.async_queue.get_events_since(sid, 0)
                row = dict(label=label, i=i, q=text, answer=answer, ttft=ttft, path=trace["execution_path"],
                           reference=ref, keyword=bool(re.search(pattern, answer, re.I)) if ref else None,
                           scene=bool(SCENE.search(answer)), pull=bool(PULL.search(answer)),
                           markup=bool(re.search(r"<(?:判断|分析|thought|think|br|analysis)\b|\[expr:", answer, re.I)),
                           rewritten=trace["rag_retrieval"]["style_rewritten"],
                           cache=trace["cache_metrics"], post_gate=trace["post_gate"],
                           search=trace["search_status"], window=state.active_window_start_turn,
                           summary=state.rolling_summary, failed=sum(ev.event=="async_failed" for ev in events),
                           profile={s.key: s.value for s in await store.list_profile_slots(cid, sid)})
                rows.append(row)
                output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
                if i % 10 == 0:
                    print(label, i, flush=True)
        batch = [r for r in rows if r["label"] == label]
        times = sorted(r["ttft"] for r in batch if r["ttft"] is not None)
        if not times:
            raise RuntimeError(f"{label}: no visible response")
        if any(r["markup"] for r in batch):
            raise RuntimeError(f"{label}: markup in visible text")
        print(label, "samples", len(times), "P50/P95", statistics.median(times),
              times[math.ceil(.95*len(times))-1], "canon_keyword", sum(bool(r["keyword"]) for r in batch),
              "open_flags", sum(r["pull"] for r in batch if not r["reference"]),
              "scene_flags", sum(r["scene"] for r in batch))
        if mode == "long":
            await engine.async_queue.drain_session(sid, timeout=120)
            final_st = await store.get_state(sid)
            persistent_failed = await store.get_metric("async_failed")
            missed = [i for i, pattern in suite["long_checks"].items()
                      if not re.search(pattern, batch[int(i)-1]["answer"])]
            evictions = len({r["window"] for r in batch}) - 1
            print("evictions", evictions, "missed_checkpoints", missed,
                  "no_drain", no_drain, "persistent_async_failed", persistent_failed,
                  "final_profile_slots", len(batch[-1]["profile"]), "final_summary_chars", len(final_st.rolling_summary))
            if evictions < 5 or persistent_failed or any(r["markup"] for r in batch):
                raise SystemExit(1)
            if not no_drain and missed:
                raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-drain", action="store_true", help="Long mode: skip per-turn drain on half or more of turns, drain once at end")
    parser.add_argument("--mode", choices=("compare", "open", "long"), default="compare")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    dataset = validate()
    if args.live:
        suffix = "_nodrain" if args.no_drain else ""
        asyncio.run(run(dataset, args.mode, args.out or ROOT / f"data/v3_{args.mode}{suffix}.json", no_drain=args.no_drain))
    else:
        print("V3 dataset validated; use --live to run model calls")
