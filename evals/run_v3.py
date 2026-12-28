"""Repeatable V3 engine comparison / long session. Explicit --live enables model calls."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import tempfile
import time
from functools import partial
from pathlib import Path
from typing import Any

from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.app.main import create_app
from backend.engine.shared.models import SessionAsyncEvent, utc_now

from evals.eval_gates import has_internal_markup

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
    if len(suite["long_checks"]) != 9:
        raise ValueError("V3 long suite requires 9 checkpoints")
    for index, pattern in suite["long_checks"].items():
        if not 1 <= int(index) <= len(suite["long"]):
            raise ValueError(f"Invalid checkpoint: {index}")
        re.compile(pattern)
    return suite


def verify_long(
    suite: dict[str, Any], *, answers: list[str], evicted_windows: list[int],
    watermark: int, batch_size: int,
    completed_turns: list[int], async_failed: int, settled_turns: int, reopened_matches: bool,
) -> dict[str, Any]:
    """Judge the visible answer at its original turn, independently of final settlement."""
    expected = len(suite["long"])
    missed = [
        int(i) for i, pattern in suite["long_checks"].items()
        if int(i) > len(answers) or not re.search(pattern, answers[int(i) - 1])
    ]
    failures = []
    if len(answers) != expected or settled_turns != expected:
        failures.append("turn_count")
    if len(suite["long_checks"]) != 9 or missed:
        failures.append("checkpoints")
    expected_windows = [1 + (n + 1) * batch_size for n, _ in enumerate(range(watermark, expected + 1, batch_size))]
    if not expected_windows or evicted_windows != expected_windows:
        failures.append("evictions")
    if completed_turns != list(range(1, expected + 1)):
        failures.append("async_order_or_missing")
    if async_failed:
        failures.append("async_failed")
    if not reopened_matches:
        failures.append("reopened_state")
    return {
        "settled_turns": settled_turns, "evictions": len(evicted_windows),
        "expected_windows": expected_windows, "evicted_windows": evicted_windows, "missed_checkpoints": missed,
        "async_completed": len(completed_turns), "async_failed": async_failed,
        "reopened_matches": reopened_matches, "failures": failures,
    }


async def _snapshot(store: SQLiteSessionStore, cid: str, sid: str) -> dict[str, Any]:
    state = await store.get_state(sid)
    return {
        "turn_count": state.turn_count, "window": state.active_window_start_turn,
        "summary": state.rolling_summary, "async_failed": await store.get_metric("async_failed"),
        "profile": {s.key: s.value for s in await store.list_profile_slots(cid, sid)},
    }


async def _reopen(path: Path, cid: str, sid: str) -> dict[str, Any]:
    store = SQLiteSessionStore(path)
    await store.initialize()
    try:
        return await _snapshot(store, cid, sid)
    finally:
        await store.close()


async def run(
    suite: dict[str, Any], mode: str, output: Path, no_drain: bool = False, *,
    drain_at_end_only: bool = False, scripted: bool = False,
) -> None:
    if scripted and mode != "long":
        raise ValueError("scripted fixtures only exercise the long runner")
    if drain_at_end_only and (mode != "long" or no_drain):
        raise ValueError("drain_at_end_only is a separate long-mode stress variant")
    with tempfile.TemporaryDirectory(prefix="v3_long_") as tmp:
        await _run(suite, mode, output, no_drain, drain_at_end_only, Path(tmp) / "long.db", scripted)


def _observe(completed: list[int], evictions: list[int], event: SessionAsyncEvent) -> None:
    if event.event == "async_post_done":
        completed.append(int(event.data["turn_index"]))
    elif event.event == "eviction_done":
        evictions.append(int(event.data["active_window_start_turn"]))


async def _run(
    suite: dict[str, Any], mode: str, output: Path, no_drain: bool,
    drain_at_end_only: bool, db_path: Path, scripted: bool,
) -> None:
    injected: dict[str, Any] = {}
    if scripted:
        from evals.long_smoke import ScriptedLongClient, ZeroEmbeddings

        injected = {"llm_client": ScriptedLongClient(), "embedding_provider": ZeroEmbeddings()}
        print("Scripted replies and zero embeddings. Runner verification only, not live performance.")
    rows: list[dict[str, Any]] = []
    now = utc_now()
    output.parent.mkdir(parents=True, exist_ok=True)
    for label in (["A", "B"] if mode == "compare" else [mode]):
        app = create_app(
            db_path=db_path if mode == "long" else ":memory:",
            enable_style_rewrite=label == "B" if label in ("A", "B") else None,
            **injected,
        )
        engine, assets, store = app.state.orchestrator, app.state.assets, app.state.store
        cid = suite["character_id"]
        completed: list[int] = []
        evictions: list[int] = []
        peak_pending = 0
        skipped = 0

        async with app.router.lifespan_context(app):
            if mode == "long":
                engine.async_queue.add_event_listener(partial(_observe, completed, evictions))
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
                should_drain = not drain_at_end_only and (
                    mode != "long" or not no_drain or i == 1 or i % 4 == 0
                )
                skipped += int(not should_drain)
                peak_pending = max(peak_pending, i - len(completed))
                if should_drain:
                    await engine.async_queue.drain_session(sid, timeout=60)
                state = await store.get_state(sid)
                answer = trace["final_output"]
                events = engine.async_queue.get_events_since(sid, 0)
                row = dict(label=label, scripted=scripted, i=i, q=text, answer=answer, ttft=ttft, path=trace["execution_path"],
                           drained=should_drain, system_prompt_hash=trace.get("system_prompt_hash", ""),
                           reference=ref, keyword=bool(re.search(pattern, answer, re.I)) if ref else None,
                           scene=bool(SCENE.search(answer)), pull=bool(PULL.search(answer)),
                            markup=has_internal_markup(answer) or bool(re.search(r"<br\b", answer, re.I)),
                           rewritten=trace["rag_retrieval"]["style_rewritten"],
                           cache=trace["cache_metrics"], post_gate=trace["post_gate"],
                           search=trace["search_status"], window=state.active_window_start_turn,
                           summary=state.rolling_summary, failed=sum(ev.event=="async_failed" for ev in events),
                           profile={s.key: s.value for s in await store.list_profile_slots(cid, sid)})
                rows.append(row)
                output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
                if i % 10 == 0:
                    print(label, i, flush=True)
            if mode == "long":
                # The lifespan closes the store. Finish all outstanding work before leaving it.
                await engine.async_queue.drain_session(sid, timeout=120)
                final = await _snapshot(store, cid, sid)
        batch = [r for r in rows if r["label"] == label]
        times = sorted(r["ttft"] for r in batch if r["ttft"] is not None)
        if not times or len(times) != len(batch) or any(not r["answer"].strip() for r in batch):
            raise RuntimeError(f"{label}: missing visible response")
        if any(r["markup"] for r in batch):
            raise RuntimeError(f"{label}: markup in visible text")
        print(label, "samples", len(times), "P50/P95", statistics.median(times),
              times[math.ceil(.95*len(times))-1], "canon_keyword", sum(bool(r["keyword"]) for r in batch),
              "open_flags", sum(r["pull"] for r in batch if not r["reference"]),
              "scene_flags", sum(r["scene"] for r in batch))
        if mode == "long":
            reopened = await _reopen(db_path, cid, sid)
            budget = assets.get_config().pipeline.context_budget
            result = verify_long(
                suite, answers=[r["answer"] for r in batch],
                watermark=budget.short_term_window_high_watermark, batch_size=budget.evict_batch_turns,
                evicted_windows=evictions, completed_turns=completed,
                async_failed=final["async_failed"], settled_turns=final["turn_count"],
                reopened_matches=final == reopened,
            )
            result.update(
                scripted=scripted, eligible_for_live_acceptance=not scripted and not result["failures"],
                skipped_drains=skipped, peak_unsettled_analysis=peak_pending,
                final_window=final["window"], final_profile_slots=len(final["profile"]),
                final_summary_chars=len(final["summary"]),
            )
            if not scripted:
                from evals.v4_release_inputs import current_build

                result.update(candidate_build=current_build(), execution_id=now.isoformat(),
                              model=assets.get_config().pipeline.models.dialogue_generator)
            batch[-1]["long_verification"] = result
            output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
            print("long_verification", result)
            if result["failures"]:
                raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--live", action="store_true")
    execution.add_argument("--scripted", action="store_true", help="Offline long-run plumbing check only")
    drains = parser.add_mutually_exclusive_group()
    drains.add_argument("--no-drain", action="store_true", help="Long mode: skip 59 per-turn waits")
    drains.add_argument("--drain-at-end-only", action="store_true", help="Long stress: skip all per-turn waits")
    parser.add_argument("--mode", choices=("compare", "open", "long"), default="compare")
    parser.add_argument("--yes", action="store_true", help="Confirm paid execution for this live suite")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    dataset = validate()
    if args.live and not args.yes:
        planned = 60 if args.mode == "compare" else len(dataset[args.mode])
        parser.error(f"Live execution may incur costs ({planned} dialogue turns plus auxiliary calls); confirm with --yes")
    if (args.scripted or args.no_drain or args.drain_at_end_only) and args.mode != "long":
        parser.error("scripted fixtures and drain options require --mode long")
    if args.live or args.scripted:
        suffix = "_endonly" if args.drain_at_end_only else "_nodrain" if args.no_drain else ""
        if args.scripted:
            suffix = "_scripted" + suffix
        asyncio.run(run(
            dataset, args.mode, args.out or ROOT / f"data/v3_{args.mode}{suffix}.json",
            no_drain=args.no_drain, drain_at_end_only=args.drain_at_end_only, scripted=args.scripted,
        ))
    else:
        print("V3 dataset validated; use --live to run model calls")
