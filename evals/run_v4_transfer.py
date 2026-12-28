"""Paired synthetic private conversations with isolated histories and a reserved final batch."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import secrets
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import load_dotenv_file
from backend.adapters.deepseek_client import DeepSeekLLMClient

from evals.run_v4_c2c import MeteredGenerator, _save
from evals.run_v4_experience import PrivateClient, conversation, scenes
from evals.v4_c2c_cases import ROOT
from evals.v4_c2c_replay import Replay
from evals.v4_release_inputs import current_build
from evals.v4_voice_lab import CurrentAssets, provenance
from evals.voice_pairs import fingerprint

Row = dict[str, Any]
LIMITS = {"sampling": 96, "listening": 72, "polish": 72, "transfer": 240}
SEALED = {"tuning": "84cf43873bab25f8ddfeb10d22f19f107e6c29551846f12fee9ca8ce152e72d5", "transfer": "83c28649b5bb4a78eadb978339f2633921f61320cfec40cc7c9b56cb0a1dcd5e"}
AXES = ("language", "grounding", "empathy", "mixed")


def fixtures(stage: str) -> dict[str, Row]:
    if stage == "sampling":
        old = scenes()
        cases = {**old["initial"], **old["fresh"]}
        names = ["practice", "banter", "listener", "care", "snack", "ticket"]
        tags = ["grounding", "language", "empathy", "empathy", "mixed", "grounding"]
        return {f"T{i:02}": {**cases[n], "title": n, "axis": a}
                for i, (n, a) in enumerate(zip(names, tags, strict=True), 1)}
    test = stage == "transfer"
    subset = "transfer" if test else "tuning"
    raw = (ROOT / f"evals/datasets/v4_private_{subset}.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SEALED[subset]:
        raise ValueError("Unknown synthetic inputs")
    pool = json.loads(raw)
    start = 7 if stage == "polish" else 1
    keys = [("H" if test else "D") + f"{i:02}" for i in range(start, start + LIMITS[stage] // 12)]
    batch = {k: pool[k] for k in keys}
    if any(x["axis"] not in AXES or x["audience"] not in ("owner", "friend")
           or len(x["turns"]) != 6 or not all(isinstance(t, str) and t.strip() for t in x["turns"])
           for x in batch.values()):
        raise ValueError("Malformed synthetic input")
    if sum(x["audience"] == "owner" for x in batch.values()) != len(keys) // 2:
        raise ValueError("Unbalanced roles")
    return batch


def policies(stage: str) -> dict[str, Row]:
    base: Row = {"private_temperature": None, "private_attunement": False}
    cooler = dict(base, private_temperature=0.82)
    sensitive = dict(cooler, private_attunement=True)
    return {
        "sampling": {"A": base, "G": cooler},
        "listening": {"A": cooler, "G": sensitive},
        "polish": {"A": cooler, "G": sensitive},
        "transfer": {"A": base, "G": sensitive},
    }[stage]


def mask(rows: list[Row], specs: dict[str, Row]) -> tuple[Row, Row]:
    """Shuffle topic order and counterbalance sides within each audience."""
    rng = secrets.SystemRandom()
    ordered = list(specs)
    rng.shuffle(ordered)
    next_left = {"owner": rng.randrange(2)}
    next_left["friend"] = 1 - next_left["owner"]
    panel: Row = {}
    key: Row = {}
    index = {(r["scene"], r["arm"], r["turn"]): r for r in rows}
    if len(index) != len(rows) or len(rows) != 2 * sum(len(s["turns"]) for s in specs.values()):
        raise ValueError("Incomplete batch")
    for n, name in enumerate(ordered, 1):
        who = specs[name]["audience"]
        left, right = ("A", "G") if next_left[who] else ("G", "A")
        next_left[who] ^= 1
        tag = f"P{n:02}"
        key[tag] = {"scene": name, "left": left, "right": right, "audience": who}
        pairs = []
        for i, text in enumerate(specs[name]["turns"], 1):
            a, b = index[name, left, i], index[name, right, i]
            if (not a["answer"] or not b["answer"] or a["user"] != text or b["user"] != text
                    or a["audience"] != who or b["audience"] != who or a["model"] != b["model"]
                    or a["system_hash"] != b["system_hash"]):
                raise ValueError("Mismatched pair")
            pairs.append({"user": text, "left": a["answer"], "right": b["answer"]})
        panel[tag] = {"audience": who, "turns": pairs}
    return panel, key


async def worker(arm: str, out: Path, stage: str, specs: dict[str, Row], live: bool) -> Row:
    assets = CurrentAssets()
    assets.activate("G")
    variant = policies(stage)[arm]
    for k, v in variant.items():
        setattr(assets.options, k, v)
    return await run_arm(assets, arm, out, specs, live, LIMITS[stage] // 2)


async def run_arm(
    assets: CurrentAssets, arm: str, out: Path, specs: dict[str, Row], live: bool, planned: int,
) -> Row:
    """Run one isolated arm after the caller has validated the exact stage ceiling."""
    if not 0 < planned <= 120 or planned != sum(len(s["turns"]) for s in specs.values()):
        raise ValueError("Unexpected arm size")
    folder = out / arm
    folder.mkdir()
    cfg = assets.get_config().pipeline
    client = PrivateClient()
    report: Row = {
        "arm": arm, "status": "incomplete", "calls": 0, "rows": [], "planned": planned,
        "mode": "live" if live else "offline", "policy": assets.options.model_dump(mode="json"),
        "effective": fingerprint(assets.get_config().model_dump(mode="json")),
    }
    _save(folder / "report.json", report)
    model = None
    meter = None
    try:
        async with Replay(bge=True, assets=assets, client=client) as lab:
            client.lab = lab
            if live:
                provider = cfg.llm_provider
                key = os.getenv(provider.api_key_env, "").strip()
                if not key:
                    raise ValueError("Missing credentials")
                model = DeepSeekLLMClient(api_key=key, max_retries=0, trust_env=provider.trust_env,
                                          base_url=os.getenv("DEEPSEEK_BASE_URL") or provider.base_url)
                meter = MeteredGenerator(model, folder, report["planned"])
                client.client = meter
            for name, spec in specs.items():
                await conversation(lab, client, meter, name, arm, spec, report, folder)
            if len(report["rows"]) != report["planned"] or (live and report["calls"] != report["planned"]):
                raise ValueError("Unexpected count")
            report["status"] = "complete"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = (meter.problem if meter else "") or client.fault or type(exc).__name__
        print(arm, report["error"], flush=True)
        if not live:
            raise
    finally:
        report["calls"] = len(meter.used) if meter else 0
        _save(folder / "report.json", report)
        if model:
            await model.close()
    return report


def check_sampling(stage: str, batch: list[Row]) -> None:
    for report in batch:
        temperature = policies(stage)[report["arm"]]["private_temperature"]
        for row in report["rows"]:
            if row["sampling"]["temperature"] != (temperature if temperature is not None else 1.2):
                raise ValueError("Temperature not applied")
            if report["mode"] == "live" and not row["usage"]["completion_tokens"]:
                raise ValueError("Missing usage")


async def execute(root: Path, stage: str, live: bool, yes: bool, limit: int) -> None:
    if live and (not yes or limit != LIMITS[stage]):
        raise ValueError("Must confirm exact stage ceiling with --live --yes --limit")
    specs = fixtures(stage)
    if sum(len(x["turns"]) for x in specs.values()) * 2 != LIMITS[stage]:
        raise ValueError("Unexpected stage size")
    out = root / stage
    out.mkdir(exist_ok=False, parents=True)
    inputs = provenance(CurrentAssets(), ("G",), True, None)
    inputs["entrypoint"] = "evals.run_v4_transfer"
    info: Row = {"phase": stage, "mode": "live" if live else "offline", "build": current_build(),
                 "provenance": inputs, "policy": policies(stage), "fixtures": fingerprint(specs),
                 "status": "incomplete", "ceiling": limit if live else 0,
                 "primary": "mean of five equal axes per conversation, then equal-weight conversations",
                 "target": 8.0, "judges": 3, "independent_unit": "conversation"}
    _save(out / "manifest.json", info)
    _save(out / "axes.json", {k: s["axis"] for k, s in specs.items()})
    if live:
        load_dotenv_file(ROOT)
    batch = await asyncio.gather(*(worker(arm, out, stage, specs, live) for arm in ("A", "G")))
    info["calls"] = sum(r["calls"] for r in batch)
    _save(out / "manifest.json", info)
    if any(r["status"] != "complete" for r in batch):
        raise RuntimeError("Incomplete arm, retained available data; no automatic retry")
    check_sampling(stage, batch)
    if live:
        panel, key = mask([x for r in batch for x in r["rows"]], specs)
        _save(out / "blind.json", panel)
        _save(out / "key.json", key)
    info["status"] = "complete"
    _save(out / "manifest.json", info)
    print(stage, info["status"], info["calls"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=LIMITS)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    asyncio.run(execute(args.root, args.stage, args.live, args.yes, args.limit))
