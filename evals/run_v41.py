"""Compare a frozen v4.0 private baseline and an opt-in character profile on synthetic scripts."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import load_dotenv_file

from evals.run_v4_c2c import _save
from evals.run_v4_transfer import mask, run_arm
from evals.v4_c2c_cases import CID, PACK, ROOT, file_digest
from evals.v4_release_inputs import current_build
from evals.v4_transfer_views import create
from evals.v4_voice_lab import CurrentAssets, provenance
from evals.voice_pairs import fingerprint

LIMITS = {"pilot": 96, "refine": 72, "confirm": 72, "holdout": 240}
FIRST = {"pilot": 1, "refine": 9, "confirm": 15, "holdout": 1}
LIBRARIES = {"A": "reviewed", "G": "profile"}
PROFILE = PACK / "private_voice_profile.json"
SEALED = {
    "tuning": "fca55d494d01e66fcc8c0860106fcab38f49bc473de020b920c323658774f147",
    "holdout": "e95f24d93641aa258751b34f517bd36951a839e5b39c25c8e367ff3c4e2b2193",
}
Row = dict[str, Any]


def fixtures(stage: str) -> dict[str, Row]:
    final = stage == "holdout"
    kind = "holdout" if final else "tuning"
    path = ROOT / f"evals/datasets/v41_private_{kind}.json"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SEALED[kind]:
        raise ValueError("Only sealed synthetic topics may be sent")
    pool = json.loads(raw)
    prefix = "H" if final else "D"
    start, n = FIRST[stage], LIMITS[stage] // 12
    batch = {f"{prefix}{i:02}": pool[f"{prefix}{i:02}"] for i in range(start, start+n)}
    if any(s["axis"] not in ("register", "language", "empathy", "mixed") or len(s["turns"]) != 6
           or not all(isinstance(t, str) and t.strip() for t in s["turns"]) for s in batch.values()):
        raise ValueError("Invalid script")
    if Counter(s["audience"] for s in batch.values()) != {"owner": n//2, "friend": n//2}:
        raise ValueError("Audience imbalance")
    return batch


def variant(arm: str) -> CurrentAssets:
    if arm not in LIBRARIES:
        raise ValueError("Unknown comparison arm")
    assets = CurrentAssets()
    if assets.config_revision == "unreviewed" or not assets.get_voice_anchors(CID)._profile_pairs:
        raise ValueError("Missing profile or unknown configuration")
    assets.activate("G")
    assets.options.private_temperature = 0.82
    assets.options.private_attunement = True
    if arm == "G":
        assets.options.private_library = "profile"
    return assets


def verify(reports: list[Row], specs: dict[str, Row], live: bool) -> None:
    by_arm = {r["arm"]: r for r in reports}
    if len(reports) != 2 or set(by_arm) != set(LIBRARIES):
        raise ValueError("Incomplete comparison")
    expected = [(name, item["audience"], i, turn) for name, item in specs.items()
                for i, turn in enumerate(item["turns"], 1)]
    common = []
    for arm, library in LIBRARIES.items():
        report = by_arm[arm]
        if report["status"] != "complete" or report["calls"] != (6*len(specs) if live else 0):
            raise RuntimeError("Incomplete generation; no automatic retry")
        actual = [(r["scene"], r["audience"], r["turn"], r["user"]) for r in report["rows"]]
        if actual != expected or any(r["arm"] != arm for r in report["rows"]):
            raise ValueError("Rows must exactly match the sealed script and arm")
        policy = report["policy"].copy()
        if policy.pop("private_library") != library:
            raise ValueError("Unexpected voice library")
        common.append(policy)
        for r in report["rows"]:
            if r["sampling"]["temperature"] != 0.82 or (live and not r["usage"]["completion_tokens"]):
                raise ValueError("Unexpected sampling or missing usage")
    if common[0] != common[1]:
        raise ValueError("Non-treatment configuration differs")
    for a, b in zip(by_arm["A"]["rows"], by_arm["G"]["rows"], strict=True):
        if any(a[k] != b[k] for k in ("user", "scene", "audience", "turn", "model", "sampling", "system_hash")):
            raise ValueError("Unmatched inputs")


async def execute(root: Path, phase: str, live: bool, yes: bool, limit: int) -> None:
    cap = LIMITS[phase]
    if live and (not yes or limit != cap):
        raise ValueError("Supply --live --yes and the exact stage --limit")
    specs = fixtures(phase)
    digest = file_digest(PROFILE)
    arms = {a: variant(a) for a in LIBRARIES}
    if digest != file_digest(PROFILE):
        raise ValueError("Profile changed during startup")
    out = root / phase
    out.mkdir(parents=True, exist_ok=False)
    # provenance() changes its input's active variant. Never pass a live arm.
    inputs = provenance(CurrentAssets(), ("G",), True, None)
    for arm, assets in arms.items():
        cfg = assets.options
        if (cfg.private_library != LIBRARIES[arm] or not cfg.private_selective or not cfg.private_rhythm
                or not cfg.private_attunement or cfg.private_temperature != 0.82):
            raise ValueError("Incorrect configuration before generation")
    inputs["effective"] = {a: fingerprint(v.get_config().model_dump(mode="json")) for a, v in arms.items()}
    inputs["entrypoint"] = "evals.run_v41"
    inputs["files"][PROFILE.relative_to(ROOT).as_posix()] = digest
    info: Row = {
        "phase": phase, "mode": "live" if live else "offline", "status": "incomplete",
        "calls": 0, "ceiling": cap if live else 0, "build": current_build(),
        "fixtures": fingerprint(specs), "provenance": inputs,
        "arms": {k: v.options.model_dump(mode="json") for k, v in arms.items()},
        "primary": "five equal dimensions then raters then paired conversations",
        "target": 8.0, "judges": 3, "profile": digest,
    }
    _save(out/"manifest.json", info)
    (out/"profile.json").write_bytes(PROFILE.read_bytes())
    _save(out/"axes.json", {k: v["axis"] for k, v in specs.items()})
    if live:
        load_dotenv_file(ROOT)
    reports = await asyncio.gather(*(run_arm(v, k, out, specs, live, cap//2) for k, v in arms.items()))
    info["calls"] = sum(r["calls"] for r in reports)
    _save(out/"manifest.json", info)
    verify(reports, specs, live)
    if live:
        panel, key = mask([x for r in reports for x in r["rows"]], specs)
        _save(out/"blind.json", panel)
        _save(out/"key.json", key)
        for name in ("blind", "key", "axes"):
            info[name+"_sha256"] = hashlib.sha256((out/f"{name}.json").read_bytes()).hexdigest()
        create(out)
    info["status"] = "complete"
    _save(out/"manifest.json", info)
    print(phase, "complete", info["calls"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--phase", choices=LIMITS, required=True)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--yes", action="store_true")
    cli.add_argument("--limit", type=int, default=0)
    opt = cli.parse_args()
    asyncio.run(execute(opt.root, opt.phase, opt.live, opt.yes, opt.limit))
