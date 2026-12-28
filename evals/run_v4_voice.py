"""Replay current rc2 on synthetic QQ events, never requesting remote model responses.

python -m evals.run_v4_voice --suite all --rag bge
"""
from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import load_config_yaml

from evals.v4_c2c_cases import AUDIENCES, ROOT, Case, load_cases
from evals.v4_c2c_replay import Replay
from evals.v4_voice_lab import (
    FOLLOWUPS,
    LIMITS,
    VARIANTS,
    CurrentAssets,
    capture,
    followup,
    provenance,
)
from evals.voice_pairs import fingerprint


def _save(path: Path, data: dict[str, Any]) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")
    pending.replace(path)


def _checks(
    row: dict[str, Any], before: dict[str, Any], label: str, case: Case, expected: str | None,
) -> None:
    for key in ("msg0_hash", "history_hash", "sampling", "model", "route"):
        if row[key] != before[key]:
            raise ValueError(f"{case.id}/{label}: changed {key}")
    if case.group and row["request_hash"] != before["request_hash"]:
        raise ValueError(f"{case.id}/{label}: changed group request")
    if label in {"E", "F0", "F"} and before["plan_hash"] != row["plan_hash"]:
        raise ValueError(f"{case.id}/{label}: changed reaction plan")
    if label in {"E", "G"} and before["voice"]["selected"] != row["voice"]["selected"]:
        raise ValueError(f"{case.id}/{label}: changed selection")
    delta = {
        key: row[key] != before[key]
        for key in ("request_hash", "tail_hash", "without_examples_hash", "example_hash", "plan_hash",
                    "trimmed", "evidence_hash")
    }
    row["delta"] = delta
    if label != "G" and delta["without_examples_hash"] and not (delta["trimmed"] or delta["evidence_hash"]):
        raise ValueError(f"{case.id}/{label}: change outside examples with no budget explanation")
    row["budget_coupled"] = delta["evidence_hash"] or delta["trimmed"]
    if label in {"F", "G"} and not case.group:
        row["match"] = row["intents"] == ([expected] if expected else [])
        if row["voice"].get("candidates") and not row["intents"]:
            raise ValueError(f"{case.id}/{label}: silently skipped all candidates")


def _manifest(cases: list[Case], spec: dict[str, Any], limits: dict[str, int]) -> dict[str, Any]:
    fixed = spec["fixed"]
    scripts = spec["scripts"]
    if (len(cases) != limits["fixed_cases"] or len({c.id for c in cases}) != len(cases)
            or set(fixed) != {c.id.split(".")[0] for c in cases}
            or spec.get("usage") != "synthetic_dev_only" or len(scripts) != 3
            or any(len(s["turns"]) != 8 or set(s["checks"]) != {"3", "6"} for s in scripts.values())):
        raise ValueError("Invalid case inventory or incomplete script set")
    return {
        c.id: {"fixture_hash": c.fixture_hash, "audience": c.audience, "required": True,
               "history": c.history_mode, "expected_private_intent": fixed[c.id.split(".")[0]],
               "scope": "per_user", "owner_register": c.audience == "owner"}
        for c in cases
    }


async def _fixed(
    lab: Replay, assets: CurrentAssets, case: Case, labels: tuple[str, ...], expected: str | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {"id": case.id, "fixture_hash": case.fixture_hash, "arms": {}}
    before = None
    for label in labels:
        assets.activate(label)
        data, prompt = await lab._run(case, "A")
        arm = capture(lab, prompt, data["voice_trace"], owner=case.owner, group=case.group)
        arm["route"] = data["route"]
        arm["gap"] = data["gap"]
        if before is not None:
            _checks(arm, before, label, case, expected)
        row["arms"][label] = before = arm
    return row


async def _run_scripts(
    lab: Replay, assets: CurrentAssets, samples: list[Case], scripts: dict[str, Any], report: dict[str, Any],
) -> None:
    for title, spec in scripts.items():
        for who in AUDIENCES:
            sample = next(c for c in samples if c.audience == who)
            try:
                paired = {}
                for label in ("A", "G"):
                    assets.activate(label)
                    paired[label] = await followup(lab, sample, title, spec, label)
                left, right = paired["A"], paired["G"]
                for a, g in zip(left, right, strict=True):
                    if (a["id"] != g["id"] or a["fixture_hash"] != g["fixture_hash"]
                            or a["msg0_hash"] != g["msg0_hash"]
                            or (sample.group and a["request_hash"] != g["request_hash"])):
                        raise ValueError("Scripted pair mismatch")
                report["scripts"].extend([*left, *right])
            except Exception as exc:
                report["errors"].append({"id": f"{title}.{who}", "reason": _reason(exc)})


def _reason(exc: Exception) -> str:
    # Never serialize underlying network/client errors or prompt bodies.
    return str(exc)[:128] if type(exc) in {ValueError, RuntimeError} else type(exc).__name__


def summarize(report: dict[str, Any], labels: tuple[str, ...]) -> None:
    limits, rows = report["limits"], report["rows"]
    owner = sum(row["arms"]["A"]["voice"]["register"] == "owner_private" for row in rows)
    leaks = sum(
        int(row["arms"]["A"]["voice"]["register"] == "owner_private")
        for row in rows if not report["cases"][row["id"]]["owner_register"]
    )
    scripts = report["scripts"]
    summary: dict[str, Any] = {
        "planned": len(report["cases"]), "completed": len(rows), "missing": len(report["cases"]) - len(rows),
        "errors": len(report["errors"]), "owner_register": owner, "owner_leaks": leaks,
        "identity_controls": len(report["identity_controls"]),
        "static_hashes": len({a["msg0_hash"] for row in rows for a in row["arms"].values()}),
        "scripted_turns": len(scripts),
        "paired_checkpoints": sum(1 for r in scripts if r["arm"] == "G" and r["checkpoint"]),
        "by_arm": {},
    }
    report["summary"] = summary
    for label in labels:
        private = [r["arms"][label] for r in rows if r["id"].split(".")[1] in {"owner", "friend"}]
        summary["by_arm"][label] = {
            "private": len(private), "selected": sum(bool(a["intents"]) for a in private),
            "exposed": sum(a["exposed"] for a in private), "trimmed_count": sum(
                len(a["voice"]["selected"]) - len(a["delivered"]) for a in private
            ),
            "mismatch": (sum(not a["match"] for a in private) if label in {"F", "G"} else None),
            "budget_coupled": sum(bool(a.get("budget_coupled")) for a in private),
            "changed_tail": sum(bool(a.get("delta", {}).get("tail_hash")) for a in private),
            "max_tokens": max((a["tokens"] for a in private), default=0),
            "bucket": dict(Counter(a["voice"]["bucket"] for a in private)),
        }
    report["baseline_id"] = fingerprint([
        report["provenance"]["files"], report["provenance"]["code_tree_hash"],
        [(r["id"], r["fixture_hash"], r["arms"]["A"]["request_hash"]) for r in rows],
    ])
    if report["errors"] or any((v["mismatch"] or 0) > limits["selector_mismatch"]
                               for v in summary["by_arm"].values()):
        report["status"] = "fail"
    elif summary["missing"] or not rows or len(report["identity_controls"]) != 2:
        report["status"] = "incomplete"
    elif (summary["static_hashes"] != 1 or owner != limits["owner_register"] or leaks > limits["owner_leaks"]
          or (report["suite"] == "all" and (
              len(scripts) != limits["scripted_turns"] or summary["paired_checkpoints"] != limits["paired_checkpoints"]
          ))):
        report["status"] = "fail"
    else:
        report["status"] = "pass"


async def run(out: Path, *, suite: str = "all", bge: bool = False, console: Path | None = None) -> dict[str, Any]:
    if suite not in {"baseline", "matrix", "all"}:
        raise ValueError("Unknown replay suite")
    spec = json.loads(FOLLOWUPS.read_bytes())
    limits = load_config_yaml(LIMITS)["v4_private_voice"]
    cases = load_cases(audience="all", history="all")
    declared = _manifest(cases, spec, limits)
    labels = ("A",) if suite == "baseline" else tuple(VARIANTS)
    assets = CurrentAssets()
    started = datetime.now(UTC)
    out.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "run_id": started.strftime("%Y%m%dT%H%M%S%fZ"), "status": "incomplete",
        "scope": "synthetic_prompt_and_delivery_only", "semantic_review": "incomplete",
        "live_calls": 0, "planned_cost": 0, "rag": "bge" if bge else "lexical", "suite": suite,
        "provenance": provenance(assets, labels, bge, console), "limits": limits, "cases": declared,
        "planned_scripts": spec["scripts"] if suite == "all" else {},
        "rows": [], "identity_controls": [], "scripts": [], "errors": [],
    }
    _save(out / "manifest.json", report)
    async with Replay(assets=assets, bge=bge) as lab:
        for identity in ("missing", "revoked"):
            try:
                assets.activate(labels[-1])
                data, prompt = await lab._run(cases[0], "A", identity=identity)
                row = capture(lab, prompt, data["voice_trace"], owner=False, group=False)
                report["identity_controls"].append({"identity": identity, **row})
            except Exception as exc:
                report["errors"].append({"id": identity, "reason": _reason(exc)})
        for index, case in enumerate(cases, 1):
            try:
                report["rows"].append(await _fixed(lab, assets, case, labels, declared[case.id]["expected_private_intent"]))
            except Exception as exc:
                report["errors"].append({"id": case.id, "reason": _reason(exc)})
            if index % 42 == 0:
                print(f"{index}/{len(cases)} cases; {len(report['errors'])} errors", flush=True)
        if suite == "all":
            await _run_scripts(lab, assets, cases, spec["scripts"], report)
    summarize(report, labels)
    _save(out / "report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--suite", choices=["baseline", "matrix", "all"], default="all")
    parser.add_argument("--rag", choices=["lexical", "bge"], default="lexical")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--console-settings", type=Path,
                        help="Record only allowlisted saved switches, never applied to this synthetic run")
    args = parser.parse_args()
    out = args.out or ROOT / "data/v4_c2c" / datetime.now(UTC).strftime("rc2_%Y%m%dT%H%M%S%fZ")
    print(f"Local synthetic replay -> {out}", flush=True)
    report = asyncio.run(run(out, suite=args.suite, bge=args.rag == "bge", console=args.console_settings))
    print(json.dumps(report["summary"], ensure_ascii=False))
    print(report["status"])
    return int(report["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
