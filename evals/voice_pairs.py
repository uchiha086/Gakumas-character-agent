"""Fail closed on stale, incomplete or unpaired voice reports. Never persist raw dialogue history."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import secrets
from pathlib import Path
from typing import Any

SHEET_FIELDS = ("pair_id", "user_input", "left_reply", "right_reply", "choice(L/R/Tie/Neither)")
KEY_FIELDS = ("pair_id", "left_label", "right_label", "case_id", "row_hash", "run_hash", "nonce")
INPUTS = ("question", "social_act", "history", "speaker_policy", "channel", "fixture_hash",
          "time", "attachments", "state_hash", "dynamic_exposed")


def fingerprint(value: Any) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf8")).hexdigest()


def _index(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    items = report.get("drift_items")
    if not isinstance(items, list) or not items:
        raise ValueError("Missing or empty case list")
    index: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Invalid voice case")
        for field in ("id", "question", "answer"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"Missing {field} in voice case")
        if item["id"] in index:
            raise ValueError(f"Duplicate case ID: {item['id']}")
        if item.get("error") or item.get("status", "ok") != "ok":
            raise ValueError(f"Failed generation: {item['id']}")
        index[item["id"]] = item
    return index


def case_manifest(items: list[dict[str, Any]]) -> dict[str, str]:
    return {item["id"]: fingerprint({k: item.get(k) for k in INPUTS}) for item in items}


def paired_rows(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    if a.get("reference_mode", "legacy") != b.get("reference_mode", "legacy"):
        raise ValueError("Cannot compare different reference modes")
    if not all(isinstance(d.get("label"), str) and d["label"].strip() for d in (a, b)) or a["label"] == b["label"]:
        raise ValueError("Two distinct labels are required")
    left, right = _index(a), _index(b)
    if left.keys() != right.keys():
        raise ValueError("Different voice case sets")
    for cid, row in left.items():
        if any(row.get(key) != right[cid].get(key) for key in INPUTS):
            raise ValueError(f"Unmatched input for {cid}")
    for key in ("character_id", "input_hashes", "pair_context"):
        if not a.get(key) or a[key] != b.get(key):
            raise ValueError(f"Missing or different {key}. Re-run legacy reports before pairing.")
    context = a["pair_context"]
    if not isinstance(context, dict) or not all(context.get(k) for k in ("model", "build", "sampling", "manifest")):
        raise ValueError("Unsealed comparison context")
    if context["manifest"] != case_manifest(list(left.values())):
        raise ValueError("Captured cases differ from the predeclared comparison manifest")
    return [(row, right[cid]) for cid, row in left.items()]


def _cell(value: str) -> str:
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def _ballot_run(a: dict[str, Any], b: dict[str, Any], nonce: str) -> str:
    return fingerprint([a["pair_context"], a["input_hashes"], a["character_id"],
                        a["label"], b["label"], a.get("reference_mode"), nonce])


def export_pairs(
    a: dict[str, Any], b: dict[str, Any], out_dir: Path, *, seed: int | None = None
) -> tuple[Path, Path]:
    pairs = paired_rows(a, b)
    rng = random.Random(seed) if seed is not None else secrets.SystemRandom()
    rng.shuffle(pairs)
    # A fresh run ID prevents accidental cross-run key reuse even with identical replies.
    nonce = secrets.token_hex(16)
    run = _ballot_run(a, b, nonce)
    rows, keys = [], []
    for i, (first, second) in enumerate(pairs, 1):
        left_label, right_label = (a["label"], b["label"])
        if rng.getrandbits(1):
            first, second, left_label, right_label = second, first, right_label, left_label
        pid = f"vbp_{run[:8]}_{i:03d}"
        row = [pid, _cell(first["question"]), _cell(first["answer"]), _cell(second["answer"])]
        rows.append([*row, ""])
        labels = [_cell(left_label), _cell(right_label), _cell(first["id"])]
        keys.append([pid, *labels, fingerprint([row, labels, run]), run, nonce])
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet = out_dir / "voice_bench_blind_sheet.csv"
    key = out_dir / "voice_bench_blind_key.csv"
    for path, header, data in ((sheet, SHEET_FIELDS, rows), (key, KEY_FIELDS, keys)):
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(data)
    return sheet, key


def _read(path: Path, header: tuple[str, ...]) -> dict[str, list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, []) != list(header):
            raise ValueError(f"Unexpected columns: {path.name}")
        rows: dict[str, list[str]] = {}
        for row in reader:
            if len(row) != len(header) or not row[0] or row[0] in rows:
                raise ValueError(f"Invalid or repeated vote: {path.name}")
            rows[row[0]] = row
    if not rows:
        raise ValueError(f"Empty file: {path.name}")
    return rows


def score_pairs(sheet: Path, key: Path, a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Check provenance and score one human preference per predeclared case, without a release verdict."""
    pairs = {item["id"]: (item, other) for item, other in paired_rows(a, b)}
    votes, keys = _read(sheet, SHEET_FIELDS), _read(key, KEY_FIELDS)
    if (votes.keys() != keys.keys() or len(votes) != len(pairs)
            or len({k[5] for k in keys.values()}) != 1):
        raise ValueError("Missing, extra or mismatched votes")
    wins = losses = ties = neither = 0
    exposed: list[float] = []
    unexposed: list[float] = []
    for pid, vote in votes.items():
        _, left_label, right_label, cid, row_hash, run, nonce = keys[pid]
        if (not nonce or run != _ballot_run(a, b, nonce) or not pid.startswith(f"vbp_{run[:8]}_")
                or fingerprint([vote[:4], [left_label, right_label, cid], run]) != row_hash
                or {left_label, right_label} != {_cell(a["label"]), _cell(b["label"])} or cid not in pairs):
            raise ValueError(f"Invalid key or changed input: {pid}")
        first, second = pairs.pop(cid)
        if left_label == _cell(b["label"]):
            first, second = second, first
        if vote[1:4] != [_cell(first["question"]), _cell(first["answer"]), _cell(second["answer"])]:
            raise ValueError(f"Ballot differs from source reports: {pid}")
        choice = vote[-1].strip().lower()
        before = wins + 0.5 * ties
        if choice == "tie":
            ties += 1
        elif choice == "neither":
            neither += 1
        elif choice in ("l", "r"):
            if (left_label if choice == "l" else right_label) == _cell(b["label"]):
                wins += 1
            else:
                losses += 1
        else:
            raise ValueError(f"Missing or invalid preference: {pid}")
        if b["label"] == "B" and isinstance(first.get("dynamic_exposed"), bool):
            group = exposed if first["dynamic_exposed"] else unexposed
            group.append(wins + 0.5 * ties - before)
    result: dict[str, Any] = {"candidate": b["label"], "n": len(votes), "wins": wins,
                              "losses": losses, "ties": ties, "neither": neither,
                              "preference": (wins + 0.5 * ties) / len(votes)}
    if exposed or unexposed:
        for name, values in (("dynamic_exposed", exposed), ("identical_request_control", unexposed)):
            result[name] = {"n": len(values), "preference": sum(values) / len(values) if values else None}
    return result
