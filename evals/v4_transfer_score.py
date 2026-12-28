"""Score internal A/G transfer panels, resampling whole paired conversations."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import TypeAdapter

from evals.v4_experience_score import AXES, Ballot, Key, Panel, aggregate, unique
from evals.v4_experience_score import score as score_panel

SEED = 20261227
DRAWS = 10_000
ARMS = ("A", "G")
SCENE = re.compile(r"(?:H(?:0[1-9]|1[0-9]|20)|D(?:0[1-9]|1[0-2])|T0[1-6])")
CATEGORIES = {"language", "grounding", "empathy", "mixed"}


def _summary(keys: dict[str, Key], ballots: list[Ballot]) -> dict[str, Any]:
    group = aggregate(keys, ballots)
    return {name: group[name] for name in ("topic_count", "vote_count", "scores", "votes", "majorities")}


def _analysis(
    keys: dict[str, Key], ballots: list[Ballot], categories: dict[str, str],
) -> dict[str, Any]:
    # Sum the original integer marks before division. The panel's display means are rounded.
    ordered = sorted(keys.items(), key=lambda item: item[1].scene)
    marks = np.asarray([
        [[b.votes[tag].left if key.left == arm else b.votes[tag].right for b in ballots]
         for arm in ARMS] for tag, key in ordered
    ], dtype=np.int64).sum(axis=2)
    paired = np.concatenate((marks, marks[:, 1:2] - marks[:, :1]), axis=1)
    paired = np.concatenate((paired, paired.sum(axis=2, keepdims=True)), axis=2)
    n = len(keys)
    denominator = n * len(ballots) * np.asarray([1] * len(AXES) + [len(AXES)])
    means = paired.sum(axis=0) / denominator
    # One shared draw per replicate keeps the two arms, five ratings and judges together.
    indices = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    samples = paired[indices].sum(axis=1)
    intervals = np.quantile(samples, [0.025, 0.975], axis=0, method="linear") / denominator

    def metric(column: int) -> dict[str, Any]:
        return {
            label: {"mean": float(means[i, column]), "ci95": intervals[:, i, column].tolist()}
            for i, label in enumerate((*ARMS, "delta"))
        }

    def breakdown(field: dict[str, str]) -> dict[str, Any]:
        return {
            label: _summary({tag: k for tag, k in ordered if field[k.scene] == label}, ballots)
            for label in sorted(set(field.values()))
        }

    enough = len(ballots) >= 3
    return {
        "topic_count": n, "judge_count": len(ballots), "difference": "G - A",
        "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "paired_scene", "method": "percentile",
                      "confidence": 0.95, "fixed_judges_and_replies": True},
        "overall": metric(-1),
        "dimensions": {name: metric(i) for i, name in enumerate(AXES)},
        "target": {
            "arm": "G", "threshold": 8.0, "minimum_judges": 3, "eligible": enough,
            "mean_at_least_8": enough and bool(means[1, -1] >= 8.0),
            "ci_lower_at_least_8": enough and bool(intervals[0, 1, -1] >= 8.0),
        },
        "by_audience": breakdown({k.scene: k.audience for k in keys.values()}),
        "by_axis": breakdown(categories),
    }


def score(folder: Path, files: list[Path]) -> dict[str, Any]:
    """Keep the original panel report and add transfer diagnostics, never a release decision."""
    result = score_panel(folder, files)
    if set(result["groups"]) != {"A_vs_G"}:
        raise ValueError("Every topic must compare A and G")
    raw = (folder / "blind.json").read_bytes()
    panels = TypeAdapter(dict[str, Panel]).validate_python(json.loads(raw, object_pairs_hook=unique))
    keys = TypeAdapter(dict[str, Key]).validate_python(
        json.loads((folder / "key.json").read_bytes(), object_pairs_hook=unique)
    )
    categories = TypeAdapter(dict[str, str]).validate_python(
        json.loads((folder / "axes.json").read_bytes(), object_pairs_hook=unique), strict=True
    )
    if (len(categories) != len(keys) or categories.keys() != {k.scene for k in keys.values()}
            or not set(categories.values()) <= CATEGORIES):
        raise ValueError("Need exactly one valid axis per unique scene")
    if hashlib.sha256(raw).hexdigest() != result["blind_hash"] or panels.keys() != keys.keys():
        raise ValueError("Panel changed while scoring")
    for tag, k in keys.items():
        if (not SCENE.fullmatch(k.scene) or k.audience not in {"owner", "friend"}
                or k.audience != panels[tag].audience or {k.left, k.right} != set(ARMS)
                or len(panels[tag].turns) not in (6, 8)):
            raise ValueError("Expected known scene IDs, private audiences and six or eight paired turns")
    ballots = [Ballot.model_validate(json.loads(f.read_bytes(), object_pairs_hook=unique)) for f in files]
    if (any(b.blind_hash != result["blind_hash"] or b.votes.keys() != keys.keys() for b in ballots)
            or aggregate(keys, ballots) != result["groups"]["A_vs_G"]):
        raise ValueError("Panel or ballots changed while scoring")
    result["analysis"] = _analysis(keys, ballots, categories)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ballots", type=Path, nargs="+", required=True)
    opt = parser.parse_args()
    result = score(opt.folder, opt.ballots)
    out = opt.folder / "scores.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
