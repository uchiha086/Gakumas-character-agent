"""Score v4.1 private conversations after restoring the three anonymous views."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter

from evals.v4_experience_score import AXES as V4_AXES
from evals.v4_experience_score import Ballot, Key, Panel, aggregate, unique
from evals.v4_transfer_score import _analysis
from evals.v4_transfer_views import OUT

AXES = ("japanese", "natural", "empathy", "continuity", "experience")
CATEGORIES = ("register", "language", "empathy", "mixed")
RANGES = {
    "pilot": range(1, 9), "refine": range(9, 15), "confirm": range(15, 21),
    "holdout": range(1, 21),
}


class Manifest(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    phase: Literal["pilot", "refine", "confirm", "holdout"]
    mode: Literal["live"]
    status: Literal["complete"]
    calls: int
    ceiling: int


def _labels(columns: dict[str, Any]) -> dict[str, Any]:
    # The v4 aggregator uses positions 0..4. Re-label *all* outputs without
    # mutating its global axes or renaming free-form strings in judge comments.
    return {new: columns[old] for old, new in zip(V4_AXES, AXES, strict=True)}


def _label_scores(group: dict[str, Any]) -> None:
    for summary in group["scores"].values():
        summary["axes"] = _labels(summary["axes"])


def score(folder: Path) -> dict[str, Any]:
    """Reject incomplete batches. Only H01–H20 count toward the primary target."""
    raw = {p: (folder / p).read_bytes()
           for p in ("manifest.json", "axes.json", "blind.json", "key.json", *OUT)}
    data = {p: json.loads(blob, object_pairs_hook=unique) for p, blob in raw.items()}
    hashes = {p: hashlib.sha256(blob).hexdigest() for p, blob in raw.items()}
    manifest = Manifest.model_validate(data["manifest.json"])
    for name in ("blind", "key", "axes"):
        field = f"{name}_sha256"
        expected = data["manifest.json"].get(field)
        if (manifest.phase == "holdout" or field in data["manifest.json"]) and expected != hashes[f"{name}.json"]:
            raise ValueError(f"Manifest does not match {name}.json")

    primary = manifest.phase == "holdout"
    prefix = "H" if primary else "D"
    scenes = {f"{prefix}{i:02d}" for i in RANGES[manifest.phase]}
    size = len(scenes)
    if manifest.calls != size * 6 * 2 or manifest.ceiling != manifest.calls:
        raise ValueError("Expected exactly one call per arm and turn within the stage ceiling")

    keys = TypeAdapter(dict[str, Key]).validate_python(data["key.json"])
    panels = TypeAdapter(dict[str, Panel]).validate_python(data["blind.json"])
    labels = TypeAdapter(dict[str, str]).validate_python(data["axes.json"], strict=True)
    if (len(keys) != size or panels.keys() != keys.keys() or {k.scene for k in keys.values()} != scenes
            or labels.keys() != scenes or not set(labels.values()) <= set(CATEGORIES)):
        raise ValueError("Missing, duplicate or unexpected topic, key or category")
    if primary and Counter(labels.values()) != {name: 5 for name in CATEGORIES}:
        raise ValueError("Holdout requires five topics in each category")
    if Counter(k.audience for k in keys.values()) != {"friend": size // 2, "owner": size // 2}:
        raise ValueError("Unbalanced private audiences")
    for tag, key in keys.items():
        if (not tag.strip() or key.audience != panels[tag].audience or len(panels[tag].turns) != 6
                or {key.left, key.right} != {"A", "G"}):
            raise ValueError("Need six paired A/G turns for the same speaker per topic")

    ballots = [Ballot.model_validate(data[name]) for name in OUT]
    if len({b.judge.casefold() for b in ballots}) != 3:
        raise ValueError("Need three distinct judges")
    if any(b.blind_hash != hashes["blind.json"] or b.votes.keys() != keys.keys() for b in ballots):
        raise ValueError("Incomplete ballot, extra topic or mismatched blind hash")

    group = aggregate(keys, ballots)
    analysis = _analysis(keys, ballots, labels)
    analysis["dimensions"] = _labels(analysis["dimensions"])
    for summary in (group, *group["topics"].values(), *analysis["by_audience"].values(),
                    *analysis["by_axis"].values()):
        _label_scores(summary)
    if not primary:
        analysis["target"].update(eligible=False, mean_at_least_8=False, ci_lower_at_least_8=False)
    return {
        "scope": "internal_ai_dev_only", "human_release_evidence": False,
        "phase": manifest.phase, "calls": manifest.calls, "input_hashes": hashes,
        "blind_hash": hashes["blind.json"], "judges": [b.judge for b in ballots],
        "axes": list(AXES), "majority_rule": "strictly more than half of judges per topic",
        "groups": {"A_vs_G": group}, "analysis": analysis,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    result = score(folder)
    out = folder / "scores.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
