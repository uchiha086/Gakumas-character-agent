"""In-memory ratings, locally generated placeholder turns, and the real three-view workflow."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from evals.v4_transfer_views import VIEWS, collect, create
from evals.v41_score import main, score


def _save(path: Path, value: Any) -> None:
    path.write_bytes(json.dumps(value, ensure_ascii=False).encode() + b"\r\n")


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seal(folder: Path) -> None:
    manifest = _read(folder / "manifest.json")
    for name in ("blind", "axes", "key"):
        manifest[name + "_sha256"] = _digest(folder / (name + ".json"))
    _save(folder / "manifest.json", manifest)


def _batch(folder: Path, phase: str = "holdout") -> None:
    first, size = {"pilot": (1, 8), "refine": (9, 6), "confirm": (15, 6), "holdout": (1, 20)}[phase]
    keys, axes, panels = {}, {}, {}
    for i in range(size):
        scene = ("H" if phase == "holdout" else "D") + f"{i + first:02d}"
        tag = f"P{i + 1:02d}"
        left, right = ("A", "G") if i % 4 < 2 else ("G", "A")
        who = "friend" if i % 2 == 0 else "owner"
        axes[scene] = ("register", "language", "empathy", "mixed")[i % 4]
        keys[tag] = {"scene": scene, "left": left, "right": right, "audience": who}
        panels[tag] = {"audience": who, "turns": [
            {"user": f"placeholder {i} {turn}", "left": left, "right": right} for turn in range(6)
        ]}
    _save(folder / "manifest.json", {
        "phase": phase, "mode": "live", "status": "complete", "calls": size * 12, "ceiling": size * 12,
    })
    _save(folder / "key.json", keys)
    _save(folder / "axes.json", axes)
    _save(folder / "blind.json", panels)
    _seal(folder)
    create(folder)
    for name in VIEWS:
        path = folder / name / "blind.json"
        votes = {}
        for tag, panel in _read(path).items():
            direction = "left" if panel["turns"][0]["left"] == "G" else "right"
            # Each topic's G score is 7 or 9, A is always one point lower.
            g = [10, 8, 7, 10, 10] if panel["audience"] == "owner" else [8, 6, 5, 8, 8]
            a = [x - 1 for x in g]
            votes[tag] = {
                "left": g if direction == "left" else a, "right": a if direction == "left" else g,
                "pick": direction if name != "r3" else "tie", "why": "synthetic",
            }
        _save(folder / name / "vote.json", {
            "judge": name, "blind_hash": _digest(path), "votes": votes,
        })
    collect(folder)


def test_restored_views_score_equal_weight_scenes_and_axes(tmp_path, monkeypatch):
    _batch(tmp_path)
    monkeypatch.setattr(sys, "argv", ["score", str(tmp_path)])
    assert main() == 0
    result = _read(tmp_path / "scores.json")
    assert result == score(tmp_path)
    assert not result["human_release_evidence"]
    group = result["groups"]["A_vs_G"]
    assert group["majorities"]["G"] == 20
    assert group["votes"]["G"] == 40 and group["votes"]["tie"] == 20
    analysis = result["analysis"]
    assert analysis["overall"]["G"]["mean"] == 8
    assert analysis["overall"]["delta"] == {"mean": 1.0, "ci95": [1, 1]}
    assert analysis["target"]["eligible"] and analysis["target"]["mean_at_least_8"]
    assert not analysis["target"]["ci_lower_at_least_8"]
    assert analysis["bootstrap"]["draws"] == 10000
    expected = {"japanese": 9, "natural": 7, "empathy": 6, "continuity": 9, "experience": 9}
    assert result["axes"] == list(expected)
    assert group["scores"]["G"]["axes"] == expected
    assert {name: d["G"]["mean"] for name, d in analysis["dimensions"].items()} == expected
    assert group["topics"]["P02"]["scores"]["G"]["axes"]["empathy"] == 7
    assert analysis["by_audience"]["friend"]["scores"]["A"]["axes"]["continuity"] == 7
    assert analysis["by_axis"]["empathy"]["scores"]["G"]["axes"]["empathy"] == 5


@pytest.mark.parametrize("phase", ["pilot", "refine", "confirm"])
def test_tuning_never_eligible(tmp_path, phase):
    _batch(tmp_path, phase)
    a = score(tmp_path)["analysis"]
    assert a["overall"]["G"]["mean"] == 8
    assert not a["target"]["eligible"] and not a["target"]["mean_at_least_8"]


@pytest.mark.parametrize(("field", "value"), [
    ("status", "incomplete"), ("mode", "offline"), ("phase", "pilot"), ("calls", 239),
    ("ceiling", 241), ("calls", "240"), ("key_sha256", ""), ("axes_sha256", None),
    ("blind_sha256", "x"),
])
def test_rejects_invalid_manifest(tmp_path, field, value):
    _batch(tmp_path)
    path = tmp_path / "manifest.json"
    _save(path, {**_read(path), field: value})
    with pytest.raises(ValueError):
        score(tmp_path)


@pytest.mark.parametrize("problem", [
    "duplicate", "missing", "foreign", "axis", "arm", "audience", "turns", "judge",
    "score", "missing_vote", "hash", "missing_seal",
])
def test_rejects_incomplete_or_invalid_panel(tmp_path, problem):
    _batch(tmp_path)
    keys = _read(tmp_path / "key.json")
    panel = _read(tmp_path / "blind.json")
    axes = _read(tmp_path / "axes.json")
    ballot = _read(tmp_path / "judge_b.json")
    if problem == "duplicate":
        keys["P01"]["scene"] = "H02"
    elif problem == "missing":
        del keys["P20"]
    elif problem == "foreign":
        keys["P01"]["scene"] = "D01"
        axes["D01"] = axes.pop("H01")
    elif problem == "axis":
        axes["H01"] = "language"
    elif problem == "arm":
        keys["P01"]["left"] = "G2"
    elif problem == "audience":
        keys["P01"]["audience"] = panel["P01"]["audience"] = "owner"
    elif problem == "turns":
        panel["P01"]["turns"].pop()
    elif problem == "judge":
        ballot["judge"] = "R1"
    elif problem == "score":
        ballot["votes"]["P02"]["left"][1] = 7.2
    elif problem == "missing_vote":
        del ballot["votes"]["P03"]
    elif problem == "hash":
        ballot["blind_hash"] = "changed"
    _save(tmp_path / "key.json", keys)
    _save(tmp_path / "axes.json", axes)
    _save(tmp_path / "blind.json", panel)
    _save(tmp_path / "judge_b.json", ballot)
    _seal(tmp_path)
    if problem == "missing_seal":
        data = _read(tmp_path / "manifest.json")
        del data["key_sha256"]
        _save(tmp_path / "manifest.json", data)
    with pytest.raises(ValueError):
        score(tmp_path)
