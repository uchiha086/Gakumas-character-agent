"""Synthetic ratings only. No actual evaluation questions or votes are loaded."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from evals.v4_experience_score import score as panel_score
from evals.v4_transfer_score import main, score


def write(path: Path, value: Any) -> Path:
    path.write_text(json.dumps(value), encoding="utf8")
    return path


def fixture(
    folder: Path, *, codes: tuple[str, str] = ("H01", "H02"),
    turns: int = 6, audience: str = "owner", arm: str = "G",
) -> list[Path]:
    keys = {
        "p": {"left": arm, "right": "A", "audience": audience, "scene": codes[0]},
        "q": {"left": "A", "right": "G", "audience": "friend", "scene": codes[1]},
    }
    write(folder / "key.json", keys)
    write(folder / "axes.json", dict(zip(codes, ["language", "empathy"], strict=True)))
    turn = {"user": "placeholder", "left": "response one", "right": "response two"}
    blind = write(folder / "blind.json", {
        "p": {"audience": audience, "turns": [turn] * turns},
        "q": {"audience": "friend", "turns": [turn] * 8},
    })
    digest = hashlib.sha256(blind.read_bytes()).hexdigest()
    files = []
    for i, pick in enumerate(("left", "right", "neither")):
        votes = {
            "p": {"left": [7] * 5, "right": [5] * 5, "pick": "left", "why": "sample"},
            "q": {"left": [7] * 5, "right": [9] * 5, "pick": pick, "why": "sample"},
        }
        files.append(write(folder / f"j{i}.json", {"votes": votes, "judge": str(i), "blind_hash": digest}))
    return files


def test_panel_cli_and_paired_conversation_bootstrap(tmp_path, monkeypatch):
    files = fixture(tmp_path)
    monkeypatch.setattr(sys, "argv", ["score", str(tmp_path), "--ballots", *map(str, files)])
    assert main() == 0
    out = json.loads((tmp_path / "scores.json").read_bytes())
    analysis = out.pop("analysis")
    assert out == panel_score(tmp_path, files)
    assert not out["human_release_evidence"]
    assert analysis == score(tmp_path, files)["analysis"]
    assert analysis["bootstrap"]["draws"] >= 10_000
    assert analysis["topic_count"] == 2 and analysis["judge_count"] == 3
    # Different turn counts cannot change topic weight. With a paired draw, delta is constant.
    assert analysis["overall"]["A"] == {"mean": 6, "ci95": [5, 7]}
    assert analysis["overall"]["G"] == {"mean": 8, "ci95": [7, 9]}
    assert analysis["overall"]["delta"] == {"mean": 2, "ci95": [2, 2]}
    assert analysis["target"]["mean_at_least_8"]
    assert not analysis["target"]["ci_lower_at_least_8"]
    assert analysis["by_axis"]["language"]["scores"]["A"]["mean"] == 5
    assert analysis["by_audience"]["friend"]["majorities"]["disagreement"] == 1
    assert analysis["by_audience"]["owner"]["votes"]["G"] == 3
    assert analysis["by_axis"]["empathy"]["votes"]["neither"] == 1


@pytest.mark.parametrize("codes", [("D01", "D12"), ("H01", "H20"), ("T01", "T06")])
def test_rating_dimensions_and_minimum_judges(tmp_path, codes):
    files = fixture(tmp_path, codes=codes)
    for f in files:
        ballot = json.loads(f.read_bytes())
        ballot["votes"]["p"]["left"] = ballot["votes"]["q"]["right"] = [10, 6, 9, 7, 8]
        write(f, ballot)
    a = score(tmp_path, files)["analysis"]
    assert a["dimensions"]["natural"]["G"]["mean"] == 6
    assert a["dimensions"]["character"]["G"]["mean"] == 10
    assert a["target"]["ci_lower_at_least_8"]
    assert a["target"]["mean_at_least_8"]
    one = score(tmp_path, files[:1])["analysis"]["target"]
    assert not one["eligible"] and not one["ci_lower_at_least_8"] and not one["mean_at_least_8"]


@pytest.mark.parametrize("problem", [
    {"codes": ("T00", "T01")}, {"codes": ("T01", "T07")}, {"codes": ("D01", "D13")},
    {"codes": ("H02", "H21")}, {"codes": ("H01", "H01")}, {"codes": ("H01", "X02")},
    {"audience": "group_owner"}, {"turns": 5}, {"turns": 7}, {"turns": 9}, {"arm": "G2"},
])
def test_invalid_panel(tmp_path, problem):
    files = fixture(tmp_path, **problem)
    with pytest.raises(ValueError):
        score(tmp_path, files)


@pytest.mark.parametrize("axes", [
    '{"H01":"language"}',
    '{"H01":"mixed","H02":"grounding","H03":"mixed"}',
    '{"H01":"mixed","H02":"unknown"}',
    '{"H01":"mixed","H01":"language","H02":"empathy"}',
])
def test_invalid_axis_mapping(tmp_path, axes):
    files = fixture(tmp_path)
    (tmp_path / "axes.json").write_text(axes, encoding="utf8")
    with pytest.raises(ValueError):
        score(tmp_path, files)


def test_does_not_drop_missing_votes(tmp_path):
    files = fixture(tmp_path)
    ballot = json.loads(files[-1].read_bytes())
    del ballot["votes"]["q"]
    write(files[-1], ballot)
    with pytest.raises(ValueError):
        score(tmp_path, files)
