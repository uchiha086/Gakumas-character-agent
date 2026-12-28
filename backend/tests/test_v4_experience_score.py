from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from evals.v4_experience_score import main, score


def write(path: Path, value: Any) -> Path:
    path.write_text(json.dumps(value), encoding="utf8")
    return path


def fixture(tmp: Path) -> list[Path]:
    keys = {
        name: {"left": left, "right": right, "scene": name, "audience": "owner"}
        for name, left, right in (("P01", "G", "A"), ("P02", "A", "G"), ("P03", "G2", "A"))
    }
    write(tmp / "key.json", keys)
    turn = {"user": "你好", "left": "晚上好", "right": "早"}
    raw = write(tmp / "blind.json", {k: {"turns": [turn], "audience": "owner"} for k in keys})
    paths = []
    for judge in ("x", "y"):
        votes = {
            k: {"left": [10, 9, 8, 7, 6], "right": [4] * 5, "pick": p, "why": "回答自然"}
            for k, p in zip(keys, ("left", "right" if judge == "x" else "tie", "neither"), strict=True)
        }
        paths.append(write(tmp / judge, {"judge": judge, "votes": votes,
                                         "blind_hash": hashlib.sha256(raw.read_bytes()).hexdigest()}))
    return paths


def test_compare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = fixture(tmp_path)
    monkeypatch.setattr(sys, "argv", ["score", "--dir", str(tmp_path), "--ballots", *map(str, files)])
    assert main() == 0
    result = json.loads((tmp_path / "scores.json").read_bytes())
    assert not result["human_release_evidence"]
    group = result["groups"]["A_vs_G"]
    assert group["topic_count"] == 2 and group["vote_count"] == 4
    assert group["votes"]["G"] == 3 and group["votes"]["tie"] == 1
    assert group["majorities"]["disagreement"] == group["majorities"]["G"] == 1
    assert group["judges"]["x"]["G"] == 2
    assert group["scores"]["G"]["mean"] == 6
    assert group["topics"]["P01"]["scores"]["G"]["axes"]["task"] == 7
    assert result["groups"]["A_vs_G2"]["majorities"]["neither"] == 1


@pytest.mark.parametrize("problem", ["duplicate", "hash", "missing", "bad_pick", "boolean", "short", "range"])
def test_reject(tmp_path: Path, problem: str) -> None:
    files = fixture(tmp_path)
    data = json.loads(files[0].read_bytes())
    vote = data["votes"]["P01"]
    if problem == "duplicate":
        data["judge"] = "Y"
    elif problem == "hash":
        data["blind_hash"] = "wrong"
    elif problem == "missing":
        del data["votes"]["P03"]
    elif problem == "bad_pick":
        vote["pick"] = "G"
    elif problem == "boolean":
        vote["left"][0] = True
    elif problem == "short":
        vote["left"].pop()
    else:
        vote["right"][0] = 11
    write(files[0], data)
    with pytest.raises(ValueError):
        score(tmp_path, files)
