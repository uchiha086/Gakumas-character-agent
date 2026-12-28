"""Synthetic view fixtures only."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from evals.v4_transfer_score import score
from evals.v4_transfer_views import OUT, VIEWS, _encode, _hash, collect, create, main


def setup_views(folder: Path):
    panels = {}
    keys = {}
    axes = {}
    for i in range(1, 6):
        name = f"S{i}"
        audience = "owner" if i < 4 else "friend"
        panels[name] = {"audience": audience, "turns": [
            {"user": f"msg-{i}-{n}", "left": f"L{i}-{n}", "right": f"R{i}-{n}"}
            for n in range(6 if i % 2 else 8)]}
        keys[name] = {"scene": f"T0{i}", "audience": audience, "left": "A", "right": "G"}
        axes[f"T0{i}"] = "mixed"
    for name, data in [("blind", panels), ("key", keys), ("axes", axes)]:
        (folder / f"{name}.json").write_bytes(_encode(data))
    return panels


def vote(folder):
    for name in VIEWS:
        raw = (folder / name / "blind.json").read_bytes()
        votes = {}
        for tag, panel in json.loads(raw).items():
            flip = panel["turns"][0]["left"].startswith("R")
            pick = {"P01": "tie", "P02": "neither"}.get(tag, "left" if flip else "right")
            votes[tag] = {"pick": pick, "why": tag, "left": [9 if flip else 5] * 5,
                          "right": [5 if flip else 9] * 5}
        ballot = {"votes": votes, "judge": name, "blind_hash": hashlib.sha256(raw).hexdigest()}
        (folder / name / "vote.json").write_bytes(_encode(ballot))


def test_roundtrip(tmp_path, monkeypatch):
    source = setup_views(tmp_path)
    monkeypatch.setattr(sys, "argv", ["views", "create", str(tmp_path)])
    assert main() == 0
    assert (tmp_path / "blind.json").read_bytes() == _encode(source)
    views = json.loads((tmp_path / "views.json").read_bytes())["views"]
    for name, view in views.items():
        data = json.loads((tmp_path / name / "blind.json").read_bytes())
        for tag, item in view["mapping"].items():
            p = source[item["original"]]
            if name != "r3":
                assert item["flip"] == (name == "r2")
            for t, original in zip(data[tag]["turns"], p["turns"], strict=True):
                assert t["user"] == original["user"]
                assert t["left"] == original["right" if item["flip"] else "left"]
                assert t["right"] == original["left" if item["flip"] else "right"]
        if name == "r3":
            for role in ("friend", "owner"):
                flips = [i["flip"] for i in view["mapping"].values() if source[i["original"]]["audience"] == role]
                assert abs(2 * sum(flips) - len(flips)) <= 1
    vote(tmp_path)
    raw = [(tmp_path / v / "vote.json").read_bytes() for v in VIEWS]
    monkeypatch.setattr(sys, "argv", ["views", "collect", str(tmp_path)])
    assert main() == 0
    assert raw == [(tmp_path / v / "vote.json").read_bytes() for v in VIEWS]
    result = score(tmp_path, [tmp_path / n for n in OUT])["groups"]["A_vs_G"]
    assert result["votes"] == {"A": 0, "G": 9, "neither": 3, "tie": 3}
    assert result["scores"]["G"]["mean"] == 9
    assert result["scores"]["A"]["mean"] == 5
    assert all("评委左为原稿右" in t["judges"]["r2"]["why"] for t in result["topics"].values())
    with pytest.raises(FileExistsError):
        collect(tmp_path)
    with pytest.raises(FileExistsError):
        create(tmp_path)


@pytest.mark.parametrize("fault", ["source", "view", "duplicate", "hash", "missing", "mapping", "conflict"])
def test_reject_before_writing(tmp_path, fault):
    setup_views(tmp_path)
    create(tmp_path)
    vote(tmp_path)
    if fault in ("source", "view"):
        p = (tmp_path if fault == "source" else tmp_path / "r3") / "blind.json"
        p.write_bytes(p.read_bytes() + b" ")
    elif fault == "conflict":
        (tmp_path / OUT[2]).write_bytes(b"old")
    elif fault == "mapping":
        p = tmp_path / "views.json"
        manifest = json.loads(p.read_bytes())
        manifest.pop("manifest_hash")
        mapping = manifest["views"]["r3"]["mapping"]
        mapping["P02"] = mapping["P01"]
        manifest["manifest_hash"] = _hash(_encode(manifest))
        p.write_bytes(_encode(manifest))
    else:
        p = tmp_path / "r3/vote.json"
        data = json.loads(p.read_bytes())
        if fault == "hash":
            data["blind_hash"] = "wrong"
        elif fault == "duplicate":
            data["judge"] = "R1"
        else:
            del data["votes"]["P01"]
        p.write_bytes(_encode(data))
    with pytest.raises(FileExistsError if fault == "conflict" else ValueError):
        collect(tmp_path)
    assert not (tmp_path / OUT[0]).exists()
    if fault == "conflict":
        assert (tmp_path / OUT[2]).read_bytes() == b"old"
