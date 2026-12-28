"""Test only artificial responses. Never use the reserved final topics in development."""
import json

import pytest
from evals.v4_transfer_views import VIEWS, _encode, _hash, create
from evals.v41_masked import sheets


def test_masked_panel_removes_signals_reverses_sides_and_rejects_tampering(tmp_path):
    turn = {"user": "confidential", "left": "制作人，あ♪我的努力～", "right": "プロデューサー♡谢谢！"}
    panel = _encode({"p": dict(audience="owner", turns=[turn]*6)})
    key = _encode({"p": dict(scene="X", left="G", right="A", audience="owner")})
    meta = _encode(dict(blind_sha256=_hash(panel), key_sha256=_hash(key)))
    for name, raw in [("blind", panel), ("key", key), ("manifest", meta)]:
        (tmp_path / f"{name}.json").write_bytes(raw)
    create(tmp_path)
    sheets(tmp_path, prepare=True)
    for name in VIEWS:
        root = tmp_path / "masked" / name
        data = (root / "blind.json").read_bytes()
        pair = json.loads(data)["P01"]
        assert sorted(pair.values()) == [["我的努力"]*6, ["谢谢"]*6]
        pick = next(k for k, turns in pair.items() if turns[0] == "我的努力")
        vote = dict(left="owner", right="unknown", pick=pick, why="测试")
        (root / "vote.json").write_bytes(_encode(dict(judge=name, blind_hash=_hash(data), votes={"P01": vote})))
    scores = sheets(tmp_path, prepare=False)
    assert scores["picks"] == {"G": 3}
    assert scores["majorities"] == {"G": 1}
    assert scores["role_counts"]["A"]["owner/unknown"] >= 1
    (tmp_path / "masked/r1/blind.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="mismatched"):
        sheets(tmp_path, prepare=False)
