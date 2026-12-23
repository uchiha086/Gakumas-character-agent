"""Tests for the local G1 blind-review frontend API (isolated tmp_path, never touches real data/)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from evals.voice_route_ab import build_blind_sheets
from fastapi.testclient import TestClient
from scripts.blind_review_server import FIELDNAMES, create_blind_review_app


@pytest.fixture()
def isolated_client(tmp_path: Path) -> tuple[TestClient, Path]:
    items = []
    rows = []
    for i in range(1, 41):
        items.append({"id": f"q{i:03d}", "input": f"测试问题{i}", "category": "测试类"})
        for arm in ("A0", "A1", "A2", "B1"):
            rows.append({
                "arm": arm, "item_id": f"q{i:03d}", "repeat": 0,
                "input": f"测试问题{i}", "category": "测试类",
                "answer": f"{arm}的第{i}号回答内容。",
            })
    build_blind_sheets(rows, tmp_path, seed=7)
    summaries = {
        arm: {"n": 40, "ttft_p50_ms": 380.0, "ttft_p95_ms": 500.0, "mean_prompt_tokens": 2600.0, "style_rewritten_share": 0.0}
        for arm in ("A0", "A1", "A2")
    }
    summaries["B1"] = {"n": 40, "ttft_p50_ms": 1010.0, "ttft_p95_ms": 1400.0, "mean_prompt_tokens": 4000.0, "style_rewritten_share": 1.0}
    (tmp_path / "gen_metrics.json").write_text(json.dumps({"summaries": summaries}), encoding="utf-8")
    doc_path = tmp_path / "decision.md"
    return TestClient(create_blind_review_app(out_dir=tmp_path, decision_doc=doc_path)), tmp_path


def test_items_api_hides_pair_id_and_arm_mapping(isolated_client: tuple[TestClient, Path]) -> None:
    client, _ = isolated_client
    res = client.get("/api/sheets/s1/items")
    assert res.status_code == 200
    items = res.json()["items"]
    assert len(items) == 55
    for it in items:
        assert "pair_id" not in it and "left_arm" not in it and "dup_of" not in it
        assert it["left_reply"] and it["right_reply"] and it["question"]
    # Do not leak arm mapping in raw JSON text either
    raw = res.text
    assert "left_arm" not in raw and "right_arm" not in raw and "blind_key" not in raw


def test_rate_persists_to_csv_and_keeps_utf8_sig_and_columns(isolated_client: tuple[TestClient, Path]) -> None:
    client, tmp_path = isolated_client
    res = client.post("/api/rate", json={
        "sheet_id": "s2", "pos": 5, "choice": "R", "left_ooc": 0, "right_ooc": 1,
    })
    assert res.status_code == 200 and res.json()["rated"] == 1
    p = tmp_path / "sheet_A1_vs_B1.csv"
    assert p.read_bytes().startswith(b"\xef\xbb\xbf")
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == FIELDNAMES
        rows = list(reader)
    assert len(rows) == 55
    assert rows[5]["choice"] == "R" and rows[5]["right_ooc"] == "1"

    again = client.get("/api/sheets/s2/items").json()["items"][5]
    assert again["choice"] == "R" and again["right_ooc"] == 1
    sheets = client.get("/api/sheets").json()
    s2 = next(s for s in sheets["sheets"] if s["id"] == "s2")
    assert s2["rated"] == 1


def test_score_blocked_before_all_rated_and_unlocks_after(isolated_client: tuple[TestClient, Path]) -> None:
    client, tmp_path = isolated_client
    # Score must not leak partial outcomes when incomplete
    blocked = client.post("/api/score")
    assert blocked.status_code == 400
    assert not (tmp_path / "g1_decision.json").exists()
    assert "decision" not in blocked.text

    # Rate all 165 via UI positions
    for sid in ("s1", "s2", "s3"):
        items = client.get(f"/api/sheets/{sid}/items").json()["items"]
        for it in items:
            r = client.post("/api/rate", json={
                "sheet_id": sid, "pos": it["pos"], "choice": "L", "left_ooc": 0, "right_ooc": 0,
            })
            assert r.status_code == 200

    assert client.get("/api/sheets").json()["all_done"] is True
    ok = client.post("/api/score")
    assert ok.status_code == 200, ok.text
    data = ok.json()
    assert data["human_scores"]["A0"]["n"] == 40
    assert data["human_scores"]["A0"]["win"] + data["human_scores"]["A0"]["loss"] + data["human_scores"]["A0"]["tie"] == 40
    assert Path(data["decision_doc"]).exists()
    assert (tmp_path / "g1_decision.json").exists()
