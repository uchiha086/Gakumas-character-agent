"""The four-choice development ballot never discloses its per-item answer mapping."""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from evals.v4_c2c_panel import score_panel, write_panel, write_panel_scores


def _fixtures(n: int = 5) -> dict[str, Any]:
    contents = ['</scriPt><img src="bad" onerror="alert(1)">', '  =1+2,"好"\r\n下一行', "同一条", "同一条"]
    rows = [
        {"id": f"private-case-{i}", "history": ["上次", "[expr:happy]记得呀。"] if i else None,
         "question": f"问题 {i}", "expected_behavior": "不要透露给投票者", "status": "verified",
         "arms": {k: {"answer": t} for k, t in zip("ABCD", contents, strict=True)}}
        for i in range(n)
    ]
    return {"mode": "injected", "run_id": "private-run", "status": "pass", "errors": [],
            "summary": {"planned_cases": n}, "rows": rows}


def _sheet(out: Path) -> tuple[dict[str, Any], list[list[str]]]:
    report = _fixtures()
    write_panel(report, out)
    page = (out / "blind/panel.html").read_text(encoding="utf8")
    data = json.loads(page.split('id="panel-data">')[1].split("</script>", 1)[0])
    votes = ["1", "1|3", "2|3|4", "None", "1|2|3|4"]
    return report, [data["columns"], *[r + [v] for r, v in zip(data["entries"], votes, strict=True)]]


def _write(out: Path, sheet: list[list[str]]) -> Path:
    result = out / "votes.csv"
    with result.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f, quoting=csv.QUOTE_ALL).writerows(sheet)
    return result


def test_anonymous_export_and_equal_split_including_full_rejections(tmp_path: Path) -> None:
    report, sheet = _sheet(tmp_path)
    page = (tmp_path / "blind/panel.html").read_text(encoding="utf8")
    key = tmp_path / "keys/panel.json"
    saved = key.read_bytes()
    private = json.loads(saved)
    assert all(term not in page for term in (
        "private-case", "private-run", "不要透露给投票者", "expr:happy", "innerHTML", "fetch(",
        "localStorage", "@@PANEL", "<img", private["nonce"],
    ))
    assert page.count("<script") == 2 and "default-src 'none'" in page
    assert all(not cell.lstrip().startswith("=") for row in sheet[1:] for cell in row)
    with pytest.raises(FileExistsError):
        write_panel(report, tmp_path)
    assert key.read_bytes() == saved
    expected = {a: 0.0 for a in "ABCD"}
    for row, (_, order) in zip(sheet[1:], private["layout"], strict=True):
        assert sorted(order) == list("ABCD")
        if row[-1] != "None":
            positions = row[-1].split("|")
            for pos in positions:
                expected[order[int(pos) - 1]] += 1 / len(positions)
    # Row order is immaterial. Stable item IDs bind each choice to its own permutation.
    result = score_panel(report, tmp_path, _write(tmp_path, [sheet[0], *reversed(sheet[1:])]))
    assert result["n"] == 5 and result["ties"] == 3 and result["neither"] == 1
    assert result["points"] == pytest.approx(expected)
    assert sum(result["shares"].values()) == pytest.approx(0.8)
    assert "14 题" in result["note"] and "两两盲评" in result["note"]


@pytest.mark.parametrize("issue", [
    "short", "duplicate", "empty", "repeat_vote", "reject_and_pick", "unknown", "batch",
    "history", "question", "answer", "wrong_key", "changed_source",
])
def test_modified_panel_or_votes_fail_closed(tmp_path: Path, issue: str) -> None:
    report, sheet = _sheet(tmp_path)
    changed = deepcopy(report)
    if issue == "short":
        sheet.pop()
    elif issue == "duplicate":
        sheet[-1] = sheet[1]
    elif issue in {"empty", "repeat_vote", "reject_and_pick", "unknown"}:
        sheet[1][-1] = {"empty": "", "repeat_vote": "1|1", "reject_and_pick": "None|2", "unknown": "5"}[issue]
    elif issue == "wrong_key":
        key = tmp_path / "keys/panel.json"
        data = json.loads(key.read_text(encoding="utf8"))
        data["layout"][0][1] = data["layout"][0][1][::-1]
        key.write_text(json.dumps(data), encoding="utf8")
    elif issue == "changed_source":
        changed["run_id"] = "other-run"
    else:
        sheet[1][{"batch": 0, "history": 2, "question": 4, "answer": 6}[issue]] += "改"
    with pytest.raises(ValueError):
        score_panel(changed, tmp_path, _write(tmp_path, sheet))


def test_invalid_run_never_writes_a_key(tmp_path: Path) -> None:
    for variant in ("offline", "live"):
        with pytest.raises(ValueError):
            write_panel(dict(_fixtures(), mode=variant), tmp_path)
    report = _fixtures()
    report["rows"][0]["arms"]["D"]["answer"] = ""
    with pytest.raises(ValueError):
        write_panel(report, tmp_path)
    assert not (tmp_path / "keys/panel.json").exists()


def test_organizer_page_stays_private_and_matches_original_ballot(tmp_path: Path) -> None:
    report, _ = _sheet(tmp_path)
    public = (tmp_path / "blind/panel.html").read_text(encoding="utf8")
    key = json.loads((tmp_path / "keys/panel.json").read_text(encoding="utf8"))
    scores = (tmp_path / "keys/panel_scores.html").read_text(encoding="utf8")
    assert sorted(p.name for p in (tmp_path / "blind").iterdir()) == ["panel.html"]
    assert "score-data" not in public and '"orders"' not in public
    assert all(term not in scores for term in (
        "private-case", "private-run", "不要透露给投票者", "<img", "innerHTML",
        "localStorage", "fetch(", "@@PANEL", key["nonce"],
    ))
    assert scores.count("<script") == 2 and "default-src 'none'" in scores
    data = json.loads(scores.split('id="score-data">')[1].split("</script>", 1)[0])
    assert data.pop("simulated") is True
    assert data.pop("orders") == [x[1] for x in key["layout"]]
    assert data == json.loads(public.split('id="panel-data">')[1].split("</script>", 1)[0])
    for tag in ("style", "script"):
        block = scores.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
        digest = base64.b64encode(hashlib.sha256(block.encode("utf8")).digest()).decode("ascii")
        assert f"{tag}-src 'sha256-{digest}'" in scores
    with pytest.raises(FileExistsError):
        write_panel_scores(report, tmp_path)
    with pytest.raises(ValueError, match="不匹配"):
        write_panel_scores({**report, "run_id": "different"}, tmp_path)


def test_readout_agrees_with_python_for_all_four_way_votes(tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to verify the offline scoring page")
    report, sheet = _sheet(tmp_path)
    html = (tmp_path / "keys/panel_scores.html").read_text(encoding="utf8")
    logic = html.split("<script>", 1)[1].split("(() => {", 1)[0]
    data = json.loads(html.split('id="score-data">')[1].split("</script>", 1)[0])
    sources, expected = [], []
    for mask in range(16):
        sheet[1][-1] = "|".join(str(i + 1) for i in range(4) if mask & (1 << i)) or "None"
        ballot = _write(tmp_path, sheet)
        sources.append(ballot.read_bytes().decode("utf-8-sig"))
        result = score_panel(report, tmp_path, ballot)
        units = {a: round(v * 12) for a, v in result["points"].items()}
        expected.append([units, result["ties"], result["neither"]])
    valid = sources[-1]
    sources.extend([
        valid + "\r\n", valid[:-1], valid.replace("问题 ", "错题 ", 1),
        valid.replace(data["entries"][0][0], "other", 1),
        valid.replace('"1|2|3|4"', '"1|1"', 1), valid.replace('"1|2|3|4"', '"None|1"', 1),
    ])
    driver = """
const {data, sources} = JSON.parse(require("fs").readFileSync(0,"utf8"));
console.log(JSON.stringify(sources.map(source => {
  try {
    const score = readPanel(source, data);
    return [score.units, score.ties, score.rejected];
  } catch { return null; }
})));
"""
    proc = subprocess.run(
        [node, "-e", logic + driver], input=json.dumps({"data": data, "sources": sources}),
        capture_output=True, check=True, timeout=15, encoding="utf8",
    )
    assert json.loads(proc.stdout) == [*expected, *([None] * 6)]
