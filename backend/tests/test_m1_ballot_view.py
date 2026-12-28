"""Anonymous HTML ballots use a synthetic sheet only. No service or browser is required."""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
from evals.v4_c2c_ballot import write_ballot
from evals.voice_pairs import SHEET_FIELDS, case_manifest, export_pairs, score_pairs


def _synthetic() -> tuple[dict[str, Any], dict[str, Any]]:
    attack = '</ScRipt><img src="bad" onerror="alert(1)"><script>bad()</script>\u2028\u2029'
    items = [
        {"id": "private-case-0", "question": "上文　你好。\n琴音　嗯！\n本轮　再见？", "answer": attack},
        {"id": "private-case-1", "question": "没有上文", "answer": '=2+2, "好"\r\n\n第二行。'},
        {"id": "private-case-2", "question": "逗她？", "answer": "第一行\n下一行 🌸"},
        {"id": "private-case-3", "question": "担心她？", "answer": "别着急。"},
    ]
    a = {
        "label": "hidden-control", "character_id": "hidden-id", "drift_items": items,
        "input_hashes": {"prompts": "hidden-prompt-hash"},
        "pair_context": {"model": "hidden-model", "sampling": "standard", "build": "hidden-build",
                         "manifest": case_manifest(items)},
    }
    b = {**a, "label": "hidden-alternate", "drift_items": [{**r, "answer": "对面的回答。"} for r in items]}
    return a, b


def test_blind_page_never_reads_the_key_and_preserves_each_cell(tmp_path: Path) -> None:
    a, b = _synthetic()
    sheet, key = export_pairs(a, b, tmp_path, seed=1)
    vault = key.rename(tmp_path / "no-key-next-to-the-sheet.csv")
    out = tmp_path / "public" / "ballot.html"
    write_ballot(sheet, out)
    page = out.read_text(encoding="utf8")
    assert not any(x in page for x in ("hidden-", "private-case", "left_label", "right_label", "nonce"))
    assert not any(x in page for x in ("<img", "innerHTML", "document.write", "fetch(", "localStorage"))
    assert page.count("<script") == 2 and "default-src 'none'" in page and "unsafe-inline" not in page
    for tag in ("script", "style"):
        source = page.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
        digest = base64.b64encode(hashlib.sha256(source.encode("utf8")).digest()).decode("ascii")
        assert f"'sha256-{digest}'" in page
    payload = json.loads(page.split('id="ballot-data">', 1)[1].split("</script>", 1)[0])
    with sheet.open(encoding="utf-8-sig", newline="") as stream:
        header, *rows = csv.reader(stream)
    assert payload["columns"] == header
    assert payload["entries"] == [r[:4] for r in rows]
    assert payload["batch"] == rows[0][0].split("_")[1]
    assert re.fullmatch(r"[a-f0-9]{8}", payload["batch"])
    # A human can edit their own copy. All original columns must round-trip through score_pairs.
    rated = tmp_path / "votes.csv"
    with rated.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, quoting=csv.QUOTE_ALL)
        writer.writerow(payload["columns"])
        for row, vote in zip(payload["entries"], ("L", "R", "Tie", "Neither"), strict=True):
            writer.writerow([*row, vote])
    score = score_pairs(rated, vault, a, b)
    assert score["n"] == 4 and score["ties"] == 1 and score["neither"] == 1


@pytest.mark.parametrize("mutation", ["empty", "extra", "duplicate", "mixed", "choice", "missing", "formula"])
def test_invalid_or_prefilled_sheet_does_not_produce_a_ballot(tmp_path: Path, mutation: str) -> None:
    sheet = tmp_path / "sheet.csv"
    out = tmp_path / "ballot.html"
    header = list(SHEET_FIELDS)
    row = ["vbp_0123abcd_001", "输入", "收到", "明白", ""]
    rows = [row]
    if mutation == "empty":
        rows = []
    elif mutation == "extra":
        header.append("left_label")
        row.append("hidden-control")
    elif mutation == "duplicate":
        rows.append(row)
    elif mutation == "mixed":
        rows.append(["vbp_7654bcde_002", *row[1:]])
    elif mutation == "choice":
        row[-1] = "Tie"
    elif mutation == "missing":
        row[2] = " "
    elif mutation == "formula":
        row[3] = "\t=1+2"
    with sheet.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows([header, *rows])
    with pytest.raises(ValueError):
        write_ballot(sheet, out)
    assert not out.exists()
