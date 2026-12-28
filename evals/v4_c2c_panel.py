"""A single-reader, four-way development ballot. No pairwise preferences are inferred."""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import re
import secrets
from fractions import Fraction
from pathlib import Path
from typing import Any

from evals.v4_c2c_ballot import _ESCAPES
from evals.voice_pairs import _cell, fingerprint

_ARMS = "ABCD"
_COLUMNS = ("batch", "item", "history_user", "history_reply", "question",
            "reply_1", "reply_2", "reply_3", "reply_4", "choice")


def _cases(report: dict[str, Any]) -> dict[str, Any]:
    rows = report["rows"]
    if (report.get("mode") not in {"live", "injected"} or report.get("status") != "pass"
            or report.get("errors") or not rows or not report.get("run_id")
            or report["summary"]["planned_cases"] != len(rows) or len(rows) > 14
            or (report["mode"] == "live" and len(rows) != 14)):
        raise ValueError("本次生成未完成，不能进行四选盲评")
    cases = {r["id"]: r for r in rows}
    if len(cases) != len(rows):
        raise ValueError("题目重复")
    for row in rows:
        if (row.get("status") != "verified" or set(row["arms"]) != set(_ARMS)
                or not row["question"].strip() or len(row.get("history") or ()) not in (0, 2)
                or any(not (a.get("answer") or "").strip() for a in row["arms"].values())):
            raise ValueError("缺少已核验的题目或回答")
    return cases


def _entries(
    report: dict[str, Any], cases: dict[str, Any], key: dict[str, Any],
) -> list[list[str]]:
    """Bind even identical text to the original arm positions via the anonymous batch ID."""
    if (not isinstance(key, dict) or set(key) != {"nonce", "layout"}
            or not re.fullmatch("[0-9a-f]{32}", str(key["nonce"]))):
        raise ValueError("无效的四选答案键")
    layout = key["layout"]
    if (not isinstance(layout, list) or len(layout) != len(cases)
            or any(not isinstance(x, list) or len(x) != 2 or not isinstance(x[0], str)
                   or not isinstance(x[1], str) or sorted(x[1]) != list(_ARMS) for x in layout)
            or {x[0] for x in layout} != set(cases)):
        raise ValueError("题目或回答顺序记录不完整")
    batch = "p_" + fingerprint([report, key, _COLUMNS])[:24]
    entries = []
    for i, (cid, order) in enumerate(layout, 1):
        row = cases[cid]
        user, prior = row.get("history") or ("", "")
        visible = re.sub(r"^\[expr:[^\]]+\]", "", prior)
        values = [user, visible, row["question"], *(row["arms"][a]["answer"] for a in order)]
        entries.append([batch, f"q{i:03d}", *map(_cell, values)])
    return entries


def _render_page(template: Path, payload: str) -> str:
    base = template.with_name("v4_c2c_ballot.html").read_text(encoding="utf8")
    style = base.split("<style>", 1)[1].split("</style>", 1)[0]
    html = template.read_text(encoding="utf8").replace("@@BALLOT_STYLE@@", style)
    for tag in ("style", "script"):
        block = html.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
        digest = base64.b64encode(hashlib.sha256(block.encode("utf8")).digest()).decode("ascii")
        html = html.replace(f"@@{tag.upper()}_HASH@@", digest)
    return html.replace("@@PANEL_DATA@@", payload)


def write_panel(report: dict[str, Any], out: Path) -> None:
    """Create a new panel and private layout. A rerun must not invalidate issued ballots."""
    cases = _cases(report)
    rng = secrets.SystemRandom()
    layout = [[cid, "".join(rng.sample(_ARMS, 4))] for cid in rng.sample(list(cases), len(cases))]
    key = {"nonce": secrets.token_hex(16), "layout": layout}
    data = {"columns": _COLUMNS, "entries": _entries(report, cases, key)}
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).translate(_ESCAPES)

    html = _render_page(Path(__file__).with_suffix(".html"), payload)
    page = out / "blind/panel.html"
    secret = out / "keys/panel.json"
    page.parent.mkdir(parents=True, exist_ok=True)
    secret.parent.mkdir(parents=True, exist_ok=True)
    if page.exists() or secret.exists() or (out / "keys/panel_scores.html").exists():
        raise FileExistsError("四选盲票或答案键已存在，禁止覆盖")
    with secret.open("x", encoding="utf8") as stream:
        json.dump(key, stream)
    with page.open("x", encoding="utf8") as stream:
        stream.write(html)
    write_panel_scores(report, out)


def write_panel_scores(report: dict[str, Any], out: Path) -> None:
    """Bind a private reader to a previously issued public panel. Never replace a ballot or key."""
    key = json.loads((out / "keys/panel.json").read_text(encoding="utf8"))
    rows = _entries(report, _cases(report), key)
    page = (out / "blind/panel.html").read_text(encoding="utf8")
    raw = page.partition('id="panel-data">')[2].partition("</script>")[0]
    if json.loads(raw) != {"columns": list(_COLUMNS), "entries": rows}:
        raise ValueError("四选评审页、原始报告和分组记录不匹配")
    data = {"columns": _COLUMNS, "entries": rows, "orders": [order for _, order in key["layout"]],
            "simulated": report["mode"] != "live"}
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).translate(_ESCAPES)
    html = _render_page(Path(__file__).with_name("v4_c2c_panel_scores.html"), payload)
    with (out / "keys/panel_scores.html").open("x", encoding="utf8") as stream:
        stream.write(html)


def score_panel(report: dict[str, Any], out: Path, sheet: Path) -> dict[str, Any]:
    """Check the sealed run, hidden order, visible text and exactly one vote per item."""
    cases = _cases(report)
    key = json.loads((out / "keys/panel.json").read_text(encoding="utf8"))
    rows = _entries(report, cases, key)
    pending = {r[1]: (r, order) for r, (_, order) in zip(rows, key["layout"], strict=True)}
    points = {arm: Fraction() for arm in _ARMS}
    ties = neither = 0
    with sheet.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            if next(reader, []) != list(_COLUMNS):
                raise ValueError("四选盲票列名不符")
            for row in reader:
                if len(row) != len(_COLUMNS) or row[1] not in pending:
                    raise ValueError("选票缺列、题号未知或重复")
                original, order = pending.pop(row[1])
                if row[:-1] != original:
                    raise ValueError("批次、题目、回答或答案键不一致")
                vote = row[-1]
                if vote == "None":
                    neither += 1
                    continue
                choices = vote.split("|")
                if not re.fullmatch(r"[1-4](?:\|[1-4]){0,3}", vote) or len(set(choices)) != len(choices):
                    raise ValueError("缺票、重复选择或选项无效")
                ties += int(len(choices) > 1)
                for position in choices:
                    points[order[int(position) - 1]] += Fraction(1, len(choices))
        except csv.Error as exc:
            raise ValueError("无效的四选盲票 CSV") from exc
    if pending:
        raise ValueError(f"四选盲票缺少 {len(pending)} 题")
    n = len(rows)
    prefix = "" if report["mode"] == "live" else f"本次为 {n} 题模拟测试，不计真实得票。"
    return {
        "n": n, "batch": rows[0][0], "ties": ties, "neither": neither,
        "points": {a: float(v) for a, v in points.items()},
        "shares": {a: float(v / n) for a, v in points.items()},
        "note": prefix + "四选结果仅用于 14 题单人开发反馈。并列最佳均分一票，全拒保留分母。不能转作两两盲评或发布结论。",
    }
