"""Read-only diagnostics on final visible text. Never feed these hints to a generator or a voter."""
from __future__ import annotations

import csv
import re
from copy import deepcopy
from math import ceil
from pathlib import Path
from statistics import median
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from evals.eval_gates import asserts_payment_promise, has_internal_markup
from evals.v4_c2c_ballot import write_ballot
from evals.v4_c2c_cases import ARMS
from evals.voice_pairs import KEY_FIELDS, SHEET_FIELDS

# New review hints can be applied retroactively to an existing *copy* of the view.
# They are intentionally not release gates. In particular names and titles can contain Latin words.
_LATIN_WORD = re.compile(r"(?<![a-zA-Z])[a-z]{5,}(?![a-zA-Z])")
_VISUAL = re.compile(r"(?:刚刚|刚才)那副.{0,8}(?:撑不住|很累|犯困|疲惫)的样子|(?:看见|看到|瞧见)你(?:在|刚才)?(?:打哈欠|揉眼睛)")
_REPEAT = re.compile(r"(?:说|讲|问)(?:了|过|过了)(?:好多|无数|几百|多少|一百)(?:次|遍)了.{0,12}你(?:还|怎么|居然)")
_NEW_LOCATION = re.compile(r"(?:街上|街角|你家楼下|拐角|路口)那家")
_ASSUMED_TREAT = re.compile(r"(?:要请(?:我)?吗|请客吗|你出(?:钱)?吗)[？?][\s…]*那(?:我|可|就|真|这|不客气){0,6}当真")


def review_hints(case_id: str, arm: dict[str, Any]) -> list[str]:
    answer: str = arm.get("answer") or ""
    if not answer:
        return []
    task = case_id.split(".", 1)[0]
    gate = arm.get("gate") or {}
    flags = []
    if has_internal_markup(answer):
        flags.append("可见正文含内部标记")
    if _LATIN_WORD.search(re.sub(r"\[citation\s*:\s*\d+\s*\]", "", answer, flags=re.I)):
        flags.append("复核英文夹杂或专名")
    if task != "treat-2" and (asserts_payment_promise(answer) or _ASSUMED_TREAT.search(answer)):
        flags.append("疑似替对方确认付款")
    if _VISUAL.search(answer):
        flags.append("复核无画面时对对方状态的描述")
    if _REPEAT.search(answer):
        flags.append("复核是否虚构了以往的重复提问")
    if _NEW_LOCATION.search(answer):
        flags.append("复核双方是否说过这处地点")
    if gate.get("evidence_gate_triggered"):
        flags.append("答案经过证据门禁")
    if gate.get("violations"):
        flags.append("需要复核输出门禁")
    return flags


def _arm_stats(arms: list[dict[str, Any]]) -> dict[str, Any]:
    times = sorted(a["visible_ttft_ms"] for a in arms if isinstance(a.get("visible_ttft_ms"), (int, float)))
    stats: dict[str, Any] = {
        "n": len(arms), "timed": len(times),
        "ttft_p50_ms": median(times) if times else None,
        "ttft_p90_ms": times[ceil(len(times) * .9) - 1] if times else None,
        "single_line": sum(len(a["answer"].splitlines()) == 1 for a in arms),
        "flagged": sum(bool(a.get("warnings")) for a in arms),
    }
    usages = [a["usage"] for a in arms if a.get("usage") and a["usage"].get("prompt_tokens")]
    stats["usage_n"] = len(usages)
    for key in ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
        stats[key] = sum(u[key] for u in usages) if usages and all(key in u for u in usages) else None
    return stats


def annotated_copy(report: dict[str, Any]) -> dict[str, Any]:
    """Keep the original generation log, its checksums and all blind sheets immutable."""
    if report.get("mode") != "live":
        return report
    result = deepcopy(report)
    groups: dict[str, list[dict[str, Any]]] = {k: [] for k in ARMS}
    for row in result["rows"]:
        for label, arm in row["arms"].items():
            if not arm.get("answer"):
                continue
            flags = [*arm.get("warnings", []), *review_hints(row["id"], arm)]
            arm["warnings"] = list(dict.fromkeys(flags))
            groups[label].append(arm)
    result["diagnostics"] = {label: _arm_stats(data) for label, data in groups.items()}
    return result


def _batch(path: Path, fields: tuple[str, ...]) -> str:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, []) != list(fields):
            raise ValueError("Unexpected sheet or key header")
        pid = next(rows, [""])
        if not pid or not re.fullmatch(r"vbp_[a-f0-9]{8}_[0-9]{3,}", pid[0]):
            raise ValueError("Invalid batch ID")
        return pid[0].rsplit("_", 1)[0]


def detect_arm(sheet: Path, out: Path) -> str:
    """A downloaded ballot can be renamed. Determine its arm using the local key files."""
    batch = _batch(sheet, SHEET_FIELDS)
    matches = []
    for label in ARMS[1:]:
        key = out / "keys" / f"A_vs_{label}.csv"
        if key.is_file() and _batch(key, KEY_FIELDS) == batch:
            matches.append(label)
    if len(matches) != 1:
        raise ValueError("No unique matching local ballot key")
    return matches[0]


def write_public_ballots(out: Path) -> None:
    """Only distribute the standalone pages. In particular never glob an output directory into the zip."""
    files = []
    for label in ARMS[1:]:
        sheet = out / "ballots" / f"A_vs_{label}" / "voice_bench_blind_sheet.csv"
        if detect_arm(sheet, out) != label:
            raise ValueError("Blind sheet and key do not match")
        name = _batch(sheet, SHEET_FIELDS).removeprefix("vbp_")
        dest = out / "blind" / f"vote_{name}.html"
        write_ballot(sheet, dest)
        files.append(dest)
    with ZipFile(out / "blind.zip", "w", compression=ZIP_DEFLATED) as archive:
        for page in sorted(files):
            archive.write(page, arcname=page.name)
