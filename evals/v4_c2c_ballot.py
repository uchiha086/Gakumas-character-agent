"""Turn an unfilled public blind sheet into a portable, service-free voting page."""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import re
from pathlib import Path

from evals.voice_pairs import SHEET_FIELDS

_TEMPLATE = Path(__file__).with_suffix(".html")
_ID = re.compile(r"vbp_([a-f0-9]{8})_[0-9]{3,}")
_ESCAPES = str.maketrans({
    "<": r"\u003c", ">": r"\u003e", "&": r"\u0026", "\u2028": r"\u2028", "\u2029": r"\u2029",
})


def _public_data(sheet: Path) -> str:
    entries = []
    seen: set[str] = set()
    batch = ""
    with sheet.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, []) != list(SHEET_FIELDS):
            raise ValueError("需要原始匿名盲票 CSV，不能增删列")
        for index, row in enumerate(reader, 1):
            if len(row) != len(SHEET_FIELDS) or row[-1]:
                raise ValueError(f"第 {index} 题列数不符或已预填选项")
            match = _ID.fullmatch(row[0])
            if not match or row[0] in seen or (batch and match[1] != batch):
                raise ValueError(f"第 {index} 题编号无效、重复或来自不同批次")
            # export_pairs protects spreadsheet formula prefixes. Do not silently modify
            # any original cell, since score_pairs later checks the exact contents.
            if any(not v.strip() or v.lstrip().startswith(("=", "+", "-", "@")) for v in row[1:4]):
                raise ValueError(f"第 {index} 题缺少内容或包含未经保护的表格公式")
            batch = match[1]
            seen.add(row[0])
            entries.append(row[:4])
    if not entries:
        raise ValueError("盲票没有题目")
    data = {"batch": batch, "columns": SHEET_FIELDS, "entries": entries}
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).translate(_ESCAPES)


def write_ballot(sheet: Path, out: Path) -> None:
    """Write one anonymous HTML document. Only the public sheet and static template are read."""
    if sheet.resolve() == out.resolve():
        raise ValueError("不能用页面覆盖原始盲票")
    try:
        payload = _public_data(sheet)
    except csv.Error as exc:
        raise ValueError("无效的盲票 CSV") from exc
    template = _TEMPLATE.read_text(encoding="utf8")
    for tag in ("style", "script"):
        block = template.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
        digest = base64.b64encode(hashlib.sha256(block.encode("utf8")).digest()).decode("ascii")
        template = template.replace(f"@@{tag.upper()}_HASH@@", digest)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("@@BALLOT_DATA@@", payload), encoding="utf8")
