"""Package a synthetic C2C replay as one self-contained, read-only HTML file."""
from __future__ import annotations

import base64
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

_TEMPLATE = Path(__file__).with_suffix(".html")
_SCRIPT_ESCAPES = str.maketrans({
    "<": r"\u003c", ">": r"\u003e", "&": r"\u0026", "\u2028": r"\u2028", "\u2029": r"\u2029",
})


def _digest(template: str, tag: str) -> str:
    block = template.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
    return base64.b64encode(hashlib.sha256(block.encode("utf-8")).digest()).decode("ascii")


def render_report(report: dict[str, Any]) -> str:
    """Return UTF-8-ready HTML. Only fixed template code can run, even for hostile model text."""
    if report.get("mode") != "live":
        report = deepcopy(report)
        for row in report.get("rows", []):
            for arm in (row.get("arms") or {}).values():
                if isinstance(arm, dict):
                    for field in ("answer", "visible_ttft_ms", "usage", "gate"):
                        arm.pop(field, None)

    # Script data is JSON, not HTML. An encoded '<' prevents even mixed-case closing tags.
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = _TEMPLATE.read_text(encoding="utf-8")
    return (
        template.replace("@@STYLE_HASH@@", _digest(template, "style"))
        .replace("@@SCRIPT_HASH@@", _digest(template, "script"))
        .replace("@@REPORT_DATA@@", data.translate(_SCRIPT_ESCAPES))
    )
