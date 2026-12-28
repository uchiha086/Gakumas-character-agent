"""The portable M1 viewer contains untrusted sample text and never needs a service."""
from __future__ import annotations

import base64
import hashlib
import json
from html.parser import HTMLParser
from typing import Any

import pytest
from evals.v4_c2c_view import render_report


class _Document(HTMLParser):
    def __init__(self, page: str) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.blocks: dict[str, str] = {}
        self.active = ""
        self.csp = ""
        self.feed(page)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        fields = dict(attrs)
        self.tags.append(tag)
        assert not any(k.startswith("on") or k in {"href", "src", "action"} for k in fields)
        if tag == "meta" and fields.get("http-equiv") == "Content-Security-Policy":
            self.csp = fields.get("content") or ""
        if tag in {"script", "style"}:
            self.active = fields.get("id") or tag
            self.blocks[self.active] = ""

    def handle_data(self, data: str) -> None:
        if self.active:
            self.blocks[self.active] += data

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"}:
            self.active = ""


def _report(mode: str = "offline") -> dict[str, Any]:
    a = {
        "request_hash": "abc", "system_hash": "xyz", "author_note": "朋友之间",
        "selected": ["留", "裁"], "anchor_ids": ["留"], "estimated_tokens": 107,
        "answer": "此文本仅在线生成时展示", "visible_ttft_ms": 987654,
    }
    return {
        "mode": mode, "status": "pass", "rag": "lexical",
        "summary": {"planned_cases": 1, "verified_cases": 1, "requests_checked": 4},
        "examples": {"A": [{"scenario": "练习", "user": "早安", "assistant": "早上好"}], "D": []},
        "rows": [{
            "id": "tease-1.owner.fixed", "title": "关心 · 逗她", "probe": "T8",
            "question": "腿酸吗？", "expected_behavior": "接住玩笑", "audience": "owner",
            "history_mode": "fixed", "history": ["还好吗？", "嗯。"], "fixture_hash": "1234",
            "arms": {
                "A": a, "B": dict(a, anchor_ids=[], request_hash="changed"),
                "C": dict(a, author_note="私聊", budget_locked=True, natural_trimmed=["额外项"]),
                "D": dict(a, system_hash="zzz", warnings=["请核验"]),
            },
        }],
    }


def test_report_escapes_untrusted_text_and_pins_executable_code() -> None:
    attack = '</ScRiPt><img src=x onerror="alert(1)"><script>bad()</script>&\u2028\u2029'
    report = _report("live")
    report["rows"][0]["question"] = attack
    report["rows"][0]["arms"]["A"]["answer"] = attack
    report["examples"]["A"][0]["assistant"] = attack
    report["errors"] = [{"id": attack, "arm": "D", "reason": attack}]
    html = render_report(report)
    assert attack not in html and "<img" not in html
    doc = _Document(html)
    assert doc.tags.count("script") == 2 and doc.tags.count("style") == 1
    assert json.loads(doc.blocks["report-data"]) == report
    assert "default-src 'none'" in doc.csp and "'unsafe-inline'" not in doc.csp
    for block in ("script", "style"):
        digest = hashlib.sha256(doc.blocks[block].encode("utf8")).digest()
        assert f"'sha256-{base64.b64encode(digest).decode()}'" in doc.csp
    for forbidden in ("innerHTML", "outerHTML", "document.write", "insertAdjacentHTML", "eval(", "fetch("):
        assert forbidden not in doc.blocks["script"]


@pytest.mark.parametrize("mode", ["offline", "injected"])
def test_offline_and_injected_do_not_export_fake_answers(mode: str) -> None:
    report = _report(mode)
    before = json.dumps(report)
    page = render_report(report)
    assert "此文本仅在线生成时展示" not in page and "987654" not in page
    assert "未生成" in page and "替身" in page
    data = json.loads(_Document(page).blocks["report-data"])
    assert data["examples"] == report["examples"]
    assert data["rows"][0]["arms"]["C"]["natural_trimmed"] == ["额外项"]
    assert data["rows"][0]["arms"]["D"]["warnings"] == ["请核验"]
    assert json.dumps(report) == before


def test_incomplete_report_with_no_results_still_has_an_error_view() -> None:
    report = {
        "mode": "offline", "status": "incomplete", "rag": "bge", "rows": [],
        "errors": [{"id": "appetite-2.member.empty", "arm": "B", "reason": "输入不一致"}],
    }
    page = render_report(report)
    assert json.loads(_Document(page).blocks["report-data"]) == report
    assert "未完成" in page and "输入不一致" in page
    assert "没有可展示" in page
