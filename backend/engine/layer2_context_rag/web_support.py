"""Bind public facts to actual prompt delivery. No raw source text in the audit."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from backend.engine.layer2_context_rag.fusion_quality import clean_url
from backend.engine.layer2_context_rag.web_facts import evaluate_web
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import EvidenceLedger, SearchHit
from backend.engine.shared.web_facts import FactField, WebAssessment

_NAMES = {
    "date": "日期", "time": "时刻", "price": "金额", "version": "版本", "location": "地点",
    "url": "网址", "quote": "原文", "number": "数值", "general": "所问内容",
}
_STATUS = {
    "missing": "未找到", "conflict": "有冲突", "stale": "时效不足",
    "supported": "见", "unknown": "未核实",
}


def source_host(hit: SearchHit) -> str:
    try:
        url = urlsplit(hit.url)
        return (url.hostname or "").lower() if url.scheme in {"http", "https"} else ""
    except ValueError:
        return ""


def _links(question: str, hits: list[SearchHit], observation: str, cfg: RuntimeConfig) -> tuple[str, set[str]]:
    """Expose only clean, requested addresses. Metadata alone is not a citation."""
    rules, claims = cfg.gates.web_fact_rules, cfg.gates.web_claim_rules
    visible = {
        link for match in re.finditer(claims["safe_source"], observation)
        if (link := clean_url(match.group().rstrip(".,);!?")))
    }
    if (not rules or cfg.pipeline.web_search.reliability_mode not in {"guide", "balanced", "enforce"}
            or not (re.search(rules["want_url"], question) or re.search(claims["citation"], question))):
        return observation, visible
    homepage = re.search(rules["official_url"], question)
    links = []
    for i, hit in enumerate(hits, 1):
        link = clean_url(hit.url)
        if not link or link in visible or not link.startswith("https://") or not hit.snippet:
            continue
        parts = urlsplit(link)
        params = parse_qsl(parts.query, keep_blank_values=True)
        locale_only = (
            len(params) == 1 and params[0][0].casefold() in {"lang", "language", "locale"}
            and all(p.isascii() and p.isalpha() and 2 <= len(p) <= 3
                    for p in params[0][1].replace("_", "-").split("-"))
        )
        if homepage and ((parts.query and not locale_only) or parts.path not in {"", "/", "/index.html"}
                         or not re.search(rules["official_url"], hit.title + hit.snippet)):
            continue
        visible.add(link)
        links.append(f"[资料 {i} 的来源地址] {link}")
        if homepage:
            break
    return "\n".join([observation, *links]), visible


def _hint(result: WebAssessment, limit: int, *, balanced: bool = False) -> str:
    # Only closed labels and original indices, never paste page text into instructions.
    facts = []
    for field in result.fields:
        state = _STATUS.get(field.status, "未核实")
        if field.status == "supported":
            state += ("资料" + "/".join(str(i) for i in field.source_ids)) if field.source_ids else "简报"
        elif field.name == "version" and field.status == "unknown" and field.source_ids:
            state = "可转述页面列的版本，别保证是最新"
        facts.append(field.scope + _NAMES.get(field.name, "所问内容") + state)
    suffix = "。只答有据且对方关心的部分，别顺手补无关数字。保留对象、单位和适用时间。没核实的别猜，转述别冒充原话。用你自己的口气接住感想或玩笑，不念检查结果。"
    prefix = "本轮核对："
    if balanced:
        suffix = ("。像平常回消息那样，先答对方关心的那一点。别加无关资料。"
                  "冲突就分开转述，没核实的只点明缺口。接住对方的心情或玩笑，"
                  "用你本人的好恶和小心思回应，不用汇报查证过程。")
        prefix = "只供你心里有数："
    suffix += " 用普通聊天文字，不用星号或加粗。"
    kept: list[str] = []
    for item in facts:
        if len(prefix + "，".join([*kept, item]) + suffix) <= limit:
            kept.append(item)
    return " " + (prefix + "，".join(kept) if kept else "本轮资料有限") + suffix


@dataclass
class WebSupport:
    evaluation: WebAssessment
    audit: dict[str, Any]
    material: bool
    sources: list[SearchHit]
    summary: str
    observation: str
    official_ids: set[int]
    visible_urls: set[str]

    @property
    def active(self) -> bool:
        return self.audit["mode"] in ("guide", "balanced", "enforce")

    def coverage_report(self) -> dict[str, Any]:
        value = self.audit["coverage"]
        return {"source": "web", "coverage": "covered" if value == "full" else value,
                "conflict": any(row["status"] == "conflict" for row in self.audit["fields"])}

    def bind(self, ledger: EvidenceLedger, delivered: bool) -> None:
        # Called after *every* assembly including retry. An unobserved fact cannot survive trimming.
        trimmed = self.material and not delivered
        current = self.evaluation
        if trimmed:
            current = WebAssessment([FactField(f.name, "missing") for f in current.fields])
        ledger.web_facts = current
        for row in self.audit["sources"]:
            row["delivered"] = delivered
        self.audit["coverage"] = "trimmed" if trimmed else current.coverage
        self.audit["fields"] = [
            {"name": f.name, "status": f.status, "source_ids": list(f.source_ids), "scope": f.scope}
            for f in current.fields
        ]
        problems = [s for s in self.audit["issue_codes"] if s in {"review_unavailable", "untrusted_source"}]
        problems.extend(f.status for f in current.fields if f.status != "supported")
        if trimmed:
            problems.append("trimmed")
        self.audit["issue_codes"] = list(dict.fromkeys(problems))

    def note(self, notes: dict[tuple[bool, bool], str], cfg: RuntimeConfig) -> None:
        if not self.active:
            return
        balanced = self.audit["mode"] == "balanced"
        hint = _hint(self.evaluation, cfg.pipeline.web_search.reliability_hint_chars, balanced=balanced)
        for key in notes:
            if key[0] and self.visible_urls:
                notes[key] = notes[key].replace(
                    " 别照念网址。",
                    " 对方问网址或出处时第一句原样附上对应的完整地址。主页归属未确认就说是候选。不要另补开放时间等旁枝。",
                )
            if key[0]:
                notes[key] += hint
            elif balanced:
                notes[key] += " 这次没核实，别报新数字。之前有依据的内容可带着当时的限定讲。用你的口气接住对方，别念免责声明。"
            else:
                notes[key] += " 本轮没有可核对的网页内容，未确认部分别报具体数值或引作官方原话。"


def assess_research(
    question: str, sources: list[SearchHit], summary: str, observation: str,
    research: dict[str, Any], cfg: RuntimeConfig, today: date,
) -> WebSupport | None:
    ws = cfg.pipeline.web_search
    mode = ws.reliability_mode
    if mode == "off" or not (research["attempted"] or observation or research["quality"] == "budget"):
        return None
    rounds = research["rounds"]
    last = rounds[-1] if rounds else {}
    kinds = last.get("source_kinds", [])
    review = last.get("review", "")
    issues = []
    if review in {"unavailable", "invalid"}:
        issues.append("review_unavailable")
    brief = research["status"] == "researched"
    available = bool(observation)
    evidence = sources if available else []
    # In the legacy brief path only the summary is sent, not the provider's raw snippets.
    used_summary = summary if available and brief else ""
    if brief:
        evidence = [s.model_copy(update={"snippet": ""}) for s in evidence]
    check = cfg.gates.web_claim_rules.get("untrusted")
    if available and check and re.search(check, observation):
        issues.append("untrusted_source")
        evidence, used_summary = [], ""
        if mode in {"guide", "balanced", "enforce"}:
            observation = ""
            available = False
    observation, links = _links(question, evidence, observation, cfg) if available and check else (observation, set())
    result = evaluate_web(question, evidence, today=today, cfg=cfg,
                          query=research["query"], review=review, summary=used_summary)
    visible = {clean_url(hit.url) for hit in evidence} & links
    for field in result.fields:
        if field.name != "url":
            continue
        field.values = [v for v in field.values if v in visible]
        field.source_ids = [i for i in field.source_ids if clean_url(evidence[i-1].url) in visible]
        if not field.values and field.status == "supported":
            field.status = "missing"
        if field.status == "missing" and visible:
            field.status = "unknown"
    if research["quality"] == "conflict" or review == "conflict":
        result = WebAssessment([FactField(f.name, "conflict") for f in result.fields]
                               or [FactField("general", "conflict")])
    elif not evidence:
        result = WebAssessment([FactField(f.name, "missing") for f in result.fields]
                               or [FactField("general", "missing")])
    official: set[int] = set()
    rows = []
    for index, hit in enumerate(sources):
        host = source_host(hit)
        if any(host == d or host.endswith("." + d) for d in ws.trusted_domains):
            official.add(index + 1)
        kind = kinds[index] if index < len(kinds) else "snippet"
        rows.append({"id": index + 1, "domain": host, "kind": "brief" if brief else kind, "delivered": False})
    audit: dict[str, Any] = {
        "mode": mode, "coverage": "not_checked", "sources": rows, "fields": [],
        "issue_codes": issues, "action": "not_checked", "review_ms": 0.0,
    }
    research["reliability"] = audit
    return WebSupport(result, audit, available, evidence, used_summary, observation, official, visible)
