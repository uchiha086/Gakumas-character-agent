"""Verify bounded public claims, preserving the surrounding role-play and uncertainty."""
from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from backend.engine.layer2_context_rag.web_facts import canonical_value, extract_values, scope_terms
from backend.engine.layer2_context_rag.web_facts_extract import covers_value
from backend.engine.layer2_context_rag.web_support import WebSupport
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import EvidenceLedger
from backend.engine.shared.web_facts import FactField


def _plain(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split()).casefold()


def _money_digits(match: re.Match[str]) -> str:
    raw, unit = match.groups()
    digits = {c: n for n, c in enumerate("零一二三四五六七八九")}
    digits.update({"两": 2, "〇": 0})
    scales = {"十": 10, "百": 100, "千": 1000, "万": 10000}
    total = part = number = 0
    for char in raw:
        if char in digits:
            number = number * 10 + digits[char]
        elif char == "万":
            total += (part + number or 1) * scales[char]
            part = number = 0
        else:
            part += (number or 1) * scales[char]
            number = 0
    return f"{total + part + number}{unit}"


def _same_scope(field: FactField, clause: str, cfg: RuntimeConfig) -> bool:

    actual = scope_terms(clause, cfg)
    known = scope_terms(field.scope, cfg)
    if field.name != "number":
        actual.pop("measurement", None)
    if field.name != "price":
        actual.pop("offer", None)
        actual.pop("edition", None)
    return all(not known.get(k) or not known[k].isdisjoint(v) for k, v in actual.items())


@dataclass
class WebVerifier:
    support: WebSupport
    ledger: EvidenceLedger
    cfg: RuntimeConfig
    question: str = ""

    @property
    def enforcing(self) -> bool:
        return self.support.audit["mode"] in ("balanced", "enforce")

    @property
    def received(self) -> bool:
        return self.ledger.web_state == "delivered" and self.support.material

    @property
    def rules(self) -> dict[str, str]:
        return self.cfg.gates.web_claim_rules

    @property
    def fields(self) -> list[FactField]:
        return self.ledger.web_facts.fields if self.ledger.web_facts else []

    def sensitive(self, text: str) -> bool:
        # Accumulated across model chunks. Never emit a numeric prefix and retract it later.
        return self.enforcing and (
            bool(re.search(self.rules["risk_start"], text))
            or self._unsupported_yes(text)
        )

    def _unsupported_yes(self, text: str) -> bool:
        if not (re.search(self.rules["confirm"], self.question)
                and re.search(self.rules["risk_start"], self.question)
                and re.fullmatch(self.rules["quoted_reply"], text.strip())):
            return False
        query = re.sub(self.rules["price_zh"], _money_digits, self.question)
        checked = False
        for name in ("price", "version", "number", "date", "time"):
            for value in extract_values(name, query, self.cfg):
                checked = True
                if self._match(name, value, query):
                    return True
        return not checked and any(f.status != "supported" for f in self.fields)

    def _contains(self, name: str, key: str, text: str) -> bool:
        return any(covers_value(name, canonical_value(name, item), key)
                   for item in extract_values(name, text, self.cfg))

    def _calculated_price(self, key: str, clause: str) -> bool:
        """An explicit unit-price comparison can be verified without another lookup."""
        if not re.search(self.rules["price_calc"], clause):
            return False
        unit = key.lstrip("0123456789.")
        if not unit:
            return False
        amounts: dict[str, Decimal] = {}
        try:
            actual = Decimal(key.removesuffix(unit))
            for field in self.fields:
                if field.name != "price" or field.status != "supported" or len(field.values) != 1:
                    continue
                if field.scope not in {"月卡", "年卡"}:
                    continue
                amount = canonical_value("price", field.values[0])
                if amount.lstrip("0123456789.") == unit:
                    amounts[field.scope] = Decimal(amount.removesuffix(unit))
        except InvalidOperation:
            return False
        if re.search(self.rules["price_save"], clause):
            return ("月卡" in amounts and "年卡" in amounts
                    and actual == amounts["月卡"] * 12 - amounts["年卡"])
        if re.search(self.rules["price_average"], clause):
            return "年卡" in amounts and actual * 12 == amounts["年卡"]
        return "月卡" in amounts and actual == amounts["月卡"] * 12

    def _other_scope(self, name: str, key: str, clause: str) -> bool:
        """A volunteered comparison must stand on its own, with an explicit second scope."""
        if name not in {"date", "version", "number", "price"}:
            return False
        actual = scope_terms(clause, self.cfg)
        if not actual or any(len(v) != 1 for v in actual.values()):
            return False
        # Do not use a qualifier from a neighbouring sentence or an unrelated page.
        candidates: set[str] = set()
        rules = self.cfg.gates.web_fact_rules
        for source in self.support.sources:
            for part in re.split(rules["clause"], source.snippet):
                labels = scope_terms(part, self.cfg)
                if (not all(labels.get(k) == v for k, v in actual.items())
                        or re.search(rules["not_fact"], part) or re.search(rules["expired"], part)):
                    continue
                candidates.update(canonical_value(name, v) for v in extract_values(name, part, self.cfg))
        return len(candidates) == 1 and covers_value(name, next(iter(candidates)), key)

    def _match(self, name: str, value: str, clause: str, *, official: bool = False,
               attributed: bool = False) -> str:
        if not self.received:
            return "unsupported_" + name
        key = canonical_value(name, value)
        if name == "url":
            if not key:
                return "invalid_url"
            if any(url.rstrip("/") == key.rstrip("/") for url in self.support.visible_urls):
                return ""
            return "unsupported_url"
        if name == "price" and not official and self._calculated_price(key, clause):
            return ""
        if name == "date" and not official and re.search(self.rules["historical_reference"], clause):
            # Only match an announcement when its own date is explicitly tied to it in a source.
            rules = self.cfg.gates.web_fact_rules
            if any(re.search(rules["event_announce"], part) and self._contains("date", key, part)
                   and len(extract_values("date", part, self.cfg)) == 1
                   for page in self.support.sources for part in re.split(rules["clause"], page.snippet)):
                return ""
        relevant = [f for f in self.fields if f.name == name]
        if relevant:
            matched = [f for f in relevant if f.status == "supported"
                       and any(covers_value(name, canonical_value(name, s), key) for s in f.values)]
            if matched:
                scoped = [f for f in matched if _same_scope(f, clause, self.cfg)]
                if not scoped:
                    return "wrong_scope"
                if official and not any(
                    self._contains(name, key, self.support.sources[index-1].snippet)
                    for field in scoped for index in self.support.official_ids.intersection(field.source_ids)
                ):
                    return "unverified_official"
                return ""
            if (not official and all(f.status == "supported" for f in relevant)
                    and not any(_same_scope(f, clause, self.cfg) for f in relevant)
                    and self._other_scope(name, key, clause)):
                return ""
            if (name == "version" and not official and self.support.audit["mode"] == "balanced"
                    and not re.search(self.cfg.gates.web_fact_rules["current"], clause)
                    and "review_unavailable" not in self.support.audit["issue_codes"]
                    and any(self._contains(name, key, self.support.sources[i-1].snippet)
                            for field in relevant if field.status == "unknown" and _same_scope(field, clause, self.cfg)
                            for i in field.source_ids)):
                # An undated source can report its own version, without establishing recency.
                return ""
            # Reporting two incompatible dates is not the same as asserting either one.
            if attributed and not official and any(f.status in {"conflict", "stale", "unknown"} for f in relevant):
                if any(self._contains(name, key, hit.snippet) for hit in self.support.sources):
                    return ""
            return "unsupported_" + name
        if official:
            return "unverified_official"
        if any(self._contains(name, key, source.snippet) for source in self.support.sources):
            return ""
        if self._contains(name, key, self.support.summary):
            return ""
        return "unsupported_" + name

    def _issues(self, clause: str, *, exact: bool, question: bool, disputed: bool = False) -> list[str]:
        rules = self.rules
        links = [m.group().rstrip(".,);!?") for m in re.finditer(rules["safe_source"], clause)]
        issues = [issue for link in links if (issue := self._match("url", link, clause))]
        clause = re.sub(rules["safe_source"], " ", clause)
        strong = bool(re.search(rules["assert"], clause))
        if question or re.search(rules["negative"], clause):
            return issues
        if not strong and any(re.search(rules[k], clause)
                              for k in ("hypothetical", "reported", "uncertain", "absent")):
            return issues
        attributed = disputed and not strong
        if re.search(rules["read"], clause):
            issues.append("false_read")
        if not self.ledger.web_searched and re.search(rules["searched"], clause):
            issues.append("false_search")
        official = bool(re.search(rules["official"], clause) and not re.search(rules["wait_for_notice"], clause))
        official_value = False
        if exact or re.search(rules["quote_marker"], clause):
            for match in re.finditer(rules["quote"], clause):
                quoted = next(x for x in match.groups() if x)
                if not self.received or not any(
                    _plain(quoted) in _plain(s) for s in
                    [self.support.summary, *(h.snippet for h in self.support.sources)]
                ):
                    issues.append("unsupported_quote")
        requested = {f.name for f in self.fields}
        if "price" in requested or official:
            clause = re.sub(rules["price_zh"], _money_digits, clause)
        for name in ("price", "date", "version", "time", "number", "location"):
            if name == "location" and name not in requested:
                continue
            if name == "number" and name not in requested and not strong:
                continue
            for value in extract_values(name, clause, self.cfg):
                if code := self._match(name, value, clause, official=official, attributed=attributed):
                    issues.append(code)
                else:
                    official_value = True
        if official and not official_value:
            issues.append("unverified_official")
        if "price" in requested and (bare := re.fullmatch(rules["terse"], clause.strip())
                                     or re.search(rules["unitless"], clause)):
            if not issues and not extract_values("price", clause, self.cfg) and not any(
                f.name == "price" and f.status == "supported" and
                any(bare[1] == "".join(x for x in value if x.isdigit() or x == ".") for value in f.values)
                for f in self.fields
            ):
                issues.append("unsupported_price")
        return list(dict.fromkeys(issues))

    def _balanced_repair(self, issue: str, clause: str) -> bool:
        # A parser missing a general measurement or a historic date is weak evidence of a
        # hallucination. Reserve edits for a direct mismatch or a high-risk assertion.
        if issue not in {"unsupported_location", "unsupported_number", "unsupported_date", "unsupported_time"}:
            return True
        if re.search(self.rules["assert"], clause) and not re.search(self.rules["attribution"], clause):
            return True
        kind = issue.removeprefix("unsupported_")
        if kind == "location":
            return False
        fields = [f for f in self.fields if f.name == kind]
        if not self.received:
            return bool(fields)
        if kind in {"date", "time"} and not fields:
            return True
        if not fields:
            return False
        if all(f.status == "supported" for f in fields):
            return True
        if kind == "date":
            return any(
                not any(self._contains(kind, canonical_value(kind, value), page.snippet)
                        for page in self.support.sources)
                for value in extract_values(kind, clause, self.cfg)
            )
        return False

    def inspect(self, draft: str) -> tuple[str, list[str]]:
        problems: list[str] = []
        pieces: list[str] = []
        exact = any(f.name == "quote" for f in self.fields)
        # Preserve URL spans including query punctuation. Split only the natural language around them.
        masked = re.sub(self.rules["safe_source"], lambda m: "·" * len(m.group()), draft)
        lost = False
        for fragment in re.finditer(self.rules["fragments"], masked):
            sentence = draft[fragment.start():fragment.end()]
            if lost and re.search(self.rules["dependent"], sentence.strip()):
                continue
            if sentence.strip():
                lost = False
            if self._unsupported_yes(sentence):
                problems.append("contradiction")
                lost = True
                continue
            quoted = bool(re.search(self.rules["quote"], sentence))
            clauses = [sentence] if quoted else [
                sentence[m.start():m.end()] for m in re.finditer(self.rules["clauses"], fragment.group())
            ]
            disputed = bool(re.search(self.rules["disputed"], draft) and (
                re.search(self.rules["attribution"], sentence) or re.search(self.rules["disputed"], sentence)
            ))
            conditional = bool(re.search(self.rules["conditional_evidence"], sentence))
            kept: list[str] = []
            for clause in clauses:
                question = bool(re.search(self.rules["question_mark"], clause))
                issues = self._issues(clause, exact=exact, question=question, disputed=disputed)
                if conditional and not re.search(self.rules["assert"], clause):
                    # A user-suggested value in a conditional is not a verified release or price.
                    issues = [issue for issue in issues if not (
                        issue in {"unsupported_version", "unsupported_price"}
                        and any(value in self.question for value in
                                extract_values(issue.removeprefix("unsupported_"), clause, self.cfg))
                    )]
                if self.support.audit["mode"] == "balanced":
                    recorded = [issue for issue in issues if not self._balanced_repair(issue, clause)]
                    if recorded:
                        problems.extend(recorded)
                        issues = [issue for issue in issues if issue not in recorded]
                if not issues:
                    if not (lost and re.search(self.rules["dependent"], clause.strip())):
                        kept.append(clause)
                    continue
                lost = True
                problems.extend(issues)
            if len(kept) == len(clauses):
                pieces.append(sentence)
            elif kept:
                part = "".join(kept).rstrip("，；; ")
                if re.fullmatch(self.rules["orphan"], part):
                    continue
                if part and part[-1] not in "。！？!?\\n":
                    part += "。"
                pieces.append(part)
        if not problems or "".join(pieces) == draft:
            return draft, list(dict.fromkeys(problems))
        remaining = "".join(pieces).strip(" \n，；;")
        if not remaining.strip("。！？!?、…~～ \n"):
            remaining = "这个我还没核实清楚，先不乱说啦。"
        return remaining, list(dict.fromkeys(problems))

    def finish(self, draft: str) -> tuple[str, list[str], int]:
        start = time.perf_counter_ns()
        cleaned, issues = self.inspect(draft)
        audit = self.support.audit
        audit["issue_codes"] = list(dict.fromkeys([*audit["issue_codes"], *issues]))
        audit["action"] = ("repair" if self.enforcing and cleaned != draft else "observe") if issues else "pass"
        elapsed = time.perf_counter_ns() - start
        audit["review_ms"] = round(elapsed / 1e6, 3)
        return (cleaned if self.enforcing else draft), issues, elapsed
