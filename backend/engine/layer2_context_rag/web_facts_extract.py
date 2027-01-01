"""Value extraction for public evidence and final responses. Keep source spellings intact."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date

from backend.engine.layer2_context_rag.fusion_quality import _DAY, _ENGLISH_DAY, _MONTHS, clean_url
from backend.engine.shared.config import RuntimeConfig


@dataclass(frozen=True)
class Value:
    text: str
    start: int
    end: int


def _day(match: re.Match[str]) -> date | None:
    first, second, third = match.groups()
    try:
        if first.isdigit():
            return date(int(first), int(second), int(third))
        return date(int(third), _MONTHS.index(first.lower()) + 1, int(second))
    except ValueError:
        return None


def dates(text: str) -> list[tuple[Value, date]]:
    result = []
    for pattern in (_DAY, _ENGLISH_DAY):
        for match in pattern.finditer(text):
            if stamp := _day(match):
                end = match.end()
                after = text[end:].lstrip()
                if after.startswith(("日", "号")):
                    end = len(text) - len(after) + 1
                result.append((Value(text[match.start():end], match.start(), end), stamp))
    return sorted(result, key=lambda item: item[0].start)


def _partial_dates(text: str, cfg: RuntimeConfig) -> Iterator[Value]:
    """A year alone is a year, never Jan 1 or proof of freshness."""
    spans = dates(text)
    for m in re.finditer(cfg.gates.web_fact_rules["short_date"], text):
        if any(span.start < m.end() and m.start() < span.end for span, _ in spans):
            continue
        try:
            if m["year"]:
                date(int(m["year"]), int(m["ym"] or "1"), 1)
            else:
                if text[:m.start()].rstrip().endswith("年"):
                    continue
                date(2000, int(m["month"]), int(m["day"]))
        except ValueError:
            continue
        yield Value(m.group(), m.start(), m.end())


def _single_values(name: str, text: str, cfg: RuntimeConfig) -> Iterator[Value]:
    rules = cfg.gates.web_fact_rules
    if name == "date":
        days = [span for span, _ in dates(text)]
        if rules:
            days.extend(_partial_dates(text, cfg))
        yield from sorted(days, key=lambda item: item.start)
        return
    if name == "quote":
        if not rules or re.search(rules["restricted_quote"], text):
            return
        name = "quotation"
    if name not in rules:
        return
    blocked = dates(text) if name in {"time", "number", "version"} else []
    for match in re.finditer(rules[name], text):
        idx = match.lastindex or 0
        raw = match[idx].strip()
        if name == "location" and re.search(rules["location_skip"], raw):
            continue
        if name == "url":
            raw = raw.rstrip(".,);!?")
            if not clean_url(raw):
                continue
        if name == "version" and raw.count(".") < 2 and not (
            raw.lower().startswith("v") or re.search(rules["want_version"], text)
        ):
            continue
        if not raw:
            continue
        start = text.index(raw, match.start(idx), match.end(idx))
        end = start + len(raw)
        if not any(span.start < end and start < span.end for span, _ in blocked):
            yield Value(raw, start, end)


_RANGE_MARKS = ("至", "到", "–", "—", "-", "~", "～", "－", "〜", "to")


def values(name: str, text: str, cfg: RuntimeConfig) -> Iterator[Value]:
    """Keep both ends of a measurement together, even if only the second has a unit."""
    rules = cfg.gates.web_fact_rules
    if name != "number" or not rules.get("number_left"):
        yield from _single_values(name, text, cfg)
        return
    measured = list(_single_values(name, text, cfg))
    if rules.get("count_zh"):
        measured.extend(Value(m[1], m.start(1), m.end(1)) for m in re.finditer(rules["count_zh"], text))
        measured.sort(key=lambda v: v.start)
    pending: Value | None = None
    for value in measured:
        # A hyphen after a space or a unit can be consumed as a minus by the
        # scalar scanner. Prefer an explicit separator before trying that case.
        prefix = text[:value.start].rstrip()
        marker = next((s for s in _RANGE_MARKS if prefix.casefold().endswith(s)), "")
        if marker or value.text.startswith("-"):
            left = prefix[:-len(marker)] if marker else prefix
            if pending and pending.end == len(left.rstrip()):
                yield Value(text[pending.start:value.end], pending.start, value.end)
                pending = None
                continue
            match = re.search(rules["number_left"], left)
            if match:
                value = Value(text[match.start():value.end], match.start(), value.end)
        if pending:
            yield pending
        pending = value
    if pending:
        yield pending


def extract_values(name: str, text: str, cfg: RuntimeConfig) -> list[str]:
    """The same scanner is used before generation and on individual final claims."""
    return list(dict.fromkeys(span.text for span in values(name, text, cfg)))


def covers_value(name: str, source: str, candidate: str) -> bool:
    """A less precise mention can agree with a date, but cannot supply a missing year."""
    if source == candidate:
        return True
    if name != "date" or len(source.partition("-")[0]) != 4:
        return False
    return source.startswith(candidate + "-") or (source.count("-") == 2 and source.endswith("-" + candidate))


def canonical_value(name: str, value: str) -> str:
    if name == "url":
        return clean_url(value)
    if name == "date":
        matches = dates(value)
        if len(matches) == 1:
            return matches[0][1].isoformat()
    key = "".join(unicodedata.normalize("NFKC", value).split()).casefold()
    if name == "date":
        parts = key.rstrip("日号月年").replace("年", "-").replace("月", "-").split("-")
        if all(p.isdigit() for p in parts):
            return "-".join(p.zfill(2) for p in parts)
    if name == "version":
        return key.removeprefix("version").removeprefix("ver").removeprefix("v").removeprefix(".")
    if name == "time":
        key = key.replace("时", ":").replace("時", ":").replace("点", ":").replace("半", "30").rstrip("分")
        hour, _, minute = key.partition(":")
        if hour.isdigit() and (not minute or minute.isdigit()):
            return f"{int(hour):02d}:{int(minute or '0'):02d}"
    if name not in {"price", "number"}:
        return key
    key = key.replace(",", "")
    if name == "number" and key:
        for marker in _RANGE_MARKS:
            left, sep, right = key[1:].partition(marker)
            if not sep:
                continue
            low = key[0] + left
            high = _scalar(right)
            if not low.lstrip("+-.0123456789"):
                low += high.lstrip("+-.0123456789")
            return _scalar(low) + ".." + high
    return _scalar(key)


def _scalar(key: str) -> str:
    # The scanner admits only explicit counts below one hundred. Preserve units and source offsets.
    numerals = "零一二三四五六七八九"
    if len(key) >= 2 and all(c in numerals + "十两" for c in key[:-1]):
        left, ten, right = key[:-1].replace("两", "二").partition("十")
        if len(left) <= 1 and len(right) <= 1:
            total = ((numerals.index(left) if left else 1) * 10 + (numerals.index(right) if right else 0)
                     if ten else numerals.index(left))
            key = str(total) + key[-1]
    if key and key[0] in "$¥€£":
        key = key[1:] + key[0]
    digits = "".join(c for c in key if c in "+-.0123456789")
    unit = key[len(digits):]
    if "." in digits:
        digits = digits.rstrip("0").rstrip(".")
    synonyms = {
        "美元": "$", "美刀": "$", "美金": "$", "usd": "$", "日元": "円", "jpy": "円", "欧元": "€", "eur": "€",
        "英镑": "£", "人民币": "元", "cny": "元", "rmb": "元", "块": "元", "块钱": "元", "圆": "元",
        "米": "m", "公尺": "m", "meters": "m", "metres": "m", "千米": "km", "公里": "km", "公斤": "kg",
        "千克": "kg", "厘米": "cm", "公分": "cm", "毫米": "mm", "摄氏度": "°c",
        "分鐘": "分钟", "minute": "分钟", "minutes": "分钟", "hours": "小时", "hour": "小时",
        "second": "秒", "seconds": "秒", "秒钟": "秒",
    }
    return digits + synonyms.get(unit, unit)
