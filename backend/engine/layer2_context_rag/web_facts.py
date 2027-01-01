"""Per-turn public fact coverage. No generated claim can be its own evidence."""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from urllib.parse import urlsplit

from backend.engine.layer2_context_rag.fusion_quality import (
    _DAY,
    _INTENTS,
    _authority,
    _clean,
    _facts,
    _fold,
    _grams,
    _publisher,
    _topic,
    _url,
    bare_event,
    event_matches_subject,
    guided_terms,
    is_guided_event,
    matches_required,
    subject_matches,
)
from backend.engine.layer2_context_rag.web_facts_extract import (
    Value,
    canonical_value,
    covers_value,
    dates,
    extract_values,
    values,
)
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import SearchHit
from backend.engine.shared.web_facts import FactField, WebAssessment

__all__ = ["canonical_value", "evaluate_web", "extract_values", "needs_more", "scope_terms"]


def needs_more(
    query: str, hits: list[SearchHit], *, min_sources: int = 2,
    cfg: RuntimeConfig | None = None, today: date | None = None,
) -> bool:
    """A second round may help when evidence comes from one site or disagrees on a date."""
    if cfg is not None and today is not None:
        ws = cfg.pipeline.web_search
        if (ws._reliability_override or ws.reliability_mode) in {"guide", "balanced", "enforce"}:
            result = evaluate_web(query, hits, cfg=cfg, today=today)
            if result.fields and any(f.name != "general" for f in result.fields):
                if result.coverage != "full":
                    return True
                ids = {i for f in result.fields for i in f.source_ids}
                direct = {i for i in ids if (u := _url(hits[i-1].url))
                          and _authority(u[2], ws.trusted_domains, query) == 1.0}
                owners = {_publisher(u[2]) for i in ids if (u := _url(hits[i-1].url))}
                if all(direct.intersection(f.source_ids) for f in result.fields):
                    return False
                return len(owners) < max(1, min_sources)
    publishers: set[str] = set()
    days: list[set[str]] = []
    versions: list[set[str]] = []
    prices: list[set[str]] = []
    for hit in hits:
        url = _url(hit.url)
        if url:
            publishers.add(_publisher(url[2]))
            facts = _facts(hit.title + " " + hit.snippet)
            if found_dates := {fact for fact in facts if _DAY.fullmatch(fact)}:
                days.append(found_dates)
            if amounts := {fact for fact in facts if fact.endswith(("元", "円"))}:
                prices.append(amounts)
            if numbers := {fact for fact in facts if fact.count(".") >= 2}:
                versions.append(numbers)
    if len(publishers) < max(1, min_sources):
        return True
    if re.search(r"日期|几号|什么时候|何日|日程|開催日|(?:上线|开放|着陆|成立|发布)时间|\b(?:date|when)\b", query, re.I):
        return not days or not set.intersection(*days)
    if "地点" in query:
        return sum(any(t in h.snippet.casefold() for t in ("地点", *_INTENTS["地点"])) for h in hits) < min_sources
    if re.search(r"版本|最新版|バージョン|\bversion\b", query, re.I):
        return len(versions) > 1 and not set.intersection(*versions)
    if re.search(r"价格|票价|料金|価格", query):
        return len(prices) > 1 and not set.intersection(*prices)
    return False

_FIELDS = ("date", "price", "version", "url", "location", "time", "number", "quote")
_SCOPES = ("region", "platform", "medium", "channel", "edition", "offer", "measurement")
_EVENTS = ("announce", "update", "end", "start", "release", "land", "open")
_EVENT_NAMES = dict(zip(_EVENTS, ("公告", "更新", "截止", "开始", "发布", "着陆", "开放"), strict=True))
_LABELS = {
    "塔身": "主体", "本体": "主体", "不含天线": "主体", "不计天线": "主体", "不算天线": "主体",
    "不包括天线": "主体", "含天线": "总高", "包括天线": "总高", "加上天线": "总高",
    "算上天线": "总高", "连同天线": "总高", "带天线": "总高", "总高度": "总高",
    "含包装": "毛重", "不含包装": "净重", "总长度": "总长",
    "pc": "PC版", "pc端": "PC版", "pc版": "PC版", "电脑版": "PC版", "电脑端": "PC版",
    "手机端": "手机版", "移动端": "手机版", "移动版": "手机版",
    "ios": "iOS版", "ios版": "iOS版", "苹果版": "iOS版", "苹果端": "iOS版",
    "android": "安卓版", "android版": "安卓版",
    "安卓端": "安卓版", "安卓": "安卓版", "steam": "Steam版", "steam版": "Steam版",
    "日本服": "日服", "中国大陆服": "国服", "大陆服": "国服",
    "月费": "月卡", "每月": "月卡", "/月": "月卡", "monthly": "月卡",
    "每年": "年卡", "年费": "年卡", "/年": "年卡", "yearly": "年卡", "annual": "年卡",
    "折后": "折后价", "优惠价": "折后价", "活动价": "折后价", "折扣价": "折后价",
    "特价": "折后价", "到手价": "折后价", "促销价": "折后价", "原价": "原价",
    "game": "游戏", "游戏版": "游戏", "手游": "游戏", "movie": "电影", "film": "电影",
    "电影版": "电影", "动画版": "动画", "anime": "动画", "漫画版": "漫画", "小说版": "小说",
}


def _label(value: str) -> str:
    return _LABELS.get(value.casefold(), value)


def scope_terms(text: str, cfg: RuntimeConfig) -> dict[str, set[str]]:
    """Only fixed public qualifiers, never arbitrary fragments of the conversation."""
    rules = cfg.gates.web_fact_rules
    return {
        key: labels for key in _SCOPES
        if key in rules and (labels := {_label(m.group()) for m in re.finditer(rules[key], text)})
    }


@dataclass(frozen=True)
class _Question:
    names: tuple[str, ...]
    subjects: tuple[str, ...]
    events: tuple[str, ...]
    scope: dict[str, list[str]]
    current: bool
    offset: int
    interval: bool
    official: bool
    restricted: bool
    guided: bool
    required: str
    historical: bool
    years: set[int]


def _guided(cfg: RuntimeConfig) -> bool:
    ws = cfg.pipeline.web_search
    return (ws._reliability_override or ws.reliability_mode) in {"guide", "balanced", "enforce"}


@dataclass(frozen=True)
class _Source:
    index: int
    title: str
    text: str
    url: str
    owner: str
    official: bool


@dataclass(frozen=True)
class _Claim:
    name: str
    value: str
    scope: str
    source: _Source
    status: str


def _subjects(query: str, cfg: RuntimeConfig) -> tuple[str, ...]:
    """Derive a required subject from the approved public query, never from a source."""
    rules = cfg.gates.web_fact_rules
    quoted = re.findall(rules["quoted_subject"], query)
    if quoted:
        return tuple(quoted[:1])
    if re.fullmatch(rules["bare_edition"], query):
        return ()
    raw = guided_terms(query)[0] if _guided(cfg) else query
    if _guided(cfg) and "past_measure" in rules and re.search(rules["want_number"], query):
        for key in ("past", "past_measure", "short_date"):
            raw = re.sub(rules[key], " ", raw)
    for key in (*("want_" + name for name in _FIELDS), *_SCOPES, *("event_" + e for e in _EVENTS),
                "subject_drop"):
        raw = re.sub(rules[key], " ", raw)
    raw = raw.strip("的那个是这款部呢啊了呀吗？！ 。，")
    aliases = cfg.pipeline.web_search.topic_terms
    topic = _topic(raw, aliases)
    return topic.groups[0] if topic.groups else ()


def _years(text: str, cfg: RuntimeConfig) -> set[int]:
    years = set()
    for day in extract_values("date", text, cfg):
        year = canonical_value("date", day).partition("-")[0]
        if len(year) == 4 and year.isdigit():
            years.add(int(year))
    return years


def _question(question: str, query: str, cfg: RuntimeConfig) -> _Question:
    rules = cfg.gates.web_fact_rules
    both = f"{question} {query}".strip()
    names = [n for n in _FIELDS if re.search(rules["want_" + n], both)]
    guided = _guided(cfg)
    required, measure = "", ""
    if guided:
        _, required, measure = guided_terms(query or question)
        if not measure:
            _, required, measure = guided_terms(question)
        if measure == "价格" and "price" not in names:
            names.append("price")
        elif measure in {"长度", "时长"} and "number" not in names:
            names.append("number")
    if "location" in names and ("url" in names or "在哪个" in both):
        names.remove("location")
    scope = {}
    for key in _SCOPES:
        labels = [_label(m.group()) for m in re.finditer(rules[key], question)]
        if not labels:
            labels = [_label(m.group()) for m in re.finditer(rules[key], query)]
        if labels:
            scope[key] = list(dict.fromkeys(labels))
    events = tuple(e for e in _EVENTS if re.search(rules["event_" + e], both))
    if len(events) > 1 and "release" in events and "announce" in events:
        # A dated announcement about an event and the event itself are different facts.
        if "公告日期" not in question and "公告时间" not in question:
            events = tuple(e for e in events if e != "announce")
    current = bool(re.search(rules["current"], both) and not re.search(rules["past"], question))
    relative = re.search(rules["relative_day"], question)
    offset = {"明天": 1, "后天": 2}.get(relative.group() if relative else "", 0)
    years = _years(question, cfg) if "number" in names else set()
    historical = bool(years or re.search(rules["past"], question)
                      or ("past_measure" in rules and re.search(rules["past_measure"], question)))
    return _Question(
        tuple(names or ["general"]), _subjects(query or question, cfg), events, scope, current,
        offset, bool(re.search(rules["interval"], both)),
        bool(re.search(rules["official_url"], both)), bool(re.search(rules["restricted_quote"], both)),
        guided, _fold(required), historical, years,
    )


def _compatible(title: str, body: str, q: _Question, rules: dict[str, str]) -> bool:
    if not q.subjects:
        return True
    titles = re.findall(rules["quoted_subject"], title + " " + body)
    target = _fold(title + " " + body)
    if not any(subject_matches(_fold(x), target, guided=q.guided) for x in q.subjects):
        return False
    if q.required and not matches_required(q.required, target):
        return False
    subject = re.search(rules["wrong_title"], body)
    if subject and not any(_fold(x) == _fold(subject[subject.lastindex or 0]) for x in q.subjects):
        return False
    if titles and not any(_fold(x) == _fold(t) for x in q.subjects for t in titles):
        return False
    # A title may identify an elliptical product offer. It cannot overrule an
    # explicitly different named subject in the body.
    if not any(subject_matches(_fold(x), _fold(body), guided=q.guided) for x in q.subjects):
        first = q.subjects[0]
        if not first.isascii() and len(first) >= 4 and first[-2:] in body:
            return False
    return True


def _sources(
    q: _Question, sources: list[SearchHit], summary: str, cfg: RuntimeConfig,
) -> Iterator[_Source]:
    rules = cfg.gates.web_fact_rules
    ws = cfg.pipeline.web_search
    for index, hit in enumerate(sources, 1):
        parsed = _url(hit.url)
        if not parsed:
            continue
        url, _, host = parsed
        title, body = _clean(hit.title), _clean(hit.snippet)
        if not title or not _compatible(title, body, q, rules):
            continue
        official = _authority(host, ws.trusted_domains, "") == 1.0
        origin = re.search(rules["attribution"], body)
        owner = origin[1].casefold() if origin else _publisher(host)
        yield _Source(index, title, body, url, owner, official)
    # A non-fusion summary is one account, not a vote for every URL it cites.
    # With several references we cannot attribute any one sentence to an ID.
    if summary and sources:
        body = _clean(summary)
        if body and _compatible("", body, q, rules) and any(_url(h.url) for h in sources):
            index = 1 if len(sources) == 1 else 0
            yield _Source(index, "", body, "", "", False)


def _event(text: str, value: Value, rules: dict[str, str]) -> str:
    """Associate one date with its own predicate, without crossing the next date."""
    if re.search(rules["article_date"], text[:value.start]):
        return "announce"
    spans = dates(text)
    left = max((v.end for v, _ in spans if v.end <= value.start), default=0)
    right = min((v.start for v, _ in spans if v.start >= value.end), default=len(text))
    events: list[tuple[int, int, str]] = []
    for i, name in enumerate(_EVENTS):
        for m in re.finditer(rules["event_" + name], text[left:right]):
            start, end = left + m.start(), left + m.end()
            between = text[end:value.start] if end <= value.start else text[value.end:start]
            if re.search(rules["clause"], between):
                continue
            events.append((len(between), i, name))
    return min(events)[2] if events else ""


def _freshness(text: str, today: date, cfg: RuntimeConfig, q: _Question) -> str:
    rules = cfg.gates.web_fact_rules
    stamps = dates(text)
    target = today + timedelta(days=q.offset)
    if re.search(rules["expired"], text):
        return "stale"
    for (a, start), (b, end) in zip(stamps, stamps[1:], strict=False):
        if re.fullmatch(rules["duration"], text[a.end:b.start]):
            return "supported" if start <= target <= end else "stale"
    expiry = [day for span, day in stamps if _event(text, span, rules) == "end"
              and not text[:span.start].strip().endswith("截至")]
    if expiry:
        return "supported" if max(expiry) >= target else "stale"
    updated = [stamp for span, stamp in stamps if _event(text, span, rules) == "update"]
    relevant = updated or [day for _, day in stamps if day <= today]
    if not relevant or max(relevant) > today:
        return "unknown"
    age = (today - max(relevant)).days
    return "stale" if age > cfg.pipeline.web_search.reliability_fresh_days else "supported"


def _measurement_state(
    sentence: str, span: Value, q: _Question, cfg: RuntimeConfig, today: date, state: str,
) -> str:
    """Keep a historical observation from becoming the general value of a changing quantity."""
    rules = cfg.gates.web_fact_rules
    if not q.guided or not rules.get("past_measure"):
        return state
    before = re.split(rules["clause"], sentence[:span.start])
    local = before[-1] + span.text + re.split(rules["clause"], sentence[span.end:], maxsplit=1)[0]
    # A prefixed date may be separated by a comma. Stop at a competing value or
    # an explicit change of time ("then ... , now ...").
    if len(before) > 1 and not (re.search(rules["current"], local)
                                or extract_values("number", before[-2], cfg)):
        local = before[-2] + " " + local
    years = _years(local, cfg)
    old = bool(re.search(rules["past_measure"], local) or re.search(rules["past"], local))
    if q.years:
        return "supported" if years == q.years else "unknown"
    if q.historical:
        return "supported" if old or any(y < today.year for y in years) else "unknown"
    if old or (years and max(years) < today.year):
        return "stale"
    if years and min(years) > today.year:
        return "unknown"
    return state


def _dated_event(
    sentence: str, value: Value, spans: list[Value], src: _Source, q: _Question, rules: dict[str, str],
) -> bool:
    """Bind the event to its own subject and year, including in a compressed timeline."""
    if re.search(rules["article_date"], sentence[:value.start]):
        return False
    start = max((v.end for v in spans if v.end <= value.start), default=0)
    end = min((v.start for v in spans if v.start >= value.end), default=len(sentence))
    before = re.split(rules["clause"], sentence[start:value.start])[-1]
    after = re.split(rules["clause"], sentence[value.end:end], maxsplit=2)
    local = before + value.text + after[0]
    if not matches_required(q.required, local) and len(after) > 1 and not before.strip(" 於于在"):
        # An introductory date can precede a comma, but not another date or a different subject.
        local += " " + after[1]
    if not matches_required(q.required, local) or re.search(rules["not_fact"], local):
        return False
    for subject in q.subjects:
        if subject_matches(_fold(subject), _fold(local), guided=True):
            return event_matches_subject(q.required, _fold(subject), _fold(local))
    # A source title can supply the noun for "始建于…年", never for a sentence
    # about another building or a later entry in a list.
    return (len(spans) == 1 and bare_event(q.required, src.text.rstrip("。．. ").replace(value.text, "", 1))
            and any(subject_matches(_fold(s), _fold(src.title), guided=True) for s in q.subjects))


def _qualifiers(name: str, sentence: str, value: Value, src: _Source, q: _Question,
                rules: dict[str, str]) -> str | None:
    """Bind scope by clause first. Global context is safe only if unambiguous."""
    clauses = list(re.finditer(rules["clause"], sentence))
    left = max((m.end() for m in clauses if m.end() <= value.start), default=0)
    right = min((m.start() for m in clauses if m.start() >= value.end), default=len(sentence))
    local = sentence[left:right]
    if re.search(rules["not_fact"], local):
        return None
    parts: list[str] = []
    for key in _SCOPES:
        if key == "measurement" and name != "number":
            continue
        if key in {"edition", "offer"} and name != "price":
            continue
        matches = list(re.finditer(rules[key], local))
        label = ""
        if matches:
            previous = [m for m in matches if m.end() <= value.start - left]
            label = _label((previous[-1] if previous else matches[0]).group())
        else:
            # A sibling offer cannot qualify its neighbour ("月卡68元，年卡折后600元").
            candidates = set() if key in {"offer", "edition"} else {
                _label(m.group()) for m in re.finditer(rules[key], src.text)
            }
            if not candidates:
                candidates = {_label(m.group()) for m in re.finditer(rules[key], src.title)}
            if len(candidates) == 1:
                label = candidates.pop()
        if key in q.scope and label not in q.scope[key]:
            return None
        if label:
            parts.append(label)
    if name == "date" and not is_guided_event(q.required):
        event = _event(sentence, value, rules)
        if q.interval:
            spans = dates(sentence)
            for (a, _), (b, _) in zip(spans, spans[1:], strict=False):
                if value in (a, b) and re.fullmatch(rules["duration"], sentence[a.end:b.start]):
                    parts.append("开始" if value == a else "截止")
                    return "/".join(parts)
        if q.events and event not in q.events:
            return None
        if event and len(q.events) != 1:
            parts.append(_EVENT_NAMES[event])
    return "/".join(parts)


def _claims(
    src: _Source, q: _Question, today: date, cfg: RuntimeConfig,
) -> Iterator[_Claim]:
    rules = cfg.gates.web_fact_rules
    body = src.text
    for name in q.names:
        if name == "url":
            if not src.url or not body:
                continue
            parts = urlsplit(src.url)
            if q.official and (not src.official or parts.scheme != "https"
                               or parts.path not in {"", "/", "/index.html"} or parts.query):
                continue
            yield _Claim(name, src.url, "", src, "supported")
            continue
        if not body or (name == "quote" and q.restricted):
            continue
        state = _freshness(body, today, cfg, q) if q.current else "supported"
        if name == "general":
            if (not re.search(rules["generic_bait"], body) and not re.search(rules["not_fact"], body)
                    and body.strip("。 .") != src.title.strip("。 .")):
                yield _Claim(name, "", "", src, state)
            continue
        for sentence in re.split(rules["sentence"], body):
            if not _compatible(src.title, sentence, q, rules):
                continue
            spans = list(values(name, sentence, cfg))
            for span in spans:
                if (name == "date" and is_guided_event(q.required)
                        and not _dated_event(sentence, span, spans, src, q, rules)):
                    continue
                scope = _qualifiers(name, sentence, span, src, q, rules)
                if scope is not None:
                    status = (_measurement_state(sentence, span, q, cfg, today, state)
                              if name == "number" else state)
                    yield _Claim(name, span.text, scope, src, status)


def _distinct_evidence(claims: list[_Claim], cfg: RuntimeConfig) -> list[int]:
    """Do not inflate corroboration with a mirror, a second URL or a second search engine."""
    ids: list[int] = []
    publishers: set[str] = set()
    known: list[set[str]] = []
    texts: set[str] = set()
    overlap = cfg.pipeline.web_search.fusion.duplicate_overlap
    for claim in sorted(claims, key=lambda c: (not c.source.official, c.source.index)):
        src = claim.source
        text = _fold(src.text)
        if not src.index or src.owner in publishers or text in texts:
            continue
        grams = _grams(text)
        if grams and any(len(grams & old) >= overlap * min(len(grams), len(old)) for old in known):
            continue
        ids.append(src.index)
        publishers.add(src.owner)
        texts.add(text)
        if grams:
            known.append(grams)
    return ids


def _aggregate(name: str, scope: str, group: list[_Claim], cfg: RuntimeConfig) -> FactField:
    supported = [c for c in group if c.status == "supported"]
    if not supported:
        state = "stale" if any(c.status == "stale" for c in group) else "unknown"
        return FactField(name, state, [], _distinct_evidence(group, cfg), scope)
    distinct: dict[str, str] = {}
    for claim in supported:
        if claim.value:
            distinct.setdefault(canonical_value(name, claim.value), claim.value)
    if name == "date" and len(distinct) > 1:
        most_precise = max(distinct, key=len)
        if all(covers_value(name, most_precise, day) for day in distinct):
            # Never combine a standalone year and a standalone month/day from different sites.
            supported = [c for c in supported if canonical_value(name, c.value) == most_precise]
            distinct = {most_precise: distinct[most_precise]}
    if len(distinct) > 1 and name not in {"general", "url", "quote"}:
        return FactField(name, "conflict", [], sorted({c.source.index for c in supported if c.source.index}), scope)
    return FactField(name, "supported", list(distinct.values()), _distinct_evidence(supported, cfg), scope)


def evaluate_web(
    question: str, sources: list[SearchHit], *, today: date, cfg: RuntimeConfig, query: str = "",
    review: str = "", summary: str = "",
) -> WebAssessment:
    """Compare each requested field to evidence that actually survived context budgeting."""
    if not cfg.gates.web_fact_rules:
        return WebAssessment()
    q = _question(question, query, cfg)
    grouped: dict[tuple[str, str], list[_Claim]] = {}
    for src in _sources(q, sources, summary, cfg):
        for item in _claims(src, q, today, cfg):
            grouped.setdefault((item.name, item.scope), []).append(item)
    result: list[FactField] = []
    for name in q.names:
        fields = [_aggregate(n, scope, group, cfg) for (n, scope), group in grouped.items() if n == name]
        for key, required in q.scope.items():
            if key == "measurement" and name != "number":
                continue
            if len(required) > 1 and (name == "price" or key not in {"offer", "edition"}):
                for label in required:
                    if not any(label in f.scope.split("/") for f in fields):
                        fields.append(FactField(name, "missing", scope=label))
        if not fields:
            fields = [FactField(name, "missing")]
        for field in fields:
            if review in {"conflict", "insufficient"}:
                field.status = "conflict" if review == "conflict" else "missing"
                field.values = []
            elif review in {"invalid", "unavailable", "timeout"} and field.status == "supported":
                field.status = "unknown"
                field.values = []
            result.append(field)
    return WebAssessment(result)
