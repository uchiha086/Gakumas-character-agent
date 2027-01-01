"""A short correction may inherit a public subject, never a prior answer or a peer's data."""
from __future__ import annotations

import re
from datetime import datetime

from backend.engine.layer2_context_rag.public_anchor import is_safe_public_term
from backend.engine.layer2_context_rag.web_facts import _subjects, scope_terms
from backend.engine.layer2_context_rag.web_retriever import is_research_text_safe
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import GroupContext, TurnTrace
from backend.engine.shared.protocols import SessionStoreProtocol

_LABELS = {
    "price": "价格", "version": "版本号", "date": "日期", "time": "时刻",
    "location": "地点", "number": "数值", "url": "官网",
}

# Only these public nouns may be appended, never the user's phrase or a proposed value.
_DIMENSIONS = ("直径", "半径", "高度", "宽度", "全长", "时长", "体重", "容量", "重量", "温度")
_AREA = ("建筑面积", "使用面积", "占地面积", "面积")


def _details(query: str, typed: str, cfg: RuntimeConfig) -> list[str]:
    rules = cfg.gates.web_fact_rules
    labels: list[str] = []
    if re.search(rules["want_url"], typed):
        if any(key in typed for key in ("官网", "官方网站", "官方主页")) and not re.search(rules["want_url"], query):
            labels.append("官网")
    elif "地址" in typed and "地址" not in query:
        labels.append("地址")
    for unit in ("省", "市", "县", "区"):
        if any(ask + unit in typed for ask in ("哪个", "哪些", "哪两个", "哪几个")):
            if unit not in query:
                labels.append("所在" + unit)
    labels.extend(sorted((v for v in _DIMENSIONS if v in typed and v not in query), key=typed.index))
    area = next((word for word in _AREA if word in typed), "")
    if area and area not in query:
        labels.append(area)
    if ("多远" in typed or "距离" in typed) and not any(x in query for x in ("距离", "多远")):
        labels.append("平均距离" if "平均" in typed else "距离")
    if "直达" in typed and "直达" not in query and any(
        term in query for term in ("地铁", "火车", "公交", "航班", "高铁", "巴士")
    ):
        labels.append("直达")
    if cfg.pipeline.understanding.precise_facets:
        for term in ("重建", "复建", "建成", "开工", "首演", "首次公开", "正式运营", "开幕", "闭幕", "报名截止",
                     "比赛", "报名", "落成", "主展望台", "第一展望台", "离地", "联票", "小学生",
                     "不含天线", "旺季", "淡季", "原生版", "平均直径", "Switch", "PS5"):
            if term in typed and term not in query and term not in labels:
                labels.append(term)
        if ("哪个科" in typed or "同一个科" in typed) and "科属" not in query:
            labels.append("科属")
    return labels


def with_current_facets(query: str, typed: str, cfg: RuntimeConfig) -> str:
    """Only closed, local vocabulary can augment a sanitized query."""
    ws, rules = cfg.pipeline.web_search, cfg.gates.web_fact_rules
    if not query or ws.reliability_mode not in {"guide", "balanced", "enforce"} or not rules:
        return query
    stop = cfg.gates.web_claim_rules.get("stop_query")
    if (stop and re.search(stop, typed)) or not is_research_text_safe(typed, cfg):
        return query
    additions = _details(query, typed, cfg)
    # A fee period does not convey which offer is being checked.
    offers = scope_terms(typed, cfg).get("offer", set())
    if (len(offers) == 1 and offers <= {"原价", "折后价", "现价", "定价"}
            and not scope_terms(query, cfg).get("offer")):
        additions.extend(offers)
    elif re.search(rules["want_price"], typed) and not re.search(rules["want_price"], query):
        additions.append(_LABELS["price"])
    if "免费" in typed and "免费" not in query and re.search(rules["current"], typed):
        additions.append("免费")
    if (offers or "免费" in typed) and re.search(rules["current"], typed) and not (
        re.search(rules["current"], query) or re.search(rules["past"], typed)
    ):
        additions.append("最新")
    if re.search(rules["want_version"], typed) and not re.search(rules["want_version"], query):
        additions.append(_LABELS["version"])
    if additions:
        query2 = " ".join([query, *additions])
        if len(query2) <= min(ws.max_query_chars, ws.external_query_max_chars):
            return query2
    return query


def _same_speaker(previous: TurnTrace, group: GroupContext | None) -> bool:
    prior = previous.group_context
    if not group or group.mode != "group":
        return not prior or prior.mode != "group"
    if (not prior or prior.mode != "group" or not group.speaker_id or not group.group_scope
            or prior.speaker_id != group.speaker_id or prior.group_scope != group.group_scope
            or group.reply_to_message_id or group.mentioned_names or group.reply_to_excerpt):
        return False
    # Do not let an intervening person supply the missing subject.
    for msg in reversed(group.recent_messages):
        if msg.is_self or msg.message_id == group.trigger_message_id:
            continue
        return bool(not msg.is_bot and msg.speaker_id == group.speaker_id and
                    msg.message_id and msg.message_id == prior.trigger_message_id)
    return False


def _prior_subjects(old: str, typed: str, cfg: RuntimeConfig) -> tuple[str, ...]:
    """Narrow an already public subject, keeping the edition year of a named competition."""
    if any(w in typed for w in ("比赛", "报名")):
        event = next((word for word in ("马拉松", "运动会", "锦标赛", "公开赛", "联赛", "大赛")
                      if word in old), "")
        if event:
            core = old[:old.index(event)+len(event)].strip()
            tail = core[4:].strip() if core[:4].isascii() and core[:4].isdigit() else core
            # Never extend the subject to an arbitrary sentence, speaker or URL.
            if tail != event and _subjects(tail, cfg) == (tail,):
                return (core,)
    result = []
    for term in _subjects(old, cfg):
        for suffix in ("普通成人", "成人", "旺季", "淡季", "主跨", "最早", "原始", "首次"):
            if term.endswith(suffix) and len(term)>len(suffix)+1:
                term = term[:-len(suffix)]
        result.append(term)
    return tuple(result)


async def inherit_public_question(
    store: SessionStoreProtocol, session: str, turn: int, typed: str,
    group: GroupContext | None, now: datetime, cfg: RuntimeConfig,
) -> str:
    ws, checks, rules = cfg.pipeline.web_search, cfg.gates.web_claim_rules, cfg.gates.web_fact_rules
    # Only resolve "Apple" as a platform when the immediately preceding lookup was platform-specific.
    comparison = re.fullmatch(checks.get("platform_compare", "(?!)"), typed.strip())
    if comparison:
        typed = comparison[1] + ("版" if comparison[1] == "苹果" else "") + "呢"
    facet = cfg.pipeline.understanding.precise_facets and re.fullmatch(
        checks.get("public_facet", "(?!)"), typed.strip().rstrip("。！!"))
    if (not checks or not rules or ws.reliability_mode not in {"guide", "balanced", "enforce"} or not ws.enabled
            or not ws.auto_knowledge_lookup or not turn or len(typed) > ws.external_query_max_chars
            or not is_research_text_safe(typed, cfg) or re.search(checks["stop_query"], typed)
            or not (facet or any(re.fullmatch(checks[k], typed.strip().rstrip("。！!"))
                       for k in ("followup", "guess_followup", "confirmation")))):
        return ""
    prev = await store.get_trace_by_turn(session, turn)
    if (not prev or prev.session_id != session or prev.turn_index != turn or prev.aborted or prev.dry_run
            or prev.has_image or prev.has_quote or (prev.delivery_key and not prev.delivery_complete)
            or not _same_speaker(prev, group) or not prev.search_query_sent):
        return ""
    age = (now - prev.timestamp.replace(tzinfo=prev.timestamp.tzinfo or now.tzinfo)).total_seconds()
    if not 0 <= age <= cfg.pipeline.understanding.topic_ttl:
        return ""
    audit = prev.rag_retrieval.retrieval_status.get("research", {})
    if not audit.get("attempted") or audit.get("mode") in {"image_verification", "song_index"}:
        return ""
    # Only closed platform comparisons may use a second, explicitly confirmed link.
    # Revalidate every boundary including intervening group messages and the original TTL.
    origin = prev
    if comparison:
        if not scope_terms(prev.search_query_sent, cfg).get("platform"):
            return ""
        if audit.get("inherited_public_subject"):
            if turn < 2:
                return ""
            before = await store.get_trace_by_turn(session, turn - 1)
            if (not before or before.session_id != session or before.turn_index != turn - 1
                    or before.aborted or before.dry_run or before.has_image or before.has_quote
                    or (before.delivery_key and not before.delivery_complete)
                    or not _same_speaker(before, prev.group_context) or not before.search_query_sent):
                return ""
            prior_age = (now - before.timestamp.replace(tzinfo=before.timestamp.tzinfo or now.tzinfo)).total_seconds()
            previous = before.rag_retrieval.retrieval_status.get("research", {})
            if (not age <= prior_age <= cfg.pipeline.understanding.topic_ttl or not previous.get("attempted")
                    or previous.get("mode") in {"image_verification", "song_index"}
                    or not is_research_text_safe(before.search_query_sent, cfg)):
                return ""
            origin = before
    # The subject must have been both explicitly typed and already eligible for public search.
    old = prev.search_query_sent
    subjects = _prior_subjects(old, typed, cfg) if facet else _subjects(old, cfg)
    terms = [s for s in subjects if s.casefold() in old.casefold()
             and s.casefold() in origin.user_input.casefold()
             and s.casefold() in origin.search_query_sent.casefold() and re.fullmatch(checks["safe_topic"], s)
             and is_safe_public_term(s, group, cfg)]
    if facet and len(terms) == 2 and any(w in typed for w in ("更大", "更小")):
        terms = [" ".join(terms) + (" 较大" if "更大" in typed else " 较小")]
    if len(terms) != 1 or not is_research_text_safe(old, cfg):
        return ""
    selected = [name for name in _LABELS if re.search(rules["want_" + name], typed)]
    if facet and any(w in typed for w in ("报名", "比赛", "重建", "复建")):
        selected = ["date"]
    elif facet and any(w in typed for w in ("展望台", "全长", "直径", "离地")):
        selected = ["number"]
    if not selected:
        selected = list(dict.fromkeys(
            row["name"] for row in audit.get("reliability", {}).get("fields", [])
            if row.get("name") in _LABELS
        ))
        if len(selected) != 1:
            return ""
    qualifiers = scope_terms(typed, cfg)
    for dimension, values in scope_terms(old, cfg).items():
        if facet and any(t in typed for t in ("报名", "比赛", "淡季", "旺季", "重建", "复建", "联票", "小学生", "PS5", "Switch")):
            continue
        if facet and dimension == "measurement" and any(t in typed for t in ("展望台", "全长", "直径", "离地", "不含")):
            continue
        if dimension in {"offer", "edition"} and "price" not in selected:
            continue
        qualifiers.setdefault(dimension, values)
    if any(len(opts) != 1 for opts in qualifiers.values()):
        return ""
    labels = [*sorted({s for opts in qualifiers.values() for s in opts})]
    if re.search(rules["current"], typed):
        labels.append("最新")
    if not (facet and selected == ["number"] and _details(terms[0], typed, cfg)):
        labels.extend(_LABELS[k] for k in selected)
    query = " ".join([terms[0], *labels])
    if facet:
        query = with_current_facets(query, typed, cfg)
    return query if len(query) <= ws.external_query_max_chars and is_research_text_safe(query, cfg) else ""
