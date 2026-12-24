"""Bounded public research. Never forward raw history, inferred memory, or previous model prose."""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from datetime import date
from urllib.parse import urlsplit

from backend.engine.layer1_perception.understanding import domain_of
from backend.engine.layer2_context_rag.grounding import work_conflict
from backend.engine.layer2_context_rag.web_retriever import is_research_text_safe
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import FactDecision, ResearchBrief, SearchHit, WorldCanonPack
from backend.engine.shared.protocols import ExternalResearchProtocol


@dataclass
class ResearchOutcome:
    status: str = "not_requested"
    quality: str = "none"
    query: str = ""
    rounds: list[dict[str, object]] = field(default_factory=list)
    brief: ResearchBrief = field(default_factory=ResearchBrief)


def _domain(hit: SearchHit) -> str:
    try:
        site = urlsplit(hit.url)
        return (site.hostname or "").lower() if site.scheme in ("http", "https") else ""
    except ValueError:
        return ""


def _assess(
    brief: ResearchBrief, decision: FactDecision, cfg: RuntimeConfig, question: str, today: date,
) -> tuple[str, list[SearchHit]]:
    trusted = cfg.pipeline.web_search.trusted_domains

    def official(hit: SearchHit) -> bool:
        domain = _domain(hit)
        return any(domain == d or domain.endswith("." + d) for d in trusted)

    sources = sorted((s for s in brief.sources if _domain(s)), key=official, reverse=True)
    if not brief.summary.strip():
        return "empty", sources
    if not brief.searched or not sources:
        return "unverified", sources
    if work_conflict(brief.summary, decision, cfg.gates):
        return "conflict", sources
    if re.search(cfg.gates.web_weak_answer, brief.summary):
        return "inconclusive", sources
    opt = cfg.pipeline.understanding
    if opt.enabled and opt.web_planning:
        domain = domain_of(question, opt)
        body = brief.summary.casefold()
        labels = [domain, *opt.domains.get(domain, []), *opt.search_aliases.get(domain, [])]
        if domain and not any(word.casefold() in body for word in labels):
            return "off_topic", sources
        if domain and any(w.casefold() in body for w in opt.reject_topics.get(domain, [])):
            return "off_topic", sources
        if re.search(cfg.gates.v6_winner_question, question) and not re.search(cfg.gates.v6_answer_result, body):
            return "incomplete", sources
        if re.search(cfg.gates.web_current_intent, question):
            dates = re.findall(cfg.gates.v6_date, body)
            if dates and all(int(year[:-1]) < today.year for year in dates):
                return "stale", sources
        for key, unrelated in opt.reject_topics.items():
            if key in question and (key.casefold() not in body and not domain or any(
                token.casefold() in body and token.casefold() not in question.casefold() for token in unrelated
            )):
                return "off_topic", sources
    return ("official_source" if official(sources[0]) else "sourced"), sources


async def research_public(
    client: ExternalResearchProtocol, cfg: RuntimeConfig, query: str, today: date,
    pack: WorldCanonPack, decision: FactDecision, *, image_check: bool = False,
) -> ResearchOutcome:
    settings = cfg.pipeline.web_search
    out = ResearchOutcome()
    if not settings.enabled or not is_research_text_safe(query, cfg):
        out.status = "skipped"
        return out
    question = query.strip()[:settings.external_query_max_chars]
    terms = [word for key, words in settings.topic_terms.items() if key in question for word in words]
    terms += [e.name_ja for e in pack.entities if e.name_zh and e.name_zh in question and e.name_ja]
    context = f"今天日期：{today.isoformat()}。优先官方公告和原始资料，核对日期与主题。"
    opt = cfg.pipeline.understanding
    if opt.enabled and opt.web_planning:
        terms += opt.search_aliases.get(domain_of(question, opt), [])
    if opt.enabled and opt.web_planning and not domain_of(question, opt):
        context += "称呼不作为检索对象。若地点和日期存在作品梗与现实活动两种解释，分开核查并标明不确定性。"
    if terms:
        context += "中日文交叉检索：" + "、".join(dict.fromkeys(terms)) + "。"
    if image_check:
        context += "只核实角色作品归属与周边参考，不可断言图片身份。"
    out.query = question
    deadline = asyncio.get_running_loop().time() + settings.research_timeout_seconds
    for step in range(settings.research_max_rounds):
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0 or (step and remaining < settings.research_min_retry_seconds):
            break
        hint = (f"上轮质量检查为{out.quality}。换日文或原文全名，定向查官方资料和明确结果，排除同名歧义。"
                if step else "") + context
        try:
            brief = await asyncio.wait_for(
                client.research_text(question, context=hint[:settings.research_context_max_chars]),
                timeout=remaining,
            )
        except Exception as exc:
            status = "timeout" if isinstance(exc, TimeoutError) else "unavailable"
            out.rounds.append({"status": status})
            if not step:
                out.status = status
            break
        quality, sources = _assess(brief, decision, cfg, question, today)
        out.rounds.append({
            "quality": quality, "cache": brief.cache_hit, "searched": brief.searched,
            "domains": list(dict.fromkeys(_domain(s) for s in sources))[:settings.max_results],
        })
        out.quality = quality
        out.brief = brief.model_copy(update={"sources": sources[:settings.max_results]})
        if quality in {"official_source", "sourced"}:
            out.status = "researched"
            break
        out.status = "empty"
    return out
