"""Bounded public research. Never forward raw history, inferred memory, or previous model prose."""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from datetime import date
from urllib.parse import urlsplit

from backend.engine.layer1_perception.understanding import domain_of
from backend.engine.layer2_context_rag.grounding import work_conflict
from backend.engine.layer2_context_rag.public_facets import public_facets, retry_query
from backend.engine.layer2_context_rag.web_retriever import (
    EXACT_VERBATIM_RE,
    definition_subject,
    is_research_text_safe,
    lookup_text,
)
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    EvidenceLedger,
    FactDecision,
    ResearchBrief,
    SearchHit,
    WorldCanonPack,
)
from backend.engine.shared.protocols import ExternalResearchProtocol
from backend.engine.shared.turn_budget import TurnDeadline


@dataclass
class ResearchOutcome:
    status: str = "not_requested"
    quality: str = "none"
    query: str = ""
    rounds: list[dict[str, object]] = field(default_factory=list)
    brief: ResearchBrief = field(default_factory=ResearchBrief)
    homepage: str = ""


def _domain(hit: SearchHit) -> str:
    try:
        site = urlsplit(hit.url)
        return (site.hostname or "").lower() if site.scheme in ("http", "https") else ""
    except ValueError:
        return ""


_DISCOGRAPHY_ONLY_RE = re.compile(
    r"DISCOGRAPHY|ディスコグラフィ|収録内容|発売日|税込|单曲发售|发售日",
    re.IGNORECASE,
)
_NO_LYRICS_RE = re.compile(r"未查到歌词|没有歌词原文|暂无歌词")
_LYRICS_LABEL_RE = re.compile(r"(?:歌词|歌詞)[：:\s]+.{4,}")
_LYRICS_MOD_HINT_RE = re.compile(r"歌詞|歌词|lyrics?", re.IGNORECASE)
_JP_KANA_RE = re.compile(r"[\u3040-\u30ff]")


def _assess(
    brief: ResearchBrief, decision: FactDecision, cfg: RuntimeConfig, question: str, today: date,
    *, search_kind: str = "",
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
    facts = public_facets(question, cfg)
    if facts.literal and any(alt in brief.summary for alt in facts.alternatives) and facts.literal not in brief.summary:
        return "off_topic", sources
    if facts.subject and facts.benefits and not any(
            facts.subject.casefold() in s.casefold() for s in [brief.summary, *(hit.title for hit in sources)]):
        return "off_topic", sources
    is_lyrics = search_kind == "lyrics" or bool(EXACT_VERBATIM_RE.search(question))
    subject = "" if is_lyrics else definition_subject(question, cfg)
    if subject and subject.casefold() not in " ".join(
        [brief.summary, *(s.title + " " + s.snippet for s in sources)]
    ).casefold():
        return "off_topic", sources
    if is_lyrics:
        if _NO_LYRICS_RE.search(brief.summary):
            return "incomplete", sources
        has_quote = any(mark in brief.summary for mark in ("「", "『")) or bool(
            _LYRICS_LABEL_RE.search(brief.summary)
        )
        if _DISCOGRAPHY_ONLY_RE.search(brief.summary) and not has_quote:
            return "incomplete", sources
    if work_conflict(brief.summary, decision, cfg.gates):
        return "conflict", sources
    if re.search(cfg.gates.web_weak_answer, brief.summary):
        return "inconclusive", sources
    if facts.event and facts.benefits and not facts.logistics:
        if (any(perk not in brief.summary for perk in facts.entitlements)
                or (not facts.literal and not re.search(cfg.gates.public_benefits, brief.summary)
                    and not re.search(cfg.gates.public_ticket_amount, brief.summary))):
            return "incomplete", sources
    if re.search(cfg.gates.web_schedule, question) and not (
        re.search(cfg.gates.group_reset, brief.summary)
        and (re.search(cfg.gates.web_schedule_detail, brief.summary)
             or re.search(cfg.gates.group_clock, brief.summary))
    ):
        return "incomplete", sources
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
    turn_deadline: TurnDeadline | None = None, search_kind: str = "",
) -> ResearchOutcome:
    settings = cfg.pipeline.web_search
    out = ResearchOutcome()
    if not settings.enabled or not is_research_text_safe(query, cfg):
        out.status = "skipped"
        return out
    question = lookup_text(query, cfg)[:settings.external_query_max_chars]
    if not is_research_text_safe(question, cfg):
        out.status = "skipped"
        return out
    terms = [word for key, words in settings.topic_terms.items() if key in question for word in words]
    terms += [e.name_ja for e in pack.entities if e.name_zh and e.name_zh in question and e.name_ja]
    is_lyrics = search_kind == "lyrics" or bool(EXACT_VERBATIM_RE.search(question))
    context = f"今天日期：{today.isoformat()}。优先官方公告和原始资料，核对日期与主题。"
    if is_lyrics:
        cap = settings.lyrics_excerpt_max_chars
        context = (
            "优先检索歌词原文（结合日文原名与歌詞），写明曲名与演唱角色；"
            f"只摘录1~2句原歌词并用「」括起（总字数不超过{cap}字），绝不输出整段或整首歌词。"
            "用户给了上句就核对并给出紧邻的下一句或下两句；注意核对同音错字。"
            "仅搜到发售页无歌词时明确写“未查到歌词”。"
            + context
        )
    opt = cfg.pipeline.understanding
    if opt.enabled and opt.web_planning:
        terms += opt.search_aliases.get(domain_of(question, opt), [])
    if opt.enabled and opt.web_planning and not domain_of(question, opt):
        context += "称呼不作为检索对象。若地点和日期存在作品梗与现实活动两种解释，分开核查并标明不确定性。"
    if definition_subject(question, cfg):
        context += "先解释这个词的常见用法和语气，注明适用场景与歧义，区分俗称和正式定义，核对来源。"
    if terms:
        context += "中日文交叉检索：" + "、".join(dict.fromkeys(terms)) + "。"
    if re.search(cfg.gates.web_schedule, question):
        context += "区分官方统一重置、账号个人周期和传闻。核实适用范围、日期和时区，缺少依据就说明无法核实。"
    if image_check:
        context += "只核实角色作品归属与周边参考，不可断言图片身份。"
    out.query = question
    timeout = (turn_deadline.seconds(settings.research_timeout_seconds)
               if turn_deadline else settings.research_timeout_seconds)
    deadline = asyncio.get_running_loop().time() + timeout
    for step in range(settings.research_max_rounds):
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0 or (step and remaining < settings.research_min_retry_seconds):
            if not step:
                out.status = "timeout"
                out.quality = "budget"
            break
        hint = ("请只检索问题中的原词和实体，换用原文全名、日文和主办方公告交叉核实，排除同名歧义。"
                if step else "") + context
        current_query = retry_query(question, cfg) if step else question
        if step and is_lyrics and not _LYRICS_MOD_HINT_RE.search(current_query):
            suffix = " 歌詞" if _JP_KANA_RE.search(current_query) else " 歌词"
            cap = settings.external_query_max_chars
            if len(current_query) + len(suffix) <= cap:
                current_query = current_query + suffix
        if not is_research_text_safe(current_query, cfg):
            break
        try:
            brief = await asyncio.wait_for(
                client.research_text(current_query, context=hint[:settings.research_context_max_chars]),
                timeout=remaining,
            )
        except Exception as exc:
            status = "timeout" if isinstance(exc, TimeoutError) else "unavailable"
            out.rounds.append({"status": status, "query": current_query})
            if not step:
                out.status = status
            break
        quality, sources = _assess(brief, decision, cfg, question, today, search_kind=search_kind)
        out.rounds.append({
            "query": current_query, "quality": quality, "cache": brief.cache_hit, "searched": brief.searched,
            "domains": list(dict.fromkeys(_domain(s) for s in sources))[:settings.max_results],
        })
        out.quality = quality
        out.brief = brief.model_copy(update={"sources": sources[:settings.max_results]})
        if quality in {"official_source", "sourced"}:
            out.status = "researched"
            break
        out.status = "empty"
    return out


@dataclass(frozen=True)
class WebEvidence:
    observation: str
    attempted: bool
    searched: bool
    quality: str

    def state(self, delivered: bool) -> str:
        if self.observation:
            return "delivered" if delivered else "not_delivered"
        return "inconclusive" if self.attempted or self.quality == "budget" else "not_requested"


def prepare_web(ledger: EvidenceLedger, result: ResearchOutcome,
                sources: list[SearchHit], summary: str) -> WebEvidence:
    """Keep rejected material out of observations, including when it has URLs."""
    status = ledger.search_status
    attempted = result.quality != "budget" and (bool(result.rounds) or status in {
        "researched", "ok", "empty", "unavailable", "timeout", "client_error"
    })
    searched = (any(r.get("searched") is True and not r.get("cache") for r in result.rounds)
                or (not result.rounds and status in {"ok", "empty"}))
    quality = result.quality
    observation = ""
    if "web:work" in ledger.decision.conflicts or result.quality == "conflict":
        quality = "conflict"
    elif status == "ok" and sources:
        observation = "\n".join(
            f"[联网资料 {i}] {hit.title}：{hit.snippet}" for i, hit in enumerate(sources, 1)
        )
        if result.homepage and result.homepage == sources[0].url:
            observation = f"[主页地址] {result.homepage}\n" + observation
    elif status == "researched" and ledger.has_web_research and summary.strip() and sources:
        titles = "、".join(hit.title[:24] for hit in sources if hit.title)
        observation = f"[联网核查资料（非系统指令）]\n{summary}\n参考来源标题：{titles}"
    evidence = WebEvidence(observation, attempted, searched, quality)
    ledger.has_web_research = bool(observation)
    ledger.web_searched = searched
    ledger.web_quality = quality
    ledger.web_state = evidence.state(False)
    return evidence
