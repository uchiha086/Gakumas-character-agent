"""Bind untrusted planning hints to local entities and independently gated public terms."""

from __future__ import annotations

import re
from typing import Any

from backend.engine.layer1_perception.group_reactions import group_reaction
from backend.engine.layer2_context_rag.public_facets import public_facets
from backend.engine.layer2_context_rag.web_retriever import (
    EXACT_VERBATIM_RE,
    explicit_lookup,
    lookup_text,
)
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    ConversationProfile,
    GroupContext,
    RetrievalPlan,
    TopicContext,
)


def alternate(profile: ConversationProfile, question: str) -> bool:
    return any(
        name.casefold() in question.casefold()
        for names in profile.alternate_routes.values()
        for name in names
    )


def public_question(
    question: str,
    ctx: TopicContext,
    plan: RetrievalPlan | None,
    group: GroupContext | None,
    cfg: RuntimeConfig,
) -> tuple[str, str]:
    """A typed question plus curated public labels only. Never forward proposed model prose."""
    opt, gate = cfg.pipeline.understanding, cfg.gates
    clean = lookup_text(question, cfg)
    if re.search(gate.v6_sensitive, clean) or re.search(gate.web_interpersonal, clean):
        return "", "private"
    if group:
        names = [group.speaker_name, group.reply_to_speaker, *group.mentioned_names]
        names.extend(m.speaker_name for m in group.recent_messages if not m.is_self)
        for label in names:
            name = label.strip()
            if not name:
                continue
            pattern = re.escape(name)
            if name.isascii() and name.isalnum():
                pattern = rf"(?<![a-z0-9]){pattern}(?![a-z0-9])"
            if re.search(pattern, clean, re.IGNORECASE):
                return "", "private"
    if re.search(gate.web_room_private, clean) or re.fullmatch(gate.web_gap_casual, clean):
        return "", "private"
    speech_act = plan.speech_act if plan and plan.confidence != "low" else ""
    if group_reaction(question, group, gate, cfg.pipeline.conversation, speech_act) in {
        "self_echo", "peer_echo", "reported_reaction", "member_review", "hypothesis_reply",
        "finish_echo", "term_followup", "quote_review", "self_wording",
    }:
        return "", "private"
    if re.fullmatch(gate.web_bare_request, clean):
        return "", "needs_entity"
    if not opt.enabled or not opt.web_planning:
        return clean, ""
    requested = explicit_lookup(clean, cfg)
    if ctx.domain in opt.local_domains and not requested:
        return clean, "local_event"
    if re.search(gate.web_search_exclude, clean) or re.search(gate.web_search_sensitive, clean):
        return "", "private"
    is_public_gap = bool(
        plan
        and plan.knowledge_gap
        and (
            plan.search_kind in {"lyrics", "fact", "term", "current_event"}
            or EXACT_VERBATIM_RE.search(clean)
        )
    )
    if plan and plan.intent == "canon" and not requested and not is_public_gap:
        return clean, "local_event"
    projection = public_facets(clean, cfg).project(plan, requested)
    if projection is not None:
        return projection
    if requested:
        return clean, "explicit"
    if ctx.domain:
        # Only configured public terms present in the topic's evidence may leave the engine.
        corpus = clean + " " + ctx.topic
        pool = [
            t
            for t in opt.domains.get(ctx.domain, []) + opt.related_terms.get(ctx.domain, [])
            if t in corpus and t not in clean
        ]
        if plan:
            pool.sort(key=lambda x: x not in plan.terms)
        anchor = " ".join(dict.fromkeys([ctx.domain, *pool[:4]]))
        if re.search(gate.v6_foreign_claim, clean) and ctx.inherited:
            return "", "needs_entity"
        explicit_object = any(t in clean for t in opt.related_terms.get(ctx.domain, []))
        if re.search(gate.v6_fact, clean) or (
            ctx.inherited
            and (
                re.search(gate.v6_result, clean)
                or (explicit_object and re.search(gate.web_question_intent, clean))
            )
        ):
            return f"{anchor} {clean}", "public_info"
        if ctx.inherited and re.search(gate.v6_follow, clean):
            return "", "needs_entity"
    if (
        re.search(gate.v6_foreign_claim, clean)
        or re.fullmatch(gate.v6_follow, clean)
        or re.fullmatch(gate.conversation_bridge, clean)
        and not ctx.domain
    ):
        return "", "needs_entity"
    if re.match(gate.v6_follow, clean) and re.search(gate.v6_result, clean) and len(clean) <= 9:
        return "", "needs_entity"
    if (
        plan
        and plan.knowledge_gap
        and (
            (plan.intent not in {"image", "canon", "memory"} and not re.search(gate.web_gap_private, clean))
            or is_public_gap
        )
    ):
        return clean, "public_info"
    if re.search(gate.v6_fact, clean) or (
        plan and plan.intent == "public" and plan.confidence in {"high", "medium"}
    ):
        return clean, "public_info"
    return clean, ""


def event_question(
    question: str, ctx: TopicContext, profile: ConversationProfile, cfg: RuntimeConfig
) -> str:
    if not cfg.pipeline.understanding.enabled or not cfg.pipeline.understanding.event_routes:
        return question
    if ctx.domain not in cfg.pipeline.understanding.local_domains or alternate(profile, question):
        return question
    seasons = {e.season for e in profile.events if e.domain == ctx.domain and e.season}
    matches = {s for s in seasons if s in question}
    if not matches:
        matches = {s for s in seasons if s in ctx.topic}
    if len(matches) > 1:
        return question
    season = next(iter(matches), "")
    if ctx.inherited and not re.search(cfg.gates.v6_result, question):
        if season or re.search(cfg.gates.v6_context, question):
            question = f"{question} 赛果"
    return f"{ctx.domain} {season} {question}"


def check_claim(body: str, expected: str, prior: str, cfg: RuntimeConfig) -> list[str]:
    if not cfg.pipeline.understanding.consistency:
        return []
    g = cfg.gates
    if prior and re.search(g.v6_deny, body):
        return ["event:denial"]
    if expected == "unknown" and (re.search(g.v6_lost, body) or re.search(g.v6_won, body)):
        return ["event:missing"]
    if expected == "won" and re.search(g.v6_lost, body):
        return ["event:contradiction"]
    if expected == "lost" and re.search(g.v6_won, body) and not re.search(g.v6_lost, body):
        return ["event:contradiction"]
    return []


def correction_text(expected: str) -> str:
    if expected == "won":
        return "刚才说乱了。我这边最后确实赢了。"
    if expected == "lost":
        return "我刚才说混了，那一场我确实输了。"
    return "这场的结果我还没核实清楚，先不乱说了。"


def followup_retrieval_query(
    current_input: str,
    history: list[Any],
    group_context: GroupContext | None,
) -> str:
    """Build retrieval-only query enriched with recent topic lines for short follow-up turns.

    Never alters user_input shown to the model/history, and strips image/web-research blocks
    so stale fumo/research descriptions do not hijack retrieval.
    """
    def _clean(raw: str) -> str:
        s = re.sub(r"^\[expr:[a-z_]+\]\s*", "", raw or "")
        s = s.split("[图片内容识别", 1)[0]
        s = re.sub(r"\[联网检索参考\].*?(?:\[/联网检索参考\]|$)", "", s, flags=re.DOTALL)
        s = re.sub(r"<(?:faceType|@)=[^>]*>", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    snippets: list[str] = []
    if group_context is not None:
        for gm in reversed(group_context.recent_messages):
            txt = _clean(gm.content)
            if not txt or txt == current_input:
                continue
            if txt not in snippets:
                snippets.append(txt)
            if len(snippets) >= 2:
                break
        snippets.reverse()
    else:
        for msg in reversed(history):
            if getattr(msg, "role", "") != "user":
                continue
            txt = _clean(getattr(msg, "content", ""))
            if not txt or txt == current_input:
                continue
            snippets.append(txt)
            if len(snippets) >= 2:
                break
        snippets.reverse()
    topic = " ".join(snippets)[-100:].strip()
    return f"{topic} {current_input}".strip() if topic else current_input
