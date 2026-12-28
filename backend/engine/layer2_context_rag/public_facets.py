"""Separate a personal choice from a verifiable public question using typed spans only."""
from __future__ import annotations

import re
from dataclasses import dataclass

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import RetrievalPlan


@dataclass(frozen=True)
class PublicFacets:
    literal: str = ""
    alternatives: tuple[str, ...] = ()
    subject: str = ""
    event: str = ""
    signature: str = ""
    choice: bool = False
    benefits: bool = False
    entitlements: tuple[str, ...] = ()
    logistics: bool = False

    @property
    def active(self) -> bool:
        return bool(self.literal or self.choice or (self.event and self.benefits))

    def project(self, plan: RetrievalPlan | None, requested: bool) -> tuple[str, str] | None:
        """Never include budgets, personal predicates or a model's query in a projected lookup."""
        gap = bool(plan and plan.knowledge_gap and plan.intent not in {"image", "memory", "canon"})
        if self.logistics and not self.choice:
            return None
        if self.signature and self.literal:
            terms = [self.subject, self.event, self.literal, self.signature, "署名规则"]
        elif self.choice or (self.event and self.benefits):
            if not (self.benefits or requested or gap):
                return "", "opinion"
            if not self.subject:
                return "", "needs_entity" if self.benefits or requested else "opinion"
            terms = [self.subject, self.event, self.signature, *self.entitlements,
                     "票价", "签名权益" if self.signature else "权益"]
        else:
            return None
        return " ".join(dict.fromkeys(t for t in terms if t)), "public_info"


def public_facets(text: str, cfg: RuntimeConfig) -> PublicFacets:
    gates = cfg.gates
    distinctions = cfg.pipeline.web_search.term_distinctions
    exact = next((word for word, others in distinctions.items()
                  if word in text and not any(alt in text for alt in others)), "")
    event = re.search(gates.public_event, text)
    subject = ""
    if event:
        prefix = text[:event.start()].strip().removesuffix("的").strip()
        name = re.split(gates.public_event_boundary, prefix)[-1].strip("《》「」")
        if re.fullmatch(gates.public_event_name, name):
            subject = name
    # An event type such as 签名会 is not itself a ticket benefit or the literal requested form.
    sign = re.search(gates.public_signature, re.sub(gates.public_event, " ", text))
    choice = bool(re.search(gates.public_choice, text, re.IGNORECASE)
                  and (event or sign or re.search(gates.public_ticket_amount, text)))
    return PublicFacets(
        exact, tuple(distinctions.get(exact, ())), subject, event[0] if event else "",
        "".join(sign[0].lower().split()) if sign else "", choice,
        bool(re.search(gates.public_benefits, text)),
        tuple(dict.fromkeys(re.findall(gates.public_entitlement, text))),
        bool(re.search(gates.public_logistics, text)),
    )


def retry_query(question: str, cfg: RuntimeConfig) -> str:
    """Change the search axis only if there is a bounded, configured expansion."""
    settings = cfg.pipeline.web_search
    facets = public_facets(question, cfg)
    if not (facets.event or facets.signature):
        return question
    expanded = [term for key, terms in settings.topic_terms.items() if key in question for term in terms]
    original = [facets.subject, facets.literal, facets.signature, *facets.entitlements]
    if not any(original) or not expanded:
        return question
    terms = dict.fromkeys([*original, *expanded, "公式"])
    return " ".join(t for t in terms if t)[:settings.external_query_max_chars]
