"""A turn-scoped decision about visible text. Never persist a rejected draft."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Literal

from backend.engine.layer1_perception.group_focus import GroupFocus
from backend.engine.layer2_context_rag.turn_planning import check_claim, correction_text
from backend.engine.layer4_post_gate import group_clarify
from backend.engine.layer4_post_gate.answer_review import AnswerReview
from backend.engine.layer4_post_gate.evidence_gate import (
    detect_unsupported_claims,
    grounded_replacement,
    grounding_violations,
    group_replacement,
    group_violations,
    web_replacement,
    web_violations,
)
from backend.engine.layer4_post_gate.image_claims import asserts_identity
from backend.engine.layer4_post_gate.research_followup import corrected_reply, followup_issue
from backend.engine.layer4_post_gate.sticker_claims import screen_sticker_claims
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import ConversationState, EvidenceLedger

# Only explicit evidence failures may replace prose. A new detector is diagnostic
# until its evidence source and correction have both been reviewed.
_CORRECT = frozenset({
    "image", "web", "identity:unsupported", "identity:appearance", "identity:uncertain",
    "identity:bare_name", "identity_unverified", "work_conflict", "unsupported_private_detail",
    "web:official", "web:local_context", "web:time",
    "group:unresolved_speaker", "group:wrong_speaker", "group:unsupported_quote",
    "group:credit", "group:limit", "group:duration", "group:denial", "group:clarify",
    "event:denial", "event:missing", "event:contradiction",
    "review:literal", "review:subject", "review:screenshot", "review:benefits",
    "review:invented_reaction", "followup:photo_role", "followup:escalation",
    "followup:rule_leak", "followup:experience", "followup:denial", "followup:projection",
    "followup:status", "followup:speculation", "followup:dismiss",
    "followup:echo_redefinition", "followup:term_unknown",
})
_ISOLATABLE = {"image", "web", "web:official", "web:time", "followup:denial",
               "followup:projection", "followup:experience", "unsupported_private_detail"}
_SENTENCES = re.compile(r"[^。！？!?\n]+(?:[。！？!?\n]+|$)")


@dataclass
class ReplyReview:
    cfg: RuntimeConfig
    ledger: EvidenceLedger
    state: ConversationState
    answer: AnswerReview
    focus: GroupFocus
    kept: list[int]
    active: bool = True
    group_quote: str | None = None
    observation: str = ""
    trusted: str = ""
    expected: str = ""
    prior_claim: str = ""
    clarify: bool = False
    private_deliverable: bool = False
    hits: list[str] = field(default_factory=list, init=False)
    observations: list[str] = field(default_factory=list, init=False)
    decision: Literal["pass", "observe", "repair", "replace", "hard"] = field(default="pass", init=False)
    elapsed_ns: int = field(default=0, init=False)

    @property
    def _has_group_evidence(self) -> bool:
        f = self.focus
        return bool(f.scope.match or f.identity or f.clocks or f.ambiguous_time or f.numeric or f.daily)

    @property
    def check_stream(self) -> bool:
        # Let ordinary chat stream without running tone and follow-up checks on each token.
        return self.active and bool(
            self.ledger.images or self.ledger.web_state != "not_requested" or self._has_group_evidence
            or self.state.intent == "invitation" or self.expected or self.answer.facts.active
            or self.ledger.decision.other_works or self.answer.action in {"member_review", "unverified_review"}
        )

    def _facts(self, text: str, *, final: bool) -> list[str]:
        ledger, rules = self.ledger, self.cfg.gates
        issues = detect_unsupported_claims(text, ledger) if final else []
        if not self.active:
            return issues
        decision = ledger.decision
        if ledger.images or decision.other_works or self.state.intent == "invitation":
            issues.extend(grounding_violations(text, ledger, self.state, rules, self.trusted))
        if ledger.web_state != "not_requested":
            issues.extend(web_violations(text, ledger, self.focus, self.kept, rules, self.observation))
        if self._has_group_evidence:
            issues.extend(group_violations(text, self.focus, self.kept, rules))
        if self.expected:
            issues.extend(check_claim(text, self.expected, self.prior_claim, self.cfg))
        v6 = self.cfg.pipeline.understanding
        if (v6.enabled and v6.visual_guard and decision.identity_question
                and decision.identity in {"unresolved", "disputed"}
                and asserts_identity(text, rules)):
            issues.append("identity:uncertain")
        action = self.answer.action
        if self.answer.facts.active or action:
            if issue := self.answer.issue(text, ledger, self.observation):
                issues.append(issue)
        if (final and (action or ledger.web_searched)) or action in {"member_review", "unverified_review"}:
            if issue := followup_issue(text, action, ledger, rules):
                issues.append(issue)
        if final and self.clarify and group_clarify.clarification_issue(text, rules):
            issues.append("group:clarify")
        return list(dict.fromkeys(issues))

    def withhold(self, text: str) -> bool:
        start = perf_counter_ns()
        blocked = not _CORRECT.isdisjoint(self._facts(text, final=False))
        self.elapsed_ns += perf_counter_ns() - start
        return blocked

    def _repair(self, draft: str) -> str:
        """Remove only an independently checkable sentence, then validate the whole remainder."""
        if not _ISOLATABLE.issuperset(self.hits) or self.ledger.decision.identity_question:
            return ""
        sentences = _SENTENCES.findall(draft)
        if len(sentences) < 2:
            return ""
        # A claim can lend false authority to another sentence ("我查了。八点开场。").
        # After a rejected source, keep only standalone conversational advice.
        kept = []
        rejected = False
        unsupported_lookup = "web" in self.hits or "web:official" in self.hits
        for sentence in sentences:
            if not _CORRECT.isdisjoint(self._facts(sentence, final=True)):
                rejected = True
            elif unsupported_lookup and re.search(self.cfg.gates.web_schedule_detail, sentence):
                continue
            elif not rejected or sentence.lstrip().startswith(("你可以", "不妨", "别急", "要不", "先别", "你再等")):
                kept.append(sentence)
        rest = "".join(kept).strip()
        if (not rejected or not any(c.isalnum() for c in rest)
                or not _CORRECT.isdisjoint(self._facts(rest, final=True))):
            return ""
        return rest

    def _replace(self, draft: str) -> str:
        hits, ledger, rules = self.hits, self.ledger, self.cfg.gates
        if "followup:status" in hits or all(h.startswith("followup:") for h in hits):
            return corrected_reply(self.answer.action, ledger, draft, rules)
        if hits == ["group:clarify"]:
            return group_clarify.clarification_reply()
        if any(h.startswith("review:") for h in hits):
            return self.answer.replacement(hits, ledger)
        if ledger.web_state != "not_requested" and all(h.startswith("web") or h == "group:denial" for h in hits):
            return web_replacement(ledger, self.focus, self.kept, rules)
        if hits == ["group:credit"]:
            return re.split(rules.group_take_credit, draft, maxsplit=1)[0] + "。"
        if all(h.startswith("group:") for h in hits):
            return group_replacement(self.focus, self.kept, rules, draft)
        if all(h.startswith("event:") for h in hits):
            return correction_text(self.expected)
        return grounded_replacement(hits, ledger, self.state)

    def _single_title(self, draft: str) -> str:
        """Pick one intact title only from an explicit pair of alternatives for a one-title request."""
        question = self.answer.question
        rules = self.cfg.gates.private_voice
        if (not self.private_deliverable or not self.active or self.group_quote is not None
                or not rules.get("title_single") or not re.search(rules["title_single"], question)
                or re.search(rules["title_exception"], question)):
            return draft
        titles = list(re.finditer(rules["title_quote"], draft))
        if len(titles) != 2:
            return draft
        first, second = titles
        intro = draft[:first.start()].strip()
        if ((intro and not re.fullmatch(rules["title_intro"], intro))
                or not re.fullmatch(rules["title_separator"], draft[first.end():second.start()])
                or re.search(rules["title_choice"], draft)):
            return draft
        result = first.group()
        if (any(term in result for term in re.findall(rules["title_exclude"], question))
                or not any(c.isalnum() for c in result) or self._facts(result, final=True)):
            return draft
        return result

    def finish(self, draft: str) -> str:
        start = perf_counter_ns()
        for tag in self._facts(draft, final=True):
            (self.hits if tag in _CORRECT else self.observations).append(tag)
        if any(phrase in draft for phrase in self.state.repeated):
            self.observations.append("quality:repeated_phrase")
        text = draft
        if self.hits:
            repaired = self._repair(draft)
            text = repaired or self._replace(draft)
            self.decision = "repair" if repaired else "replace"
        elif (formatted := self._single_title(draft)) != draft:
            text = formatted
            self.observations.append("format:single_title")
            self.decision = "repair"
        elif self.observations:
            self.decision = "observe"
        if self.group_quote is not None:
            text, changed = screen_sticker_claims(
                self.cfg.gates, text, self.answer.question, self.group_quote,
            )
            if changed:
                self.hits.append("sticker:unconfirmed")
                self.decision = "replace"
        self.elapsed_ns += perf_counter_ns() - start
        return text
