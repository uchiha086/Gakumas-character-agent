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
    work_task: str = ""
    work_title: str = ""
    work_resumed: bool = False
    guard_scene: bool = False
    acting: bool = False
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
            self.work_task or self.work_title or self.guard_scene or self.ledger.images or self.ledger.web_state != "not_requested" or self._has_group_evidence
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
        blocked = bool(self.work_task or self._title_gate(text)) or self._invented_scene(text) or not _CORRECT.isdisjoint(
            self._facts(text, final=False)
        )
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

    def _title_gate(self, text: str) -> str:
        if not self.work_title or self.work_task:
            return ""
        rules = self.cfg.gates.work_dialogue
        if re.search(rules["title_only"], self.answer.question):
            return "format:work_title"
        if re.search(rules["unsolicited_quote"], text):
            return "work:unsupported_quote"
        return ""

    def _invented_scene(self, text: str) -> bool:
        pattern = self.cfg.gates.work_dialogue.get("false_scene")
        if not self.guard_scene or not pattern:
            return False
        rules = self.cfg.gates.work_dialogue
        if self.cfg.pipeline.understanding.expressive_interaction and "stated_fiction" in rules:
            return any(re.search(pattern, line) and (re.search(rules["scene_reality"], line)
                       or not (self.acting or re.search(rules["stated_fiction"], line)))
                       for line in _SENTENCES.findall(text))
        return bool(re.search(pattern, text) and not re.search(pattern, self.answer.question))

    def _work_issue(self, draft: str) -> bool:
        rules = self.cfg.gates.work_dialogue
        if re.search(rules["fake_audio"], re.sub(rules["denied_audio"], "", draft)):
            return True
        if self.work_task == "supplied":
            return False
        if re.search(rules["excerpt_claim"], draft):
            return True
        return bool(self.work_task in {"performance", "excerpt"} and re.search(rules["quote_block"], draft)
                    and not re.search(rules["fresh_text"], draft)
                    and not re.search(rules["acknowledges_limit"], draft))

    def _work_repair(self, draft: str) -> str:
        rules = self.cfg.gates.work_dialogue
        if not self.work_task:
            return ""
        if self.cfg.pipeline.understanding.expressive_interaction and "fake_audio" in rules:
            if not self._work_issue(draft):
                return ""
            if self.work_task == "audio":
                return "没发语音哦，刚刚只有文字。"
            if self.work_task == "excerpt":
                return "原句我就不凭印象乱接啦。"
            title = f"《{self.work_title}》" if self.work_title and not self.work_resumed else ""
            return title + ("这回轮到我给你鼓掌啦！" if self.work_resumed else "这次换我给你打气啦。")
        if (re.search(rules["acknowledges_limit"], draft)
                and not re.search(rules["unsafe_performance"], draft)):
            return ""
        title = f"《{self.work_title}》" if self.work_title else "这首歌"
        if self.work_task == "excerpt":
            if self.work_resumed:
                return "再催我也不能把猜的当原句呀。"
            return f"{title}的原句我没核实，不敢凭印象乱说。"
        if self.work_resumed:
            return "这么想听呀？可惜这里发不了歌声。你更想听我聊唱的时候怎么把握情绪，还是聊舞台？"
        return f"我也想让你听听{title}呀。可隔着文字，连我最得意的那点语气都传不过去。"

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
        if not self.hits and (reason := self._title_gate(text)):
            title = f"《{self.work_title}》"
            if title != text:
                if reason.startswith("format:"):
                    self.observations.append(reason)
                else:
                    self.hits.append(reason)
                text, self.decision = title, "repair"
        elif not self.hits and (safe := self._work_repair(text)):
            self.hits.append("work:unverified_performance")
            text = safe
            rules = self.cfg.gates.work_dialogue
            if (self.cfg.pipeline.understanding.expressive_interaction and "fake_audio" in rules
                    and re.search(rules["fake_audio"], draft) and not re.search(rules["excerpt_claim"], draft)):
                kept = "".join(line for line in _SENTENCES.findall(draft) if not self._work_issue(line)).strip()
                if kept and not self._work_issue(kept) and not self._facts(kept, final=True):
                    text = kept
            self.decision = "replace" if text == safe else "repair"
        elif not self.hits and self._invented_scene(text):
            self.hits.append("scene:unsupported")
            remainder = "".join(s for s in _SENTENCES.findall(text) if not self._invented_scene(s)).strip()
            self.decision = "repair" if remainder else "replace"
            text = remainder or "被你这么一说，我倒有点不好意思了。"
        if self.group_quote is not None:
            text, changed = screen_sticker_claims(
                self.cfg.gates, text, self.answer.question, self.group_quote,
            )
            if changed:
                self.hits.append("sticker:unconfirmed")
                self.decision = "replace"
        self.elapsed_ns += perf_counter_ns() - start
        return text
