"""Local claim checks scoped to typed terms, delivered public facts and the current speech act."""
from __future__ import annotations

import re
from dataclasses import dataclass

from backend.engine.layer2_context_rag.public_facets import PublicFacets
from backend.engine.shared.config import GatesConfig
from backend.engine.shared.models import EvidenceLedger


@dataclass(frozen=True)
class AnswerReview:
    question: str
    facts: PublicFacets
    action: str
    rules: GatesConfig
    preceding: str = ""

    def _observation(self, draft: str) -> str:
        f, r = self.facts, self.rules
        if f.signature and f.literal and re.search(r.public_sign_motive, draft):
            return "review:motive"
        if self.action == "quote_review" and re.search(r.reaction_quote_you, draft):
            return "review:quote"
        if self.action == "finish_echo":
            if re.search(r.reaction_flip_speaker, draft):
                return "review:echo_speaker"
            if any(item not in self.preceding and item not in self.question
                   for item in re.findall(r.reaction_scene, draft)):
                return "review:echo_scene"
        return ""

    def issue(self, draft: str, ledger: EvidenceLedger, observation: str) -> str:
        return self._fact_issue(draft, ledger, observation) or self._observation(draft)

    def _fact_issue(self, draft: str, ledger: EvidenceLedger, observation: str) -> str:
        f, r = self.facts, self.rules
        if f.literal:
            for sentence in re.split(r.reaction_fragment, draft):
                if not any(alt in sentence for alt in f.alternatives):
                    continue
                if not re.search(r.public_spelling_clarification, sentence) and (
                        f.literal not in sentence or re.search(r.public_term_equals, sentence)):
                    return "review:literal"
        if self.action == "screenshot_review":
            original = ledger.images[0].parts.body
            for quoted in re.findall(r.group_target_claim, draft):
                if quoted not in original and re.search(r.screenshot_attribution, draft):
                    return "review:screenshot"
            for fragment in re.findall(r.screenshot_attribution, draft):
                if fragment[:2] not in original:
                    return "review:screenshot"
        if self.action in {"term_followup", "reported_reaction"}:
            for sentence in re.split(r.reaction_fragment, draft):
                if re.search(r.reaction_first_person, sentence):
                    continue
                if any(t not in self.question for t in re.findall(r.reaction_unstated_time, sentence)):
                    return "review:invented_reaction"
                for hit in re.finditer(r.reaction_new_body, sentence):
                    if hit[0] not in self.question and not re.search(r.reaction_distancing, sentence[:hit.start()]):
                        return "review:invented_reaction"
        if not f.active:
            return ""
        if f.subject and f.subject not in draft and not re.search(r.public_spelling_clarification, draft):
            if f.event and f.event in draft:
                before = draft.partition(f.event)[0].strip().removesuffix("的")
                if _near_name(before[-len(f.subject):], f.subject):
                    return "review:subject"
            for m in re.finditer(r.public_false_correction, draft):
                candidate = m[1] or ""
                if _near_name(candidate, f.subject):
                    return "review:subject"
        for sentence in re.split(r.reaction_fragment, draft):
            if (not re.search(r.public_affirm_benefits, sentence) or re.search(r.public_uncertain, sentence)
                    or re.search(r.public_perk_question, sentence.strip())):
                continue
            if not ledger.has_web_research or ledger.web_state != "delivered":
                return "review:benefits"
            for item in re.findall(r.public_entitlement, sentence):
                sources = [s for s in re.split(r.reaction_fragment, observation) if item in s]
                if not sources or not any(bool(re.search(r.public_negative_benefit, s)) ==
                                          bool(re.search(r.public_negative_benefit, sentence)) for s in sources):
                    return "review:benefits"
            if not re.search(r.public_benefits, observation) or any(
                    amount not in observation for amount in re.findall(r.public_ticket_amount, sentence)):
                return "review:benefits"
        return ""

    def replacement(self, hits: list[str], ledger: EvidenceLedger) -> str:
        if "review:screenshot" in hits:
            original = ledger.images[0].parts.body
            if (re.search(self.rules.screenshot_prepared, original)
                    and re.search(self.rules.screenshot_forgot, original)):
                return "准备好了要说的话，真见到人反而全忘了呀。换我回去以后，大概每一句都想得起来了！"
            return "我能看见这段话，最后那句的意思还真没读准。你最在意哪一句呀？"
        if "review:literal" in hits:
            if self.facts.signature and self.facts.alternatives:
                return (f"你说的是「{self.facts.literal}」还是「{self.facts.alternatives[0]}」呀？"
                        "换我会写自己常用的昵称，一看就知道是签给我的嘛。")
            return f"你说的「{self.facts.literal}」是指哪一层意思呀？"
        if "review:subject" in hits:
            return "活动名字我怕认错了，能给我看看海报上的写法吗？"
        if "review:invented_reaction" in hits:
            if self.action == "term_followup":
                return "噢，原来你是接着说签名的抬头呀。那我得挑个念出来也不害羞的！"
            return "换成我见到喜欢的人，没准也会卡一下呢。"
        if self.facts.choice:
            return "换我会先算算值不值。实际票价和附带的东西，我还得看看活动公告。"
        return "具体能拿到什么，我还得看看这场的公告。"


def _near_name(value: str, subject: str) -> bool:
    if len(subject) < 3 or len(value) != len(subject):
        return False
    same = sum(x == y for x, y in zip(value, subject, strict=True))
    return value != subject and same >= 2 and same * 2 >= len(subject)
