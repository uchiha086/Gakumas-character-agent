"""High-precision private speech acts. No history-derived facts and no model calls."""
from __future__ import annotations

import re
from dataclasses import dataclass, fields

from backend.engine.layer1_perception.conversation import _plain
from backend.engine.shared.config import ConversationConfig, GatesConfig, VoiceAnchorRagConfig
from backend.engine.shared.models import TurnMessage


@dataclass(frozen=True, slots=True)
class PrivateAct:
    intent: str = ""
    direction: str = "neutral"
    serious: bool = False


def private_act(text: str, cfg: VoiceAnchorRagConfig, rules: dict[str, str]) -> PrivateAct:
    """Classify only the typed sentence. Abstain on conflicting speaker or payment evidence."""
    def matches(name: str) -> bool:
        return bool(rules.get(name) and re.search(rules[name], text))

    if not text or matches("danger") or matches("task"):
        return PrivateAct("task")
    if re.search(cfg.tech_query_regex, text) or matches("technical"):
        return PrivateAct("technical")
    if matches("closing"):
        return PrivateAct("closing", "mutual")
    if matches("listen_only"):
        return PrivateAct("vent", "to_speaker")
    if matches("deliverable") and not (matches("title_single") and matches("title_exception")):
        return PrivateAct("deliverable", "to_speaker")
    if matches("declined") or (matches("offer") and matches("own_budget")):
        return PrivateAct("payment_unclear")
    if matches("offer"):
        return PrivateAct("offer", "to_character")
    if matches("own_budget"):
        return PrivateAct("own_budget", "to_character")
    if matches("care_gesture"):
        return PrivateAct("care_gesture", "to_character")
    if matches("self_eval"):
        return PrivateAct("self_eval", "to_character")
    if matches("teach"):
        return PrivateAct("teach", "to_speaker")
    if matches("method"):
        return PrivateAct("method", "to_speaker")
    serious = matches("seriousness")
    if matches("concern") and matches("vent"):
        return PrivateAct("mixed_care", "mutual", serious)
    if matches("concern"):
        return PrivateAct("concern", "to_character", serious)
    if matches("vent"):
        return PrivateAct("vent", "to_speaker", serious)
    if matches("appetite"):
        return PrivateAct("appetite", "mutual")
    if matches("prediction"):
        return PrivateAct("prediction", "to_character")
    if matches("praise"):
        return PrivateAct("praise", "to_character")
    if serious:
        return PrivateAct("serious", serious=True)
    if matches("tease"):
        return PrivateAct("tease", "to_character")
    return PrivateAct()


@dataclass(frozen=True, slots=True)
class PrivateFrame:
    listening: bool = False
    imagined: bool = False
    corrected: bool = False
    distress: bool = False
    recent_distress: bool = False
    finished_copy: bool = False
    leaving: bool = False
    advice: bool = False
    perspective: bool = False
    revising: bool = False
    uncertain: bool = False
    availability: bool = False
    split_cost: bool = False

    def flags(self) -> list[str]:
        return [f.name for f in fields(self) if getattr(self, f.name)]


def private_frame(
    question: str, history: list[TurnMessage], speaker: str, rules: GatesConfig,
    config: ConversationConfig, *, cross_day: bool,
) -> PrivateFrame:
    """Only signal the kind of support needed. No past strings or model claims leave this function."""
    def match(key: str, text: str) -> bool:
        pattern = rules.private_voice.get(key, "")
        return bool(pattern and re.search(pattern, text))

    def listen(text: str) -> bool:
        return match("listen_only", text) or match("listen_signal", text)

    q = _plain(question)
    if not q or match("danger", q):
        return PrivateFrame()
    leaving = match("leave_chat", q) or match("closing", q)
    copy = match("finished_copy", q) or match("deliverable", q)
    recent_distress = False
    listening = listen(q)
    imagined = match("imagine", q)
    availability = match("availability", q)
    availability_known = availability or match("confirmed", q)
    split_cost = match("split_cost", q)
    inherit = not (leaving or copy or match("reset_request", q))
    if not cross_day and not re.search(rules.conversation_reset, q):
        for msg in reversed(history[-2 * config.history_turns:]):
            if msg.aborted or msg.speaker_id != speaker or msg.role != "user":
                continue
            text = _plain(msg.content)
            if (not text or "[图片内容识别" in msg.content or "[附带" in msg.content
                    or re.search(rules.conversation_reset, text) or match("leave_chat", text)
                    or match("closing", text)):
                break
            # The most recent confirmation wins. Never carry a time, price or name.
            if not availability_known:
                availability = match("availability", text)
                availability_known = availability or match("confirmed", text)
            split_cost |= match("split_cost", text)
            imagined |= match("imagine", text)
            # A past hurt is a cue for tact, never proof of a present mood.
            recent_distress |= match("distress", text)
            if inherit and listen(text):
                listening = True
            if match("reset_request", text) or match("finished_copy", text):
                inherit = False
    return PrivateFrame(
        listening=listening and not (leaving or copy), imagined=imagined,
        corrected=match("self_correction", q), distress=match("distress", q),
        recent_distress=recent_distress and not leaving,
        finished_copy=copy and not (match("title_exception", q) and match("title_single", q)),
        leaving=leaving, advice=match("advice_request", q) and not listen(q),
        perspective=match("perspective", q), revising=match("wording_change", q),
        uncertain=match("open_guess", q), availability=availability, split_cost=split_cost,
    )
