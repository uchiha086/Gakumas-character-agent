"""Recognize follow-ups without copying previous assistant claims into a query."""
from __future__ import annotations

import re

import numpy as np

from backend.engine.layer1_perception.private_image import strip_image_vocative
from backend.engine.shared.config import ConversationConfig, GatesConfig
from backend.engine.shared.models import ConversationState, GroupContext, TurnMessage, WorldEntity
from backend.engine.shared.protocols import EmbeddingProviderProtocol


class IntentMatcher:
    """Small, local nearest-example classifier. Abstain on weak or ambiguous matches."""

    def __init__(self) -> None:
        self._examples: list[tuple[str, str]] = []
        self._vectors: list[list[float]] = []

    async def match(
        self, question: str, config: ConversationConfig, provider: EmbeddingProviderProtocol,
    ) -> tuple[str, float, list[float]]:
        examples = [(kind, text) for kind, texts in config.semantic_examples.items() for text in texts]
        if not examples or not question:
            return "", 0, []
        if self._examples != examples:
            vectors = await provider.embed_documents([text for _, text in examples])
            self._examples, self._vectors = examples, vectors
        vectors = self._vectors
        query = await provider.embed_query(question)
        if not query or not vectors:
            return "", 0, query
        matrix = np.asarray(vectors)
        scores = (matrix @ query) / np.maximum(np.linalg.norm(matrix, axis=1) * np.linalg.norm(query), 1e-12)
        best: dict[str, float] = {}
        for (kind, _), score in zip(examples, scores, strict=True):
            best[kind] = max(best.get(kind, 0), float(score))
        label = max(best, key=lambda k: best[k])
        score = best.pop(label)
        if score < config.semantic_min or score - max(best.values(), default=0) < config.semantic_margin:
            label = ""
        return label, round(score, 3), query


def person_names(text: str, people: list[WorldEntity]) -> list[str]:
    """Return canonical pack names only. Exclude generic titles and ambiguous short aliases."""
    names: list[str] = []
    normalized = text.casefold().replace(" ", "")
    for ent in people:
        if ent.entity_type != "person":
            continue
        for term in (ent.name_zh, ent.name_ja, *ent.aliases):
            alias = term.casefold().replace(" ", "")
            if len(alias) < 2 or alias in {"同学", "老师", "学园长", "社长", "制作人", "先生", "社長", "学園長"}:
                continue
            if alias in normalized and (not alias.isascii() or re.search(
                r"(?<![a-z0-9_@＠])" + re.escape(alias) + r"(?![a-z0-9_])", normalized
            )):
                names.append(ent.name_zh)
                break
    return list(dict.fromkeys(names))


def _plain(text: str) -> str:
    for marker in ("[被引用的原消息内容", "[图片内容识别", "[联网检索参考]"):
        text = text.partition(marker)[0]
    return text.strip()


def perceive(
    question: str, history: list[TurnMessage], group: GroupContext | None,
    config: ConversationConfig, rules: GatesConfig,
    *, people: list[WorldEntity] | None = None, semantic: str = "", score: float = 0,
    fresh_image: bool = False,
) -> ConversationState:
    state = ConversationState()
    state.shopping = bool(re.search(rules.price_context, question))
    people = people or []
    state.focus = person_names(question, people)
    state.semantic_score = score
    if not config.followups or re.search(rules.conversation_reset, question):
        return state
    current = _plain(question)
    if not group or group.mode != "group":
        current = strip_image_vocative(current, rules)
    state.correction = semantic == "correction" or bool(re.search(rules.conversation_correction, current))
    state.referential = bool(re.search(rules.conversation_reference, current))
    invite = semantic == "invitation" or bool(re.search(rules.conversation_invite, current))
    supplement = bool(re.search(rules.conversation_supplement, current))
    state.followup = supplement or state.correction or bool(re.search(rules.conversation_followup, current))
    state.followup |= state.referential or semantic == "followup"
    state.intent = ("correction" if state.correction else "invitation" if invite else
                    "followup" if state.followup else "ordinary")
    if fresh_image or not state.followup or (state.focus and not supplement and not state.correction):
        return state
    if group and group.mode == "group":
        # Only the active speaker may supply implicit history. An explicit quote
        # of another speaker stays in the existing public quote block.
        if group.reply_to_excerpt and not group.reply_to_is_bot and state.referential and not state.focus:
            explicit = person_names(_plain(group.reply_to_excerpt), people)
            if explicit:
                state.ambiguous = len(explicit) > 1
                state.focus = [] if state.ambiguous else explicit
                return state
        messages = group.recent_messages[-2 * config.history_turns:]
        if group.reply_to_message_id and not group.reply_to_is_bot:
            messages = [m for m in messages if m.matches_reference(group.reply_to_message_id)]
        previous = [
            m.content for m in messages
            if not m.is_bot and group.speaker_id and m.speaker_id == group.speaker_id
            and not (group.trigger_message_id and m.message_id == group.trigger_message_id)
        ]
    else:
        previous = [
            msg.content for msg in history[-2 * config.history_turns:]
            if not msg.aborted and msg.role == "user"
        ]
    for raw in reversed(previous):
        topic = _plain(raw)
        if "[图片内容识别" in raw or "[附带" in raw:
            # A fresh image starts a new topic even if its caption is just "这个是谁".
            break
        if re.search(rules.conversation_reset, topic):
            break
        if not topic or topic == current:
            continue
        if re.fullmatch(rules.conversation_bridge, topic):
            continue
        names = person_names(topic, people)
        if not names and (re.search(rules.conversation_reference, topic)
                          or re.search(rules.conversation_correction, topic)):
            continue
        if state.focus and names and not set(state.focus).intersection(names) and not supplement:
            break
        if state.referential and len(names) > 1:
            state.ambiguous = True
            break
        if not state.focus:
            state.focus = names
        state.topic = topic[:config.topic_chars]
        state.supplement = supplement
        state.shopping = state.shopping or bool(re.search(rules.price_context, topic))
        break
    return state
