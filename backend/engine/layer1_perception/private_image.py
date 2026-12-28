"""Resolve a short private follow-up to one committed, same-speaker visual description."""

from __future__ import annotations

import re
from datetime import datetime

from backend.engine.shared.config import GatesConfig, RuntimeConfig
from backend.engine.shared.models import ImageEvidence, TurnMessage, TurnTrace
from backend.engine.shared.protocols import SessionStoreProtocol
from backend.engine.shared.visual_text import split_caption


def strip_image_vocative(text: str, rules: GatesConfig) -> str:
    """Normalize the question used for matching only. Preserve ordinary terms of address."""
    question = text.strip()
    rest = re.sub(rules.image_vocative, "", question, count=1).strip()
    if rest != question and (
        re.fullmatch(rules.image_followup, rest)
        or re.fullmatch(rules.reaction_quote_review, rest)
        or (re.search(rules.image_question, rest) and re.search(rules.image_evaluation, rest))
    ):
        return rest
    return question


def _is_followup(text: str, rules: GatesConfig) -> bool:
    return not re.search(rules.conversation_reset, text) and bool(
        re.fullmatch(rules.image_followup, strip_image_vocative(text, rules))
    )


def _legacy_caption(trace: TurnTrace) -> tuple[str, str]:
    # Pre-memory QQ traces stored the public, formatted caption. Its original image
    # ID includes private fields absent from that text. Never parse arbitrary chat.
    heading = "\n- 对方随消息附带的图片1（视觉说明）："
    text = trace.user_input
    if trace.speaker_policy is None or text.count("[图片内容识别") != 1 or text.count(heading) != 1:
        return "", ""
    block = text.partition("[图片内容识别")[2]
    visual = block.partition(heading)[2].partition("\n[本轮证据摘要（系统事实）]")[0]
    visual = visual.partition("\n- 对方随消息附带的图片1（图片检索线索")[0].strip()
    if visual.startswith(("外观候选（非确认）", "参考图匹配不足")):
        fields = visual.split(maxsplit=1)
        return (fields[1], fields[0]) if len(fields) == 2 else ("", "")
    return visual, ""


def _source_image(trace: TurnTrace) -> ImageEvidence | None:
    ids = trace.image_ids
    if len(ids) != 1 or not ids[0] or ids[0].startswith("img_unreadable"):
        return None
    conv = trace.rag_retrieval.retrieval_status.get("conversation")
    if not isinstance(conv, dict):
        return None
    origins = conv.get("image_origins")
    if "image_memory" in conv:
        memory = conv["image_memory"]
        if not isinstance(memory, dict) or memory.get("source_turn") != trace.turn_index:
            return None
        if trace.has_quote and origins != ["quote"]:
            return None
        if origins and origins not in (["quote"], ["current"]):
            return None
        visual, comparison = memory.get("visual"), memory.get("comparison", "")
    elif not trace.has_quote and origins == ["current"]:
        visual, comparison = _legacy_caption(trace)
    else:
        return None
    if not isinstance(visual, str) or not isinstance(comparison, str):
        return None
    if any(
        marker in visual + comparison
        for marker in ("未能识别", "://", "data:image", "[联网检索参考]")
    ):
        return None
    public = split_caption(visual).public.strip()
    if not public:
        return None
    return ImageEvidence(
        origin="recent",
        reference_id=f"turn:{trace.turn_index}",
        visual=public[:620],
        comparison=comparison.strip()[:200],
    )


async def resolve_private_image(
    store: SessionStoreProtocol,
    sid: str,
    turn: int,
    question: str,
    history: list[TurnMessage],
    now: datetime,
    cfg: RuntimeConfig,
    *,
    audit: dict[str, str] | None = None,
) -> ImageEvidence | None:
    """Only cross consecutive image questions. Check freshness on the original turn."""
    if (
        not sid
        or turn < 1
        or not history
        or history[-1].turn_index != turn
        or not _is_followup(question, cfg.gates)
    ):
        return None
    users = {m.turn_index: m for m in history if m.role == "user"}
    speaker = history[-1].speaker_id
    for index in range(turn, max(0, turn - cfg.pipeline.conversation.history_turns), -1):
        row = users.get(index)
        if not row or row.aborted or not speaker or row.speaker_id != speaker:
            return None
        trace = await store.get_trace_by_turn(sid, index)
        if (
            not trace
            or trace.session_id != sid
            or trace.turn_index != index
            or trace.aborted
            or trace.dry_run
            or trace.group_scope
            or (trace.group_context and trace.group_context.mode == "group")
        ):
            return None
        stamp = trace.timestamp
        age = (
            now.replace(tzinfo=now.tzinfo or stamp.tzinfo)
            - stamp.replace(tzinfo=stamp.tzinfo or now.tzinfo)
        ).total_seconds()
        if not 0 <= age <= cfg.pipeline.understanding.topic_ttl:
            if audit is not None and trace.has_image:
                audit["reference"] = "expired"
            return None
        if trace.has_image:
            # A new image is a hard boundary, including unreadable or ambiguous sets.
            source = _source_image(trace)
            if source is None and audit is not None:
                audit["reference"] = "multiple" if len(trace.image_ids) > 1 else "unavailable"
            return source
        if trace.image_ids or trace.has_quote or not _is_followup(row.content, cfg.gates):
            return None
    return None
