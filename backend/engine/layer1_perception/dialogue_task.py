"""Reconstruct the active request from eligible rows, without creating durable user facts."""
from __future__ import annotations

import re
from dataclasses import dataclass

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import GroupContext, TopicContext


@dataclass
class TaskFrame:
    kind: str = ""
    inherited: bool = False
    reaction: str = ""
    source: int = -1
    song_context: bool = False


def task_frame(
    question: str, group: GroupContext | None, ctx: TopicContext, cfg: RuntimeConfig, *,
    cross_day: bool, quote: str,
) -> TaskFrame:
    rules = cfg.gates.work_dialogue
    frame = TaskFrame()
    indexed = (cfg.pipeline.understanding.expressive_interaction and cfg.pipeline.web_search.song_index_enabled
               and "song_request" in rules)

    def has(key: str, text: str = question) -> bool:
        return bool(re.search(rules[key], text, re.I))

    def action_in(line: str) -> bool:
        return has("performance", line) or has("perform_direct", line) or (indexed and has("song_request", line))

    def verbatim(line: str) -> bool:
        return has("verbatim_song", line) or (indexed and (has("song_original", line) or has("song_source", line)))

    def reset(line: str) -> bool:
        return bool(re.search(cfg.gates.conversation_reset, line) or has("cancel", line)
                    or has("other_medium", line) or has("imagined", line))

    # A quoted message can identify a subject, never authorise a request on its own.
    prior: list[tuple[int, str]] = []
    if group and not cross_day and not quote and not group.reply_to_message_id and not reset(question):
        for i in reversed(ctx.visible_indices):
            if not 0 <= i < len(group.recent_messages):
                continue
            row = group.recent_messages[i]
            if row.is_bot or row.is_self or row.speaker_id != group.speaker_id:
                continue
            line = row.content.partition("（引用：")[0].partition("[被引用的原消息")[0].strip()
            if reset(line) or row.reply_to_message_id:
                break
            prior.append((i, line))

    if not has("imagined"):
        for key in ("repair", "intro", "hello", "noticed", "listen", "relief", "cost"):
            if has(key):
                frame.reaction = key
                break
        if frame.reaction in ("", "cost") and (has("free") or has("settle")):
            window = " ".join([line for _, line in prior[:2]] + [question])
            if has("free", window) and has("slow", window):
                frame.reaction = "tradeoff"

    if reset(question):
        return frame
    frame.song_context = has("song_material") or has("song_material", quote)
    action = action_in(question)
    specific = verbatim(question)
    if indexed and has("song_original"):
        frame.song_context = True
    if action:
        frame.kind = "performance"
    elif specific and frame.song_context:
        frame.kind = "excerpt"
    if not (action or specific or has("resume")):
        return frame

    # A short confirmation can resume a prior request, but a new user task breaks the chain.
    for idx, line in prior:
        if has("external_owner", line):
            break
        if has("song_material", line) or (indexed and has("song_original", line)):
            frame.song_context = True
        if specific and frame.song_context:
            frame.kind = "excerpt"
            break
        prev_action = action_in(line)
        prev_excerpt = verbatim(line) and frame.song_context
        if prev_action or prev_excerpt:
            if not frame.kind:
                frame.kind = "performance" if prev_action else "excerpt"
                frame.inherited, frame.source = True, idx
            break
        if not has("resume", line):
            break
    return frame
