"""Select one public speaker's own words for targeted, transient group reviews."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import GroupContext


@dataclass
class SpeakerScope:
    match: str = ""
    original: list[int] = field(default_factory=list)
    statements: list[str] = field(default_factory=list)
    foreign: set[str] = field(default_factory=set)
    excerpts: dict[int, str] = field(default_factory=dict)

    def view(self, group: GroupContext) -> GroupContext:
        if not self.match:
            return group
        items = [
            group.recent_messages[idx].model_copy(update={
                "content": text, "reply_to_speaker": "", "speaker_name": group.mentioned_names[0],
            }) for idx, text in zip(self.original, self.statements, strict=True)
        ]
        return group.model_copy(update={
            "recent_messages": items, "reply_to_speaker": "", "reply_to_excerpt": "",
            "reply_to_message_id": "", "reply_to_is_bot": False, "recent_images": [],
        })


def _resolve(group: GroupContext, raw: str) -> tuple[str, str]:
    # New adapters supply structured non-self IDs. For older traces only accept typed @ tags.
    typed = raw.partition("\n\n")[0]
    ids = set(group.mentioned_ids or re.findall(r"<@!?([a-zA-Z0-9_-]+)>", typed))
    rows = group.recent_messages
    if len(ids) == 1:
        return "id", next(iter(ids))
    if ids or not group.mentioned_names or group.mentioned_names[0] == "群成员":
        return "ambiguous", ""
    matches = {m.speaker_id for m in rows if m.speaker_name == group.mentioned_names[0] and not m.is_bot}
    if len(matches) == 1 and "" not in matches:
        return "unique_name", next(iter(matches))
    return ("ambiguous" if matches else "absent"), ""


def speaker_scope(
    question: str, raw: str, group: GroupContext | None, cfg: RuntimeConfig,
) -> SpeakerScope:
    scope = SpeakerScope()
    rules = cfg.gates
    if (not group or group.mode != "group" or len(group.mentioned_names) != 1
            or not re.search(rules.group_target_history, question)):
        return scope
    scope.match, target = _resolve(group, raw)
    for i, row in enumerate(group.recent_messages):
        text, _, quote = row.content.partition("（引用：")
        text = text.partition("[被引用的原消息内容")[0].partition("[图片内容识别")[0]
        text = re.sub(rules.group_target_noise, "", text).strip()
        own = bool(target and row.speaker_id == target and not row.is_bot and not row.is_self
                   and not (row.message_id and row.message_id == group.trigger_message_id))
        for fragment in (quote, "" if own else text):
            core = re.sub(rules.group_quote_core, "", fragment).strip("。！？，、!?, ）")
            if 2 <= len(core) <= cfg.pipeline.conversation.target_excerpt_chars:
                if core not in question:
                    scope.foreign.add(core)
                # Keep short content phrases when the draft reorders a peer's sentence.
                scope.foreign.update(
                    word for word in re.split(rules.group_statement_separator, core)
                    if word not in question and re.fullmatch(rules.group_distinct_topic, word)
                )
        if not own or not text:
            continue
        if (2 <= len(text) <= cfg.pipeline.conversation.target_excerpt_chars
                and not re.search(rules.v6_sensitive, text)
                and not re.search(r"[<>@「」\n]", text)):
            scope.excerpts[len(scope.statements)] = text
        scope.original.append(i)
        scope.statements.append(text)
    if target and not scope.statements:
        scope.match = "absent"
    return scope
