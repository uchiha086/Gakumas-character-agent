"""Attach room-local identities to prompt copies. Transport keys never become dialogue."""
from __future__ import annotations

from collections import defaultdict
from html import escape

from backend.engine.layer1_perception.group_thread import reference_index
from backend.engine.shared.models import GroupContext


def attribute_group(group: GroupContext, *, correction_indices: list[int]) -> GroupContext:
    rows = group.recent_messages
    names: dict[str, list[str]] = defaultdict(list)
    latest: dict[str, str] = {}
    for sid, name in [(m.speaker_id, m.speaker_name) for m in rows if not m.is_self] + [
        (group.speaker_id, group.speaker_name)
    ]:
        if sid and name:
            if sid not in names[name]:
                names[name].append(sid)
            latest[sid] = name

    def label(sid: str, name: str) -> str:
        if len(names[name]) > 1 and sid in names[name]:
            return f"{name}（同名成员{names[name].index(sid) + 1}）"
        return name

    def target(sid: str) -> str:
        return escape(label(sid, latest[sid]), quote=False) if sid in latest else "另一位群友"

    refs = reference_index(rows)
    annotated = []
    for i, m in enumerate(rows):
        if m.is_self:
            annotated.append(m)
            continue
        info: list[str] = []
        if m.is_bot:
            info.append("其他机器人")
        if i in correction_indices:
            info.append("该发言人更正")
        if m.addressed_self:
            info.append("点名你")
        if m.addressed_ids:
            info.append("提及" + "、".join(dict.fromkeys(target(sid) for sid in m.addressed_ids)))
        parent = refs.get(m.reply_to_message_id, -1)
        if 0 <= parent < i:
            sender = rows[parent]
            info.append("回复你" if sender.is_self else "回复" + target(sender.speaker_id))
        prefix = "（" + "，".join(info) + "）" if info else ""
        annotated.append(m.model_copy(update={
            "speaker_name": label(m.speaker_id, m.speaker_name), "content": prefix + m.content,
        }))

    updates = {"recent_messages": annotated, "speaker_name": label(group.speaker_id, group.speaker_name)}
    if len(group.mentioned_ids) == len(group.mentioned_names) == 1:
        updates["mentioned_names"] = [label(group.mentioned_ids[0], group.mentioned_names[0])]
    if group.reply_to_message_id in refs:
        author = rows[refs[group.reply_to_message_id]]
        if not author.is_self and not group.interaction_target:
            updates["reply_to_speaker"] = label(author.speaker_id, author.speaker_name)
    return group.model_copy(update=updates)
