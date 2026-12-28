"""Build a bounded public view without exposing private session messages."""
from __future__ import annotations

from typing import Any

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import GroupContext, GroupMessageItem, SpeakerPolicy, TurnMessage
from backend.engine.shared.protocols import SessionStoreProtocol


async def mask_public_sources(
    store: object, cid: str, group: GroupContext,
) -> tuple[GroupContext, bool, bool]:
    """Resolve both forms of QQ references before topic selection or retrieval."""
    read = getattr(store, "blocked_group_sources", None)
    if not callable(read) or not group.group_scope:
        return group, False, False
    keys = {group.trigger_message_id, group.reply_to_message_id, *(m.msg_id for m in group.recent_images)}
    for item in group.recent_messages:
        keys.update([item.message_id, item.origin_id, item.msg_idx, item.reply_to_message_id])
    hidden = await read(cid, group.group_scope, list(keys - {""}))
    if not hidden:
        return group, False, False
    aliases = set(hidden)
    for msg in group.recent_messages:
        if not msg.is_bot and (msg.message_id in hidden or msg.msg_idx in hidden):
            aliases.update(key for key in (msg.message_id, msg.msg_idx) if key)
    quote = group.reply_to_message_id in aliases
    updates: dict[str, Any] = {
        "recent_messages": [m for m in group.recent_messages if not aliases.intersection(
            (m.message_id, m.msg_idx, m.origin_id, m.reply_to_message_id)
        )],
        "recent_images": [m for m in group.recent_images if m.msg_id not in aliases],
    }
    if quote:
        updates.update(reply_to_speaker="", reply_to_excerpt="", reply_to_is_bot=False,
                       reply_to_message_id="", image_reference_missing=True)
    # Removing entries invalidates a position-based invitation.
    if len(group.recent_messages) != len(updates["recent_messages"]):
        updates["social"] = None
    return group.model_copy(update=updates), group.trigger_message_id in aliases, quote


def _normalize_public_group_items(items: list[GroupMessageItem]) -> list[GroupMessageItem]:
    out: list[GroupMessageItem] = []
    for item in items:
        name = (item.speaker_name or "").strip()
        if not name:
            name = "群成员"
        out.append(item.model_copy(update={"speaker_name": name}))
    return out


async def public_history(
    store: SessionStoreProtocol, cfg: RuntimeConfig, group_context: GroupContext,
    history: list[TurnMessage], session_id: str, name: str, owner: str, speaker_policy: SpeakerPolicy | None,
) -> tuple[GroupContext, str]:
    v6 = cfg.pipeline.understanding
    group_cfg = cfg.pipeline.group_chat
    win_limit = (v6.history_size if v6.enabled and v6.topics_enabled else max(20, group_cfg.native_history_max_messages))
    if group_context.recent_messages:
        # The adapter-owned group-scoped public view is authoritative; a per-user
        # private session must not overwrite or replace the shared group history.
        gm_items = _normalize_public_group_items(
            list(group_context.recent_messages)[-win_limit:]
        )
    else:
        # Fallback for shared group sessions / restarts without a client-side view.
        db_recent = await store.get_recent_messages(session_id, limit=win_limit)
        traces_recent = await store.get_traces(
            session_id, limit=max(40, win_limit * 2)
        )
        name_by_turn = {
            int(tr.turn_index): (tr.group_context.speaker_name if tr.group_context else "")
            for tr in traces_recent
        }
        gm_items = []
        for m in db_recent[-win_limit:]:
            if m.role == "assistant":
                gm_items.append(GroupMessageItem(
                    speaker_id="bot", speaker_name=name, content=m.content, authored_by_self=True,
                    timestamp=m.created_at.isoformat(), is_bot=True, source="backfill",
                ))
            else:
                # Old anonymous/default placeholders must not enter the public group view.
                if (m.speaker_id or "").strip() in {"", "default"}:
                    continue
                spk_name = name_by_turn.get(m.turn_index) or (
                    group_context.speaker_name if m.speaker_id == owner else ""
                ) or "群成员"
                gm_items.append(GroupMessageItem(
                    speaker_id=m.speaker_id, speaker_name=spk_name, content=m.content,
                    timestamp=m.created_at.isoformat(), source="backfill",
                ))
        gm_items = _normalize_public_group_items(gm_items)
    group_context = group_context.model_copy(update={"recent_messages": gm_items})
    # Per-speaker familiarity in THIS room (computed from public turn count of this speaker only).
    counter = getattr(store, "speaker_turn_count", None)
    prior_speaker_turns = await counter(session_id, owner) if counter else sum(
        1 for m in history if m.role == "user" and m.speaker_id == owner
    )
    if speaker_policy is not None and speaker_policy.is_owner:
        speaker_familiarity_note = (
            f"对方就是你的专属{speaker_policy.role_title or '制作人'}，你们平时一起工作、很熟悉"
        )
    elif prior_speaker_turns == 0:
        speaker_familiarity_note = "这是你第一次在这群里跟她搭话"
    elif prior_speaker_turns <= 5:
        speaker_familiarity_note = "你们刚认识不久，还不太熟"
    elif prior_speaker_turns <= 20:
        speaker_familiarity_note = "你们平时在群里偶尔会聊上几句"
    else:
        speaker_familiarity_note = "你们在群里挺聊得来的，算熟人了"
    return group_context, speaker_familiarity_note
