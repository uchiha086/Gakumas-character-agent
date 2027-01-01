"""Keep a weak image reaction or explicit visual correction within its speaker boundary."""
import re

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import GroupContext


def image_scope(
    group_context: GroupContext | None, fresh_image: bool, quote_context: bool, typed_question: str, cfg: RuntimeConfig,
) -> tuple[bool, GroupContext | None]:
    opt49 = cfg.pipeline.understanding
    isolated_image = bool(
        opt49.room_focus and group_context and fresh_image and not quote_context
        and not group_context.reply_to_message_id and not group_context.mentioned_ids
        and re.fullmatch(cfg.gates.image_reaction, typed_question.strip())
        and (not group_context.recent_messages or group_context.recent_messages[-1].is_bot
             or group_context.recent_messages[-1].speaker_id != group_context.speaker_id)
    )
    if (opt49.room_focus and group_context and group_context.speaker_id
            and not quote_context and not group_context.reply_to_message_id
            and not group_context.mentioned_ids and not group_context.mentioned_names
            and re.search(cfg.gates.image_correction, typed_question)):
        peers = [m for m in group_context.recent_messages if not m.is_self]
        if peers and peers[-1].speaker_id == group_context.speaker_id and not peers[-1].is_bot:
            group_context = group_context.model_copy(update={
                "recent_messages": [m for m in group_context.recent_messages
                                    if m.speaker_id == group_context.speaker_id or m.is_self],
                "recent_images": [im for im in group_context.recent_images
                                  if im.speaker_id == group_context.speaker_id],
            })
    return isolated_image, group_context
