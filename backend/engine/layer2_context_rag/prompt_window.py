"""Project the public thread for generation without changing the reader's indices."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from backend.engine.layer1_perception.group_focus import GroupFocus
from backend.engine.layer1_perception.group_thread import select_group_thread
from backend.engine.layer2_context_rag.context_limits import choose_context_limit
from backend.engine.layer2_context_rag.group_attribution import attribute_group
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import GroupContext, ReplyPlan, RetrievalPlan


@dataclass
class PromptWindow:
    group: GroupContext | None
    limit: int
    tier: str
    source: list[int] = field(default_factory=list)
    corrections: list[int] = field(default_factory=list)
    ambiguous: bool = False

    def record(self, delivered: list[int]) -> dict[str, object]:
        """Restore original, scope-relative indices for focus checks and retries."""
        delivered[:] = [self.source[i] for i in delivered]
        return {
            "tier": self.tier, "limit": self.limit, "selected": len(self.source),
            "delivered": delivered.copy(), "corrections": self.corrections,
            "corrections_kept": [i for i in self.corrections if i in delivered],
            "ambiguous_target": self.ambiguous,
        }


def project_window(
    cfg: RuntimeConfig, question: str, group: GroupContext | None, now: datetime, *,
    plan: ReplyPlan, focus: GroupFocus, reader: RetrievalPlan | None, override: int | None,
    long_form: bool, image_count: int, deep_private: bool,
) -> PromptWindow:
    indices: list[int] = []
    corrections: list[int] = []
    ambiguous = complex_turn = False
    in_room = group is not None and group.mode == "group"
    review = focus.summary or bool(re.search(cfg.gates.group_thread_summary, question))
    if group is not None and not in_room:
        group = group.model_copy(update={"recent_messages": []})
    if group is not None and in_room:
        rows = group.recent_messages
        # Reader links refer to this public view, not to indices in the shorter generation window.
        links = reader.links if reader else []
        preferred = list(dict.fromkeys([*links, *plan.preferred_history]))
        thread = select_group_thread(
            question, group, now, cfg, preferred=preferred,
            summary=bool(review or focus.scope.match or focus.time_topic),
        )
        indices = thread.indices
        position = {idx: pos for pos, idx in enumerate(indices)}
        corrections = [idx for idx in thread.corrections if idx in position]
        ambiguous = thread.ambiguous or focus.scope.match == "ambiguous"
        priority = dict.fromkeys([*thread.priority, *preferred])
        plan.preferred_history = [position[idx] for idx in priority if idx in position]
        view = group.model_copy(update={"recent_messages": [rows[idx] for idx in indices]})
        group = attribute_group(view, correction_indices=[position[i] for i in corrections])
        if ambiguous:
            plan.cues.append("对话对象有歧义，别猜具体是谁。有人指出你认错对象时先认错，需要时只确认一句。")
        if corrections or focus.correction:
            plan.cues.append("同一人的同一件事以其最新更正为准，保留没改的细节。引用、转述和你的猜测不能替别人改口。")
        complex_turn = bool(
            thread.complex_turn or corrections or focus.correction or ambiguous
            or group.mentioned_ids or group.interaction_target or group.reply_to_message_id
            or group.reply_to_excerpt or focus.scope.match
            or (reader and reader.intent == "correction")
            or any(rows[i].speaker_id != group.speaker_id and not rows[i].is_self
                   for i in links if i in position)
        )
    limit, tier = choose_context_limit(
        cfg, override=override, long_form=long_form,
        summary=review,
        complex_group=complex_turn, deep_private=not in_room and deep_private, image_count=image_count,
    )
    return PromptWindow(group, limit, tier, indices, corrections, ambiguous)
