"""Turn-scoped post-generation pass-through (never withholds, strips, or replaces model prose)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from backend.engine.layer1_perception.group_focus import GroupFocus
from backend.engine.layer4_post_gate.answer_review import AnswerReview
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import ConversationState, EvidenceLedger


@dataclass
class ReplyReview:
    cfg: RuntimeConfig
    ledger: EvidenceLedger
    state: ConversationState
    answer: AnswerReview
    focus: GroupFocus
    kept: list[int]
    active: bool = True
    group_quote: str | None = None
    observation: str = ""
    trusted: str = ""
    expected: str = ""
    prior_claim: str = ""
    clarify: bool = False
    private_deliverable: bool = False
    work_task: str = ""
    work_title: str = ""
    work_resumed: bool = False
    guard_scene: bool = False
    acting: bool = False
    song_link: str = ""
    hits: list[str] = field(default_factory=list, init=False)
    observations: list[str] = field(default_factory=list, init=False)
    decision: Literal["pass", "observe", "repair", "replace", "hard"] = field(default="pass", init=False)
    elapsed_ns: int = field(default=0, init=False)

    @property
    def check_stream(self) -> bool:
        return False

    def withhold(self, text: str) -> bool:
        return False

    def empty_song_reply(self) -> str:
        return ""

    def finish(self, draft: str) -> str:
        self.decision = "pass"
        return draft
