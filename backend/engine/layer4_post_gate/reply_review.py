"""Keep ordinary prose untouched. Public claims may opt in to local review."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from backend.engine.layer1_perception.group_focus import GroupFocus
from backend.engine.layer4_post_gate.answer_review import AnswerReview
from backend.engine.layer4_post_gate.web_review import WebVerifier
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
    pending_media: bool = False
    media_return: bool = False
    media_status: bool = False
    verifier: WebVerifier | None = None
    hits: list[str] = field(default_factory=list, init=False)
    observations: list[str] = field(default_factory=list, init=False)
    decision: Literal["pass", "observe", "repair", "replace", "hard"] = field(default="pass", init=False)
    elapsed_ns: int = field(default=0, init=False)

    @property
    def check_stream(self) -> bool:
        return self.pending_media or bool(self.verifier and self.verifier.enforcing)

    def withhold(self, text: str) -> bool:
        return self.pending_media or bool(self.verifier and self.verifier.sensitive(text))

    def empty_song_reply(self) -> str:
        return ""

    def finish(self, draft: str) -> str:
        self.decision = "pass"
        if self.pending_media and re.search(self.cfg.gates.media_ack, draft):
            self.hits.append("media:missing_receipt")
            self.decision = "replace"
            if self.media_return:
                return "这次没能把原图发回来。拿别的图顶替可不行吧。"
            if self.media_status:
                return "还不能说存好了。万一弄丢了，我可赔不起你那张呀。"
            return "我还没存好呢，你先留着原图呀。"
        if self.verifier:
            text, issues, elapsed = self.verifier.finish(draft)
            self.elapsed_ns += elapsed
            if issues and self.verifier.enforcing and text != draft:
                self.hits.extend("web:" + code for code in issues)
                self.decision = "repair"
            elif issues and self.verifier.support.active:
                self.observations.extend("web:" + code for code in issues)
                self.decision = "observe"
            return text
        return draft
