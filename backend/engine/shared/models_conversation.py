"""Conversation understanding, group-chat, speaker-policy, and bubble DTOs."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from backend.engine.shared.models_canon import (
    CanonEpisode,
    RelationshipStage,
    utc_now,
)


class TopicContext(BaseModel):
    topic: str = ""
    domain: str = ""
    inherited: bool = False
    preferred: list[int] = Field(default_factory=list)
    history: list[str] = Field(default_factory=list)
    prior_claim: str = ""
    active: int = 0


class RetrievalPlan(BaseModel, extra="forbid"):
    intent: Literal["chat", "public", "canon", "correction", "followup", "image", "clarify", "memory"]
    topic: str = Field(default="", max_length=48)
    query: str = Field(default="", max_length=96)
    terms: list[str] = Field(default_factory=list, max_length=6)
    participation: Literal["silent", "react", "engage"] = "silent"
    confidence: Literal["high", "medium", "low"] = "low"
    links: list[int] = Field(default_factory=list, max_length=6)


class ConversationUnderstanding(BaseModel):
    status: str = "skipped"
    elapsed_ms: int = 0
    topic: str = ""
    plan: RetrievalPlan | None = None
    usage: dict[str, int] = Field(default_factory=dict)


class EvidenceAssessment(BaseModel):
    coverage: str = "unknown"
    source: str = ""
    conflict: bool = False
    expected: Literal["won", "lost", ""] = ""


class EventIndexEntry(BaseModel, extra="forbid"):
    route: str = ""
    result: Literal["won", "lost", "unknown", ""] = ""
    domain: str = ""
    season: str = ""
    roles: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    key: str = Field(min_length=1)
    participants: list[str] = Field(min_length=1)
    triggers: list[str] = Field(min_length=1)
    exclude: list[str] = Field(default_factory=list)
    # Source IDs only. Never store a second version of the plot here.
    outcome: str
    cause: str
    process: list[str] = Field(default_factory=list)


class BehaviorRule(BaseModel, extra="forbid"):
    context: Literal["", "shopping"] = ""
    triggers: list[str] = Field(min_length=1)
    reaction: str = Field(min_length=1, max_length=120)


class ConversationProfile(BaseModel, extra="forbid"):
    perspective: str = ""
    work: str = ""
    alternate_routes: dict[str, list[str]] = Field(default_factory=dict)
    character_id: str
    events: list[EventIndexEntry] = Field(default_factory=list)
    behaviors: list[BehaviorRule] = Field(default_factory=list)


class ImageEvidence(BaseModel):
    """One adapter attachment or a scoped reference, never a signed URL."""

    origin: Literal["current", "quote", "recent"] = "current"
    visual: str = ""
    research: str = ""
    comparison: str = ""
    reference_id: str = ""


class FactDecision(BaseModel):
    focus: list[str] = Field(default_factory=list)
    candidates: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    sources: dict[str, list[str]] = Field(default_factory=dict)
    identity: Literal["none", "unresolved", "tentative", "disputed"] = "none"
    work_aliases: list[str] = Field(default_factory=list)
    member_aliases: list[str] = Field(default_factory=list)
    other_works: list[str] = Field(default_factory=list)


class ConversationState(BaseModel):
    intent: str = "ordinary"
    semantic_score: float = 0
    referential: bool = False
    ambiguous: bool = False
    pending: bool = False
    repeated_hedge: bool = False
    focus: list[str] = Field(default_factory=list)
    supplement: bool = False
    shopping: bool = False
    topic: str = ""
    followup: bool = False
    correction: bool = False
    repeated: list[str] = Field(default_factory=list)
    repeated_question: bool = False
    repeated_multiline: bool = False


class EventEvidence(BaseModel):
    route: str = ""
    result: str = ""
    key: str
    required_ids: list[str]
    episodes: list[CanonEpisode]


class ReplyPlan(BaseModel):
    interpretation: str = ""
    preferred_history: list[int] = Field(default_factory=list)
    expected_result: str = ""
    mode: Literal["ordinary", "recheck", "recall", "brief", "continue"] = "ordinary"
    cues: list[str] = Field(default_factory=list)
    required_ids: list[str] = Field(default_factory=list)


class GroupMessageItem(BaseModel):
    speaker_id: str = ""
    speaker_name: str
    content: str
    timestamp: str = ""
    reply_to_speaker: str = ""
    is_bot: bool = False
    message_id: str = ""
    authored_by_self: bool | None = None

    @property
    def is_self(self) -> bool:
        # Older stored turns use bot:<character> or bot. An external bot has a QQ id.
        if self.authored_by_self is not None:
            return self.authored_by_self
        return self.is_bot and (self.speaker_id in ("", "bot") or self.speaker_id.startswith("bot:"))


class GroupImageItem(BaseModel):
    image_id: str = ""
    msg_id: str = ""
    speaker_id: str = ""
    speaker_name: str = ""
    caption: str = ""
    entities: list[str] = Field(default_factory=list)
    timestamp: str = ""
    origin: str = "message"
    url: str = ""


class GroupContext(BaseModel):
    mode: Literal["dm", "group"] = "dm"
    group_name: str = ""
    speaker_id: str = ""
    speaker_name: str = ""
    reply_to_speaker: str = ""
    mentioned_names: list[str] = Field(default_factory=list)
    mentioned_bot: bool = False
    force_reply: bool = False
    sampled: bool = False
    recent_messages: list[GroupMessageItem] = Field(default_factory=list)
    recent_images: list[GroupImageItem] = Field(default_factory=list)
    image_reference_missing: bool = False
    trigger_message_id: str = ""
    reply_to_message_id: str = ""
    reply_to_is_bot: bool = False
    reply_to_excerpt: str = ""
    chat_mode: Literal["", "quiet", "normal", "active"] = ""
    playful_mode: bool = False
    fact_check_mode: bool = False
    group_scope: str = ""

    @property
    def memory_owner(self) -> str:
        if self.mode != "group":
            return "default"
        value = self.speaker_id.strip()
        if value and value not in {"default", "*", "anonymous:"} and not value.startswith("name:"):
            return value
        return "name:" + self.speaker_name.strip() if self.speaker_name.strip() else "anonymous:"


class GroupPublicMemory(BaseModel):
    """Public group-chat fact shared by everyone in one character's group scope.

    Never contains private DM facts, private profile slots, or relationship-stage
    deltas; it is retrieved as a scoped, low-trust reference for group replies.
    """

    id: str = ""
    character_id: str = ""
    group_scope: str = ""
    content: str
    category: str = "group_fact"
    confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    keywords: list[str] = Field(default_factory=list)
    source_message_ids: list[str] = Field(default_factory=list)
    source_speaker_ids: list[str] = Field(default_factory=list)
    mention_count: int = Field(default=1, ge=1)
    active: bool = True
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime | None = None
    dedup_key: str = ""

    def effective_confidence(self, now: datetime | None = None, decay_per_day: float = 0.015) -> float:
        reference = now or utc_now()
        age_days = max(0.0, (reference - self.updated_at).total_seconds() / 86400.0)
        return max(0.0, self.confidence - max(0.0, decay_per_day) * age_days)

    def is_expired(self, now: datetime | None = None) -> bool:
        return self.expires_at is not None and (now or utc_now()) >= self.expires_at


class SpeakerPolicy(BaseModel):
    """Character-agnostic speaker identity & relationship progression lock."""

    is_owner: bool = True
    role_label: str = ""
    role_title: str = "制作人"
    role_directive: str = ""
    lock_relationship: bool = False
    max_affection: float | None = None
    max_stage: RelationshipStage | None = None
    allow_new_milestones: bool = True
    allow_flag_updates: bool = True
    allow_long_term_memory: bool = True


class WillingnessDecision(BaseModel):
    @property
    def participation(self) -> Literal["silent", "react", "engage"]:
        if not self.should_reply:
            return "silent"
        return "react" if self.reason.startswith("organic:") else "engage"

    should_reply: bool
    score: float
    reason: str
    addressee_speaker: str = ""
    reply_message_id: str = ""


class OutputBubble(BaseModel):
    text: str
    delay_ms: int = 0

