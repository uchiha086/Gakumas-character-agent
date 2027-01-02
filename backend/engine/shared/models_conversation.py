"""Conversation understanding, group-chat, speaker-policy, and bubble DTOs."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator

from backend.engine.shared.models_canon import (
    STAGE_ORDER,
    CanonEpisode,
    RelationshipStage,
    utc_now,
)
from backend.engine.shared.visual_text import CaptionParts, split_caption, split_sources

GroupTarget = Literal["self", "room", "other", "unknown"]


class TopicContext(BaseModel):
    visible_indices: list[int] = Field(default_factory=list)
    group_social: bool = False
    weak_fragment: bool = False
    everyday: bool = False
    image_share: bool = False
    quoted_line: int = -1
    topic: str = ""
    domain: str = ""
    inherited: bool = False
    preferred: list[int] = Field(default_factory=list)
    history: list[str] = Field(default_factory=list)
    prior_claim: str = ""
    active: int = 0


class RetrievalPlan(BaseModel, extra="forbid"):
    target: GroupTarget = "unknown"
    social_hold: Literal["", "no_invite", "directed", "sensitive", "closed", "repeat", "no_value", "uncertain"] = ""
    knowledge_gap: bool = False
    speech_act: Literal["", "other", "report", "echo", "continue", "clarify", "opinion", "mixed", "review"] = ""
    intent: Literal["chat", "public", "canon", "correction", "followup", "image", "clarify", "memory"]
    needs: list[Literal["canon", "memory", "web", "image"]] = Field(default_factory=list, max_length=4)
    search_kind: Literal["", "lyrics", "fact", "term", "current_event"] = ""
    search_keywords: list[str] = Field(default_factory=list, max_length=5)
    topic: str = Field(default="", max_length=48)
    query: str = Field(default="", max_length=96)
    terms: list[str] = Field(default_factory=list, max_length=6)
    participation: Literal["silent", "react", "engage"] = "silent"
    confidence: Literal["high", "medium", "low"] = "low"
    links: list[int] = Field(default_factory=list, max_length=6)


class ConversationUnderstanding(BaseModel):
    status: str = "skipped"
    elapsed_ms: int = 0
    resilience: dict[str, str | int | bool] = Field(default_factory=dict)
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


class GroupMotive(BaseModel, extra="forbid"):
    """A pack-authored reason to join a public discussion, never a reply template."""

    opportunities: list[Literal["open_question", "progress", "greeting", "everyday", "banter", "cheer"]] = Field(
        min_length=1, max_length=6
    )
    keywords: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=24)]] = Field(
        min_length=1, max_length=32
    )
    cue: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]

    @field_validator("cue")
    @classmethod
    def plain_text(cls, value: str) -> str:
        if "<" in value or ">" in value or len(value.splitlines()) != 1:
            raise ValueError("group motive cue must be a single line of plain text")
        return value


class ConversationProfile(BaseModel, extra="forbid"):
    perspective: str = ""
    work: str = ""
    alternate_routes: dict[str, list[str]] = Field(default_factory=dict)
    character_id: str
    events: list[EventIndexEntry] = Field(default_factory=list)
    behaviors: list[BehaviorRule] = Field(default_factory=list)
    motives: dict[str, GroupMotive] = Field(default_factory=dict, max_length=24)

    @field_validator("motives")
    @classmethod
    def valid_motive_ids(cls, values: dict[str, GroupMotive]) -> dict[str, GroupMotive]:
        if any(not key.isascii() or not key.isidentifier() or len(key) > 40 for key in values):
            raise ValueError("group motive IDs must be short ASCII identifiers")
        return values


class ImageEvidence(BaseModel):
    """One adapter attachment or a scoped reference, never a signed URL."""

    origin: Literal["current", "quote", "recent"] = "current"
    visual: str = ""
    research: str = ""
    research_status: str = "unknown"
    comparison: str = ""
    reference_id: str = ""

    @property
    def parts(self) -> CaptionParts:
        return split_caption(self.visual)

    @property
    def lookup(self) -> tuple[str, list[str]]:
        return split_sources(self.research)


class FactDecision(BaseModel):
    focus: list[str] = Field(default_factory=list)
    candidates: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    sources: dict[str, list[str]] = Field(default_factory=dict)
    identity: Literal["none", "unresolved", "tentative", "disputed"] = "none"
    work_aliases: list[str] = Field(default_factory=list)
    member_aliases: list[str] = Field(default_factory=list)
    other_works: list[str] = Field(default_factory=list)
    identity_question: bool = False
    excluded_images: list[int] = Field(default_factory=list)
    image_checks: list[list[str]] = Field(default_factory=list)
    visual_clues: list[str] = Field(default_factory=list)
    watermark_title: str = ""
    is_self_candidate: bool = False

    @property
    def local_candidate(self) -> str:
        """Only a single, uncontested local comparison can support a tentative name."""
        if (self.identity == "tentative" and not self.conflicts and not self.excluded_images
                and len(self.image_checks) == len(self.candidates) == 1
                and self.sources.get("visual_comparison") == self.candidates):
            return self.candidates[0]
        return ""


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
    fact_cues: list[str] = Field(default_factory=list)
    cues: list[str] = Field(default_factory=list)
    required_ids: list[str] = Field(default_factory=list)


class GroupMessageItem(BaseModel):
    # Room-local transport facts. Never serialize bystander IDs in historical mentions.
    addressed_ids: tuple[str, ...] = Field(default=(), exclude=True)
    addressed_self: bool = Field(default=False, exclude=True)
    speaker_id: str = ""
    speaker_name: str
    content: str
    timestamp: str = ""
    reply_to_speaker: str = ""
    is_bot: bool = False
    message_id: str = ""
    msg_idx: str = ""
    authored_by_self: bool | None = None
    source: Literal["live", "delivered", "backfill"] = "live"
    origin_id: str = ""
    reply_to_message_id: str = ""
    event_key: str = ""

    def matches_reference(self, key: str) -> bool:
        """QQ references can use either the message ID or the room-scoped scene index."""
        return bool(key and self.source != "backfill" and key in (self.message_id, self.msg_idx))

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


class GroupSocial(BaseModel, extra="forbid"):
    """Transient addressing hints. A speaker's identity and policy never come from here."""

    target: GroupTarget = "unknown"
    reason: str = ""
    anchor: int = Field(default=-1, ge=-1)
    motive: str = ""
    priority: bool = False


class GroupContext(BaseModel):
    mode: Literal["dm", "group"] = "dm"
    group_name: str = ""
    speaker_id: str = ""
    speaker_name: str = ""
    reply_to_speaker: str = ""
    interaction_target: str = ""  # Verified addressee of a direct request, never the memory owner.
    mentioned_names: list[str] = Field(default_factory=list)
    mentioned_ids: list[str] = Field(default_factory=list)
    mentioned_map: dict[str, str] = Field(default_factory=dict)
    mentioned_bot: bool = False
    force_reply: bool = False
    sampled: bool = False
    recent_messages: list[GroupMessageItem] = Field(default_factory=list)
    recent_images: list[GroupImageItem] = Field(default_factory=list)
    image_reference_missing: bool = False
    trigger_message_id: str = ""
    trigger_timestamp: str = ""
    reply_to_message_id: str = ""
    reply_to_is_bot: bool = False
    reply_to_excerpt: str = ""
    chat_mode: Literal["", "quiet", "normal", "active"] = ""
    playful_mode: bool = False
    fact_check_mode: bool = False
    group_scope: str = ""
    social: GroupSocial | None = None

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
    shared_relationship_read_only: bool = False

    def relationship_view(
        self, affection: float, stage: RelationshipStage,
    ) -> tuple[float, RelationshipStage]:
        """Cap the speaker's view without writing their ceiling onto a shared room."""
        if self.max_affection is not None:
            affection = min(affection, self.max_affection)
        if self.max_stage is not None and STAGE_ORDER.index(stage) > STAGE_ORDER.index(self.max_stage):
            stage = self.max_stage
        return affection, stage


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

