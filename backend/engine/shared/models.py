"""Pydantic v2 DTOs aligned with schemas/*.schema.json (v2.1)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

RelationshipStage = Literal["stranger", "acquaintance", "friend", "close", "intimate"]
ExecutionPath = Literal["fast_path", "deep_inline", "deep_tool"]
Continuity = Literal[
    "game_main", "manga_gold_rush", "four_koma", "collab", "spinoff"
]
WorldEntityType = Literal[
    "person", "organization", "school", "place", "unit", "term", "event", "media", "work"
]
WorldFactLayer = Literal["world_rule", "entity_bio", "profile_stat", "private_event"]
KnowledgeFamiliarity = Literal[
    "self", "close", "familiar", "public_only", "heard_only", "unfamiliar"
]
STAGE_ORDER: tuple[RelationshipStage, ...] = (
    "stranger",
    "acquaintance",
    "friend",
    "close",
    "intimate",
)


def utc_now() -> datetime:
    return datetime.now(UTC)


class CharacterIdentity(BaseModel):
    summary: str
    background: str
    personality_traits: list[str]
    relationship_to_user: str = ""
    world_setting_brief: str = ""


class SpeechStyle(BaseModel):
    tone: str
    catchphrases: list[str]
    first_person_pronoun: str = ""
    user_address_forms: list[str] = Field(default_factory=list)
    stage_address_forms: dict[str, str] = Field(default_factory=dict)
    response_length_guideline: str
    use_action_narration: bool = False
    group_register: str = ""


class FewShotExample(BaseModel):
    scenario: str
    user: str
    inner_monologue: str | None = None
    assistant: str


class CharacterTaboos(BaseModel):
    never_say: list[str]
    ooc_behaviors: list[str]
    deflection_style: str
    post_gate_whitelist: list[str] = Field(default_factory=list)


class VoiceContrast(BaseModel):
    user: str
    bad: str
    good: str


class SamplingOverrides(BaseModel):
    temperature: float | None = None
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    max_tokens: int | None = None


class CharacterCard(BaseModel):
    id: str
    name: str
    version: str = "2.1.0"
    output_language: Literal["zh", "en", "ja"] = "zh"
    source_culture: str = "ja"
    default_mood: str = "neutral"
    identity: CharacterIdentity
    speech_style: SpeechStyle
    few_shot_examples: list[FewShotExample]
    taboos: CharacterTaboos
    expressions: list[str]
    fallback_lines: list[str]
    moderation_fallback_lines: list[str] = Field(default_factory=list)
    sampling_overrides: SamplingOverrides | None = None
    voice_contrasts: list[VoiceContrast] = Field(default_factory=list)


class VoiceAnchor(BaseModel):
    id: str
    social_act: str
    other: str
    reply: str
    trigger_keywords: list[str] = Field(default_factory=list)
    story_id: str = ""
    enabled: bool = True


class VoiceAnchorsPack(BaseModel):
    version: str = "1.0.0"
    character_id: str = ""
    split_policy: Literal["train_only"] = "train_only"
    pairs: list[VoiceAnchor] = Field(default_factory=list)


class LorebookEntry(BaseModel):
    id: str
    title: str
    triggers: list[str]
    content: str
    priority: int = 50
    min_relationship_stage: RelationshipStage = "stranger"
    required_flags: list[str] = Field(default_factory=list)
    enabled: bool = True
    continuity: Continuity = "game_main"
    secondary_triggers: list[str] = Field(default_factory=list)
    exclude_triggers: list[str] = Field(default_factory=list)
    scan_depth: int = Field(default=0, ge=0, le=8)
    vectorized: bool = False
    story_refs: list[str] = Field(default_factory=list)
    self_profile_only: bool = False


class Lorebook(BaseModel):
    lorebook_version: str = "2.1.0"
    entries: list[LorebookEntry] = Field(default_factory=list)


class AddressForms(BaseModel):
    self_calls_other: str = ""
    other_calls_self: str = ""


class RelationshipEntry(BaseModel):
    id: str
    target_name: str
    aliases: list[str] = Field(default_factory=list)
    signature_phrases: list[str] = Field(default_factory=list)
    signature_reaction: str = ""
    affiliation: str = ""
    relation_type: str = ""
    address_forms: AddressForms = Field(default_factory=AddressForms)
    how_met_or_interacted: str = ""
    explicit_boundaries: list[str] = Field(default_factory=list)
    attitude_and_vibe: str = ""
    key_shared_moments: list[str] = Field(default_factory=list)
    source_story_ids: list[str] = Field(default_factory=list)
    min_relationship_stage: RelationshipStage = "stranger"
    required_flags: list[str] = Field(default_factory=list)
    priority: int = 50
    split: Literal["train", "dev", "blind"] = "train"
    enabled: bool = True


class RelationshipsPack(BaseModel):
    version: str = "1.0.0"
    character_id: str = ""
    split_policy: Literal["train_only", "train_dev", "all"] = "train_only"
    entries: list[RelationshipEntry] = Field(default_factory=list)


class CanonEpisode(BaseModel):
    id: str
    story_id: str
    story_category: str
    title: str
    summary: str
    participants: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    emotional_arc: str = ""
    min_relationship_stage: RelationshipStage = "stranger"
    required_flags: list[str] = Field(default_factory=list)
    priority: int = 50
    split: Literal["train", "dev", "blind"] = "train"
    enabled: bool = True
    arc_path: str = ""
    episode_kind: Literal["episode", "macro"] = "episode"
    recall_hint: str = ""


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


class CanonEpisodesPack(BaseModel):
    version: str = "1.0.0"
    character_id: str = ""
    split_policy: Literal["train_only", "train_dev", "all"] = "train_only"
    episodes: list[CanonEpisode] = Field(default_factory=list)


class CanonDialogueTurn(BaseModel):
    line_index: int = Field(ge=1)
    speaker: str
    jp_text: str
    zh_ref: str | None = None


class CanonScene(BaseModel):
    """A contiguous multi-turn scene excerpt linked to one canon episode."""

    id: str
    story_id: str
    episode_id: str
    story_category: str = ""
    title: str = ""
    topics: list[str] = Field(default_factory=list)
    topic_labels: list[str] = Field(default_factory=list)
    context_keywords: list[str] = Field(default_factory=list)
    co_speakers: list[str] = Field(default_factory=list)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    turns: list[CanonDialogueTurn] = Field(default_factory=list)
    source_ref: str = ""
    min_relationship_stage: RelationshipStage = "stranger"
    required_flags: list[str] = Field(default_factory=list)
    priority: int = 50
    split: Literal["train", "dev", "blind"] = "train"
    enabled: bool = True


class CanonScenesPack(BaseModel):
    version: str = "1.0.0"
    character_id: str = ""
    split_policy: Literal["train_only", "train_dev", "all"] = "train_only"
    scenes: list[CanonScene] = Field(default_factory=list)


class CanonSceneHit(BaseModel):
    """A retrieved scene excerpt with its injected (possibly trimmed) turns."""

    scene_id: str
    episode_id: str
    story_id: str
    title: str = ""
    start_line: int = 0
    end_line: int = 0
    topics: list[str] = Field(default_factory=list)
    turns: list[CanonDialogueTurn] = Field(default_factory=list)
    score: float = 0.0


class CanonLineHit(BaseModel):
    """A concise raw-line quote match shown when no full scene was injected."""

    line_id: str
    scene_id: str
    episode_id: str
    story_id: str
    title: str = ""
    speaker: str
    jp_text: str
    zh_ref: str | None = None
    line_index: int
    score: float = 0.0


class CanonHitTrace(BaseModel):
    episode_id: str
    story_id: str
    title: str
    raw_cosine: float
    lexical_rank: int | None = None
    score: float


class WorldEntity(BaseModel):
    id: str
    entity_type: WorldEntityType
    name_ja: str
    name_zh: str
    aliases: list[str] = Field(default_factory=list)
    character_id: str = ""
    code: str = ""
    speaker_names: list[str] = Field(default_factory=list)
    profile_url: str = ""
    summary_zh: str = ""


class WorldFact(BaseModel):
    id: str
    subject_entity_id: str
    predicate: str
    fact_text: str
    fact_layer: WorldFactLayer
    keywords: list[str] = Field(default_factory=list)
    continuity: Continuity = "game_main"
    time_scope: str = ""
    evidence_quote: str = ""
    source_refs: list[str] = Field(default_factory=list)
    verification_status: Literal["verified", "derived_from_canon"] = "verified"
    priority: int = 50
    enabled: bool = True


class EntityRelation(BaseModel):
    id: str
    subject_entity_id: str
    predicate: str
    object_entity_id: str
    fact_text: str
    continuity: Continuity = "game_main"
    time_scope: str = ""
    source_refs: list[str] = Field(default_factory=list)
    priority: int = 50
    enabled: bool = True


class WorldCanonEvent(BaseModel):
    id: str
    story_id: str
    title: str
    story_category: str
    arc: str = ""
    summary: str
    speaker_names: list[str] = Field(default_factory=list)
    participant_entity_ids: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    continuity: Continuity = "game_main"
    publicly_announced: bool = False
    split: Literal["train", "dev", "blind"] = "train"
    priority: int = 50
    enabled: bool = True


class WorldCanonPack(BaseModel):
    work_aliases: list[str] = Field(default_factory=list)
    work_members: list[str] = Field(default_factory=list)
    other_works: list[str] = Field(default_factory=list)
    version: str = "1.0.0"
    split_policy: Literal["train_only", "train_dev", "all"] = "all"
    default_continuity: Continuity = "game_main"
    entities: list[WorldEntity] = Field(default_factory=list)
    facts: list[WorldFact] = Field(default_factory=list)
    relations: list[EntityRelation] = Field(default_factory=list)
    events: list[WorldCanonEvent] = Field(default_factory=list)


class EntityKnowledgeView(BaseModel):
    entity_id: str
    familiarity: KnowledgeFamiliarity = "public_only"
    relation_summary: str = ""
    allow_profile_stat: bool = True


class CharacterKnowledgeView(BaseModel):
    version: str = "1.0.0"
    character_id: str = ""
    self_entity_id: str = ""
    split_policy: Literal["train_only", "train_dev", "all"] = "train_only"
    experienced_story_ids: list[str] = Field(default_factory=list)
    public_known_story_ids: list[str] = Field(default_factory=list)
    entity_views: list[EntityKnowledgeView] = Field(default_factory=list)


class WorldFactTrace(BaseModel):
    fact_id: str
    title: str = ""
    score: float = 0.0


class WorldCanonSelection(BaseModel):
    facts: list[WorldFact] = Field(default_factory=list)
    relations: list[EntityRelation] = Field(default_factory=list)
    events: list[WorldCanonEvent] = Field(default_factory=list)
    context_entities: list[WorldEntity] = Field(default_factory=list)
    fact_labels: dict[str, str] = Field(default_factory=dict)
    event_labels: dict[str, str] = Field(default_factory=dict)
    entity_labels: dict[str, str] = Field(default_factory=dict)
    traces: list[WorldFactTrace] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not (self.facts or self.relations or self.events or self.context_entities)


class StyleExemplar(BaseModel):
    id: str
    story_id: str
    mood_gear: str = "casual_banter"
    situation: str
    trigger_keywords: list[str] = Field(default_factory=list)
    jp_source: str = ""
    zh_exemplar: str
    split: Literal["train", "dev", "blind"] = "train"
    enabled: bool = True


class StyleExemplarsPack(BaseModel):
    version: str = "1.0.0"
    character_id: str = ""
    split_policy: Literal["train_only", "train_dev", "all"] = "train_only"
    exemplars: list[StyleExemplar] = Field(default_factory=list)


class StyleHitTrace(BaseModel):
    exemplar_id: str
    story_id: str
    mood_gear: str
    raw_cosine: float
    lexical_rank: int | None = None
    score: float


class VoiceDialoguePair(BaseModel):
    other: str
    reply: str
    jp_ref: str = ""
    story_id: str = ""


class ContrastiveExample(BaseModel):
    bad_ai: str
    good_character: str
    why: str


class AudienceRegister(BaseModel):
    line_count: int = 0
    median_chars: float = 20.0
    style_cue: str = ""
    sample_endings: list[str] = Field(default_factory=list)
    match_speaker_keywords: list[str] = Field(default_factory=list)
    match_relation_keywords: list[str] = Field(default_factory=list)


class VoiceFingerprint(BaseModel):
    char_length_p25: float = 15.0
    char_length_median: float = 21.0
    char_length_p75: float = 27.0
    short_burst_ratio: float = 0.35
    punctuation_rates: dict[str, float] = Field(default_factory=dict)
    core_voice_traits: list[str] = Field(default_factory=list)


class VoicePolicy(BaseModel):
    id: str
    label: str
    trigger_keywords: list[str] = Field(default_factory=list)
    situation_summary: str = ""
    audience_default: str = ""
    target_sentences: str = "1~2句短句"
    target_chars_range: list[int] = Field(default_factory=lambda: [8, 42])
    acting_beats: list[str] = Field(default_factory=list)
    sentence_patterns: list[str] = Field(default_factory=list)
    avoid_patterns: list[str] = Field(default_factory=list)
    dialogue_pairs: list[VoiceDialoguePair] = Field(default_factory=list)
    contrastive_examples: list[ContrastiveExample] = Field(default_factory=list)
    source_story_ids: list[str] = Field(default_factory=list)
    is_fallback: bool = False
    enabled: bool = True


class VoiceModelPack(BaseModel):
    version: str = "1.0.0"
    character_id: str = ""
    split_policy: Literal["train_only", "train_dev", "all"] = "train_only"
    corpus_stats: dict[str, int] = Field(default_factory=dict)
    voice_fingerprint: VoiceFingerprint = Field(default_factory=VoiceFingerprint)
    audience_registers: dict[str, AudienceRegister] = Field(default_factory=dict)
    policies: list[VoicePolicy] = Field(default_factory=list)
    global_anti_patterns: list[str] = Field(default_factory=list)
    source_story_ids: list[str] = Field(default_factory=list)


class VoiceGuidancePlan(BaseModel):
    policy: VoicePolicy
    audience_key: str = ""
    audience_cue: str = ""
    director_cue: str = ""
    demo_pairs: list[VoiceDialoguePair] = Field(default_factory=list)
    contrastive_examples: list[ContrastiveExample] = Field(default_factory=list)
    voice_fingerprint: VoiceFingerprint = Field(default_factory=VoiceFingerprint)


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


class SceneState(BaseModel):
    time_of_day: str = "afternoon"


class SocialProgress(BaseModel):
    trust: float = 0.0
    last_trust_change_at: datetime | None = None
    rewarded_turns: dict[str, int] = Field(default_factory=dict)


class AffectionGateMeta(BaseModel):
    by_speaker: dict[str, SocialProgress] = Field(default_factory=dict)
    recent_gain_in_window: float = 0.0
    window_started_at: datetime | None = None
    last_affection_change_at: datetime | None = None
    stage_unlocked_at: datetime | None = None


class CharacterState(BaseModel):
    character_id: str
    session_id: str
    state_version: int = 0
    active_window_start_turn: int = 0
    mood: str = "neutral"
    expression: str = "neutral"
    affection: float = 0.0
    relationship_stage: RelationshipStage = "stranger"
    scene: SceneState = Field(default_factory=SceneState)
    turn_count: int = 0
    rolling_summary: str = ""
    next_turn_anchor: str = ""
    next_turn_anchor_for_turn: int | None = None
    custom_flags: dict[str, Any] = Field(default_factory=dict)
    last_interaction_at: datetime | None = None
    affection_gate_meta: AffectionGateMeta = Field(default_factory=AffectionGateMeta)
    state_source_turn: int = 0
    updated_at: datetime | None = None


class TurnMessage(BaseModel):
    speaker_id: str = "default"
    turn_index: int
    role: Literal["user", "assistant"]
    content: str
    aborted: bool = False
    created_at: datetime = Field(default_factory=utc_now)


class MemorySnippet(BaseModel):
    memory_id: str
    content: str
    event_date: str | None = None
    raw_cosine: float = 0.0
    bm25_rank: int | None = None
    score: float = 0.0
    importance: float = 0.5
    created_at: datetime | None = None


MemoryScope = Literal["session", "character_global"]
EpisodicCategory = Literal[
    "user_profile", "shared_event", "promise", "preference", "emotional_milestone"
]
EpisodicSource = Literal["user_fact", "mutual_promise"]
EpisodicStatus = Literal["active", "consolidated", "expired", "forgotten", "superseded"]


class UserProfileSlot(BaseModel):
    speaker_id: str = "default"
    character_id: str
    session_id: str | None = None
    scope: MemoryScope = "session"
    key: str
    value: str
    confidence: float = 0.8
    updated_at: datetime = Field(default_factory=utc_now)
    source_turn: int = 0
    supersedes: str | None = None
    importance: float = 0.5
    canonical_key: str | None = None
    updated_source_turn: int = 0
    pinned: bool = False


class Milestone(BaseModel):
    speaker_id: str = "default"
    id: str
    character_id: str
    session_id: str | None = None
    scope: MemoryScope = "session"
    title: str
    summary: str
    trigger_turn: int = 0
    pinned: bool = True
    created_at: datetime = Field(default_factory=utc_now)


class EpisodicMemory(BaseModel):
    speaker_id: str = "default"
    id: str
    character_id: str
    session_id: str | None = None
    scope: MemoryScope = "session"
    content: str
    category: EpisodicCategory = "shared_event"
    source: EpisodicSource = "user_fact"
    event_date: str | None = None
    importance: float = 0.6
    mention_count: int = 1
    entities: list[str] = Field(default_factory=list)
    status: EpisodicStatus = "active"
    ttl_days: int | None = None
    consolidated_into_id: str | None = None
    superseded_by_id: str | None = None
    source_turn: int = 0
    created_at: datetime = Field(default_factory=utc_now)
    last_accessed_at: datetime = Field(default_factory=utc_now)

    def visible_to(self, speaker_id: str) -> bool:
        return (self.scope == "character_global" or self.speaker_id == speaker_id
                or (self.speaker_id == "*" and speaker_id != "default"))

    def expired_at(self, now: datetime) -> bool:
        return self.ttl_days is not None and now >= self.created_at + timedelta(days=self.ttl_days)


class RagHitTrace(BaseModel):
    memory_id: str
    raw_cosine: float
    bm25_rank: int | None = None
    score: float


class RagRetrievalMetrics(BaseModel):
    lorebook_hits: list[str] = Field(default_factory=list)
    relationship_hits: list[str] = Field(default_factory=list)
    bm25_hits: list[str] = Field(default_factory=list)
    embedding_top1_cosine: float = 0.0
    fusion_method: str = "rrf"
    episodic_hits: list[RagHitTrace] = Field(default_factory=list)
    dropped_below_threshold: int = 0
    canon_story_hits: list[CanonHitTrace] = Field(default_factory=list)
    canon_scene_hits: list[CanonSceneHit] = Field(default_factory=list)
    canon_line_hits: list[CanonLineHit] = Field(default_factory=list)
    world_canon_hits: list[WorldFactTrace] = Field(default_factory=list)
    style_exemplar_hits: list[StyleHitTrace] = Field(default_factory=list)
    voice_policy_id: str = ""
    style_rewritten: bool = False
    style_rewrite_error: str = ""
    canon_top_candidates: list[dict[str, Any]] = Field(default_factory=list)
    retrieval_status: dict[str, Any] = Field(default_factory=dict)


class TurnDebugOverrides(BaseModel):
    """Optional per-turn debug overrides. Defaults preserve normal production behavior."""

    read_episodic: bool = True
    read_profile: bool = True
    read_milestones: bool = True
    read_lorebook: bool = True
    read_canon: bool = True
    read_world: bool = True
    force_canon_ids: list[str] = Field(default_factory=list)
    exclude_canon_ids: list[str] = Field(default_factory=list)
    force_lore_ids: list[str] = Field(default_factory=list)
    exclude_memory_ids: list[str] = Field(default_factory=list)
    exclude_lore_ids: list[str] = Field(default_factory=list)
    dry_run_only: bool = False
    max_total_tokens_override: int | None = None
    temperature_override: float | None = None


class ProfileSlotUpdateProposal(BaseModel):
    evidence: str = ""
    key: str
    value: str
    confidence: float = 0.8
    supersedes: str | None = None
    importance: float = 0.5
    pinned: bool = False


class MilestoneProposal(BaseModel):
    evidence: str = ""
    title: str
    summary: str


class EpisodicMemoryProposal(BaseModel):
    evidence: str = ""
    content: str
    supersedes: str | None = None
    category: EpisodicCategory = "shared_event"
    source: EpisodicSource = "user_fact"
    event_date: str | None = None
    importance: float = 0.6
    ttl_days: int | None = 90
    entities: list[str] = Field(default_factory=list)


class StateProposal(BaseModel):
    interaction: str = ""
    reason: str = ""
    mood: str | None = None
    affection_delta: float = 0.0
    flag_updates: dict[str, Any] = Field(default_factory=dict)


class OocReviewProposal(BaseModel):
    ooc_detected: bool = False
    issues: list[str] = Field(default_factory=list)
    next_turn_anchor: str = ""


class ForgetProposal(BaseModel):
    target: str
    evidence: str = ""


class PostTurnAnalysisResult(BaseModel):
    profile_slot_updates: list[ProfileSlotUpdateProposal] = Field(default_factory=list)
    forget_profile_keys: list[ForgetProposal] = Field(default_factory=list)
    forget_memories: list[ForgetProposal] = Field(default_factory=list)
    new_milestones: list[MilestoneProposal] = Field(default_factory=list)
    new_episodic_memories: list[EpisodicMemoryProposal] = Field(default_factory=list)
    state_proposal: StateProposal = Field(default_factory=StateProposal)
    ooc_review: OocReviewProposal = Field(default_factory=OocReviewProposal)


class TimeDeltaInfo(BaseModel):
    elapsed_seconds: float = 0.0
    gap_bucket: str = "continuous"
    local_time_of_day: str = "afternoon"
    cross_day: bool = False
    mood_decayed_from: str | None = None


class PreGateResult(BaseModel):
    passed: bool
    sanitized_input: str
    triggered_rules: list[str] = Field(default_factory=list)
    deflect_in_character: bool = False
    truncated: bool = False
    too_long: bool = False


class RouterDecision(BaseModel):
    rag_query_rewrite: str = ""
    user_emotion: str = "neutral"
    fallback_reason: str = ""
    execution_path: ExecutionPath = "fast_path"
    intent: str = "casual_chat"
    escalated_by: str = "default"
    need_episodic_rag: bool = False
    need_lorebook: bool = True
    retrieval_profile: Literal["lite", "full"] = "lite"


class StreamingGateMetrics(BaseModel):
    thought_chars: int = 0
    expr_parsed: str | None = None
    expr_fallback_used: bool = False
    buffered_body_chars: int = 0
    flushed_clean: bool = True
    aborted_and_retried: bool = False
    post_flush_violation: bool = False
    replaced_output: str | None = None


class EvidenceLedger(BaseModel):
    """Deterministic per-turn evidence facts. Gate decisions and traces must use this, not prose."""

    has_image: bool = False
    image_ids: list[str] = Field(default_factory=list)
    images: list[ImageEvidence] = Field(default_factory=list)
    decision: FactDecision = Field(default_factory=FactDecision)
    image_descriptions: list[str] = Field(default_factory=list)
    has_quote: bool = False
    has_web_research: bool = False
    image_research_used: bool = False
    evidence_sources: list[str] = Field(default_factory=list)
    search_status: str = "not_requested"
    search_entity: str = ""

    @property
    def can_see_image(self) -> bool:
        return bool(self.has_image and self.image_descriptions)


class PostGateMetrics(BaseModel):
    passed: bool = True
    retries: int = 0
    filler_retries: int = 0
    violations: list[str] = Field(default_factory=list)
    used_fallback: bool = False
    used_moderation_fallback: bool = False
    evidence_gate_triggered: bool = False
    evidence_violations: list[str] = Field(default_factory=list)


class CacheMetrics(BaseModel):
    prompt_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    completion_tokens: int = 0


class LatencyMetrics(BaseModel):
    total: int = 0
    layer1: int = 0
    layer2: int = 0
    layer3: int = 0
    layer4_sync: int = 0
    raw_ttft_ms: int = 0
    visible_ttft_ms: int = 0
    ttft_breakdown: dict[str, int] = Field(default_factory=dict)
    prompt_token_breakdown: dict[str, int] = Field(default_factory=dict)
    search_latency_ms: int = 0
    search_turn_ttft_ms: int = 0

class ToolCall(BaseModel):
    name: str
    arguments: str


class AgentLoopTrace(BaseModel):
    rejection_reason: str = ""
    steps_taken: int = Field(default=0, ge=0, le=2)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    stop_reason: str = "disabled"


class SearchHit(BaseModel):
    title: str
    url: str
    snippet: str


class ResearchBrief(BaseModel):
    """Bounded result from an external web-research pre-pass (never injected into trusted canon)."""

    cache_hit: bool = False

    summary: str = ""
    sources: list[SearchHit] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    searched: bool = False
    tool_counts: dict[str, int] = Field(default_factory=dict)


class TurnTrace(BaseModel):
    group_context: GroupContext | None = None
    speaker_policy: SpeakerPolicy | None = None
    dry_run: bool = False
    audience_key: str = ""
    audience_cue: str = ""
    director_cue: str = ""
    search_status: str = "not_requested"
    search_mode: str = ""
    has_image: bool = False
    image_ids: list[str] = Field(default_factory=list)
    has_quote: bool = False
    has_web_research: bool = False
    image_research_used: bool = False
    evidence_sources: list[str] = Field(default_factory=list)
    build_id: str = ""
    config_hash: str = ""
    group_scope: str = ""
    search_reason: str = ""
    trimmed_items: list[str] = Field(default_factory=list)
    injected_context_counts: dict[str, int] = Field(default_factory=dict)
    injected_canon_ids: list[str] = Field(default_factory=list)
    injected_canon_scene_ids: list[str] = Field(default_factory=list)
    injected_canon_line_ids: list[str] = Field(default_factory=list)
    injected_world_fact_ids: list[str] = Field(default_factory=list)
    search_query_sent: str = ""
    search_sources: list[SearchHit] = Field(default_factory=list)
    memory_journal: bool = False
    trace_id: str
    session_id: str
    character_id: str
    turn_index: int
    timestamp: datetime = Field(default_factory=utc_now)
    user_input: str
    execution_path: ExecutionPath = "fast_path"
    aborted: bool = False
    state_snapshot: dict[str, Any] = Field(default_factory=dict)
    system_prompt_hash: str = ""
    history_turn_ids: list[int] = Field(default_factory=list)
    history_turns_dropped: int = 0
    ephemeral_tail: str = ""
    request_hash: str = ""
    dialogue_model: str = ""
    sampling: dict[str, float | int] = Field(default_factory=dict)
    agent_loop: AgentLoopTrace = Field(default_factory=AgentLoopTrace)
    time_delta: TimeDeltaInfo = Field(default_factory=TimeDeltaInfo)
    pre_gate: dict[str, Any] = Field(default_factory=dict)
    router_decision: dict[str, Any] = Field(default_factory=dict)
    lorebook_hits: list[str] = Field(default_factory=list)
    rag_retrieval: RagRetrievalMetrics = Field(default_factory=RagRetrievalMetrics)
    inner_monologue: str = ""
    streaming_buffer_gate: StreamingGateMetrics = Field(default_factory=StreamingGateMetrics)
    post_gate: PostGateMetrics = Field(default_factory=PostGateMetrics)
    state_gate: dict[str, Any] | None = None
    cache_metrics: CacheMetrics = Field(default_factory=CacheMetrics)
    final_output: str
    group_willingness: dict[str, Any] | None = None
    output_bubbles: list[OutputBubble] = Field(default_factory=list)
    latency_ms: LatencyMetrics = Field(default_factory=LatencyMetrics)


class LlmChunk(BaseModel):
    delta: str = ""
    usage: CacheMetrics | None = None


class StreamEvent(BaseModel):
    event: Literal[
        "stage_update",
        "thought_complete",
        "expression",
        "token",
        "gate_retry",
        "message_replace",
        "bubbles",
        "bubble_chunk",
        "bubble_end",
        "reply_skipped",
        "trace_complete",
        "error",
    ]
    data: dict[str, Any]


class SessionAsyncEvent(BaseModel):
    event_id: int
    session_id: str
    event: Literal["async_post_done", "eviction_done", "async_failed", "session_deleted"]
    data: dict[str, Any]
    created_at: datetime = Field(default_factory=utc_now)


class StateGateOutcome(BaseModel):
    limited_delta: float | None = None
    proposed_affection_delta: float
    applied_affection_delta: float
    affection_after: float
    clamped_reason: str | None = None
    stage_before: RelationshipStage
    stage_after: RelationshipStage
    demoted: bool = False
    exempt_hourly_cap: bool = False


class SessionSummary(BaseModel):
    session_id: str
    character_id: str
    turn_count: int = 0
    relationship_stage: RelationshipStage = "stranger"
    affection: float = 0.0
    mood: str = "neutral"
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
