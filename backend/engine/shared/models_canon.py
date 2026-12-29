"""Character, canon, world-canon, style, and voice DTOs (re-exported by shared.models)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, PrivateAttr, model_validator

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
    # Runtime-only sidecar. Never part of the static prompt, editable card, or group cues.
    _private_registers: tuple[str, str] | None = PrivateAttr(default=None)

    def private_cue(self, library: str, *, verified: bool) -> str:
        if library == "profile" and self._private_registers is not None:
            return self._private_registers[int(verified)]
        return self.owner_private_register.strip() if verified else ""

    tone: str
    catchphrases: list[str]
    first_person_pronoun: str = ""
    user_address_forms: list[str] = Field(default_factory=list)
    stage_address_forms: dict[str, str] = Field(default_factory=dict)
    response_length_guideline: str
    use_action_narration: bool = False
    reaction_cues: dict[str, str] = Field(default_factory=dict)
    group_register: str = ""
    owner_private_register: str = Field(default="", max_length=240, pattern=r"^[^<>\r\n]*$")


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


class SongIndexRef(BaseModel, extra="forbid"):
    artist: str = Field(min_length=1, max_length=80, pattern=r"^[^<>\r\n]+$")
    utaten_id: str = Field(pattern=r"^[1-9][0-9]{0,8}$")
    jlyric_id: str = Field(pattern=r"^a[0-9a-f]{6}$")


class CharacterCard(BaseModel):
    song_index: SongIndexRef | None = None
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
    audience: Literal["legacy", "public", "private", "owner_private"] = "legacy"
    direction: Literal["neutral", "to_character", "to_speaker", "mutual"] = "neutral"
    intent: str = ""
    review: Literal["keep", "rewrite", "disable", "restrict", "new", ""] = ""
    source_kind: Literal["legacy", "authored", "train_adaptation"] = "legacy"
    source_id: str = ""
    source_ref: str = ""
    episode_id: str = ""
    speaker: str = ""
    start_line: int | None = Field(default=None, ge=0)
    end_line: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_source(self) -> VoiceAnchor:
        source = (self.story_id, self.source_id, self.source_ref, self.episode_id, self.speaker)
        if self.source_kind == "train_adaptation":
            if (not all(source) or self.start_line is None or self.end_line is None
                    or self.end_line < self.start_line):
                raise ValueError("Train adaptations require source, episode, speaker and a valid line range")
        elif self.source_kind == "authored" and (
            any(source) or self.start_line is not None or self.end_line is not None
        ):
            raise ValueError("Authored examples cannot claim original source lines")
        return self


class VoiceAnchorsPack(BaseModel):
    _profile_pairs: list[VoiceAnchor] | None = PrivateAttr(default=None)
    version: str = "1.0.0"
    character_id: str = ""
    split_policy: Literal["train_only"] = "train_only"
    pairs: list[VoiceAnchor] = Field(default_factory=list)
    private_pairs: list[VoiceAnchor] = Field(default_factory=list, exclude=True)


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

