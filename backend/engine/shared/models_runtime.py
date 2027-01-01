"""Runtime state, memory, RAG, analyzer proposal, trace, and streaming DTOs."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.engine.shared.models_canon import (
    CanonHitTrace,
    CanonLineHit,
    CanonSceneHit,
    ExecutionPath,
    RelationshipStage,
    StyleHitTrace,
    WorldFactTrace,
    utc_now,
)
from backend.engine.shared.models_conversation import (
    FactDecision,
    GroupContext,
    ImageEvidence,
    OutputBubble,
    SpeakerPolicy,
)
from backend.engine.shared.web_facts import WebAssessment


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
    image_topic: bool = False
    image_ids: list[str] = Field(default_factory=list)
    images: list[ImageEvidence] = Field(default_factory=list)
    delivered_image_candidates: list[str] = Field(default_factory=list)
    decision: FactDecision = Field(default_factory=FactDecision)
    image_descriptions: list[str] = Field(default_factory=list)
    has_quote: bool = False
    has_web_research: bool = False
    image_research_used: bool = False
    evidence_sources: list[str] = Field(default_factory=list)
    search_status: str = "not_requested"
    search_entity: str = ""
    web_searched: bool = False
    web_state: str = "not_requested"
    web_quality: str = "none"
    # Only the final prompt's evidence can support a claim. Never persist raw values.
    web_facts: WebAssessment | None = Field(default=None, exclude=True)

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
    decision: Literal["legacy", "pass", "observe", "repair", "replace", "hard"] = "legacy"
    observations: list[str] = Field(default_factory=list)
    review_ms: float = Field(default=0.0, ge=0)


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
    delivery_key: str = ""
    delivery_complete: bool = False
    delivery_phases: list[str] = Field(default_factory=list)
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
    image_research_available: bool = False
    image_research_delivered: bool = False
    image_research_delivered_ids: list[str] = Field(default_factory=list)
    image_research_drop_reason: str = ""
    image_candidate_count: int = 0
    image_candidate_mentioned: bool = False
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
