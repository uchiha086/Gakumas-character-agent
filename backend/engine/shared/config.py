"""Typed Pydantic v2 configuration models loaded from configs/*.yaml (SSOT, B7b)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr

from backend.engine.shared.config_gates import (
    FastPathEscalationTriggersConfig,
    GatesConfig,
    LowInfoSkipRulesConfig,
    PostGateRulesConfig,
    PreGateRulesConfig,
    ProfileSlotValidationRulesConfig,
)
from backend.engine.shared.config_rag import (
    CanonSceneRagConfig,
    CanonStoryRagConfig,
    ContextBudgetConfig,
    EpisodicRagConfig,
    EpisodicRagScoringWeights,
    GroupChatConfig,
    GroupChatSamplingConfig,
    GroupMemoryConfig,
    LorebookBudgetConfig,
    MilestonesBudgetConfig,
    OutputBubblesConfig,
    RelationshipsBudgetConfig,
    StyleExemplarRagConfig,
    UserProfileSlotsBudgetConfig,
    VoiceAnchorRagConfig,
    VoiceGuidanceConfig,
    WorldCanonRagConfig,
)
from backend.engine.shared.sticker_config import StickerConfig


class PipelineTargetsConfig(BaseModel):
    streaming_enabled: bool = True
    target_fast_path_ttft_ms: int = 1200
    target_deep_inline_ttft_ms: int = 1600
    target_deep_tool_ttft_ms: int = 4200


class LLMProviderConfig(BaseModel):
    # Runtime projection of the console's persisted provider selection.
    _opencode_only: bool = PrivateAttr(default=False)
    _original_slots: dict[str, str] = PrivateAttr(default_factory=dict)
    go_backup_model: str = "opencode-go/glm-5.3-flash"
    go_reader_seconds: float = Field(default=6, gt=0, le=30)
    go_backup_seconds: float = Field(default=9, gt=0, le=30)
    go_private_social_fast: bool = False
    go_private_social_cue: bool = True
    go_group_first_text_seconds: float = Field(default=6.0, ge=0, le=15)
    max_retries: int = Field(default=2, ge=0, le=4)
    name: str = "deepseek"
    base_url: str = "https://api.deepseek.com"
    api_key_env: str = "DEEPSEEK_API_KEY"
    trust_env: bool = True
    prefix_cache_ordering: bool = True
    stream_options_include_usage: bool = True
    moderation_fallback_enabled: bool = True
    request_timeout_seconds: float = 15.0

    @property
    def opencode_only(self) -> bool:
        return self._opencode_only

    @opencode_only.setter
    def opencode_only(self, enabled: bool) -> None:
        self._opencode_only = enabled


class SamplingSlotConfig(BaseModel):
    temperature: float = 1.2
    top_p: float = 0.9
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    max_tokens: int = 320
    enforce_json_object: bool = False
    empty_response_fallback: bool = True


class SamplingConfig(BaseModel):
    dialogue_generator: SamplingSlotConfig = Field(default_factory=SamplingSlotConfig)
    dialogue_generator_long: SamplingSlotConfig = Field(
        default_factory=lambda: SamplingSlotConfig(
            temperature=1.1, top_p=0.9, frequency_penalty=0.2, presence_penalty=0.2, max_tokens=640
        )
    )
    json_slots: SamplingSlotConfig = Field(
        default_factory=lambda: SamplingSlotConfig(
            temperature=0.1,
            top_p=0.95,
            max_tokens=600,
            enforce_json_object=True,
            empty_response_fallback=True,
        )
    )
    post_turn_analyzer: SamplingSlotConfig = Field(
        default_factory=lambda: SamplingSlotConfig(
            temperature=0.1,
            top_p=0.95,
            max_tokens=1000,
            enforce_json_object=True,
            empty_response_fallback=True,
        )
    )


class ModelsConfig(BaseModel):
    router: str = "deepseek-chat"
    planner_and_tools: str = "deepseek-chat"
    dialogue_generator: str = "deepseek-chat"
    critic_gate: str = "deepseek-chat"
    post_turn_analyzer: str = "deepseek-chat"
    canon_selector: str = ""
    offline_eval_judge: str = ""


class DisabledEmbeddingFallback(BaseModel):
    """Accept historical YAML, but never enable an unimplemented network fallback."""

    enabled: Literal[False] = False
    base_url: str = ""
    api_key_env: str = ""
    model: str = ""


class EmbeddingsConfig(BaseModel):
    api_fallback: DisabledEmbeddingFallback = Field(
        default_factory=DisabledEmbeddingFallback, exclude=True, repr=False,
    )
    provider: str = "local_fastembed"
    model: str = "BAAI/bge-small-zh-v1.5"
    dimensions: int = 512
    query_instruction_prefix: str = "为这个句子生成表示以用于检索相关文章："
    document_instruction_prefix: str = ""
    run_in_threadpool: bool = True
    local_cache_dir: str = "./data/models"


class StorageConfig(BaseModel):
    sqlite_path: str = "./data/agent.db"
    wal_mode: bool = True
    vector_backend: str = "sqlite_numpy"
    single_worker_only: bool = True
    fts_enabled: bool = True
    chinese_tokenizer: str = "jieba"
    per_character_jieba_tokenizer: bool = True
    load_lorebook_to_jieba_dict: bool = True


class LocalEmbeddingEscalationConfig(BaseModel):
    enabled: Literal[False] = False
    memory_top1_threshold: float = 0.52
    reuse_hits_in_layer2: bool = True


class RoutingConfig(BaseModel):
    default_path: str = "fast_path"
    enable_rule_escalation: bool = True
    local_embedding_escalation: LocalEmbeddingEscalationConfig = Field(
        default_factory=LocalEmbeddingEscalationConfig
    )
    # DEPRECATED (R1): foreground router LLM is removed; kept false for YAML back-compat only.
    router_llm_gray_zone_only: Literal[False] = False
    min_message_chars_for_deep_check: int = Field(default=60, gt=0)
    long_gap_escalation_hours: float = 12.0
    long_form_request_regex: str = (
        r"(?:详细|仔细|展开|完整).{0,8}(?:讲|说|解释|分析|写|介绍)"
        r"|写(?:一个|一段|个|几行)?(?:代码|脚本|函数|程序)|代码示例|详细步骤"
    )


class GapBucketsMinutesConfig(BaseModel):
    continuous: int = 30
    short_break: int = 180
    hours: int = 720
    days: int = 4320


class TemporalHookConfig(BaseModel):
    enabled: bool = True
    timezone: str = "Asia/Shanghai"
    mood_decay_hours: float = 6.0
    gap_buckets_minutes: GapBucketsMinutesConfig = Field(default_factory=GapBucketsMinutesConfig)
    time_of_day_buckets: dict[str, list[int]] = Field(
        default_factory=lambda: {
            "late_night": [0, 5],
            "morning": [6, 11],
            "afternoon": [12, 17],
            "evening": [18, 23],
        }
    )


class AgentLoopConfig(BaseModel):
    deep_tool_enabled: bool = False
    strip_unexpected_thought_in_fast_path: bool = True
    deep_inline_thought_max_chars: int = 200
    deep_tool_max_steps: int = Field(default=1, ge=1, le=2)
    deep_tool_hard_cap: int = Field(default=2, ge=1, le=2)
    planner_timeout_seconds: float = Field(default=2.0, gt=0)
    use_native_function_calling: bool = True
    allowed_tools: list[Literal["search_memory", "lookup_lore"]] = ["search_memory", "lookup_lore"]


class StageThresholdConfig(BaseModel):
    min_affection: float
    min_turns: int
    required_flags: list[str] = Field(default_factory=list)


class StateTransitionGateConfig(BaseModel):
    affection_min: float = 0.0
    affection_max: float = 37.0
    affection_delta_clamp: list[float] = Field(default_factory=lambda: [-3.0, 1.0])
    cooldown_seconds: float = 30.0
    max_positive_gain_per_hour: float = 3.0
    negative_exempt_from_hourly_cap: bool = True
    stage_demotion_hysteresis_buffer: float = 1.0
    stage_thresholds: dict[str, StageThresholdConfig] = Field(
        default_factory=lambda: {
            "acquaintance": StageThresholdConfig(min_affection=3, min_turns=3),
            "friend": StageThresholdConfig(min_affection=7, min_turns=10),
            "close": StageThresholdConfig(min_affection=11, min_turns=20),
            "intimate": StageThresholdConfig(min_affection=21, min_turns=45),
        }
    )


class StreamingBufferGateConfig(BaseModel):
    enabled: bool = True
    expr_lookahead_max_bytes: int = 24
    min_body_chars: int = 16
    min_chars_on_delimiter: int = 10
    sentence_end_delimiters: list[str] = Field(default_factory=lambda: ["。", "！", "？", "\n"])
    abort_on_match: bool = True
    emit_message_replace_on_tail_violation: bool = True
    enforce_action_narration_flag: bool = True


class FillerRetryConfig(BaseModel):
    enabled: bool = True
    max_retries: int = Field(default=1, ge=0, le=2)
    min_body_chars: int = Field(default=14, ge=4, le=80)


class PostGateConfig(BaseModel):
    enable_deterministic_rules: bool = True
    enable_sync_critic: bool = False
    enable_async_ooc_review: bool = True
    max_retries: int = 1
    fallback_strategy: str = "clean_or_preset_line"
    filler_retry: FillerRetryConfig = Field(default_factory=FillerRetryConfig)
    streaming_buffer_gate: StreamingBufferGateConfig = Field(
        default_factory=StreamingBufferGateConfig
    )


class AsyncPostProcessingConfig(BaseModel):
    idle_worker_seconds: float = Field(default=600, gt=0)
    unified_post_turn_analyzer: bool = True
    per_session_serial_fifo_queue: bool = True
    recent_turns_context_window: int = 3
    consume_once_next_turn_anchor: bool = True
    graceful_shutdown_timeout_seconds: float = 15.0
    skip_low_info_turns: bool = True
    db_only_session_lock: bool = True
    events_sse_channel: str = "/api/sessions/{session_id}/events"
    persist_turn_trace: bool = True


SearchStrategy = Literal["auto", "free", "official", "fusion", "deep"]


class FusionConfig(BaseModel):
    candidates: int = Field(default=6, ge=2, le=10)
    per_channel_seconds: float = Field(default=4.5, gt=0, le=10)
    merge_grace_seconds: float = Field(default=0.65, ge=0, le=5)
    normal_seconds: float = Field(default=8.0, gt=0, le=15)
    deep_seconds: float = Field(default=15.0, gt=0, le=30)
    review_seconds: float = Field(default=4.0, gt=0, le=8)
    max_pages: int = Field(default=2, ge=0, le=3)
    min_sources: int = Field(default=2, ge=1, le=4)
    min_coverage: float = Field(default=0.6, gt=0, le=1)
    duplicate_overlap: float = Field(default=0.8, gt=0, le=1)
    cache_entries: int = Field(default=96, ge=0, le=256)
    circuit_failures: int = Field(default=3, ge=1, le=10)
    cooldown_seconds: float = Field(default=60, gt=0, le=900)


ReliabilityMode = Literal["off", "observe", "guide", "balanced", "enforce"]


class WebSearchConfig(BaseModel):
    # The console owns the runtime selection. YAML only owns thresholds.
    _strategy: SearchStrategy = PrivateAttr(default="auto")
    _reliability_override: ReliabilityMode | None = PrivateAttr(default=None)
    reliability_mode: ReliabilityMode = "balanced"
    reliability_fresh_days: int = Field(default=30, ge=1, le=365)
    reliability_hint_chars: int = Field(default=210, ge=80, le=480)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    song_index_enabled: bool = False
    lyrics_excerpt_enabled: bool = False
    lyrics_excerpt_max_chars: int = Field(default=90, ge=20, le=240)
    research_max_rounds: int = Field(default=2, ge=1, le=2)
    research_min_retry_seconds: float = Field(default=2.0, ge=0)
    trusted_domains: list[str] = Field(default_factory=list)
    topic_terms: dict[str, list[str]] = Field(default_factory=dict)
    term_distinctions: dict[str, list[str]] = Field(default_factory=dict)
    enabled: bool = True
    provider: str = "public"  # "public" | "bing_rss" (keyless) or "api" (HTTPS JSON API)
    endpoint: str = ""
    api_key_env: str = ""
    api_key_header: str = "Authorization"
    api_key_prefix: str = "Bearer "
    http_method: str = "GET"
    results_path: str = "results"
    query_field: str = "q"
    snippet_field: str = "snippet"
    fallback_to_public: bool = True
    external_query_max_chars: int = Field(default=60, ge=10, le=120)
    timeout_seconds: float = Field(default=5, gt=0)
    max_results: int = Field(default=3, ge=1, le=5)
    max_query_chars: int = Field(default=120, ge=1)
    max_snippet_chars: int = Field(default=240, ge=32, le=500)
    # Knowledge-gap research pre-pass (server-side deepseek_web_search; off by default for legacy callers)
    auto_knowledge_lookup: bool = False
    research_model: str = "deepseek-flash"
    research_timeout_seconds: float = Field(default=14.0, gt=1, le=60)
    research_max_tokens: int = Field(default=650, ge=100, le=4000)
    research_brief_max_chars: int = Field(default=420, ge=80, le=1200)
    research_context_max_chars: int = Field(default=240, ge=40, le=1000)
    research_cache_ttl_seconds: float = Field(default=600.0, ge=0, le=86400)
    kb_min_shared_bigrams: int = Field(default=2, ge=1, le=6)
    min_salient_bigrams_for_lookup: int = Field(default=2, ge=1, le=5)
    knowledge_research_preserve_voice_rewrite: bool = True


class LlmQueryExpansionConfig(BaseModel):
    """One best-effort LLM query-understanding/expansion round before canon/scene retrieval."""

    enabled: bool = True
    model: str = ""  # empty -> reuse models.canon_selector
    timeout_seconds: float = Field(default=3.0, gt=0.0, le=10.0)
    max_queries: int = Field(default=2, ge=1, le=3)
    max_tokens: int = Field(default=200, ge=50, le=500)
    trigger: str = (
        r"吗|呢|[?？]|什么|怎么|谁|哪|多少|是不是|真的|记得|忘了|认识|组成|打败|输|赢"
    )


class VisualMatchConfig(BaseModel):
    enabled: bool = False
    min_similarity: float = Field(default=0.72, ge=0, le=1)
    min_margin: float = Field(default=0.04, ge=0, le=1)
    assisted_min_similarity: float = Field(default=0.66, ge=0, le=1)
    assisted_min_margin: float = Field(default=0.015, ge=0, le=1)


class RelationshipGrowthConfig(BaseModel):
    enabled: bool = False
    trust_max: float = Field(default=10, gt=0)
    trust_cooldown_seconds: int = Field(default=300, ge=0)
    repeat_window_turns: int = Field(default=6, ge=0)
    trust_deltas: dict[str, float] = Field(default_factory=dict)
    affection_caps: dict[str, float] = Field(default_factory=dict)


class ConversationConfig(BaseModel):
    target_excerpt_chars: int = Field(default=30, ge=4, le=80)
    echo_clause_chars: int = Field(default=8, ge=4)
    echo_clause_ratio: float = Field(default=0.3, gt=0, le=1)
    echo_min_chars: int = Field(default=4, ge=2, le=40)
    semantic_examples: dict[str, list[str]] = Field(default_factory=dict)
    semantic_min: float = Field(default=0.78, ge=0, le=1)
    semantic_margin: float = Field(default=0.04, ge=0, le=1)
    enabled: bool = False
    event_recall: bool = True
    followups: bool = True
    behavior: bool = True
    rhythm: bool = True
    history_turns: int = Field(default=4, ge=1, le=12)
    repeat_count: int = Field(default=2, ge=1)
    short_chars: int = Field(default=18, ge=1)
    topic_chars: int = Field(default=100, ge=1)


class UnderstandingConfig(BaseModel):
    image_strategy: Literal["A", "B", "C"] = "A"
    image_open_seconds: float = Field(default=10, gt=0, le=60)
    image_reserve_seconds: float = Field(default=5, gt=0, le=30)
    image_merge_seconds: float = Field(default=6, gt=0, le=15)
    field_observation_hours: int = Field(default=168, ge=0, le=720)
    room_focus: bool = False
    room_voice: bool = False
    shared_channel_guard: bool = False
    date_grounding: bool = False
    action_receipts: bool = False
    precise_facets: bool = False
    short_chat_bypass: bool = False
    typed_evidence_filter: bool = False
    reject_topics: dict[str, list[str]] = Field(default_factory=dict)
    enabled: bool = True
    model: str = 'deepseek-flash'
    timeout_seconds: float = Field(default=4.0, gt=0, le=15)
    private_timeout_seconds: float = Field(default=5.0, gt=0, le=15)
    fallback_model: str = Field(default="", max_length=160)
    fallback_timeout_seconds: float = Field(default=5.0, gt=0, le=15)
    failure_threshold: int = Field(default=3, ge=1, le=20)
    recovery_seconds: float = Field(default=60, gt=0, le=3600)
    sticker_timeout_seconds: float = Field(default=2.0, gt=0, le=10)
    max_tokens: int = Field(default=256, ge=1, le=512)
    topics_enabled: bool = True
    event_routes: bool = True
    web_planning: bool = True
    social_enabled: bool = True
    group_social_enabled: bool = True
    group_motives_enabled: bool = True
    group_everyday_enabled: bool = True
    group_banter_enabled: bool = True
    group_image_enabled: bool = True
    group_visual_field_chars: int = Field(default=120, ge=32, le=320)
    image_candidate_limit: int = Field(default=2, ge=0, le=30)
    banter_exchange_seconds: int = Field(default=15, ge=1, le=120)
    everyday_max_chars: int = Field(default=48, ge=1, le=160)
    everyday_candidate_limit: int = Field(default=2, ge=0, le=30)
    group_continuation_enabled: bool = True
    group_voice_filter_enabled: bool = True
    social_window_seconds: int = Field(default=45, ge=1, le=600)
    social_window_messages: int = Field(default=6, ge=1, le=60)
    social_topic_seconds: int = Field(default=120, ge=1, le=600)
    social_followup_seconds: int = Field(default=90, ge=1, le=600)
    social_interruption_limit: int = Field(default=2, ge=0, le=10)
    social_topic_limit: int = Field(default=2, ge=1, le=8)
    social_candidate_limit: int = Field(default=3, ge=0, le=30)
    social_audit_size: int = Field(default=256, ge=1, le=4096)
    group_repeat_probability: float = Field(default=0.3, ge=0, le=1)
    group_repeat_max_chars: int = Field(default=48, ge=1, le=120)
    direct_burst_limit: int = Field(default=6, ge=1, le=100)
    direct_burst_seconds: float = Field(default=15, gt=0, le=3600)
    qq_receipt_window_hours: int = Field(default=24, ge=1, le=168)
    qq_delivery_timeout_seconds: float = Field(default=15, gt=0, le=120)
    qq_worker_idle_seconds: float = Field(default=60, gt=0, le=3600)
    consistency: bool = True
    expressive_interaction: bool = False
    visual_guard: bool = True
    visual_titles: dict[str, list[str]] = Field(default_factory=dict)
    expression: bool = True
    telemetry: bool = True
    history_size: int = Field(default=200, ge=1)
    history_for_llm: int = Field(default=32, ge=1)
    max_topics: int = Field(default=5, ge=1)
    topic_ttl: int = Field(default=600, ge=1)
    topic_messages: int = Field(default=12, ge=1)
    cooldown_seconds: int = Field(default=45, ge=1)
    quota_window: int = Field(default=600, ge=1)
    quota_limit: int = Field(default=3, ge=1)
    passive_baseline: float = Field(default=0.02, ge=0, le=1)
    probabilities: dict[str, float] = Field(default_factory=dict)
    flash_rates: tuple[float, float, float] = (1.0, 0.02, 4.0)
    peak_multiplier: float = 2.0
    domains: dict[str, list[str]] = Field(default_factory=dict)
    related_terms: dict[str, list[str]] = Field(default_factory=dict)
    search_aliases: dict[str, list[str]] = Field(default_factory=dict)
    local_domains: list[str] = Field(default_factory=list)


class TurnBudgetConfig(BaseModel):
    total_seconds: float = Field(default=45, gt=0)
    generation_reserve_seconds: float = Field(default=5, ge=0)


class PipelineConfig(BaseModel):
    turn_budget: TurnBudgetConfig = Field(default_factory=TurnBudgetConfig)
    stickers: StickerConfig = Field(default_factory=StickerConfig)
    vision_max_pixels: int = Field(default=24000000, ge=1, le=50000000)
    understanding: UnderstandingConfig = Field(default_factory=UnderstandingConfig)
    visual_match: VisualMatchConfig = Field(default_factory=VisualMatchConfig)
    relationship_growth: RelationshipGrowthConfig = Field(default_factory=RelationshipGrowthConfig)
    conversation: ConversationConfig = Field(default_factory=ConversationConfig)
    web_search: WebSearchConfig = Field(default_factory=WebSearchConfig)
    pipeline: PipelineTargetsConfig = Field(default_factory=PipelineTargetsConfig)
    llm_provider: LLMProviderConfig = Field(default_factory=LLMProviderConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    llm_query_expansion: LlmQueryExpansionConfig = Field(
        default_factory=LlmQueryExpansionConfig
    )
    storage: StorageConfig = Field(default_factory=StorageConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    temporal_hook: TemporalHookConfig = Field(default_factory=TemporalHookConfig)
    context_budget: ContextBudgetConfig = Field(default_factory=ContextBudgetConfig)
    agent_loop: AgentLoopConfig = Field(default_factory=AgentLoopConfig)
    state_transition_gate: StateTransitionGateConfig = Field(
        default_factory=StateTransitionGateConfig
    )
    post_gate: PostGateConfig = Field(default_factory=PostGateConfig)
    async_post_processing: AsyncPostProcessingConfig = Field(
        default_factory=AsyncPostProcessingConfig
    )
    group_chat: GroupChatConfig = Field(default_factory=GroupChatConfig)
    group_memory: GroupMemoryConfig = Field(default_factory=GroupMemoryConfig)
    output_bubbles: OutputBubblesConfig = Field(default_factory=OutputBubblesConfig)

    @classmethod
    def from_raw(cls, data: dict[str, Any]) -> PipelineConfig:
        return cls.model_validate(data, extra="forbid")


class RuntimeConfig(BaseModel):
    """Unified snapshot of pipeline + gates config (atomically swapped on reload)."""

    pipeline: PipelineConfig
    gates: GatesConfig


__all__ = [
    "AgentLoopConfig",
    "AsyncPostProcessingConfig",
    "CanonSceneRagConfig",
    "CanonStoryRagConfig",
    "ContextBudgetConfig",
    "ConversationConfig",
    "DisabledEmbeddingFallback",
    "EmbeddingsConfig",
    "EpisodicRagConfig",
    "EpisodicRagScoringWeights",
    "FastPathEscalationTriggersConfig",
    "FillerRetryConfig",
    "GapBucketsMinutesConfig",
    "GatesConfig",
    "GroupChatConfig",
    "GroupChatSamplingConfig",
    "GroupMemoryConfig",
    "LLMProviderConfig",
    "LlmQueryExpansionConfig",
    "LocalEmbeddingEscalationConfig",
    "LorebookBudgetConfig",
    "LowInfoSkipRulesConfig",
    "MilestonesBudgetConfig",
    "ModelsConfig",
    "OutputBubblesConfig",
    "PipelineConfig",
    "PipelineTargetsConfig",
    "PostGateConfig",
    "PostGateRulesConfig",
    "PreGateRulesConfig",
    "ProfileSlotValidationRulesConfig",
    "RelationshipGrowthConfig",
    "RelationshipsBudgetConfig",
    "RoutingConfig",
    "RuntimeConfig",
    "SamplingConfig",
    "SamplingSlotConfig",
    "StageThresholdConfig",
    "StateTransitionGateConfig",
    "StorageConfig",
    "StreamingBufferGateConfig",
    "StyleExemplarRagConfig",
    "TemporalHookConfig",
    "UnderstandingConfig",
    "UserProfileSlotsBudgetConfig",
    "VisualMatchConfig",
    "VoiceAnchorRagConfig",
    "VoiceGuidanceConfig",
    "WebSearchConfig",
    "WorldCanonRagConfig",
]
