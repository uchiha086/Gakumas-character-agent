"""Typed Pydantic v2 configuration models loaded from configs/*.yaml (SSOT)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class PipelineTargetsConfig(BaseModel):
    streaming_enabled: bool = True
    target_fast_path_ttft_ms: int = 1200
    target_deep_inline_ttft_ms: int = 1600
    target_deep_tool_ttft_ms: int = 4200


class LLMProviderConfig(BaseModel):
    max_retries: int = Field(default=2, ge=0, le=4)
    name: str = "deepseek"
    base_url: str = "https://api.deepseek.com"
    api_key_env: str = "DEEPSEEK_API_KEY"
    trust_env: bool = True
    prefix_cache_ordering: bool = True
    stream_options_include_usage: bool = True
    moderation_fallback_enabled: bool = True
    request_timeout_seconds: float = 15.0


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


class LorebookBudgetConfig(BaseModel):
    max_entries: int = 3
    case_sensitive: bool = False
    respect_stage_gates: bool = True
    knowledge_stage_gate_enabled: bool = False
    respect_flag_gates: bool = True
    respect_continuity: bool = True
    min_trigger_chars: int = Field(default=2, ge=1, le=4)
    context_scan_depth: int = Field(default=0, ge=0, le=6)
    vector_min_cosine: float = Field(default=0.54, ge=0.0, le=1.0)


class RelationshipsBudgetConfig(BaseModel):
    enabled: bool = True
    max_entries: int = Field(default=3, ge=1, le=8)
    case_sensitive: bool = False
    respect_stage_gates: bool = True
    knowledge_stage_gate_enabled: bool = False
    respect_flag_gates: bool = True
    supplement_enabled: bool = True
    supplement_max_entries: int = Field(default=4, ge=0, le=6)
    group_role_terms: list[str] = Field(
        default_factory=lambda: [
            "同班同学", "同学", "同班", "队友", "室友", "朋友", "同事", "前辈", "后辈", "大家",
        ]
    )


class UserProfileSlotsBudgetConfig(BaseModel):
    max_slots: int = Field(default=32, ge=1, le=200)
    max_value_chars: int = Field(default=80, ge=10, le=200)
    pinned_slot_keys: list[str] = Field(default_factory=lambda: ["user.nickname"])
    canonical_aliases: dict[str, list[str]] = Field(default_factory=dict)


class EpisodicRagScoringWeights(BaseModel):
    relevance_rrf: float = 0.60
    recency: float = 0.20
    importance: float = 0.20


class MilestonesBudgetConfig(BaseModel):
    max_pinned: int = 6


class EpisodicRagConfig(BaseModel):
    top_k: int = 4
    min_semantic_similarity: float = 0.52
    bm25_min_cosine_floor: float = 0.45
    short_query_chars: int = Field(default=2, ge=2)
    short_exact_cosine_floor: float = Field(default=0.35, ge=0, le=1)
    consolidation_min_cosine: float = Field(default=0.80, ge=0, le=1)
    fusion_method: str = "rrf"
    rrf_k: int = 60
    dedup_cosine_threshold: float = 0.88
    default_ttl_days: int = 90
    consolidation_interval_turns: int = 25
    scoring_weights: EpisodicRagScoringWeights = Field(default_factory=EpisodicRagScoringWeights)


class CanonSceneRagConfig(BaseModel):
    """Level 2/3 canon retrieval: bilingual scene excerpts and raw-line lookup (no extra embeddings)."""

    enabled: bool = True
    top_k: int = Field(default=4, ge=1, le=4)
    max_turns: int = Field(default=10, ge=1, le=30)
    max_chars_per_scene: int = Field(default=1100, ge=120, le=4000)
    picked_episode_bonus: float = Field(default=0.20, ge=0.0, le=1.0)
    min_score: float = Field(default=0.18, ge=0.0, le=1.0)
    line_lookup_enabled: bool = True
    max_line_hits: int = Field(default=3, ge=1, le=6)
    line_min_trigram_overlap: int = Field(default=3, ge=2, le=12)
    line_min_bigram_overlap: int = Field(default=2, ge=2, le=8)
    zh_line_min_coverage: float = Field(default=0.45, ge=0.0, le=1.0)
    zh_line_min_line_coverage: float = Field(default=0.25, ge=0.0, le=1.0)
    bilingual_enabled: bool = True
    chinese_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    japanese_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    rrf_k: int = Field(default=20, ge=1)
    bilingual_fusion_bonus: float = Field(default=0.05, ge=0.0, le=0.2)
    alias_expansion_enabled: bool = True
    max_japanese_query_variants: int = Field(default=4, ge=1, le=10)
    display_mode: Literal["zh_primary", "bilingual"] = "bilingual"


class CanonStoryRagConfig(BaseModel):
    enabled: bool = True
    top_k: int = Field(default=4, ge=1, le=6)
    query_synonym_map: dict[str, str] = Field(
        default_factory=lambda: {
            "刚开始见面": "初遇",
            "第一次见面": "初遇",
            "比跳舞": "舞蹈对决",
            "跳舞比赛": "舞蹈对决",
            "比舞": "舞蹈对决",
            "跳舞": "舞蹈",
            "见面": "初遇",
            "谁赢了": "胜负",
            "谁输了": "胜负",
            "谁赢": "胜负",
            "谁输": "胜负",
        }
    )
    min_semantic_similarity: float = Field(default=0.56, ge=0.0, le=1.0)
    intent_semantic_floor: float = Field(default=0.50, ge=0.0, le=1.0)
    lexical_min_cosine_floor: float = Field(default=0.52, ge=0.0, le=1.0)
    keyword_min_cosine_floor: float = Field(default=0.47, ge=0.0, le=1.0)
    lexical_min_rank: int = Field(default=12, ge=1, le=50)
    candidate_pool_size: int = Field(default=32, ge=5, le=80)
    macro_query_bonus: float = Field(default=0.05, ge=0.0, le=0.3)
    rrf_k: int = Field(default=60, ge=1)
    respect_stage_gates: bool = True
    knowledge_stage_gate_enabled: bool = False
    respect_flag_gates: bool = True
    canon_query_intent: str = (
        r"剧情|那集|这一集|活动|台词|新曲|单曲|卡面|卡牌|SSR|sr|漫画|官方|原作|演唱会|演出|solo|"
        r"主线|外传|章节|第.{1,4}话|第.{1,4}章|声优|STEP|step"
    )
    character_question_intent: str = (
        r"(?:你|她).{0,18}(?:为什么|是不是|有没有|吗|什么|怎么|第一次|小时候|以前|生日|血型|身高|"
        r"喜欢|讨厌|擅长|不擅长)|(?:第一次|初次|初遇).{0,10}(?:见面|搭话|相遇|遇到|上台|演出|登台)"
    )
    guided_selection_enabled: bool = False
    guided_selection_pool_size: int = Field(default=8, ge=3, le=15)
    guided_selection_max_picked: int = Field(default=3, ge=1, le=6)
    guided_selection_pool_min_cosine: float = Field(default=0.42, ge=0.0, le=1.0)
    guided_selection_timeout_seconds: float = Field(default=4.0, gt=0.0, le=20.0)
    meta_profile_intent: str = (
        r"声优|身高|体重|三围|血型|星座|罗马音|(?:生日|年龄).{0,3}(?:几|多少|哪天|哪一天|多大)"
    )
    plot_word_intent: str = (
        r"剧情|初遇|第一次|演出|舞台|比赛|公演|故事|经历|相处|发生什么|怎么认识|训练|练习"
    )
    summary_overlap_min_ratio: float = Field(default=0.26, ge=0.0, le=1.0)
    summary_overlap_min_cosine: float = Field(default=0.42, ge=0.0, le=1.0)
    summary_overlap_score_weight: float = Field(default=0.22, ge=0.0, le=1.0)
    lore_story_link_enabled: bool = True
    lore_story_link_max: int = Field(default=2, ge=0, le=6)
    producer_episode_terms: list[str] = Field(default_factory=lambda: ["制作人", "プロデューサー"])
    shared_experience_intent: str = (
        r"你忘了|忘了.{0,8}(?:吗|呢)|约会|和我.{0,10}一起|咱们"
    )
    producer_query_template: str = "{producer}和你的共同回忆 {query}"


class WorldCanonRagConfig(BaseModel):
    enabled: bool = True
    max_facts: int = Field(default=5, ge=1, le=12)
    max_relations: int = Field(default=4, ge=0, le=12)
    max_events: int = Field(default=2, ge=0, le=6)
    max_context_entities: int = Field(default=4, ge=0, le=10)
    max_total_chars: int = Field(default=1800, ge=200, le=6000)
    respect_continuity: bool = True
    vector_supplement_enabled: bool = True
    vector_min_cosine: float = Field(default=0.58, ge=0.0, le=1.0)
    vector_max_extra_facts: int = Field(default=2, ge=0, le=6)
    abbr_entity_map: dict[str, str] = Field(default_factory=dict)
    wh_question_pattern: str = (
        r"是什么|什么是|为什么|谁|哪位|哪个|哪班|几年级|什么关系|区别|规则|制度|多少|多高|多重|"
        r"生日|血型|身高|体重|三围|出身|兴趣|爱好|特技|特长|声优|CV|介绍|知道吗|认识|了解|熟吗|在哪|属于"
    )


class StyleExemplarRagConfig(BaseModel):
    enabled: bool = True
    top_k: int = Field(default=2, ge=1, le=6)
    max_exemplar_chars: int = Field(default=60, ge=20, le=200)
    min_semantic_similarity: float = Field(default=0.45, ge=0.0, le=1.0)
    lexical_min_cosine_floor: float = Field(default=0.38, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1)
    mood_to_gear: dict[str, str] = Field(default_factory=dict)
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)
    gear_bonus_weight: float = Field(default=0.05, ge=0.0, le=1.0)


class VoiceGuidanceConfig(BaseModel):
    enabled: bool = True
    style_rewrite_enabled: bool = False
    render_demo_pairs: bool = True
    render_fingerprint: bool = False
    director_cue_max_chars: int = Field(default=0, ge=0)
    min_semantic_similarity: float = Field(default=0.42, ge=0.0, le=1.0)
    lexical_min_cosine_floor: float = Field(default=0.34, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1)
    max_demo_pairs: int = Field(default=3, ge=1, le=6)
    rewrite_temperature: float = Field(default=0.90, ge=0.0, le=2.0)
    rewrite_max_tokens: int = Field(default=160, ge=64, le=600)
    rewrite_timeout_seconds: float = Field(default=12.0, gt=0.0)
    skip_rewrite_under_chars: int = Field(default=0, ge=0)
    opener_window: int = Field(default=12, ge=2, le=40)
    opener_min_count: int = Field(default=2, ge=1, le=10)
    opener_excess_factor: float = Field(default=2.5, ge=1.0, le=20.0)
    opener_excess_margin: float = Field(default=0.12, ge=0.0, le=1.0)


class GroupChatSamplingConfig(BaseModel):
    temperature: float = 1.05
    top_p: float = 0.9
    frequency_penalty: float = 0.1
    presence_penalty: float = 0.05
    max_tokens: int = Field(default=160, ge=32, le=1024)


class GroupChatConfig(BaseModel):
    enabled: bool = True
    mode: Literal["quiet", "normal", "active"] = "normal"
    reply_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    active_reply_threshold: float = Field(default=0.40, ge=0.0, le=1.0)
    mention_score: float = Field(default=1.0, ge=0.0, le=1.0)
    direct_reply_score: float = Field(default=0.90, ge=0.0, le=1.0)
    topic_relevance_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    continuation_window_seconds: int = Field(default=120, ge=0)
    continuation_bonus: float = Field(default=0.30, ge=0.0, le=1.0)
    cooldown_consecutive_bot_turns: int = Field(default=3, ge=1)
    cooldown_penalty: float = Field(default=0.40, ge=0.0, le=1.0)
    max_recent_group_messages: int = Field(default=12, ge=1, le=50)
    native_history_enabled: bool = True
    native_history_max_messages: int = Field(default=24, ge=4, le=60)
    sampling: GroupChatSamplingConfig = Field(default_factory=GroupChatSamplingConfig)


class GroupMemoryConfig(BaseModel):
    """Lightweight, character x group isolated public chat memory (P2)."""

    enabled: bool = True
    extraction_enabled: bool = True
    max_items_per_group: int = Field(default=60, ge=1, le=500)
    max_injected: int = Field(default=6, ge=0, le=20)
    min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    min_inject_confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    confidence_decay_per_day: float = Field(default=0.015, ge=0.0, le=0.5)
    ttl_days: int = Field(default=45, ge=1, le=365)
    extraction_max_tokens: int = Field(default=450, ge=80, le=1000)
    extraction_max_candidates: int = Field(default=3, ge=0, le=10)
    extraction_recent_messages: int = Field(default=10, ge=1, le=30)
    max_content_chars: int = Field(default=120, ge=20, le=300)
    ambient_limit: int = Field(default=2, ge=0, le=6)
    min_keyword_chars: int = Field(default=2, ge=1, le=8)
    injection_max_chars: int = Field(default=700, ge=100, le=2000)


class OutputBubblesConfig(BaseModel):
    enabled: bool = True
    max_bubbles: int = Field(default=3, ge=1, le=5)
    min_split_chars: int = Field(default=28, ge=10)
    base_delay_ms: int = Field(default=420, ge=0)
    per_char_delay_ms: int = Field(default=28, ge=0)
    max_delay_ms: int = Field(default=1400, ge=0)


class VoiceAnchorRagConfig(BaseModel):
    enabled: bool = True
    top_k: int = Field(default=2, ge=1, le=4)
    contrast_limit: int = Field(default=6, ge=0, le=10)
    tech_query_regex: str = (
        r"(?:代码|报错|bug|Bug|BUG|python|Python|java|Java|函数|接口|编译|调试|脚本|程序|编程|"
        r"SQL|sql|算法|怎么实现|写一个|命令行|终端|数组|变量|正则|报错信息|依赖|安装包)"
    )
    social_act_keywords: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "praise_fluster": [
                "可爱", "厉害", "真棒", "好看", "耀眼", "好听", "靠谱", "能干", "夸", "宝藏", "崇拜",
            ],
            "sweet_affection": [
                "想你", "喜欢你", "爱你", "陪我", "抱抱", "约会", "宝贝", "撒娇", "亲一下", "想我",
            ],
            "tired_care": [
                "加班", "熬夜", "睡不着", "失眠", "辛苦", "崩溃", "心累", "难受", "不想上班", "撑不住",
                "好累", "疲惫", "难过", "委屈", "焦虑", "压力大", "被老板骂",
            ],
            "banter_tease": [
                "哈哈哈", "笑死", "笨蛋", "傻子", "太菜", "气死", "逗你", "吹牛", "摸鱼", "摆烂",
                "鸽了", "懒死", "嫌弃", "嘚瑟", "幼稚",
            ],
            "refuse_boundary": [
                "别管我", "你懂什么", "关你什么事", "认错人", "你认错", "别说教", "不想听道理",
                "替我答", "逼我", "随你便",
            ],
            "daily_food_money": [
                "吃什么", "外卖", "奶茶", "火锅", "烧烤", "甜品", "咖啡", "拉面", "宵夜", "夜宵",
                "贵", "便宜", "划算", "打折", "工资", "报销", "省钱", "兼职", "钱包", "吃饭",
            ],
        }
    )


class ContextBudgetConfig(BaseModel):
    protected_recent_messages: int = Field(default=4, ge=1, le=24)
    max_total_tokens: int = 6000
    per_message_overhead_tokens: int = Field(default=4, ge=0)
    dialogue_few_shot_limit: int = Field(default=6, ge=1, le=10)
    token_estimator: str = "cjk_0.85_en_0.35"
    truncation_priority: list[str] = Field(
        default_factory=lambda: [
            "tool_observation",
                "style_exemplar",
                "voice_anchor",
                "episodic_memory",
                "group_public_memory",
                "group_message",
                "canon_scene",
                "relationship",
                "supplement_relationship",
                "canon_story",
                "world_canon",
                "lorebook_low_priority",
                "milestone",
                "user_profile",
            ]
        )
    protected_min_lore_entries: int = Field(default=1, ge=0, le=5)
    protected_min_supplement_rel_entries: int = Field(default=2, ge=0, le=5)
    protected_min_world_facts: int = Field(default=2, ge=0, le=5)
    protected_min_canon_hits: int = Field(default=2, ge=0, le=4)
    protected_min_canon_scenes: int = Field(default=1, ge=0, le=4)
    short_term_window_high_watermark: int = 16
    evict_batch_turns: int = 8
    memory_scope_default: str = "session"
    lorebook: LorebookBudgetConfig = Field(default_factory=LorebookBudgetConfig)
    relationships: RelationshipsBudgetConfig = Field(default_factory=RelationshipsBudgetConfig)
    user_profile_slots: UserProfileSlotsBudgetConfig = Field(
        default_factory=UserProfileSlotsBudgetConfig
    )
    milestones: MilestonesBudgetConfig = Field(default_factory=MilestonesBudgetConfig)
    episodic_rag: EpisodicRagConfig = Field(default_factory=EpisodicRagConfig)
    canon_story_rag: CanonStoryRagConfig = Field(default_factory=CanonStoryRagConfig)
    canon_scene_rag: CanonSceneRagConfig = Field(default_factory=CanonSceneRagConfig)
    world_canon_rag: WorldCanonRagConfig = Field(default_factory=WorldCanonRagConfig)
    style_exemplar_rag: StyleExemplarRagConfig = Field(default_factory=StyleExemplarRagConfig)
    voice_guidance: VoiceGuidanceConfig = Field(default_factory=VoiceGuidanceConfig)
    voice_anchor_rag: VoiceAnchorRagConfig = Field(default_factory=VoiceAnchorRagConfig)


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


class WebSearchConfig(BaseModel):
    research_max_rounds: int = Field(default=2, ge=1, le=2)
    research_min_retry_seconds: float = Field(default=2.0, ge=0)
    trusted_domains: list[str] = Field(default_factory=list)
    topic_terms: dict[str, list[str]] = Field(default_factory=dict)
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


class RelationshipGrowthConfig(BaseModel):
    enabled: bool = False
    trust_max: float = Field(default=10, gt=0)
    trust_cooldown_seconds: int = Field(default=300, ge=0)
    repeat_window_turns: int = Field(default=6, ge=0)
    trust_deltas: dict[str, float] = Field(default_factory=dict)
    affection_caps: dict[str, float] = Field(default_factory=dict)


class ConversationConfig(BaseModel):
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
    reject_topics: dict[str, list[str]] = Field(default_factory=dict)
    enabled: bool = True
    model: str = 'deepseek-flash'
    timeout_seconds: float = Field(default=2.0, gt=0, le=2.0)
    max_tokens: int = Field(default=256, ge=1, le=256)
    topics_enabled: bool = True
    event_routes: bool = True
    web_planning: bool = True
    social_enabled: bool = True
    consistency: bool = True
    visual_guard: bool = True
    expression: bool = True
    telemetry: bool = True
    history_size: int = Field(default=60, ge=1)
    history_for_llm: int = Field(default=10, ge=1)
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


class PipelineConfig(BaseModel):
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


class PreGateRulesConfig(BaseModel):
    max_user_input_chars: int = 6000
    prompt_injection_patterns: list[str] = Field(default_factory=list)
    on_injection_match: str = "deflect_in_character"


class LowInfoSkipRulesConfig(BaseModel):
    max_chars: int = 6
    phatic_regexes: list[str] = Field(default_factory=list)


class ProfileSlotValidationRulesConfig(BaseModel):
    key_regex: str = r"^[a-z0-9_.]{2,40}$"
    reject_injection_patterns: bool = True


class PostGateRulesConfig(BaseModel):
    max_output_chars: int = 500
    max_output_chars_long: int = 1200
    never_say_hard_exclude: list[str] = Field(default_factory=list)
    forbidden_ai_cliches: list[str] = Field(default_factory=list)
    forbidden_internal_leaks: list[str] = Field(default_factory=list)
    action_narration_patterns: list[str] = Field(default_factory=list)
    expression_tag_regex: str = r"^(?:\[expr:([a-z_]+)\]\s*)?"
    on_violation: str = "retry_with_feedback"


class FastPathEscalationTriggersConfig(BaseModel):
    multi_hop_patterns: list[str] = Field(default_factory=list)
    ambiguous_reference_patterns: list[str] = Field(default_factory=list)
    memory_recall_patterns: list[str] = Field(default_factory=list)
    emotional_event_patterns: list[str] = Field(default_factory=list)


class GatesConfig(BaseModel):
    v6_winner_question: str = "(?!)"
    v6_answer_result: str = "(?!)"
    v6_address: str = "(?!)"
    v6_follow: str = "(?!)"
    v6_result: str = "(?!)"
    v6_fact: str = "(?!)"
    v6_context: str = "(?!)"
    v6_won: str = "(?!)"
    v6_lost: str = "(?!)"
    v6_deny: str = "(?!)"
    v6_sensitive: str = "(?!)"
    v6_noise: str = "(?!)"
    v6_opening: str = "(?!)"
    v6_marker: str = "(?!)"
    v6_identity_assert: str = "(?!)"
    v6_date: str = "(?!)"
    v6_foreign_claim: str = "(?!)"
    web_current_intent: str = "(?!)"
    web_subjective: str = "(?!)"
    web_weak_answer: str = "(?!)"
    web_image_verify: str = "(?!)"
    conversation_reference: str = "(?!)"
    conversation_invite: str = "(?!)"
    conversation_reset: str = "(?!)"
    conversation_hedge: str = "(?!)"
    conversation_origin_claim: str = "(?!)"
    conversation_certainty: str = "(?!)"
    conversation_private_detail: str = "(?!)"
    conversation_work_claim: str = "(?!)"
    conversation_followup: str = "(?!)"
    conversation_correction: str = "(?!)"
    multi_bubble_request: str = "(?!)"
    story_request: str = "(?!)"
    money_offer: str = "(?!)"
    price_context: str = "(?!)"
    conversation_supplement: str = "(?!)"
    conversation_bridge: str = "(?!)"
    conversation_detail: str = "(?!)"
    shared_event: str = r"^(?:群公告|全群共享|群共享事件)[:：]"
    web_search_trigger: str = r"联网查|搜一下|最新消息"
    web_search_exclude: str = r"不要联网|别搜"
    web_search_sensitive: str = r"\d{11}|://"
    web_question_intent: str = (
        r"是什么|是啥|这啥|是谁|叫什么|什么意思|为什么|为啥|怎么[样办回搞用]|多少|几号|哪天|什么时候|在哪|哪个|哪些|区别|"
        r"真的假的|真假|真的.{0,20}吗|是不是|有没有|价格|多少钱|发售|上映|卡池|攻略|最新消息"
    )
    web_personal_skip: str = r"你想我|爱我|喜欢我|亲我|抱我|陪我|我难过|我累了|我饿了|早安|晚安"
    followup_context_trigger: str = (
        r"这个|那个|这张|那张|那件事|那个人|刚才|上次|他|她|它|真的吗|是吗|真的假的|"
        r"为什么|为啥|怎么了|后来呢|呢$|吗$"
    )
    filler_tool_narration: str = r"(?:我在网上刷到|网上刷到过|根据搜索|搜索结果显示|检索结果显示|检索到|联网查到)"
    filler_empty_evade: str = r"(?:怎么能随便|哪能随便|不能随便|不太好(?:说|讲|排|评价)|不好(?:说|排|评价)(?:啊|嘛|吧|呢)?|没法(?:说|排|评价)|不好说|这哪能)"
    filler_stance_marker: str = r"(?:最喜欢|最欣赏|最佩服|更(?:喜欢|佩服|欣赏|想)|第一是|排第一|我投|我选|偏向|偏爱|最讨厌|最烦|比.{1,6}更)"
    memory_question: str = r"[？?]|还记得"
    relationship_origin_question: str = (
        r"怎么认识|咋认识|如何认识|怎么熟|熟不熟|关系怎么样|关系好不好|怎么相处|初次见面|第一次见|印象怎么样|是什么关系|同班|同事|一起共事"
    )
    memory_consent: str = r"约好|说定|同意|答应"
    memory_refusal: str = r"不行|不同意|拒绝"
    memory_unsafe: str = r"<[/!]?(?:untrusted_memory_data|user_message|thought)|\[SYSTEM:"
    pre_gate: PreGateRulesConfig = Field(default_factory=PreGateRulesConfig)
    low_info_skip_patterns: LowInfoSkipRulesConfig = Field(default_factory=LowInfoSkipRulesConfig)
    profile_slot_validation: ProfileSlotValidationRulesConfig = Field(
        default_factory=ProfileSlotValidationRulesConfig
    )
    post_gate: PostGateRulesConfig = Field(default_factory=PostGateRulesConfig)
    fast_path_escalation_triggers: FastPathEscalationTriggersConfig = Field(
        default_factory=FastPathEscalationTriggersConfig
    )

    @classmethod
    def from_raw(cls, data: dict[str, Any]) -> GatesConfig:
        return cls.model_validate(data, extra="forbid")


class RuntimeConfig(BaseModel):
    """Unified snapshot of pipeline + gates config (atomically swapped on reload)."""

    pipeline: PipelineConfig
    gates: GatesConfig
