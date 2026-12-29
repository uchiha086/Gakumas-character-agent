"""RAG, context-budget, group-chat, and output-bubble config models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

_DEFAULT_MAX_TOTAL_TOKENS = 16384
_DEFAULT_ENHANCED_TOTAL_TOKENS = 24576
_DEFAULT_LONG_TOTAL_TOKENS = 32768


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
    work_name_terms: list[str] = Field(default_factory=list)
    work_aliases: dict[str, str] = Field(default_factory=dict)
    vector_fallback_enabled: bool = False
    vector_fallback_min_cosine: float = Field(default=0.46, ge=0.0, le=1.0)
    vector_fallback_max_entries: int = Field(default=2, ge=1, le=5)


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
    native_history_max_messages: int = Field(default=60, ge=4, le=60)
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
    natural_bilingual: bool = False
    private_library: Literal["base", "edited", "reviewed", "profile"] = "base"
    private_selective: bool = False
    private_rhythm: bool = False
    private_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    private_attunement: bool = False
    opener_chars: int = Field(default=3, ge=1, le=12)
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
    protected_recent_messages: int = Field(default=12, ge=1, le=24)
    max_total_tokens: int = Field(default=_DEFAULT_MAX_TOTAL_TOKENS, ge=1)
    enhanced_total_tokens: int = Field(default=_DEFAULT_ENHANCED_TOTAL_TOKENS, ge=1)
    long_total_tokens: int = Field(default=_DEFAULT_LONG_TOTAL_TOKENS, ge=1)
    dynamic_enabled: bool = True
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
    short_term_window_high_watermark: int = Field(default=48, ge=2)
    evict_batch_turns: int = Field(default=24, ge=1)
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

    @model_validator(mode="after")
    def _validate_budget_and_eviction(self) -> ContextBudgetConfig:
        fields = self.model_fields_set
        if (
            "max_total_tokens" in fields
            and self.max_total_tokens < _DEFAULT_MAX_TOTAL_TOKENS
            and "enhanced_total_tokens" not in fields
            and "long_total_tokens" not in fields
            and "dynamic_enabled" not in fields
        ):
            self.enhanced_total_tokens = self.max_total_tokens
            self.long_total_tokens = self.max_total_tokens
            self.dynamic_enabled = False
        else:
            if "enhanced_total_tokens" not in fields and self.enhanced_total_tokens < self.max_total_tokens:
                self.enhanced_total_tokens = self.max_total_tokens
            if "long_total_tokens" not in fields and self.long_total_tokens < self.enhanced_total_tokens:
                self.long_total_tokens = self.enhanced_total_tokens

        if not (self.max_total_tokens <= self.enhanced_total_tokens <= self.long_total_tokens):
            raise ValueError(
                "context_budget tiers must be non-decreasing: "
                f"max_total_tokens ({self.max_total_tokens}) <= "
                f"enhanced_total_tokens ({self.enhanced_total_tokens}) <= "
                f"long_total_tokens ({self.long_total_tokens})"
            )
        if self.evict_batch_turns >= self.short_term_window_high_watermark:
            raise ValueError(
                "evict_batch_turns must be strictly less than short_term_window_high_watermark: "
                f"{self.evict_batch_turns} >= {self.short_term_window_high_watermark}"
            )
        return self

