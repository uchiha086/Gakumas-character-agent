"""Pre-gate, post-gate, escalation, and regex ruleset config models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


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

