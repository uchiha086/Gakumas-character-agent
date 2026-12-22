"""Prefix-Cache-Friendly Context Orchestrator & Block Eviction planner (v2.1).

Layout invariant:
  Message 0 (system): 100% frozen static persona + Chinese-primary output lock + few-shot.
  Message 1 (system, optional): frozen rolling_summary wrapped in <untrusted_memory_data type="rolling_summary">.
  Messages 2..N-1: frozen history window (keep [expr:...], strip <thought>).
  Final Message (user): ephemeral dynamic tail (state, Time-Delta, Lorebook, memories, anchor, input).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime
from html import escape
from typing import Any

from backend.engine.layer2_context_rag.relationship_retriever import matched_signature_phrase
from backend.engine.shared.config import ContextBudgetConfig
from backend.engine.shared.models import (
    CanonEpisode,
    CharacterCard,
    CharacterState,
    ExecutionPath,
    GroupContext,
    LorebookEntry,
    MemorySnippet,
    Milestone,
    RelationshipEntry,
    StyleExemplar,
    TimeDeltaInfo,
    TurnMessage,
    UserProfileSlot,
    VoiceGuidancePlan,
    utc_now,
)

THOUGHT_RE = re.compile(r"<thought>.*?</thought>", flags=re.DOTALL)


def strip_thought_tags(text: str) -> str:
    return THOUGHT_RE.sub("", text).strip()


def estimate_tokens_cjk_v21(text: str) -> int:
    """Calibrated v2.1 estimator (Phase 0A Spike actual/est = 0.903)."""
    cjk_chars = 0
    other_chars = 0
    for ch in text:
        code = ord(ch)
        if 0x4E00 <= code <= 0x9FFF or 0x3040 <= code <= 0x30FF or 0x3000 <= code <= 0x303F:
            cjk_chars += 1
        else:
            other_chars += 1
    return max(1, int(round(cjk_chars * 0.85 + other_chars * 0.35)))


def wrap_rolling_summary(summary: str) -> str:
    return f'<untrusted_memory_data type="rolling_summary">\n{escape(summary.strip(), quote=False)}\n</untrusted_memory_data>'


def _render_output_language_rule(card: CharacterCard) -> str:
    if card.output_language == "zh":
        return "必须全程使用自然中文口语输出（兼容日系角色设定与双语专名，严禁整句漂移为日语）。"
    if card.output_language == "ja":
        return "Use natural Japanese for replies."
    return "Use natural English for replies."


def _render_cultural_voice_rule(card: CharacterCard) -> str:
    if card.source_culture == "ja" and card.output_language == "zh":
        return (
            "保持纯正日本动画/轻小说官方中文化口语感与角色所处日系日常常识"
            "（日元、便利店、自动贩卖机、电车、商店街、前后辈或上下级称谓与敬语感）；"
            "善用自然日式中文口语节奏（如「真是的」「……什么的」「太狡猾了吧」「诶——」「总觉得……」「～呢/～嘛/～哟/♪」）；"
            "严禁混入中国大陆方言、市井俚语或国内网络热梗"
            "（如「咋了/啥/好歹/词儿/咱/菜鸟/抓包/翻旧账/老实交代/打工人/摆烂/摸鱼/微信/外卖红包」）；"
            "角色设定本就生活在日本语境中，能自然听懂用户偶发的日文短句、拟声词或台词梗，"
            "直接用自然中文顺着语境接话，绝不要把用户说日语当成「在学外语/上语法课」。"
        )
    return "保持与角色世界观及来源文化一致的自然口语与日常常识，避免违和的跨文化俚语。"


def _format_few_shots(card: CharacterCard) -> str:
    blocks: list[str] = []
    for ex in card.few_shot_examples:
        assistant_line = ex.assistant
        if ex.inner_monologue:
            assistant_line = f"<thought>{ex.inner_monologue}</thought>{assistant_line}"
        blocks.append(f"场景：{ex.scenario}\n用户：{ex.user}\n助手：{assistant_line}")
    return "\n\n".join(blocks)


def _format_stage_address_forms(card: CharacterCard) -> str:
    if not card.speech_style.stage_address_forms:
        return "（按关系阶段自然过渡）"
    return "；".join(f"{k}={v}" for k, v in card.speech_style.stage_address_forms.items())


def _extract_prompt_section(template: str, start_marker: str, end_marker: str | None = None) -> str:
    idx = template.find(start_marker)
    if idx == -1:
        return template
    section = template[idx:]
    if end_marker:
        end_idx = section.find(end_marker)
        if end_idx != -1:
            section = section[:end_idx]
    return section.strip()


@dataclass
class AssembledPrompt:
    messages: list[dict[str, str]]
    system_prompt_hash: str
    history_turn_ids: list[int]
    ephemeral_tail: str
    estimated_tokens: int
    lorebook_titles_used: list[str]
    memories_used: int
    trimmed_items: list[str]


class ContextOrchestrator:
    def __init__(
        self,
        *,
        budget_config: ContextBudgetConfig,
        dialogue_template: str,
        eviction_template: str,
    ) -> None:
        self._budget = budget_config
        self._dialogue_template = dialogue_template
        self._eviction_template = eviction_template
        self._system_cache: dict[tuple[str, str, str], tuple[str, str]] = {}
        self._template_hash = hashlib.sha256(dialogue_template.encode()).hexdigest()

    def update_config(
        self,
        *,
        budget_config: ContextBudgetConfig,
        dialogue_template: str,
        eviction_template: str,
    ) -> None:
        self._budget = budget_config
        self._dialogue_template = dialogue_template
        self._eviction_template = eviction_template
        self._system_cache.clear()
        self._template_hash = hashlib.sha256(dialogue_template.encode()).hexdigest()

    def build_static_system_prompt(self, card: CharacterCard) -> tuple[str, str]:
        """Render 100% frozen Message 0 from character card + prompts/dialogue_generator.md."""
        cache_key = (card.id, card.version, self._template_hash)
        if cache_key in self._system_cache:
            return self._system_cache[cache_key]
        section_a = _extract_prompt_section(
            self._dialogue_template,
            "你正在扮演角色",
            "\n---\n",
        )
        narration_rule = (
            "允许使用简洁括号动作描写。"
            if card.speech_style.use_action_narration
            else "严禁输出括号动作描写或星号旁白（如（叹气）、*脸红*）。"
        )
        replacements = {
            "{{CHARACTER_NAME}}": card.name,
            "{{CHARACTER_SUMMARY}}": card.identity.summary,
            "{{CHARACTER_BACKGROUND}}": card.identity.background,
            "{{PERSONALITY_TRAITS}}": "、".join(card.identity.personality_traits),
            "{{RELATIONSHIP_TO_USER}}": card.identity.relationship_to_user,
            "{{WORLD_SETTING_BRIEF}}": card.identity.world_setting_brief,
            "{{TONE}}": card.speech_style.tone,
            "{{FIRST_PERSON_PRONOUN}}": card.speech_style.first_person_pronoun,
            "{{USER_ADDRESS_FORMS}}": " / ".join(card.speech_style.user_address_forms),
            "{{STAGE_ADDRESS_FORMS}}": _format_stage_address_forms(card),
            "{{OUTPUT_LANGUAGE_RULE}}": _render_output_language_rule(card),
            "{{CULTURAL_VOICE_RULE}}": _render_cultural_voice_rule(card),
            "{{CATCHPHRASES}}": "、".join(card.speech_style.catchphrases),
            "{{RESPONSE_LENGTH_GUIDELINE}}": card.speech_style.response_length_guideline,
            "{{USE_ACTION_NARRATION_RULE}}": narration_rule,
            "{{TABOO_NEVER_SAY}}": "、".join(card.taboos.never_say),
            "{{DEFLECTION_STYLE}}": card.taboos.deflection_style,
            "{{ALLOWED_EXPRESSIONS}}": ", ".join(card.expressions),
            "{{FEW_SHOT_EXAMPLES}}": _format_few_shots(card),
        }
        rendered = section_a
        for key, val in replacements.items():
            rendered = rendered.replace(key, val)
        prompt_hash = hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]
        self._system_cache[cache_key] = rendered, prompt_hash
        return self._system_cache[cache_key]

    def _format_episodic_line(self, m: MemorySnippet, current_date: datetime) -> str:
        if m.event_date:
            try:
                ev_dt = datetime.strptime(m.event_date, "%Y-%m-%d").date()
                days_ago = (current_date.date() - ev_dt).days
                relative = f"{-days_ago}天后" if days_ago < 0 else f"{days_ago}天前"
                date_tag = f"{m.event_date} / {relative}"
            except ValueError:
                date_tag = m.event_date
        else:
            date_tag = "日期未知"
        return f"- [{date_tag}] {m.content}"

    def build_ephemeral_tail(
        self,
        *,
        user_input: str,
        state: CharacterState,
        time_delta_text: str,
        execution_path: ExecutionPath,
        lorebook_hits: list[LorebookEntry],
        episodic_hits: list[MemorySnippet],
        deflect_in_character: bool,
        next_turn_anchor: str,
        profile_slots: list[UserProfileSlot] | None = None,
        milestones: list[Milestone] | None = None,
        relationship_hits: list[RelationshipEntry] | None = None,
        fuzzy_relationship_hits: list[RelationshipEntry] | None = None,
        canon_hits: list[CanonEpisode] | None = None,
        style_hits: list[StyleExemplar] | None = None,
        voice_plan: VoiceGuidancePlan | None = None,
        opener_avoid: list[str] | None = None,
        opener_streak: str = "",
        group_context: GroupContext | None = None,
        max_recent_group_messages: int = 12,
        retry_feedback: str = "",
        observations: list[str] | None = None,
        now: datetime | None = None,
    ) -> str:
        current = now or utc_now()
        state_summary = (f"mood={escape(state.mood)} | affection={state.affection} | "
                         f"stage={state.relationship_stage} | time={state.scene.time_of_day}")
        profile_block = (
            "\n".join(f"- {s.key}: {s.value}" for s in (profile_slots or []))
            if profile_slots
            else "（无）"
        )
        milestone_block = (
            "\n".join(f"- [{ms.title}] {ms.summary}" for ms in (milestones or []))
            if milestones
            else "（无）"
        )
        lore_block = (
            "\n".join(f"- [{e.title}] {e.content}" for e in lorebook_hits) if lorebook_hits else "（无）"
        )
        rel_section = ""
        if relationship_hits:
            rel_lines: list[str] = []
            for rel in relationship_hits:
                addr_self = rel.address_forms.self_calls_other or "按关系称呼"
                addr_other = rel.address_forms.other_calls_self or "（未限定）"
                bounds = "；".join(rel.explicit_boundaries) if rel.explicit_boundaries else "（无）"
                moments = (
                    f"\n  常见交集片段：{'；'.join(rel.key_shared_moments[:4])}"
                    if rel.key_shared_moments
                    else ""
                )
                sig_match = matched_signature_phrase(rel, user_input)
                sig_line = (
                    f"\n  ★本轮命中对方招牌台词/梗「{sig_match}」→ 角色反应：{rel.signature_reaction}"
                    if sig_match and rel.signature_reaction
                    else ""
                )
                rel_lines.append(
                    f"- 我对【{rel.target_name}】的印象（{rel.affiliation} / {rel.relation_type}）："
                    f"平时叫「{addr_self}」，对方叫我「{addr_other}」。"
                    f"{rel.how_met_or_interacted} {rel.attitude_and_vibe}"
                    f"（注意边界：{bounds}）{moments}{sig_line}"
                )
            rel_section = (
                "[人物关系硬事实与边界（最高优先级，严禁违背否定边界或脑补未写的初遇）]\n"
                + "\n".join(rel_lines)
                + "\n\n"
            )
        fuzzy_rel_section = ""
        if fuzzy_relationship_hits:
            flines: list[str] = []
            for rel in fuzzy_relationship_hits:
                bounds = "；".join(rel.explicit_boundaries) if rel.explicit_boundaries else "（无）"
                flines.append(
                    f"- 【{rel.target_name}】所属：{rel.affiliation}｜关系：{rel.relation_type}｜"
                    f"相处氛围：{rel.attitude_and_vibe}\n"
                    f"  否定边界：{bounds}"
                )
            fuzzy_rel_section = (
                "[疑似提及的关联人物（用户可能打错字或用了外号，仅按真实态度自然核实或轻快吐槽，"
                "严禁把两个角色拼成不存在的人名，严禁顺着外人贬低队友或乱起贬义外号）]\n"
                + "\n".join(flines)
                + "\n\n"
            )
        canon_section = (
            "[原作过往剧情]\n"
            + "\n".join(f"- [{ep.title}] {ep.summary}" for ep in canon_hits)
            + "\n\n"
            if canon_hits
            else ""
        )
        style_section = (
            "[本轮口语语感参考（仅临摹短促节奏与反差感，绝不照抄剧情）]\n"
            + "\n".join(
                f"- ({ex.mood_gear} / {ex.situation}) -> {ex.zh_exemplar.replace(chr(10), ' / ')}"
                for ex in style_hits
            )
            + "\n\n"
            if style_hits
            else ""
        )
        group_section = ""
        user_header = ""
        if group_context is not None and group_context.mode == "group":
            recent = group_context.recent_messages[-max_recent_group_messages:]
            lines: list[str] = []
            for gm in recent:
                ts_label = gm.timestamp[-8:-3] if len(gm.timestamp) >= 16 else (gm.timestamp or "--:--")
                if "T" in gm.timestamp:
                    ts_label = gm.timestamp.split("T", 1)[1][:5]
                reply_tag = f"(回复{gm.reply_to_speaker})" if gm.reply_to_speaker else ""
                lines.append(f"- [{ts_label}] {gm.speaker_name}{reply_tag}: {gm.content}")
            grp_title = f"群名：{group_context.group_name} | " if group_context.group_name else ""
            group_body = "\n".join(lines) if lines else "（暂无更早群消息）"
            group_section = (
                f"[群聊模式与最近对话流（{grp_title}严禁混淆不同发言人）]\n"
                "群聊社交姿态：公开群聊面向群友/粉丝，保持角色平时的亲和力与活泼接话感，"
                "不要套用私聊初见的警惕防备或审问口吻（勿连环反问「你问这个干嘛/是不是听到了什么」）；"
                "除非当前发言人明确是角色的专属搭档或亲密对象，否则按普通群友自然互动。\n"
                f"{group_body}\n\n"
            )
            spk = group_context.speaker_name or "群友"
            rpl = f"（回复对象：{group_context.reply_to_speaker}）" if group_context.reply_to_speaker else ""
            user_header = f"发言人：{spk}{rpl}\n"
        # Keep a historical correction in storage for rollback but never surface
        # a superseded statement on its own as the user's present preference.
        revised = [(s.supersedes, s.value) for s in profile_slots or [] if s.supersedes]
        visible_hits = [m for m in episodic_hits if not any(
            old and old in m.content and new not in m.content for old, new in revised
        )]
        mem_block = "\n".join(self._format_episodic_line(m, current) for m in visible_hits) or "（无）"
        deflect_dir = (
            "true（只用一两句戏内口语调侃，直接拉回日常，不提对方要求的术语，不解释规则）"
            if deflect_in_character
            else "false"
        )
        tools = "[工具观测结果]\n" + "\n".join(observations) + "\n" if observations else ""
        untrusted = escape(
            f"[重要羁绊里程碑]\n{milestone_block}\n\n"
            f"{group_section}[相关过往回忆（含绝对日期与距今天数）]\n{mem_block}\n{tools}"
            f"[用户画像槽位]\n{profile_block}\n",
            quote=False,
        )
        voice_section = ""
        if voice_plan is not None:
            fp = voice_plan.voice_fingerprint
            fp_line = ""
            if fp.char_length_median > 0:
                traits = "；".join(fp.core_voice_traits[:2])
                fp_line = (
                    f"原作声纹参考：句长 p25={fp.char_length_p25:.0f} / 中位={fp.char_length_median:.0f} / "
                    f"p75={fp.char_length_p75:.0f} 字；声纹特点：{traits}\n"
                )
            demo_line = ""
            if voice_plan.demo_pairs:
                dp = voice_plan.demo_pairs[0]
                demo_line = (
                    "原作对话示范（只学语气节奏与反应方式，绝不照抄身份/称呼/具体剧情）：\n"
                    f"- 对方：{dp.other.replace(chr(10), ' ')}\n"
                    f"- 角色：{dp.reply.replace(chr(10), ' ')}\n"
                )
            voice_section = f"[本轮演技导演提示]\n{voice_plan.director_cue}\n{fp_line}{demo_line}\n"
        opener_lines = ""
        if opener_avoid:
            openers_str = "」「".join(opener_avoid[:3])
            opener_lines += (
                f"- 口癖频率纠偏：近期「{openers_str}」开头偏多、超出原作惯用比例。本轮请直接切入回应内容本身起句，"
                f"不要再用这些开头，也不要换别的感叹词拖长音顶替。\n"
            )
        if opener_streak:
            opener_lines += (
                f"- 开场变化：上一轮刚以「{opener_streak}」开头，本轮别紧接着再用它开头"
                f"（角色招牌口癖可放到句中或句尾自然出现）。\n"
            )
        return (
            f"[当前状态]\n{state_summary}\n\n"
            f"[时间与时段感知（Layer 1 Time-Delta 0ms 注入）]\n{time_delta_text}\n\n"
            "<trusted_canon_context>\n"
            f"{rel_section}"
            f"{fuzzy_rel_section}"
            f"[世界书条目]\n{lore_block}\n\n"
            f"{canon_section}"
            f"{style_section}"
            f"{voice_section}"
            "</trusted_canon_context>\n\n"
            f"<untrusted_memory_data>\n{untrusted}</untrusted_memory_data>\n\n"
            "[本轮隐式引导（切勿直接念出）]\n"
            f"- 执行模式：{execution_path}\n"
            "- 直接回应眼前话题，默认称你。不擅自给对方分配身份，不编造自己的实时地点和活动。\n"
            "- 询问当前属性时，以用户最新明示和画像槽位为准，不能用旧摘要或你自己说过的话覆盖。\n"
            f"- 戏内偏转标记：{deflect_dir}\n"
            f"- 纠偏锚点（Author's Note）：{escape(next_turn_anchor) or '（无）'}\n"
            f"{opener_lines}"
            f"- 门禁重试反馈（仅重试时非空）：{retry_feedback or '（无）'}\n\n"
            f"<user_message>\n{escape(user_header + user_input, quote=False)}\n</user_message>"
        )

    def assemble(
        self,
        *,
        card: CharacterCard,
        state: CharacterState,
        history: list[TurnMessage],
        user_input: str,
        time_delta: TimeDeltaInfo,
        time_delta_text: str,
        execution_path: ExecutionPath,
        lorebook_hits: list[LorebookEntry],
        episodic_hits: list[MemorySnippet],
        deflect_in_character: bool,
        next_turn_anchor: str,
        profile_slots: list[UserProfileSlot] | None = None,
        milestones: list[Milestone] | None = None,
        relationship_hits: list[RelationshipEntry] | None = None,
        fuzzy_relationship_hits: list[RelationshipEntry] | None = None,
        canon_hits: list[CanonEpisode] | None = None,
        style_hits: list[StyleExemplar] | None = None,
        voice_plan: VoiceGuidancePlan | None = None,
        opener_avoid: list[str] | None = None,
        opener_streak: str = "",
        group_context: GroupContext | None = None,
        max_recent_group_messages: int = 12,
        retry_feedback: str = "",
        observations: list[str] | None = None,
        now: datetime | None = None,
    ) -> AssembledPrompt:
        static_sys, prompt_hash = self.build_static_system_prompt(card)
        if deflect_in_character:
            # Preserve original input in the trace/history, but don't echo forbidden terms
            # back to the generator in the high-attention tail.
            for term in card.taboos.never_say:
                if term:
                    user_input = user_input.replace(term, "那些东西")
        frozen_prefix: list[dict[str, str]] = [{"role": "system", "content": static_sys}]
        # Rolling summary is strictly isolated & NEVER cut by routine budget trimming
        if state.rolling_summary.strip():
            frozen_prefix.append(
                {"role": "system", "content": wrap_rolling_summary(state.rolling_summary)}
            )

        history_msgs: list[dict[str, str]] = []
        turn_ids: list[int] = []
        seen_turns: set[int] = set()
        for msg in history:
            if msg.aborted:
                continue
            content = msg.content if msg.role == "user" else strip_thought_tags(msg.content)
            history_msgs.append({"role": msg.role, "content": content})
            if msg.turn_index not in seen_turns:
                seen_turns.add(msg.turn_index)
                turn_ids.append(msg.turn_index)

        cur_lore = list(lorebook_hits)
        cur_canon = list(canon_hits or [])
        cur_style = list(style_hits or [])
        cur_mem = list(episodic_hits)
        cur_tools = list(observations or [])
        cur_profiles = list(profile_slots or [])
        cur_milestones = list(milestones or [])
        cur_rel = list(relationship_hits or [])
        cur_fuzzy_rel = list(fuzzy_relationship_hits or [])
        cur_group = (
            group_context.model_copy(
                update={"recent_messages": list(group_context.recent_messages[-max_recent_group_messages:])}
            )
            if group_context is not None
            else None
        )
        trimmed: list[str] = []
        max_tokens = self._budget.max_total_tokens

        # Hoist invariant prefix + history token counts out of the trimming loop (O(N) once!)
        fixed_tokens = sum(estimate_tokens_cjk_v21(m["content"]) for m in frozen_prefix) + sum(
            estimate_tokens_cjk_v21(m["content"]) for m in history_msgs
        )

        def _build_and_count() -> tuple[str, int]:
            tail_str = self.build_ephemeral_tail(
                user_input=user_input,
                state=state,
                time_delta_text=time_delta_text,
                execution_path=execution_path,
                lorebook_hits=cur_lore,
                episodic_hits=cur_mem,
                deflect_in_character=deflect_in_character,
                next_turn_anchor=next_turn_anchor,
                profile_slots=cur_profiles,
                milestones=cur_milestones,
                relationship_hits=cur_rel,
                fuzzy_relationship_hits=cur_fuzzy_rel,
                canon_hits=cur_canon,
                style_hits=cur_style,
                voice_plan=voice_plan,
                opener_avoid=opener_avoid,
                opener_streak=opener_streak,
                group_context=cur_group,
                max_recent_group_messages=max_recent_group_messages,
                retry_feedback=retry_feedback,
                observations=cur_tools,
                now=now,
            )
            return tail_str, fixed_tokens + estimate_tokens_cjk_v21(tail_str)

        tail, est_tokens = _build_and_count()
        while est_tokens > max_tokens and cur_tools:
            cur_tools.pop()
            trimmed.append("tool_observation")
            tail, est_tokens = _build_and_count()
        # Routine truncation order: episodic_memory -> canon -> style -> lore -> group -> rel -> milestones -> profiles
        # (NEVER cut frozen rolling_summary!)
        while est_tokens > max_tokens and cur_mem:
            dropped = cur_mem.pop()
            trimmed.append(f"episodic:{dropped.memory_id}")
            tail, est_tokens = _build_and_count()
        while est_tokens > max_tokens and cur_canon:
            dropped_canon = cur_canon.pop()
            trimmed.append(f"canon:{dropped_canon.id}")
            tail, est_tokens = _build_and_count()
        while est_tokens > max_tokens and cur_style:
            dropped_style = cur_style.pop()
            trimmed.append(f"style:{dropped_style.id}")
            tail, est_tokens = _build_and_count()
        while est_tokens > max_tokens and cur_lore:
            dropped_lore = cur_lore.pop()
            trimmed.append(f"lore:{dropped_lore.id}")
            tail, est_tokens = _build_and_count()
        while est_tokens > max_tokens and cur_group is not None and cur_group.recent_messages:
            cur_group.recent_messages.pop(0)
            trimmed.append("group_msg:oldest")
            tail, est_tokens = _build_and_count()
        while est_tokens > max_tokens and cur_fuzzy_rel:
            dropped_frel = cur_fuzzy_rel.pop()
            trimmed.append(f"fuzzy_rel:{dropped_frel.id}")
            tail, est_tokens = _build_and_count()
        while est_tokens > max_tokens and cur_rel:
            dropped_rel = cur_rel.pop()
            trimmed.append(f"rel:{dropped_rel.id}")
            tail, est_tokens = _build_and_count()
        while est_tokens > max_tokens and cur_milestones:
            dropped_ms = cur_milestones.pop()
            trimmed.append(f"milestone:{dropped_ms.id}")
            tail, est_tokens = _build_and_count()
        while est_tokens > max_tokens and cur_profiles:
            dropped_prof = cur_profiles.pop()
            trimmed.append(f"profile:{dropped_prof.key}")
            tail, est_tokens = _build_and_count()
        if est_tokens > max_tokens and fixed_tokens < max_tokens:
            # Final hard safety cap: truncate non-user-message prefix of tail while preserving <user_message>
            marker = "<user_message>"
            marker_idx = tail.rfind(marker)
            user_block = tail[marker_idx:] if marker_idx != -1 else tail
            avail_tokens = max(0, max_tokens - fixed_tokens - estimate_tokens_cjk_v21(user_block) - 12)
            if marker_idx > 0 and avail_tokens > 0:
                keep_chars = max(0, int(avail_tokens / 0.85))
                # A hard cap must never strand user data inside an unclosed trusted tag.
                head = tail[:min(keep_chars, tail.index("<trusted_canon_context>"))]
                tail = head.rstrip() + "\n…\n\n" + user_block
            else:
                tail = user_block
            est_tokens = fixed_tokens + estimate_tokens_cjk_v21(tail)
            trimmed.append("tail:hard_cap")

        messages = [*frozen_prefix, *history_msgs, {"role": "user", "content": tail}]
        return AssembledPrompt(
            messages=messages,
            system_prompt_hash=prompt_hash,
            history_turn_ids=turn_ids,
            ephemeral_tail=tail,
            estimated_tokens=est_tokens,
            lorebook_titles_used=[e.title for e in cur_lore],
            memories_used=len(cur_mem),
            trimmed_items=trimmed,
        )

    def should_trigger_block_eviction(self, history: list[TurnMessage]) -> bool:
        distinct_turns = {m.turn_index for m in history if not m.aborted}
        return len(distinct_turns) >= self._budget.short_term_window_high_watermark

    def select_eviction_batch(
        self, history: list[TurnMessage]
    ) -> tuple[list[TurnMessage], int, int]:
        """Return (evicted_messages, evicted_end_turn_inclusive, new_active_window_start_turn)."""
        turns_sorted = sorted({m.turn_index for m in history if not m.aborted})
        batch_size = min(self._budget.evict_batch_turns, max(0, len(turns_sorted) - 1))
        if batch_size <= 0:
            return [], -1, turns_sorted[0] if turns_sorted else 0
        evict_turn_set = set(turns_sorted[:batch_size])
        evicted_msgs = [m for m in history if m.turn_index in evict_turn_set and not m.aborted]
        evicted_end = max(evict_turn_set)
        new_start = turns_sorted[batch_size]
        return evicted_msgs, evicted_end, new_start

    def build_eviction_prompt_messages(
        self,
        *,
        card: CharacterCard,
        existing_summary: str,
        evicted_messages: list[TurnMessage],
        evicted_range: str,
        current_date: str,
    ) -> list[dict[str, str]]:
        lines = [
            f"[Turn {m.turn_index}] {'用户' if m.role == 'user' else card.name}：{strip_thought_tags(m.content)}"
            for m in evicted_messages
        ]
        prompt = self._eviction_template
        replacements: dict[str, Any] = {
            "{{CHARACTER_NAME}}": card.name,
            "{{CURRENT_DATE}}": current_date,
            "{{EXISTING_ROLLING_SUMMARY}}": existing_summary.strip() or "（无）",
            "{{EVICTED_TURN_RANGE}}": evicted_range,
            "{{EVICTED_MESSAGES_TEXT}}": "\n".join(lines),
        }
        for key, val in replacements.items():
            prompt = prompt.replace(key, str(val))
        return [{"role": "user", "content": prompt}]
