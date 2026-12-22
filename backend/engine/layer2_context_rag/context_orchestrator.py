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
from typing import Any

from backend.engine.shared.config import ContextBudgetConfig
from backend.engine.shared.models import (
    CanonEpisode,
    CharacterCard,
    CharacterState,
    ExecutionPath,
    LorebookEntry,
    MemorySnippet,
    Milestone,
    TimeDeltaInfo,
    TurnMessage,
    UserProfileSlot,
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
    return f'<untrusted_memory_data type="rolling_summary">\n{summary.strip()}\n</untrusted_memory_data>'


def _render_output_language_rule(card: CharacterCard) -> str:
    if card.output_language == "zh":
        return "必须全程使用自然中文口语输出（兼容日系角色设定与双语专名，严禁整句漂移为日语）。"
    if card.output_language == "ja":
        return "Use natural Japanese for replies."
    return "Use natural English for replies."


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

    def build_static_system_prompt(self, card: CharacterCard) -> tuple[str, str]:
        """Render 100% frozen Message 0 from character card + prompts/dialogue_generator.md."""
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
        return rendered, prompt_hash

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
        canon_hits: list[CanonEpisode] | None = None,
        retry_feedback: str = "",
        observations: list[str] | None = None,
        now: datetime | None = None,
    ) -> str:
        current = now or utc_now()
        state_summary = (
            f"mood={state.mood} | affection={state.affection} | stage={state.relationship_stage} | "
            f"scene={state.scene.location}({state.scene.time_of_day}) {state.scene.activity}".strip()
        )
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
        canon_section = (
            "[原作过往剧情]\n"
            + "\n".join(f"- [{ep.title}] {ep.summary}" for ep in canon_hits)
            + "\n\n"
            if canon_hits
            else ""
        )
        mem_block = (
            "\n".join(self._format_episodic_line(m, current) for m in episodic_hits)
            if episodic_hits
            else "（无）"
        )
        deflect_dir = (
            "true（只用一两句戏内口语调侃，直接拉回日常，不提对方要求的术语，不解释规则）"
            if deflect_in_character
            else "false"
        )
        tools = "[工具观测结果]\n" + "\n".join(observations) + "\n" if observations else ""
        return (
            f"[当前状态]\n{state_summary}\n\n"
            f"[时间与时段感知（Layer 1 Time-Delta 0ms 注入）]\n{time_delta_text}\n\n"
            "<untrusted_memory_data>\n"
            f"[用户画像槽位]\n{profile_block}\n\n"
            f"[重要羁绊里程碑]\n{milestone_block}\n\n"
            f"[世界书条目]\n{lore_block}\n\n"
            f"{canon_section}"
            f"[相关过往回忆（含绝对日期与距今天数）]\n{mem_block}\n"
            f"{tools}</untrusted_memory_data>\n\n"
            "[本轮隐式引导（切勿直接念出）]\n"
            f"- 执行模式：{execution_path}\n"
            f"- 戏内偏转标记：{deflect_dir}\n"
            f"- 纠偏锚点（Author's Note）：{next_turn_anchor or '（无）'}\n"
            f"- 门禁重试反馈（仅重试时非空）：{retry_feedback or '（无）'}\n\n"
            f"<user_message>\n{user_input}\n</user_message>"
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
        canon_hits: list[CanonEpisode] | None = None,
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
        cur_mem = list(episodic_hits)
        cur_tools = list(observations or [])
        trimmed: list[str] = []
        max_tokens = self._budget.max_total_tokens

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
                profile_slots=profile_slots,
                milestones=milestones,
                canon_hits=cur_canon,
                retry_feedback=retry_feedback,
                observations=cur_tools,
                now=now,
            )
            total = sum(estimate_tokens_cjk_v21(m["content"]) for m in frozen_prefix)
            total += sum(estimate_tokens_cjk_v21(m["content"]) for m in history_msgs)
            total += estimate_tokens_cjk_v21(tail_str)
            return tail_str, total

        tail, est_tokens = _build_and_count()
        while est_tokens > max_tokens and cur_tools:
            cur_tools.pop()
            trimmed.append("tool_observation")
            tail, est_tokens = _build_and_count()
        # Routine truncation order: episodic_memory -> lorebook_low_priority (NEVER rolling_summary!)
        while est_tokens > max_tokens and cur_mem:
            dropped = cur_mem.pop()
            trimmed.append(f"episodic:{dropped.memory_id}")
            tail, est_tokens = _build_and_count()
        while est_tokens > max_tokens and cur_canon:
            dropped_canon = cur_canon.pop()
            trimmed.append(f"canon:{dropped_canon.id}")
            tail, est_tokens = _build_and_count()
        while est_tokens > max_tokens and cur_lore:
            dropped_lore = cur_lore.pop()
            trimmed.append(f"lore:{dropped_lore.id}")
            tail, est_tokens = _build_and_count()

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
