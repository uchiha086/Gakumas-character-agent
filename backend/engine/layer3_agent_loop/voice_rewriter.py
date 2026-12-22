"""Layer 3 pure-engine Stage-2 Voice Rewriter prompt builder (Option B)."""

from __future__ import annotations

from html import escape

from backend.engine.shared.models import CharacterCard, GroupContext, VoiceGuidancePlan


def _extract_system_section(template: str) -> str:
    idx = template.find("你是「")
    if idx == -1:
        idx = 0
    end_idx = template.find("\n---\n", idx)
    if end_idx != -1:
        return template[idx:end_idx].strip()
    return template[idx:].strip()


def _extract_user_template(template: str) -> str:
    marker = "<!-- 待改写模板 -->"
    idx = template.find(marker)
    if idx != -1:
        return template[idx + len(marker) :].strip()
    return "对方刚刚说：{{USER_INPUT}}\n草稿意思：\n{{BRAIN_DRAFT}}"


def build_rewrite_messages(
    *,
    template: str,
    card: CharacterCard,
    cultural_voice_rule: str,
    plan: VoiceGuidancePlan,
    user_input: str,
    brain_draft: str,
    brain_expr: str,
    group_context: GroupContext | None = None,
    recent_context: str = "",
) -> list[dict[str, str]]:
    """Build clean multi-turn acting messages (real user/assistant demos, zero raw lore dumps)."""
    fp = plan.voice_fingerprint
    fp_lines = [
        f"- 原作句长：p25={fp.char_length_p25:.0f}字 / 中位={fp.char_length_median:.0f}字 / p75={fp.char_length_p75:.0f}字 / 短爆句(≤16字)占比={fp.short_burst_ratio*100:.1f}%"
    ]
    for trait in fp.core_voice_traits[:3]:
        fp_lines.append(f"- {trait}")

    contr_lines: list[str] = []
    for ex in plan.contrastive_examples[:2]:
        contr_lines.append(
            f"- ✗坏例子（AI味）：{ex.bad_ai}\n"
            f"  ✓好例子（{card.name}）：{ex.good_character.replace(chr(10), ' / ')}（原因：{ex.why}）"
        )
    contr_text = "\n".join(contr_lines) if contr_lines else "（忌：写满前因后果的公文总结腔、审问式反问）"

    narration_rule = (
        "允许简洁括号动作描写。"
        if card.speech_style.use_action_narration
        else "严禁括号动作描写或星号旁白。"
    )
    sys_tpl = _extract_system_section(template)
    sys_replacements = {
        "{{CHARACTER_NAME}}": card.name,
        "{{CULTURAL_VOICE_RULE}}": cultural_voice_rule,
        "{{ALLOWED_EXPRESSIONS}}": ", ".join(card.expressions),
        "{{USE_ACTION_NARRATION_RULE}}": narration_rule,
        "{{VOICE_FINGERPRINT}}": "\n".join(fp_lines),
    }
    sys_rendered = sys_tpl
    for k, v in sys_replacements.items():
        sys_rendered = sys_rendered.replace(k, v)

    messages: list[dict[str, str]] = [{"role": "system", "content": sys_rendered}]

    # Inject genuine multi-turn user/assistant demonstration pairs for cadence mimicry (no fixed expr tag)
    for pair in plan.demo_pairs:
        messages.append({"role": "user", "content": pair.other})
        messages.append({"role": "assistant", "content": pair.reply})

    user_tpl = _extract_user_template(template)
    ctx_text = escape(recent_context.strip(), quote=False) if recent_context.strip() else "（无更早上下文）"
    if "{{RECENT_CONTEXT}}" not in user_tpl:
        user_tpl = "### 最近对话背景（仅供接梗参考）\n{{RECENT_CONTEXT}}\n---\n" + user_tpl
    speaker_hint = ""
    if group_context is not None and group_context.mode == "group" and group_context.speaker_name:
        speaker_hint = f"（群聊发言人：{group_context.speaker_name}）"
    user_replacements = {
        "{{AUDIENCE_REGISTER_CUE}}": plan.audience_cue or "保持角色自然鲜活口语。",
        "{{DIRECTOR_CUE}}": f"{plan.director_cue}\n草稿表情：{brain_expr}",
        "{{CONTRASTIVE_EXAMPLES}}": contr_text,
        "{{RECENT_CONTEXT}}": ctx_text,
        "{{USER_INPUT}}": f"{speaker_hint}{user_input}",
        "{{BRAIN_DRAFT}}": brain_draft.strip(),
    }
    final_user = user_tpl
    for k, v in user_replacements.items():
        final_user = final_user.replace(k, v)
    messages.append({"role": "user", "content": final_user})
    return messages
