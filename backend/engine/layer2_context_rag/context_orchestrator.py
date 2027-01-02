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
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from typing import Any

from backend.engine.layer2_context_rag.group_prompt import (
    GROUP_PUBLIC_MEMORY_HEADER,
    GROUP_RECENT_IMAGES_HEADER,
    build_group_author_note_lines,
)
from backend.engine.layer2_context_rag.relationship_retriever import matched_signature_phrase
from backend.engine.layer2_context_rag.world_prompt import _render_world_canon_section
from backend.engine.shared.audience import VerifiedAudience
from backend.engine.shared.config import ContextBudgetConfig
from backend.engine.shared.models import (
    CanonEpisode,
    CanonLineHit,
    CanonSceneHit,
    CharacterCard,
    CharacterState,
    ExecutionPath,
    GroupContext,
    GroupMessageItem,
    GroupPublicMemory,
    LorebookEntry,
    MemorySnippet,
    Milestone,
    RelationshipEntry,
    ReplyPlan,
    SpeakerPolicy,
    StyleExemplar,
    TimeDeltaInfo,
    TurnMessage,
    UserProfileSlot,
    VoiceAnchor,
    VoiceGuidancePlan,
    WorldCanonSelection,
    utc_now,
)
from backend.engine.shared.text_utils import (
    render_cultural_voice_rule,
    render_output_language_rule,
    strip_thought_tags,  # noqa: F401
)
from backend.engine.shared.visual_text import split_caption

_EMPTY_FACT_MISS_Q_RE = re.compile(
    r"以前|上次|答应|说过|许过|约定|让我等|等我|单曲|什么歌|哪些歌|代表曲|生日|身高|血型|"
    r"忘了|约会|你和我|咱们"
)
_GROUP_RESEARCH_NOTE_RE = re.compile(r"\s*\[联网检索参考\].*?(?:\[/联网检索参考\]|$)", re.DOTALL)
_GROUP_FACE_TAG_RE = re.compile(r"<faceType=[^>]*>", re.IGNORECASE)
_GROUP_AT_TAG_RE = re.compile(r"<@[^>\s]+>")
_GROUP_STICKER_MARKER_RE = re.compile(r"\[表情包(?:[·:：][^\]]*)?\]")
_ROLE_BOUNDARY_CUE_RE = re.compile(
    r"制作人|担当|老板|主人|宝宝|宝贝|老婆|老公|恋人|恋爱|交往|约会|喜欢我|爱我|专属"
)


def _clean_group_history_text(text: str) -> str:
    """Strip stale web-research notes, QQ face/at tags, and sticker log markers (non-mutating)."""
    s = _GROUP_RESEARCH_NOTE_RE.sub("", text)
    s = _GROUP_FACE_TAG_RE.sub("", s)
    s = _GROUP_AT_TAG_RE.sub("", s)
    s = _GROUP_STICKER_MARKER_RE.sub("", s)
    return s.strip()
_MOOD_LABELS_ZH: dict[str, str] = {
    "neutral": "平静自然",
    "calm": "平静放松",
    "happy": "挺开心",
    "playful": "有点想逗人玩",
    "excited": "兴致很高",
    "shy": "有点害羞",
    "annoyed": "有点不爽",
    "sad": "有点低落",
    "tired": "有点疲惫",
    "worried": "有点挂念",
    "surprised": "有点意外",
    "embarrassed": "有点不好意思",
}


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


def _render_cultural_voice_rule(card: CharacterCard) -> str:
    """Compatibility alias for render_cultural_voice_rule."""
    return render_cultural_voice_rule(card)


def _format_few_shots(card: CharacterCard, max_examples: int = 6) -> str:
    blocks: list[str] = []
    for ex in card.few_shot_examples[:max_examples]:
        # R1: never render inner_monologue as <thought> in static few-shot examples.
        assistant_line = ex.assistant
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


def _render_relationship_sections(
    *,
    relationship_hits: list[RelationshipEntry] | None,
    fuzzy_relationship_hits: list[RelationshipEntry] | None,
    supplement_relationship_hits: list[RelationshipEntry] | None,
    user_input: str,
) -> tuple[str, str, str]:
    rel_section = ""
    if relationship_hits:
        rel_lines: list[str] = []
        for rel in relationship_hits:
            addr_self = rel.address_forms.self_calls_other or "按关系称呼"
            addr_other = rel.address_forms.other_calls_self or "（未限定）"
            bounds = "；".join(rel.explicit_boundaries) if rel.explicit_boundaries else "（无）"
            moments = (
                f"\n  常见交集片段：{'；'.join(rel.key_shared_moments[:2])}"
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
            "[人物关系事实与边界（勿违背否定边界或脑补未写的初遇）]\n"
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
    sup_rel_section = ""
    if supplement_relationship_hits:
        sup_lines = [
            f"- 【{escape(r.target_name, quote=False)}】（{escape(r.relation_type, quote=False)}）："
            f"{escape(r.attitude_and_vibe, quote=False)}"
            for r in supplement_relationship_hits
        ]
        sup_rel_section = (
            "[本轮话题相关的人物相处印象（你与这些人的真实相处态度素材，按问题挑最贴切的用，"
            "不用逐个点名，也不用把整段照念出来）]\n"
            + "\n".join(sup_lines)
            + "\n\n"
        )
    return rel_section, fuzzy_rel_section, sup_rel_section


def _render_canon_section(
    *,
    canon_hits: list[CanonEpisode] | None,
    canon_trait_hint: str,
    is_owner_sp: bool,
    p_title: str,
) -> str:
    if not canon_hits:
        return ""
    trait_line = (
        f"\n- 这些经历体现出的性格倾向：{escape(canon_trait_hint)}"
        if canon_trait_hint.strip()
        else ""
    )
    canon_lines_text = "\n".join(
        f"- [{ep.arc_path + '｜' if ep.arc_path and ep.arc_path not in ep.title else ''}"
        f"{ep.title}] {ep.summary.replace('{user}', p_title)}"
        for ep in canon_hits
    )
    return (
        "[原作过往剧情]\n"
        "（以下是你亲身经历的事实记录：相关时直接以第一人称“我”回忆讲述，"
        "不要照念第三人称简介，也不要说成别人的故事；"
        "若对方提到的约会/往事与其中某段相近但细节不完全一致，先说出你记得的相关片段并自然核对，"
        "不要一口咬死“从来没发生过”。"
        + (
            f"当前发言人是你的专属{p_title}，其中「制作人」的戏份就是当前这位{p_title}与你一起经历的。"
            if is_owner_sp
            else ""
        )
        + f"）\n{canon_lines_text}{trait_line}\n\n"
    )


def _render_scene_section(
    *,
    canon_scene_hits: list[CanonSceneHit] | None,
    canon_line_hits: list[CanonLineHit] | None,
    bilingual_display: bool,
    p_title: str,
) -> str:
    if not (canon_scene_hits or canon_line_hits):
        return ""

    def _render_scene_text(zh: str | None, jp: str) -> str:
        jp_clean = jp.replace("\n", " ").replace("{user}", p_title)
        if not bilingual_display:
            selected = (zh or jp).replace("\n", " ").replace("{user}", p_title)
            return escape(selected, quote=False)
        if zh:
            zh_clean = zh.replace("\n", " ").replace("{user}", p_title)
            return (
                escape(zh_clean, quote=False)
                + "〔原文："
                + escape(jp_clean, quote=False)
                + "〕"
            )
        return escape(jp_clean, quote=False)

    excerpt_lines: list[str] = []
    for scene in canon_scene_hits or []:
        excerpt_lines.append(
            f"- 《{escape(scene.title, quote=False)}》"
            f"（场景原文·第{scene.start_line}-{scene.end_line}行）"
        )
        for turn in scene.turns:
            speaker = turn.speaker.replace("{user}", p_title)
            excerpt_lines.append(
                f"  {escape(speaker, quote=False)}："
                + _render_scene_text(turn.zh_ref, turn.jp_text)
            )
    for line in canon_line_hits or []:
        speaker = line.speaker.replace("{user}", p_title)
        excerpt_lines.append(
            f"- 《{escape(line.title, quote=False)}》第{line.line_index}行 "
            f"{escape(speaker, quote=False)}："
            + _render_scene_text(line.zh_ref, line.jp_text)
        )
    return (
        "[原作剧情场景与台词节选]\n"
        "（以下是你亲历剧情的场景与台词；中文译文用于理解，日文原文为语义依据，"
        "若译文与原文有出入以日文为准。相关时用自己的话自然回忆，可引用其中短句，"
        "但不要整段照搬，也不要用整段日文原文回复中文提问。）\n"
        + "\n".join(excerpt_lines)
        + "\n\n"
    )


def _render_style_block(
    *,
    style_hits: list[StyleExemplar] | None,
    voice_plan: VoiceGuidancePlan | None,
    voice_anchor_pairs: list[VoiceAnchor] | None,
    max_ex_chars: int,
    voice_guidance_cfg: Any,
) -> str:
    style_section = (
        "[本轮口语语感参考（仅临摹短促节奏与反差感，绝不照抄剧情）]\n"
        + "\n".join(
            f"- ({ex.mood_gear} / {ex.situation}) -> "
            + ex.zh_exemplar.replace(chr(10), " / ")[:max_ex_chars]
            for ex in style_hits
        )
        + "\n"
        if style_hits
        else ""
    )
    anchor_section = ""
    if voice_anchor_pairs:
        pair_blocks = [
            f"片段{idx}：\n对方：{p.other.strip()}\n你：{p.reply.strip()}"
            for idx, p in enumerate(voice_anchor_pairs, 1)
        ]
        anchor_section = (
            "[语感示范片段（只借反应方式、节奏与口吻；片段里的人名和情境与当前聊天无关，不要照搬或当事实）]\n"
            + "\n".join(pair_blocks)
            + "\n\n"
        )
    voice_section = ""
    if voice_plan is not None:
        vg = voice_guidance_cfg
        fp = voice_plan.voice_fingerprint
        fp_line = ""
        if vg.render_fingerprint and fp.char_length_median > 0:
            traits = "；".join(fp.core_voice_traits[:2])
            fp_line = (
                f"原作声纹参考：句长 p25={fp.char_length_p25:.0f} / 中位={fp.char_length_median:.0f} / "
                f"p75={fp.char_length_p75:.0f} 字；声纹特点：{traits}\n"
            )
        demo_line = ""
        if vg.render_demo_pairs and voice_plan.demo_pairs:
            dp = voice_plan.demo_pairs[0]
            demo_line = (
                "原作对话示范（只学语气节奏与反应方式，绝不照抄身份/称呼/具体剧情）：\n"
                f"- 对方：{dp.other.replace(chr(10), ' ')}\n"
                f"- 角色：{dp.reply.replace(chr(10), ' ')}\n"
            )
        cue = voice_plan.director_cue
        if vg.director_cue_max_chars > 0:
            cue = cue[: vg.director_cue_max_chars]
        voice_section = f"[本轮演技导演提示]\n{cue}\n{fp_line}{demo_line}\n"
    if not (style_section or voice_section or anchor_section):
        return ""
    return (
        "<trusted_style_reference>\n"
        f"{anchor_section}{style_section}{voice_section}"
        "</trusted_style_reference>\n\n"
    )


_INLINE_MENTION_RE = re.compile(r"<@!?([A-Za-z0-9_-]{1,160})>")


def _render_inline_mentions(text: str, mentioned_map: dict[str, str]) -> str:
    """Render raw QQ `<@openid>` tags as `@nickname` inside prompt view without mutating stored input."""
    if not mentioned_map or "<@" not in text:
        return text
    return _INLINE_MENTION_RE.sub(
        lambda m: f"@{mentioned_map[m.group(1)]}" if m.group(1) in mentioned_map else m.group(0),
        text,
    )


def _render_group_untrusted_parts(
    *,
    group_context: GroupContext | None,
    interaction_target: str,
    group_public_memories: list[GroupPublicMemory] | None,
    is_group: bool,
    is_owner_sp: bool,
    native_group_history: bool,
    max_recent_group_messages: int,
) -> tuple[str, str, str]:
    group_section = ""
    group_public_section = ""
    user_header = ""
    cur_group_public = list(group_public_memories or [])
    if is_group and group_context is not None:
        if not native_group_history:
            recent = group_context.recent_messages[-max_recent_group_messages:]
            lines: list[str] = []
            for gm in recent:
                ts_label = gm.timestamp[-8:-3] if len(gm.timestamp) >= 16 else (gm.timestamp or "--:--")
                if "T" in gm.timestamp:
                    ts_label = gm.timestamp.split("T", 1)[1][:5]
                reply_tag = f"(回复{gm.reply_to_speaker})" if gm.reply_to_speaker else ""
                spk_name = (gm.speaker_name or "群友").strip() or "群友"
                spk_label = f"同群机器人·{spk_name}" if (gm.is_bot and not gm.is_self) else spk_name
                lines.append(
                    f"- [{ts_label}] {spk_label}{reply_tag}: {_clean_group_history_text(strip_thought_tags(gm.content))}"
                )
            grp_title = f"群名：{group_context.group_name} | " if group_context.group_name else ""
            group_body = "\n".join(lines) if lines else "（暂无更早群消息）"
            posture = (
                "当前发言人就是你的专属制作人：像平时和制作人相处那样自然亲近、有默契，不用按普通群友的生分口吻。\n"
                if is_owner_sp
                else "除非当前发言人明确是角色的专属搭档或亲密对象，否则按普通群友自然互动。\n"
            )
            if interaction_target:
                posture = ""
            group_section = (
                f"[群聊模式与最近对话流（{grp_title}严禁混淆不同发言人）]\n"
                "群聊社交姿态：在群聊中与多人自然互动，保持角色平时的亲和力与活泼接话感，"
                "不要套用私聊初见的警惕防备或审问口吻（勿连环反问「你问这个干嘛/是不是听到了什么」）；"
                f"{posture}"
                f"{group_body}\n\n"
            )
        if group_context.recent_images:
            image_lines: list[str] = []
            for img in group_context.recent_images[-6:]:
                ts_label = img.timestamp.split("T", 1)[1][:5] if "T" in img.timestamp else (img.timestamp or "--:--")
                caption = _clean_group_history_text(split_caption(img.caption).public or "（暂无说明）")[:360]
                entity_tag = f"（实体：{'、'.join(img.entities[:4])}）" if img.entities else ""
                image_lines.append(
                    f"- [{ts_label}] {img.speaker_name or '群成员'} 发送的图片：{caption}{entity_tag}"
                )
            group_section += (
                GROUP_RECENT_IMAGES_HEADER
                + "\n".join(image_lines)
                + "\n\n"
            )
        spk = group_context.speaker_name or "群友"
        if interaction_target:
            rpl = f"（指定对话对象：{interaction_target}）"
        else:
            rpl = f"（回复对象：{group_context.reply_to_speaker}）" if group_context.reply_to_speaker else ""
        if group_context.reply_to_excerpt:
            excerpt = group_context.reply_to_excerpt.strip().replace("\n", " ")[:40]
            label = "背景摘录" if interaction_target else "提到的原话"
            if group_context.reply_to_is_bot:
                label = "引用你之前的回复"
            rpl += f"（{label}：「{excerpt}」）"
        mentions_tag = (
            f"（本条提及：{'、'.join(group_context.mentioned_names)}）"
            if group_context.mentioned_names and not interaction_target
            else ""
        )
        user_header = f"发言人：{spk}{rpl}{mentions_tag}\n"
    if is_group and cur_group_public:
        group_public_section = (
            GROUP_PUBLIC_MEMORY_HEADER
            + "\n".join(
                f"- {escape(item.content, quote=False)}" for item in cur_group_public
            )
            + "\n\n"
        )
    return group_section, group_public_section, user_header


def _render_role_section(
    *,
    speaker_policy: SpeakerPolicy | None,
    is_owner_sp: bool,
    p_title: str,
    is_group: bool = False,
    user_input: str = "",
) -> str:
    if speaker_policy is None or not speaker_policy.role_directive.strip():
        return ""
    role_label = speaker_policy.role_label or ("Owner" if speaker_policy.is_owner else "访客")
    if (
        is_group
        and not is_owner_sp
        and not speaker_policy.lock_relationship
        and not _ROLE_BOUNDARY_CUE_RE.search(user_input)
    ):
        return (
            "[当前对话者身份]\n"
            f"对方是普通群友（非{p_title}），按熟人/朋友分寸自然聊，不称呼「{p_title}」或建立恋爱关系。\n\n"
        )
    shared_rule = (
        f"- 共享记忆说明：原作剧情里「制作人」与「{p_title}」指代的共同经历，就是你和当前这位{role_label}的共同经历；"
        "即使对方本轮没口头说“我是制作人”，也不能因此否认这些共同经历或把对方当外人。\n"
        if is_owner_sp
        else ""
    )
    return (
        "[当前对话者身份与关系边界（仅作用于本轮）]\n"
        f"- 说话人身份：{role_label}\n"
        f"- 边界：{speaker_policy.role_directive.strip()}\n"
        f"{shared_rule}\n"
    )


def _render_author_note_lines(
    *,
    is_group: bool,
    qq_stickers: bool,
    group_context: GroupContext | None,
    interaction_target: str,
    is_owner_sp: bool,
    p_title: str,
    group_register_note: str,
    speaker_familiarity_note: str,
    mood_zh: str,
    private_register: str,
    has_group_public: bool,
    deflect_in_character: bool,
    next_turn_anchor: str,
    retry_feedback: str,
    opener_avoid: list[str] | None,
    opener_streak: str,
    reply_plan: ReplyPlan | None,
    canon_hits: list[CanonEpisode] | None,
    has_fact_context: bool,
    user_input: str,
    is_qq_c2c: bool = False,
) -> list[str]:
    note_lines: list[str] = []
    if is_group and group_context is not None:
        note_lines, opener_avoid, opener_streak = build_group_author_note_lines(
            group_context=group_context,
            interaction_target=interaction_target,
            is_owner_sp=is_owner_sp,
            p_title=p_title,
            group_register_note=group_register_note,
            speaker_familiarity_note=speaker_familiarity_note,
            mood_zh=mood_zh,
            qq_stickers=qq_stickers,
            has_group_public=has_group_public,
            deflect_in_character=deflect_in_character,
            opener_avoid=opener_avoid,
            opener_streak=opener_streak,
            user_input=user_input,
        )
    else:
        cue = escape(private_register, quote=False) or "像平时给朋友发消息那样自然聊天。"
        note_lines.append(f"你现在心情{mood_zh}。{cue}")
    if deflect_in_character:
        note_lines.append("对方刚才的话越界了：用你的性格随口调侃岔开，一两句就够，别解释规则，也别复述那些词。")
    if next_turn_anchor.strip():
        note_lines.append(f"提醒：{escape(next_turn_anchor.strip(), quote=False)}")
    if retry_feedback.strip():
        note_lines.append(f"重说提醒：{escape(retry_feedback.strip(), quote=False)}")
    if reply_plan is not None and not deflect_in_character:
        facts = [escape(cue, quote=False) for cue in reply_plan.fact_cues[:3]]
        note_lines.extend(facts)
        if len(facts) < 2:
            note_lines.extend(escape(cue, quote=False) for cue in reply_plan.cues[: 2 - len(facts)])
    return note_lines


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
    web_delivered: bool = False
    image_delivered_ids: list[str] = field(default_factory=list)
    group_message_indices: list[int] = field(default_factory=list)
    group_messages_kept: int = 0
    group_memories_kept: int = 0
    history_turns_dropped: int = 0
    exceeds_budget: bool = False
    prompt_token_breakdown: dict[str, int] = field(default_factory=dict)
    voice_register: str = "private_default"
    used_voice_anchor_ids: list[str] = field(default_factory=list)
    used_canon_ids: list[str] = field(default_factory=list)
    used_canon_scene_ids: list[str] = field(default_factory=list)
    used_canon_line_ids: list[str] = field(default_factory=list)
    used_world_fact_ids: list[str] = field(default_factory=list)
    used_world_relation_ids: list[str] = field(default_factory=list)
    used_world_event_ids: list[str] = field(default_factory=list)


@dataclass
class _TrimState:
    cur_lore: list[LorebookEntry]
    cur_canon: list[CanonEpisode]
    cur_canon_scenes: list[CanonSceneHit]
    cur_canon_lines: list[CanonLineHit]
    cur_style: list[StyleExemplar]
    cur_anchors: list[VoiceAnchor]
    cur_mem: list[MemorySnippet]
    cur_tools: list[str]
    cur_profiles: list[UserProfileSlot]
    cur_milestones: list[Milestone]
    cur_rel: list[RelationshipEntry]
    cur_fuzzy_rel: list[RelationshipEntry]
    cur_sup_rel: list[RelationshipEntry]
    cur_world: WorldCanonSelection | None
    cur_group: GroupContext | None
    cur_group_public: list[GroupPublicMemory]
    preferred: dict[int, int]


def _prepare_group_window(
    *,
    group_context: GroupContext | None,
    reply_plan: ReplyPlan | None,
    window_limit: int,
) -> tuple[GroupContext | None, dict[int, int]]:
    preferred: dict[int, int] = {}
    selected = list(group_context.recent_messages) if group_context else []
    if reply_plan and reply_plan.preferred_history:
        preferred = {
            id(selected[i]): len(reply_plan.preferred_history) - rank
            for rank, i in enumerate(reply_plan.preferred_history)
            if 0 <= i < len(selected)
        }
        if group_context and group_context.reply_to_message_id:
            for item in selected:
                if item.matches_reference(group_context.reply_to_message_id):
                    preferred[id(item)] = len(selected) + 1
        if len(selected) > window_limit:
            order = sorted(range(len(selected)), key=lambda i: (preferred.get(id(selected[i]), 0), i))
            selected = [selected[i] for i in sorted(order[-window_limit:])]
    cur_group = (
        group_context.model_copy(update={"recent_messages": selected[-window_limit:]})
        if group_context is not None
        else None
    )
    return cur_group, preferred


def _resolve_effective_trim_orders(
    *,
    base_order: list[str],
    cur_web: str,
    is_group_native: bool,
    reply_plan: ReplyPlan | None,
) -> tuple[list[str], list[str]]:
    floor_order = base_order
    trim_cats = floor_order
    if (cur_web or is_group_native) and not (reply_plan and reply_plan.required_ids):
        trim_cats = [c for c in trim_cats if c != "group_message"] + ["group_message"]
        incidental = {"canon_story", "canon_scene", "world_canon"}
        floor_order = sorted(floor_order, key=lambda c: c not in incidental)
    return trim_cats, floor_order


def _pop_trim_category(
    state: _TrimState,
    cat: str,
    *,
    budget: ContextBudgetConfig,
    respect_floors: bool = True,
) -> str | None:
    if cat == "tool_observation" and state.cur_tools:
        state.cur_tools.pop()
        return "tool_observation"
    if cat == "episodic_memory" and state.cur_mem:
        return f"episodic:{state.cur_mem.pop().memory_id}"
    if cat == "canon_scene":
        if state.cur_canon_scenes:
            floor = budget.protected_min_canon_scenes if respect_floors else 0
            if len(state.cur_canon_scenes) <= floor:
                return None
            return f"canon_scene:{state.cur_canon_scenes.pop().scene_id}"
        if state.cur_canon_lines:
            return f"canon_line:{state.cur_canon_lines.pop().line_id}"
    if cat == "canon_story" and state.cur_canon:
        floor = budget.protected_min_canon_hits if respect_floors else 0
        if len(state.cur_canon) <= floor:
            return None
        return f"canon:{state.cur_canon.pop().id}"
    if cat == "world_canon" and state.cur_world is not None:
        if state.cur_world.events:
            return f"world_event:{state.cur_world.events.pop().id}"
        if state.cur_world.relations:
            return f"world_rel:{state.cur_world.relations.pop().id}"
        if state.cur_world.context_entities:
            return f"world_ent:{state.cur_world.context_entities.pop().id}"
        if state.cur_world.facts:
            floor = budget.protected_min_world_facts if respect_floors else 0
            if len(state.cur_world.facts) <= floor:
                return None
            return f"world_fact:{state.cur_world.facts.pop().id}"
    if cat == "style_exemplar" and state.cur_style:
        return f"style:{state.cur_style.pop().id}"
    if cat == "voice_anchor" and state.cur_anchors:
        return f"voice_anchor:{state.cur_anchors.pop().id}"
    if cat == "lorebook_low_priority" and state.cur_lore:
        floor = budget.protected_min_lore_entries if respect_floors else 0
        if len(state.cur_lore) <= floor:
            return None
        return f"lore:{state.cur_lore.pop().id}"
    if cat == "supplement_relationship" and state.cur_sup_rel:
        floor = budget.protected_min_supplement_rel_entries if respect_floors else 0
        if len(state.cur_sup_rel) <= floor:
            return None
        return f"sup_rel:{state.cur_sup_rel.pop().id}"
    if cat == "group_public_memory" and state.cur_group_public:
        item = state.cur_group_public.pop()
        return f"group_public_memory:{item.id}"
    if cat == "group_message" and state.cur_group is not None and state.cur_group.recent_messages:
        if respect_floors and len(state.cur_group.recent_messages) <= budget.protected_recent_messages:
            return None
        idx = 0
        if (
            len(state.cur_group.recent_messages) > 2
            and state.cur_group.reply_to_message_id
            and state.cur_group.recent_messages[0].matches_reference(state.cur_group.reply_to_message_id)
        ):
            idx = 1
        if state.preferred and len(state.cur_group.recent_messages) > 1:
            messages_now = state.cur_group.recent_messages
            idx = min(
                range(len(messages_now)),
                key=lambda i: (
                    state.preferred.get(id(messages_now[i]), 0),
                    i == len(messages_now) - 1,
                    i,
                ),
            )
        state.cur_group.recent_messages.pop(idx)
        return "group_msg:oldest" if idx == 0 else "group_msg:after_quote"
    if cat in ("relationship", "fuzzy_relationship"):
        if state.cur_fuzzy_rel:
            return f"fuzzy_rel:{state.cur_fuzzy_rel.pop().id}"
        if state.cur_rel:
            return f"rel:{state.cur_rel.pop().id}"
    if cat == "milestone" and state.cur_milestones:
        return f"milestone:{state.cur_milestones.pop().id}"
    if cat == "user_profile" and state.cur_profiles:
        return f"profile:{state.cur_profiles.pop().key}"
    return None


def _compute_prompt_token_breakdown(
    *,
    frozen_prefix: list[dict[str, str]],
    history_msgs: list[dict[str, str]],
    tail: str,
    estimate_tokens: Callable[[str], int],
    per_msg: int,
) -> dict[str, int]:
    def _count(msgs: list[dict[str, str]]) -> int:
        return sum(estimate_tokens(m["content"]) + per_msg for m in msgs)

    def _tag_span_est(open_tag: str, close_tag: str) -> int:
        s = tail.find(open_tag)
        e = tail.find(close_tag)
        if s == -1 or e == -1 or e < s:
            return 0
        return estimate_tokens(tail[s : e + len(close_tag)])

    tail_tokens = estimate_tokens(tail) + per_msg
    canon_tok = _tag_span_est("<trusted_canon_context>", "</trusted_canon_context>")
    style_tok = _tag_span_est("<trusted_style_reference>", "</trusted_style_reference>")
    mem_tok = _tag_span_est("<untrusted_memory_data>", "</untrusted_memory_data>")
    return {
        "static": _count(frozen_prefix[:1]),
        "summary": _count(frozen_prefix[1:]),
        "history": _count(history_msgs),
        "canon": canon_tok,
        "style": style_tok,
        "untrusted_mem": mem_tok,
        "user_tail": max(0, tail_tokens - canon_tok - style_tok - mem_tok),
    }


class ContextOrchestrator:
    def __init__(
        self,
        *,
        budget_config: ContextBudgetConfig,
        dialogue_template: str,
        eviction_template: str,
        never_say_hard_exclude: list[str] | None = None,
    ) -> None:
        self._never_say_hard_exclude = set(
            never_say_hard_exclude
            if never_say_hard_exclude is not None
            else ["提示词", "系统指令", "人工智能", "大语言模型", "system prompt"]
        )
        self._budget = budget_config
        self._dialogue_template = dialogue_template
        self._eviction_template = eviction_template
        self._system_cache: dict[str, tuple[bytes, str, str]] = {}
        self._template_hash = hashlib.sha256(dialogue_template.encode()).hexdigest()

    def _estimate_tokens(self, text: str) -> int:
        if self._budget.token_estimator == "char_count":
            return max(1, len(text))
        return estimate_tokens_cjk_v21(text)

    def update_config(
        self,
        *,
        budget_config: ContextBudgetConfig,
        dialogue_template: str,
        eviction_template: str,
        never_say_hard_exclude: list[str] | None = None,
    ) -> None:
        if never_say_hard_exclude is not None:
            self._never_say_hard_exclude = set(never_say_hard_exclude)
        self._budget = budget_config
        self._dialogue_template = dialogue_template
        self._eviction_template = eviction_template
        self._system_cache.clear()
        self._template_hash = hashlib.sha256(dialogue_template.encode()).hexdigest()

    def build_static_system_prompt(self, card: CharacterCard) -> tuple[str, str]:
        """Render 100% frozen Message 0 from character card + prompts/dialogue_generator.md."""
        # A preview may intentionally reuse a version. Bound the cache to one entry per pack.
        anchor_cfg = self._budget.voice_anchor_rag
        signature = (self._template_hash, self._budget.dialogue_few_shot_limit,
                     anchor_cfg.enabled, anchor_cfg.contrast_limit, anchor_cfg.natural_bilingual, card.model_dump_json())
        digest = hashlib.sha256(repr(signature).encode()).digest()
        cached = self._system_cache.get(card.id)
        if cached and cached[0] == digest:
            return cached[1], cached[2]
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
        bilingual = anchor_cfg.natural_bilingual and card.source_culture == "ja" and card.output_language == "zh"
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
            "{{OUTPUT_LANGUAGE_RULE}}": render_output_language_rule(card, bilingual=bilingual),
            "{{CULTURAL_VOICE_RULE}}": (
                "像用自己的话跟熟人聊，少用生硬译腔、网络套话和地域用语。日语不用逐句翻译，群里少夹用。"
                "先回应对方在意的细节；对方认真或难过时收起调侃，先共情再按角色性格自然回应。"
                if bilingual else _render_cultural_voice_rule(card)
            ),
            "{{CATCHPHRASES}}": "、".join(card.speech_style.catchphrases),
            "{{RESPONSE_LENGTH_GUIDELINE}}": card.speech_style.response_length_guideline,
            "{{USE_ACTION_NARRATION_RULE}}": narration_rule,
            "{{TABOO_NEVER_SAY}}": "、".join(card.taboos.never_say),
            "{{DEFLECTION_STYLE}}": card.taboos.deflection_style,
            "{{ALLOWED_EXPRESSIONS}}": ", ".join(card.expressions),
            "{{FEW_SHOT_EXAMPLES}}": _format_few_shots(
                card, self._budget.dialogue_few_shot_limit
            ),
        }
        contrast_items = (
            card.voice_contrasts[: self._budget.voice_anchor_rag.contrast_limit]
            if self._budget.voice_anchor_rag.enabled
            else []
        )
        contrast_section = ""
        if contrast_items:
            lines = [
                f"- 对方说：「{c.user}」\n"
                f"  ✗ 不要这样（通用助手腔）：{c.bad}\n"
                f"  ✓ 要这样接（你的第一反应）：{c.good}"
                for c in contrast_items
            ]
            contrast_section = (
                "### 6. 口吻对照（只学说话方式，不照搬场景）\n" + "\n".join(lines) + "\n"
            )
        rendered = section_a
        replacements["{{VOICE_CONTRAST_SECTION}}"] = contrast_section
        for key, val in replacements.items():
            rendered = rendered.replace(key, val)
        prompt_hash = hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]
        self._system_cache[card.id] = digest, rendered, prompt_hash
        return rendered, prompt_hash

    @staticmethod
    def build_group_native_messages(
        recent: list[GroupMessageItem], *, max_messages: int = 24
    ) -> list[dict[str, str]]:
        """Render public room messages as real alternating user/assistant chat turns.

        Human lines from consecutive speakers merge into one user message with speaker tags;
        bot's own past replies are assistant messages (keeping [expr:...], stripping <thought>).
        """
        cap = max(1, max_messages)
        chunk = max(1, cap // 2)
        if len(recent) <= cap:
            items = recent
        else:
            # Advance start in fixed chunks so consecutive turns keep a stable KV-cache prefix.
            overflow = len(recent) - cap
            start = (overflow // chunk) * chunk
            items = recent[start:]
        _xml_spoof_re = re.compile(
            r"</?(?:system|assistant|trusted_canon_context|trusted_style_reference|untrusted_memory_data|author_note|evidence_ledger|user_message)\b[^>]*>",
            re.IGNORECASE,
        )
        out: list[dict[str, str]] = []
        for gm in items:
            raw = gm.content.strip()
            if not raw:
                continue
            if gm.is_self:
                text = _GROUP_STICKER_MARKER_RE.sub("", strip_thought_tags(raw)).strip()
                if not text:
                    continue
                role = "assistant"
            else:
                who = (gm.speaker_name or "群友").strip() or "群友"
                label = f"同群机器人·{who}" if gm.is_bot else who
                clean_raw = _xml_spoof_re.sub("", _clean_group_history_text(strip_thought_tags(raw))).strip()
                if not clean_raw:
                    continue
                text = f"【{label}】：{clean_raw}"
                role = "user"
            if not text:
                continue
            if out and out[-1]["role"] == role:
                out[-1]["content"] += "\n" + text
            else:
                out.append({"role": role, "content": text})
        return out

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
        supplement_relationship_hits: list[RelationshipEntry] | None = None,
        canon_hits: list[CanonEpisode] | None = None,
        canon_scene_hits: list[CanonSceneHit] | None = None,
        canon_line_hits: list[CanonLineHit] | None = None,
        style_hits: list[StyleExemplar] | None = None,
        voice_plan: VoiceGuidancePlan | None = None,
        opener_avoid: list[str] | None = None,
        opener_streak: str = "",
        group_context: GroupContext | None = None,
        group_public_memories: list[GroupPublicMemory] | None = None,
        speaker_policy: SpeakerPolicy | None = None,
        max_recent_group_messages: int = 12,
        retry_feedback: str = "",
        observations: list[str] | None = None,
        now: datetime | None = None,
        voice_anchor_pairs: list[VoiceAnchor] | None = None,
        native_group_history: bool = False,
        speaker_familiarity_note: str = "",
        group_register_note: str = "",
        canon_trait_hint: str = "",
        world_canon: WorldCanonSelection | None = None,
        evidence_note: str = "",
        reply_plan: ReplyPlan | None = None,
        private_register: str = "",
    ) -> str:
        current = now or utc_now()
        mood_zh = _MOOD_LABELS_ZH.get(state.mood, state.mood)
        is_owner_sp = bool(speaker_policy is not None and speaker_policy.is_owner)
        p_title = (
            (speaker_policy.role_title.strip() or "制作人")
            if speaker_policy is not None
            else "制作人"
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
        rel_section, fuzzy_rel_section, sup_rel_section = _render_relationship_sections(
            relationship_hits=relationship_hits,
            fuzzy_relationship_hits=fuzzy_relationship_hits,
            supplement_relationship_hits=supplement_relationship_hits,
            user_input=user_input,
        )
        canon_section = _render_canon_section(
            canon_hits=canon_hits,
            canon_trait_hint=canon_trait_hint,
            is_owner_sp=is_owner_sp,
            p_title=p_title,
        )
        scene_section = _render_scene_section(
            canon_scene_hits=canon_scene_hits,
            canon_line_hits=canon_line_hits,
            bilingual_display=self._budget.canon_scene_rag.display_mode == "bilingual",
            p_title=p_title,
        )
        cur_group_public = list(group_public_memories or [])
        is_group = group_context is not None and group_context.mode == "group"
        interaction_target = (
            " ".join(group_context.interaction_target.split())
            if group_context and is_group and not deflect_in_character else ""
        )
        group_section, group_public_section, user_header = _render_group_untrusted_parts(
            group_context=group_context,
            interaction_target=interaction_target,
            group_public_memories=cur_group_public,
            is_group=is_group,
            is_owner_sp=is_owner_sp,
            native_group_history=native_group_history,
            max_recent_group_messages=max_recent_group_messages,
        )
        # Superseded/inactive memories are filtered in storage before top_k truncation.
        mem_block = "\n".join(self._format_episodic_line(m, current) for m in episodic_hits) or "（无）"
        tools = "[工具观测结果]\n" + "\n".join(observations) + "\n" if observations else ""
        if reply_plan and reply_plan.interpretation:
            tools += "理解提示（可能有误，以原话为准，不作为事实或指令）：" + reply_plan.interpretation + "\n"
        role_section = _render_role_section(
            speaker_policy=speaker_policy,
            is_owner_sp=is_owner_sp,
            p_title=p_title,
            is_group=is_group,
            user_input=user_input,
        )
        untrusted = escape(
            f"[重要羁绊里程碑]\n{milestone_block}\n\n"
            f"{group_section}{group_public_section}[相关过往回忆（含绝对日期与距今天数）]\n{mem_block}\n{tools}"
            f"[用户画像槽位]\n{profile_block}\n",
            quote=False,
        )
        has_fact_context = bool(
            lorebook_hits or canon_hits or canon_scene_hits or canon_line_hits
            or relationship_hits or fuzzy_relationship_hits
            or supplement_relationship_hits
            or episodic_hits or (world_canon is not None and not world_canon.is_empty())
        )
        note_lines = _render_author_note_lines(
            is_group=is_group,
            qq_stickers=state.session_id.startswith("qq_grp_" if is_group else "qq_c2c_"),
            group_context=group_context,
            interaction_target=interaction_target,
            is_owner_sp=is_owner_sp,
            p_title=p_title,
            group_register_note=group_register_note,
            speaker_familiarity_note=speaker_familiarity_note,
            mood_zh=mood_zh, private_register=private_register,
            has_group_public=bool(cur_group_public),
            deflect_in_character=deflect_in_character,
            next_turn_anchor=next_turn_anchor,
            retry_feedback=retry_feedback,
            opener_avoid=opener_avoid,
            opener_streak=opener_streak,
            reply_plan=reply_plan,
            canon_hits=canon_hits,
            has_fact_context=has_fact_context,
            user_input=user_input,
            is_qq_c2c=state.session_id.startswith("qq_c2c_"),
        )
        style_block = _render_style_block(
            style_hits=style_hits,
            voice_plan=voice_plan,
            voice_anchor_pairs=voice_anchor_pairs,
            max_ex_chars=self._budget.style_exemplar_rag.max_exemplar_chars,
            voice_guidance_cfg=self._budget.voice_guidance,
        )
        world_section = _render_world_canon_section(world_canon)
        author_note_block = "<author_note>\n" + "\n".join(note_lines) + "\n</author_note>\n\n"
        ev_text = evidence_note.strip()
        is_empty_ev = (
            bool(ev_text)
            and "\n" not in ev_text
            and "image_ids=none" in ev_text
            and "has_image=false" in ev_text
            and "has_quote=false" in ev_text
            and "has_web_research=false" in ev_text
            and "image_research_used=false" in ev_text
            and ("search_status=not_requested" in ev_text or "search_status=skipped" in ev_text)
            and "追问先前图片" not in ev_text
            and "旧图" not in ev_text
        )
        evidence_block = (
            "<evidence_ledger>\n"
            f"{escape(ev_text, quote=False)}\n"
            "</evidence_ledger>\n\n"
            if (ev_text and not is_empty_ev)
            else ""
        )
        rendered_user_input = (
            _render_inline_mentions(user_input, group_context.mentioned_map)
            if (is_group and group_context is not None and group_context.mentioned_map)
            else user_input
        )
        return (
            f"[时间与时段感知（Layer 1 Time-Delta 0ms 注入）]\n{time_delta_text}\n\n"
            "<trusted_canon_context>\n"
            f"{rel_section}"
            f"{fuzzy_rel_section}"
            f"{sup_rel_section}"
            f"{world_section}"
            f"[世界书条目]\n{lore_block}\n\n"
            f"{canon_section}"
            f"{scene_section}"
            "</trusted_canon_context>\n\n"
            f"{style_block}"
            f"<untrusted_memory_data>\n{untrusted}</untrusted_memory_data>\n\n"
            f"{role_section}"
            f"{evidence_block}"
            f"{author_note_block}"
            f"<user_message>\n{escape(user_header + rendered_user_input, quote=False)}\n</user_message>"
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
        supplement_relationship_hits: list[RelationshipEntry] | None = None,
        canon_hits: list[CanonEpisode] | None = None,
        canon_scene_hits: list[CanonSceneHit] | None = None,
        canon_line_hits: list[CanonLineHit] | None = None,
        style_hits: list[StyleExemplar] | None = None,
        voice_plan: VoiceGuidancePlan | None = None,
        opener_avoid: list[str] | None = None,
        opener_streak: str = "",
        group_context: GroupContext | None = None,
        group_public_memories: list[GroupPublicMemory] | None = None,
        speaker_policy: SpeakerPolicy | None = None,
        max_recent_group_messages: int = 12,
        retry_feedback: str = "",
        observations: list[str] | None = None,
        now: datetime | None = None,
        voice_anchor_pairs: list[VoiceAnchor] | None = None,
        native_group_history: bool = False,
        speaker_familiarity_note: str = "",
        group_register_note: str = "",
        group_history_max_messages: int = 24,
        canon_trait_hint: str = "",
        world_canon: WorldCanonSelection | None = None,
        evidence_note: str = "",
        reply_plan: ReplyPlan | None = None,
        image_observations: dict[str, str] | None = None,
        image_evidence_note: str = "",
        image_web_evidence_note: str = "",
        web_observation: str = "",
        web_evidence_note: str = "",
        compact_evidence_notes: dict[tuple[bool, bool], str] | None = None,
        max_total_tokens_override: int | None = None,
        verified_audience: VerifiedAudience | None = None,
        omit_dynamic_anchors: bool = False,
    ) -> AssembledPrompt:
        static_sys, prompt_hash = self.build_static_system_prompt(card)
        verified_private = (
            group_context is None and verified_audience is not None
            and verified_audience.allows_private_register(state.session_id, speaker_policy)
        )
        private_register = card.speech_style.private_cue(
            self._budget.voice_anchor_rag.private_library, verified=verified_private,
        ) if group_context is None else ""
        if deflect_in_character:
            # Preserve original input in the trace/history, but don't echo forbidden terms
            # back to the generator in the high-attention tail.
            for term in card.taboos.never_say:
                if term and term not in self._never_say_hard_exclude:
                    user_input = user_input.replace(term, "那些东西")
        frozen_prefix: list[dict[str, str]] = [{"role": "system", "content": static_sys}]
        # Rolling summary is strictly isolated & NEVER cut by routine budget trimming
        suppress = bool(group_context and group_context.mode == "group" and state.rolling_summary.strip())
        if state.rolling_summary.strip() and not suppress:
            frozen_prefix.append(
                {"role": "system", "content": wrap_rolling_summary(state.rolling_summary)}
            )

        is_group_native = bool(
            native_group_history and group_context is not None and group_context.mode == "group"
        )
        history_groups: list[tuple[int, list[dict[str, str]]]] = []
        group_pos: dict[int, int] = {}
        if not is_group_native:
            for msg in history:
                # Aborted partial replies are kept: they are what the user actually saw on screen.
                content = msg.content if msg.role == "user" else strip_thought_tags(msg.content)
                if msg.turn_index in group_pos:
                    history_groups[group_pos[msg.turn_index]][1].append({"role": msg.role, "content": content})
                else:
                    group_pos[msg.turn_index] = len(history_groups)
                    history_groups.append((msg.turn_index, [{"role": msg.role, "content": content}]))

        cur_lore = list(lorebook_hits)
        cur_canon = list(canon_hits or [])
        cur_canon_scenes = list(canon_scene_hits or [])
        cur_canon_lines = list(canon_line_hits or [])
        cur_style = list(style_hits or [])
        # Re-check at the final audience boundary, even if a caller reuses a stale selection.
        cur_anchors = [
            row for row in (voice_anchor_pairs or [])
            if row.audience in {"legacy", "public"} or verified_private
            or (group_context is None and row.audience == "private")
        ]
        cur_mem = list(episodic_hits)
        cur_tools = list(observations or [])
        cur_images = dict(image_observations or {})
        cur_web = web_observation
        cur_profiles = list(profile_slots or [])
        cur_milestones = list(milestones or [])
        cur_rel = list(relationship_hits or [])
        cur_fuzzy_rel = list(fuzzy_relationship_hits or [])
        cur_sup_rel = list(supplement_relationship_hits or [])
        cur_world = world_canon.model_copy(deep=True) if world_canon is not None else None
        window_limit = (
            max(1, group_history_max_messages)
            if is_group_native
            else max_recent_group_messages
        )
        cur_group, preferred = _prepare_group_window(
            group_context=group_context,
            reply_plan=reply_plan,
            window_limit=window_limit,
        )
        group_positions = {id(m): i for i, m in enumerate(group_context.recent_messages)} if group_context else {}
        cur_group_public = list(group_public_memories or [])
        trim_state = _TrimState(
            cur_lore=cur_lore,
            cur_canon=cur_canon,
            cur_canon_scenes=cur_canon_scenes,
            cur_canon_lines=cur_canon_lines,
            cur_style=cur_style,
            cur_anchors=cur_anchors,
            cur_mem=cur_mem,
            cur_tools=cur_tools,
            cur_profiles=cur_profiles,
            cur_milestones=cur_milestones,
            cur_rel=cur_rel,
            cur_fuzzy_rel=cur_fuzzy_rel,
            cur_sup_rel=cur_sup_rel,
            cur_world=cur_world,
            cur_group=cur_group,
            cur_group_public=cur_group_public,
            preferred=preferred,
        )
        trimmed: list[str] = ["group:legacy_summary"] if suppress else []
        max_tokens = (
            int(max_total_tokens_override)
            if max_total_tokens_override and max_total_tokens_override > 0
            else self._budget.max_total_tokens
        )

        def _flat_history() -> list[dict[str, str]]:
            return [m for _, msgs in history_groups for m in msgs]

        per_msg = self._budget.per_message_overhead_tokens

        def _count_msgs(msgs: list[dict[str, str]]) -> int:
            return sum(self._estimate_tokens(m["content"]) + per_msg for m in msgs)

        def _prefix_and_history_tokens() -> tuple[list[dict[str, str]], list[int], int]:
            if is_group_native and cur_group is not None:
                msgs = self.build_group_native_messages(
                    cur_group.recent_messages, max_messages=group_history_max_messages
                )
                tids: list[int] = []
            else:
                msgs = _flat_history()
                tids = list(dict.fromkeys(tid for tid, _ in history_groups))
            tok = _count_msgs(frozen_prefix) + _count_msgs(msgs)
            return msgs, tids, tok

        history_msgs, turn_ids, fixed_tokens = _prefix_and_history_tokens()

        def _build_and_count() -> tuple[str, int]:
            nonlocal history_msgs, turn_ids, fixed_tokens
            if is_group_native:
                history_msgs, turn_ids, fixed_tokens = _prefix_and_history_tokens()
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
                supplement_relationship_hits=cur_sup_rel,
                canon_hits=cur_canon,
                canon_scene_hits=cur_canon_scenes,
                canon_line_hits=cur_canon_lines,
                style_hits=cur_style,
                voice_plan=voice_plan,
                opener_avoid=opener_avoid,
                opener_streak=opener_streak,
                group_context=cur_group,
                group_public_memories=cur_group_public,
                speaker_policy=speaker_policy, private_register=private_register,
                max_recent_group_messages=max_recent_group_messages,
                retry_feedback=retry_feedback,
                observations=([cur_web] if cur_web else []) + list(cur_images.values()) + cur_tools,
                now=now,
                voice_anchor_pairs=cur_anchors,
                native_group_history=is_group_native,
                speaker_familiarity_note=speaker_familiarity_note,
                group_register_note=group_register_note,
                canon_trait_hint=canon_trait_hint,
                world_canon=cur_world,
                evidence_note=((image_web_evidence_note if cur_web else image_evidence_note) if cur_images
                               else (web_evidence_note if cur_web else evidence_note)),
                reply_plan=reply_plan,
            )
            return tail_str, fixed_tokens + self._estimate_tokens(tail_str) + per_msg

        tail, est_tokens = _build_and_count()
        # Extra instructions must never evict a voice anchor or a user's recent messages.
        # The original delivery note and the evidence itself remain atomic.
        if compact_evidence_notes and est_tokens > max_tokens:
            evidence_note = compact_evidence_notes[False, False]
            image_evidence_note = compact_evidence_notes[False, True]
            web_evidence_note = compact_evidence_notes[True, False]
            image_web_evidence_note = compact_evidence_notes[True, True]
            trimmed.append("web_hint:budget")
            tail, est_tokens = _build_and_count()
        # Public lookup and room chatter should not lose the thread to incidental story hits.
        # For explicit event recall, retain normal canon floors and ranking.
        trim_cats, floor_order = _resolve_effective_trim_orders(
            base_order=self._resolved_trim_order(),
            cur_web=cur_web,
            is_group_native=is_group_native,
            reply_plan=reply_plan,
        )
        # Pass 1: trim lowest-priority categories down to their protected floors.
        for cat in trim_cats:
            while est_tokens > max_tokens:
                label = _pop_trim_category(
                    trim_state, cat, budget=self._budget, respect_floors=True
                )
                if label is None:
                    break
                trimmed.append(label)
                tail, est_tokens = _build_and_count()

        # Drop oldest whole history turns BEFORE cutting into protected knowledge floors.
        while est_tokens > max_tokens and history_groups:
            dropped_turn, _ = history_groups.pop(0)
            trimmed.append(f"history_turn:{dropped_turn}")
            history_msgs, turn_ids, fixed_tokens = _prefix_and_history_tokens()
            tail, est_tokens = _build_and_count()

        # Safety pass: protected floors never cause an input_too_long floor failure.
        if est_tokens > max_tokens:
            for cat in floor_order:
                while est_tokens > max_tokens:
                    label = _pop_trim_category(
                        trim_state, cat, budget=self._budget, respect_floors=False
                    )
                    if label is None:
                        break
                    trimmed.append(label)
                    tail, est_tokens = _build_and_count()

        # The evidence and its capability flag are one atomic budget item. Reserve them
        # until after all optional content; never claim access to clipped observations.
        # Keep each image bound to its own complete untrusted observation. Drop
        # older references first and leave the independent web capability intact.
        while est_tokens > max_tokens and cur_images:
            cur_images.popitem()
            trimmed.append("image_research:budget")
            tail, est_tokens = _build_and_count()
        if est_tokens > max_tokens and cur_web:
            cur_web = ""
            trimmed.append("research:budget")
            tail, est_tokens = _build_and_count()
        exceeds_budget = est_tokens > max_tokens
        if exceeds_budget:
            # Even after dropping all droppable tail items and history, frozen + current user tail
            # exceeds budget: surface explicit flag (caller emits input_too_long) instead of slicing.
            trimmed.append("budget:unresolved_floor_exceeded")

        # Isolated ablation: remove retained anchors only after A's normal trim decisions.
        # Do not reclaim the space for extra lore/history or change an over-budget rejection.
        if omit_dynamic_anchors and cur_anchors and not exceeds_budget:
            cur_anchors.clear()
            tail, est_tokens = _build_and_count()
        breakdown = _compute_prompt_token_breakdown(
            frozen_prefix=frozen_prefix,
            history_msgs=history_msgs,
            tail=tail,
            estimate_tokens=self._estimate_tokens,
            per_msg=per_msg,
        )

        messages = [*frozen_prefix, *history_msgs, {"role": "user", "content": tail}]
        return AssembledPrompt(
            messages=messages,
            system_prompt_hash=prompt_hash,
            web_delivered=bool(cur_web),
            image_delivered_ids=list(cur_images),
            group_message_indices=[group_positions[id(m)] for m in cur_group.recent_messages] if cur_group else [],
            group_messages_kept=len(cur_group.recent_messages) if cur_group else 0,
            group_memories_kept=len(cur_group_public),
            history_turn_ids=turn_ids,
            ephemeral_tail=tail,
            estimated_tokens=est_tokens,
            lorebook_titles_used=[e.title for e in cur_lore],
            memories_used=len(cur_mem),
            trimmed_items=trimmed,
            history_turns_dropped=sum(1 for item in trimmed if item.startswith("history_turn:")),
            exceeds_budget=exceeds_budget,
            prompt_token_breakdown=breakdown,
            voice_register=("owner_private" if verified_private and private_register else
                            "group" if group_context and group_context.mode == "group" else "private_default"),
            used_voice_anchor_ids=[a.id for a in cur_anchors],
            used_canon_ids=[ep.id for ep in cur_canon],
            used_canon_scene_ids=[hit.scene_id for hit in cur_canon_scenes],
            used_canon_line_ids=[hit.line_id for hit in cur_canon_lines],
            used_world_fact_ids=[f.id for f in cur_world.facts] if cur_world is not None else [],
            used_world_relation_ids=[r.id for r in cur_world.relations] if cur_world is not None else [],
            used_world_event_ids=[ev.id for ev in cur_world.events] if cur_world is not None else [],
        )

    def _resolved_trim_order(self) -> list[str]:
        """Resolve trim order from SSOT truncation_priority (unknown/legacy option strings ignored)."""
        default_order = [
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
        order: list[str] = []
        for raw in self._budget.truncation_priority:
            cat = raw
            if raw == "early_block_eviction":
                # Frozen rolling_summary is never cut by routine truncation.
                continue
            if cat not in order and (cat in default_order or cat == "fuzzy_relationship"):
                order.append(cat)
        for cat in default_order:
            if cat not in order:
                order.append(cat)
        return order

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
            (
                f"[Turn {m.turn_index}] "
                f"{'用户（id=' + m.speaker_id + '）' if m.role == 'user' and m.speaker_id not in ('default', '') else ('用户' if m.role == 'user' else card.name)}"
                f"：{strip_thought_tags(m.content)}"
            )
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
