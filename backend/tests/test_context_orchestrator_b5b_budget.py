"""B5b characterization & budget-trimming tests for ContextOrchestrator.assemble."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.context_orchestrator import (
    AssembledPrompt,
    ContextOrchestrator,
    _compute_prompt_token_breakdown,
    _prepare_group_window,
    _resolve_effective_trim_orders,
)
from backend.engine.shared.models import (
    CanonDialogueTurn,
    CanonEpisode,
    CanonLineHit,
    CanonSceneHit,
    CharacterCard,
    CharacterState,
    EntityRelation,
    GroupContext,
    GroupMessageItem,
    GroupPublicMemory,
    LorebookEntry,
    MemorySnippet,
    Milestone,
    RelationshipEntry,
    ReplyPlan,
    StyleExemplar,
    TimeDeltaInfo,
    TurnMessage,
    UserProfileSlot,
    VoiceAnchor,
    WorldCanonEvent,
    WorldCanonSelection,
    WorldEntity,
    WorldFact,
)
from backend.tests.conftest import REPO_ROOT

FIXED_NOW = datetime(2026, 12, 24, 15, 30, 0, tzinfo=UTC)
CHAR_ID = "fujita_kotone"


def _make_orchestrator() -> tuple[ContextOrchestrator, CharacterCard, CharacterState]:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config().model_copy(deep=True)
    orch = ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
        never_say_hard_exclude=cfg.gates.post_gate.never_say_hard_exclude,
    )
    card = assets.get_character_card(CHAR_ID)
    state = assets.get_initial_state(CHAR_ID, "b5b_sess")
    state.rolling_summary = "2026-12-23：聊过排练与拉面。"
    return orch, card, state


def _sample_world() -> WorldCanonSelection:
    return WorldCanonSelection(
        facts=[
            WorldFact(
                id="wf1", subject_entity_id="e1", predicate="school_role",
                fact_text="世界事实一" * 18, fact_layer="world_rule",
            ),
            WorldFact(
                id="wf2", subject_entity_id="e1", predicate="school_role",
                fact_text="世界事实二" * 18, fact_layer="world_rule",
            ),
            WorldFact(
                id="wf3", subject_entity_id="e1", predicate="school_role",
                fact_text="世界事实三" * 18, fact_layer="world_rule",
            ),
        ],
        relations=[
            EntityRelation(
                id="wr1", subject_entity_id="e1", predicate="r", object_entity_id="e2",
                fact_text="实体关系内容" * 12,
            )
        ],
        events=[
            WorldCanonEvent(
                id="we1", story_id="s1", title="活动", story_category="live",
                summary="活动梗概" * 12,
            )
        ],
        context_entities=[
            WorldEntity(id="e1", entity_type="person", name_ja="A", name_zh="甲", summary_zh="简介" * 10)
        ],
        fact_labels={"wf1": "游戏本篇", "wf2": "游戏本篇", "wf3": "游戏本篇"},
        event_labels={"we1": "公开"},
        entity_labels={"e1": "熟悉"},
    )


def _rich_assemble_kwargs(
    card: CharacterCard,
    state: CharacterState,
    *,
    max_total_tokens_override: int | None = None,
    web_observation: str = "[联网资料 1] 标题：" + "天气信息" * 15,
    deflect_in_character: bool = False,
    group_context: GroupContext | None = None,
    native_group_history: bool = False,
    reply_plan: ReplyPlan | None = None,
) -> dict[str, Any]:
    history = [
        TurnMessage(turn_index=1, role="user", content="第一轮消息" * 16),
        TurnMessage(turn_index=1, role="assistant", content="[expr:happy]<thought>思考</thought>第一轮回复" * 16),
        TurnMessage(turn_index=2, role="user", content="第二轮消息" * 16),
        TurnMessage(turn_index=2, role="assistant", content="[expr:neutral]第二轮回复" * 16),
    ]
    return {
        "card": card,
        "state": state,
        "history": [] if native_group_history else history,
        "user_input": "聊聊今天的事和排练吧",
        "time_delta": TimeDeltaInfo(elapsed_seconds=600, gap_bucket="minutes", local_time_of_day="afternoon"),
        "time_delta_text": "下午 15:30",
        "execution_path": "fast_path",
        "lorebook_hits": [
            LorebookEntry(id=f"l{i}", title=f"设定{i}", triggers=["排练"], content=f"设定正文{i}" * 20)
            for i in range(1, 5)
        ],
        "episodic_hits": [
            MemorySnippet(memory_id=f"m{i}", content=f"回忆正文{i}" * 16, raw_cosine=0.9, score=0.9)
            for i in range(1, 4)
        ],
        "deflect_in_character": deflect_in_character,
        "next_turn_anchor": "",
        "profile_slots": [
            UserProfileSlot(character_id=CHAR_ID, key=f"user.k{i}", value=f"槽位值{i}" * 8)
            for i in range(1, 3)
        ],
        "milestones": [
            Milestone(id="ms1", character_id=CHAR_ID, title="里程碑", summary="重要记忆" * 12)
        ],
        "relationship_hits": [
            RelationshipEntry(id="r1", target_name="甲", attitude_and_vibe="关系内容" * 12)
        ],
        "fuzzy_relationship_hits": [
            RelationshipEntry(id="fr1", target_name="乙", attitude_and_vibe="模糊关系" * 12)
        ],
        "supplement_relationship_hits": [
            RelationshipEntry(id=f"sr{i}", target_name=f"丙{i}", attitude_and_vibe=f"补充关系{i}" * 12)
            for i in range(1, 4)
        ],
        "canon_hits": [
            CanonEpisode(
                id=f"c{i}", story_id=f"st_{i}", story_category="main",
                title=f"剧情{i}", summary=f"剧情摘要{i}" * 22,
            )
            for i in range(1, 5)
        ],
        "canon_scene_hits": [
            CanonSceneHit(
                scene_id=f"sc{i}", episode_id="c1", story_id="st_1", title=f"场景{i}",
                start_line=1, end_line=2,
                turns=[CanonDialogueTurn(line_index=1, speaker="角色", jp_text="台词" * 20, zh_ref="译文" * 20)],
            )
            for i in range(1, 3)
        ],
        "canon_line_hits": [
            CanonLineHit(
                line_id="ln1", scene_id="sc1", episode_id="c1", story_id="st_1",
                title="场景1", speaker="角色", jp_text="原文台词" * 12, zh_ref="译文台词" * 12, line_index=5,
            )
        ],
        "style_hits": [
            StyleExemplar(id="sx1", story_id="st_1", situation="闲聊", zh_exemplar="样例" * 15)
        ],
        "voice_anchor_pairs": [
            VoiceAnchor(id="va1", social_act="greet", other="你好", reply="早呀" * 10)
        ],
        "observations": ["工具观测" * 16],
        "now": FIXED_NOW,
        "world_canon": _sample_world(),
        "evidence_note": "普通证据说明",
        "web_observation": web_observation,
        "web_evidence_note": "含联网证据说明",
        "group_context": group_context,
        "group_public_memories": [GroupPublicMemory(id="gp1", content="群公共记忆" * 12)] if group_context else None,
        "native_group_history": native_group_history,
        "reply_plan": reply_plan,
        "max_total_tokens_override": max_total_tokens_override,
    }


def _snapshot_assembled(res: AssembledPrompt) -> dict[str, Any]:
    return {
        "messages": res.messages,
        "system_prompt_hash": res.system_prompt_hash,
        "history_turn_ids": res.history_turn_ids,
        "trimmed_items": res.trimmed_items,
        "history_turns_dropped": res.history_turns_dropped,
        "exceeds_budget": res.exceeds_budget,
        "web_delivered": res.web_delivered,
        "group_messages_kept": res.group_messages_kept,
        "group_memories_kept": res.group_memories_kept,
        "lorebook_titles_used": res.lorebook_titles_used,
        "memories_used": res.memories_used,
        "estimated_tokens": res.estimated_tokens,
        "prompt_token_breakdown": res.prompt_token_breakdown,
        "used_canon_ids": res.used_canon_ids,
        "used_canon_scene_ids": res.used_canon_scene_ids,
        "used_canon_line_ids": res.used_canon_line_ids,
        "used_world_fact_ids": res.used_world_fact_ids,
        "used_world_relation_ids": res.used_world_relation_ids,
        "used_world_event_ids": res.used_world_event_ids,
    }


def collect_b5b_replays() -> dict[str, dict[str, Any]]:
    orch, card, state = _make_orchestrator()
    out: dict[str, dict[str, Any]] = {}

    full = orch.assemble(**_rich_assemble_kwargs(card, state))
    out["dm_full"] = _snapshot_assembled(full)

    out["dm_pass1_trim"] = _snapshot_assembled(
        orch.assemble(**_rich_assemble_kwargs(card, state, max_total_tokens_override=full.estimated_tokens - 350))
    )
    out["dm_tight_safety"] = _snapshot_assembled(
        orch.assemble(**_rich_assemble_kwargs(card, state, max_total_tokens_override=1900))
    )
    out["dm_exceeds_budget"] = _snapshot_assembled(
        orch.assemble(**_rich_assemble_kwargs(card, state, max_total_tokens_override=400))
    )

    msgs = [
        GroupMessageItem(message_id=f"gm_{i}", speaker_id=f"u{i % 2}", speaker_name=f"群友{i % 2}", content=f"群聊消息{i}" * 18)
        for i in range(10)
    ]
    gctx = GroupContext(
        mode="group",
        speaker_id="u1",
        speaker_name="群友1",
        reply_to_message_id="gm_0",
        recent_messages=msgs,
    )
    plan_pref = ReplyPlan(preferred_history=[2, 5])
    out["group_native_preferred_trim"] = _snapshot_assembled(
        orch.assemble(
            **_rich_assemble_kwargs(
                card,
                state,
                max_total_tokens_override=2600,
                group_context=gctx,
                native_group_history=True,
                reply_plan=plan_pref,
            )
        )
    )
    plan_req = ReplyPlan(preferred_history=[2], required_ids=["c1"])
    out["group_native_required_canon"] = _snapshot_assembled(
        orch.assemble(
            **_rich_assemble_kwargs(
                card,
                state,
                max_total_tokens_override=2600,
                group_context=gctx,
                native_group_history=True,
                reply_plan=plan_req,
            )
        )
    )

    kw_deflect = _rich_assemble_kwargs(card, state, deflect_in_character=True, web_observation="")
    if card.taboos.never_say:
        kw_deflect["user_input"] = f"别提 {card.taboos.never_say[0]} 啦"
    out["deflect_never_say_mask"] = _snapshot_assembled(orch.assemble(**kw_deflect))
    return out


def test_b5b_budget_passes_and_invariants() -> None:
    replays = collect_b5b_replays()
    assert not replays["dm_full"]["exceeds_budget"]
    assert replays["dm_full"]["web_delivered"] is True
    assert replays["dm_full"]["history_turns_dropped"] == 0

    assert len(replays["dm_pass1_trim"]["trimmed_items"]) > 0
    assert replays["dm_exceeds_budget"]["exceeds_budget"] is True
    assert "budget:unresolved_floor_exceeded" in replays["dm_exceeds_budget"]["trimmed_items"]
    assert "research:budget" in replays["dm_exceeds_budget"]["trimmed_items"]
    assert replays["dm_exceeds_budget"]["web_delivered"] is False

    # Rolling summary system message is NEVER dropped
    assert len([m for m in replays["dm_exceeds_budget"]["messages"] if m["role"] == "system"]) == 2
    assert replays["group_native_preferred_trim"]["group_messages_kept"] <= 10


def test_b5b_helpers_direct() -> None:
    msgs = [
        GroupMessageItem(message_id=f"g{i}", speaker_id="u1", speaker_name="甲", content=f"m{i}")
        for i in range(5)
    ]
    gctx = GroupContext(mode="group", speaker_id="u1", reply_to_message_id="g0", recent_messages=msgs)
    cur_g, pref = _prepare_group_window(
        group_context=gctx, reply_plan=ReplyPlan(preferred_history=[1]), window_limit=3
    )
    assert cur_g is not None and len(cur_g.recent_messages) == 3
    assert [m.message_id for m in cur_g.recent_messages] == ["g0", "g1", "g4"]
    assert id(cur_g.recent_messages[0]) in pref

    base = ["lorebook_low_priority", "group_message", "canon_story"]
    tc, fo = _resolve_effective_trim_orders(
        base_order=base, cur_web="w", is_group_native=False, reply_plan=None
    )
    assert tc[-1] == "group_message"
    assert fo[0] == "canon_story"

    tc_req, fo_req = _resolve_effective_trim_orders(
        base_order=base, cur_web="w", is_group_native=True, reply_plan=ReplyPlan(required_ids=["c1"])
    )
    assert tc_req == base and fo_req == base

    bd = _compute_prompt_token_breakdown(
        frozen_prefix=[{"role": "system", "content": "sys"}, {"role": "system", "content": "sum"}],
        history_msgs=[{"role": "user", "content": "hi"}],
        tail="<trusted_canon_context>c</trusted_canon_context><untrusted_memory_data>m</untrusted_memory_data>end",
        estimate_tokens=len,
        per_msg=4,
    )
    assert bd["static"] == 7 and bd["summary"] == 7 and bd["history"] == 6
    assert bd["canon"] > 0 and bd["untrusted_mem"] > 0 and bd["style"] == 0


if __name__ == "__main__":
    out_path = Path(sys.argv[1])
    data = collect_b5b_replays()
    out_path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    print(f"Wrote {len(data)} B5b replays to {out_path}")
