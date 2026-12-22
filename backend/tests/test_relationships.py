"""Tests for universal structured relationship governance (relationships.json + Layer 2 retriever)."""

from __future__ import annotations

import json
from pathlib import Path

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.relationship_retriever import (
    RelationshipRetriever,
    filter_canon_hits_for_relationship_query,
)
from backend.engine.shared.config import RelationshipsBudgetConfig
from backend.engine.shared.models import (
    AddressForms,
    CanonEpisode,
    RelationshipEntry,
    RelationshipsPack,
    TimeDeltaInfo,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _sample_pack() -> RelationshipsPack:
    return RelationshipsPack(
        version="1.0.0",
        character_id="test_char",
        split_policy="train_only",
        entries=[
            RelationshipEntry(
                id="rel_tsubame",
                target_name="雨夜燕",
                aliases=["雨夜燕", "雨夜前辈", "副会长", "Tsubame"],
                affiliation="3年生、学生会副会长",
                relation_type="跨年级前辈（非同组织）",
                address_forms=AddressForms(self_calls_other="副会长", other_calls_self="藤田"),
                how_met_or_interacted="原作未描写具体首次相遇；主要是校园偶遇与打工餐厅碰面。",
                explicit_boundaries=[
                    "主角不是学生会成员，绝不是在学生会共事熟起来的",
                    "不同年级，平时见面机会很少",
                ],
                attitude_and_vibe="有点紧张但也觉得她不坦率",
                key_shared_moments=["打扫宿舍被表扬"],
                source_story_ids=["train_001"],
                min_relationship_stage="stranger",
                priority=90,
            ),
            RelationshipEntry(
                id="rel_hiro",
                target_name="筱泽广",
                aliases=["筱泽广", "广", "篠澤さん"],  # includes 1-char alias to test safeguard
                affiliation="1年2组",
                relation_type="不同班同学",
                address_forms=AddressForms(self_calls_other="筱泽同学", other_calls_self="藤田"),
                how_met_or_interacted="原作未描写具体初遇。",
                explicit_boundaries=["与主角不同班（主角1年1组，对方1年2组）"],
                attitude_and_vibe="觉得她很有趣",
                source_story_ids=["train_002"],
                min_relationship_stage="stranger",
                priority=70,
            ),
            RelationshipEntry(
                id="rel_secret",
                target_name="神秘人物",
                aliases=["神秘人物"],
                affiliation="秘密组织",
                relation_type="隐藏关系",
                explicit_boundaries=["仅亲密阶段知晓"],
                min_relationship_stage="close",
                required_flags=["unlocked_secret"],
                priority=50,
            ),
        ],
    )


def test_relationship_retriever_aliases_single_char_guard_and_stage_gate() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    card = assets.list_characters()[0]
    state = assets.get_initial_state(card.id, "s_rel")
    retriever = RelationshipRetriever(RelationshipsBudgetConfig(enabled=True, max_entries=3))
    pack = _sample_pack()

    # Matches alias >= 2 chars
    hits = retriever.retrieve(pack=pack, state=state, query="你和雨夜燕是怎么认识的")
    assert [h.id for h in hits] == ["rel_tsubame"]

    hits_alias = retriever.retrieve(pack=pack, state=state, query="副会长平时严不严")
    assert [h.id for h in hits_alias] == ["rel_tsubame"]

    # 1-char alias "广" MUST NOT false-match "广场"
    assert retriever.retrieve(pack=pack, state=state, query="今天去广场逛街") == []

    # Full name matches
    hits_hiro = retriever.retrieve(pack=pack, state=state, query="筱泽广是谁")
    assert [h.id for h in hits_hiro] == ["rel_hiro"]

    # Stage & flag gate blocks rel_secret at stranger
    assert retriever.retrieve(pack=pack, state=state, query="神秘人物是谁") == []
    state.relationship_stage = "close"
    state.custom_flags["unlocked_secret"] = True
    assert [h.id for h in retriever.retrieve(pack=pack, state=state, query="神秘人物是谁")] == [
        "rel_secret"
    ]


def test_filter_canon_hits_for_relationship_query() -> None:
    rel = _sample_pack().entries[0]
    unrelated = CanonEpisode(
        id="ep_other",
        story_id="s1",
        story_category="dear",
        title="某次无关的星南独角戏",
        summary="十王星南宣布引退",
        participants=["十王星南"],
    )
    related = CanonEpisode(
        id="ep_rel",
        story_id="s2",
        story_category="csprt",
        title="打工餐厅突遇雨夜燕",
        summary="副会长雨夜燕带着千奈佑芽来店里",
        participants=["雨夜燕", "藤田琴音"],
    )
    kept = filter_canon_hits_for_relationship_query([unrelated, related], [rel], max_supporting=1)
    assert [e.id for e in kept] == ["ep_rel"]


def test_prefix_cache_invariance_with_relationship_card() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    card = assets.list_characters()[0]
    state = assets.get_initial_state(card.id, "s_rel_cache")
    ctx = ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    td = TimeDeltaInfo(elapsed_seconds=0, gap_bucket="continuous", local_time_of_day="afternoon")
    rel = _sample_pack().entries[0]

    p_plain = ctx.assemble(
        card=card,
        state=state,
        history=[],
        user_input="嗨",
        time_delta=td,
        time_delta_text="午后",
        execution_path="fast_path",
        lorebook_hits=[],
        episodic_hits=[],
        deflect_in_character=False,
        next_turn_anchor="",
    )
    p_rel = ctx.assemble(
        card=card,
        state=state,
        history=[],
        user_input="你和雨夜燕是怎么认识的",
        time_delta=td,
        time_delta_text="午后",
        execution_path="fast_path",
        lorebook_hits=[],
        episodic_hits=[],
        relationship_hits=[rel],
        deflect_in_character=False,
        next_turn_anchor="",
    )
    assert p_plain.system_prompt_hash == p_rel.system_prompt_hash
    assert "[人物关系硬事实与边界" in p_rel.ephemeral_tail
    assert "主角不是学生会成员" in p_rel.ephemeral_tail
    assert "否定边界" in p_plain.messages[0]["content"]


def test_kotone_relationships_pack_invariants() -> None:
    rel_path = REPO_ROOT / "characters" / "fujita_kotone" / "relationships.json"
    if not rel_path.exists():
        return
    data = json.loads(rel_path.read_text(encoding="utf-8"))
    assert data["split_policy"] == "train_only"
    entries = data["entries"]
    assert len(entries) >= 13

    names_blob = " ".join(e["target_name"] for e in entries)
    for must_have in ("雨夜燕", "秦谷美铃", "十王星南", "花海咲季", "月村手毬", "仓本千奈"):
        assert any(must_have in e["target_name"] or must_have in e["aliases"] for e in entries), (
            f"Missing core relationship card for {must_have} (found: {names_blob})"
        )

    for e in entries:
        assert e["explicit_boundaries"], f"{e['id']} missing explicit_boundaries"
        assert "原作共现" not in e["attitude_and_vibe"]
        assert "原作共现" not in e["how_met_or_interacted"]
        assert e["split"] == "train"
