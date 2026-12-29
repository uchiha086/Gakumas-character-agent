"""Tests for general grounded-stance supply, budget protection and filler-retry loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.layer2_context_rag.relationship_retriever import RelationshipRetriever
from backend.engine.shared.config import ContextBudgetConfig, RelationshipsBudgetConfig
from backend.engine.shared.models import (
    GroupContext,
    GroupMessageItem,
    TimeDeltaInfo,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RANKING_Q = "你给你的同学同事排个名"


def _lore_hit(assets: FileSystemAssetProvider, query: str) -> list[Any]:
    lb = assets.get_lorebook("fujita_kotone")
    st = assets.get_initial_state("fujita_kotone", "s_ground_unit")
    cfg = LorebookRetriever(assets.get_config().pipeline.context_budget.lorebook)
    return cfg.retrieve(lorebook=lb, state=st, query=query)


def test_relationship_supplements_collective_and_negation_guards() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    pack = assets.get_relationships("fujita_kotone")
    st = assets.get_initial_state("fujita_kotone", "s_ground_unit")
    ret = RelationshipRetriever(RelationshipsBudgetConfig())
    lore = _lore_hit(assets, RANKING_Q)
    assert any(e.title == "所属与年级班级" for e in lore)
    ctx_text = "\n".join(f"{e.title} {e.content}" for e in lore)

    sup = ret.retrieve_supplements(
        pack=pack, state=st, query=RANKING_Q, context_text=ctx_text
    )
    names = {e.target_name for e in sup}
    assert {"花海咲季", "月村手毬", "紫云清夏", "葛城莉莉娅"} <= names
    assert "打工前辈" not in names and "学园长" not in names
    assert "蓝井抚子" not in names  # relation_type has 非同学 -> non-negation guard

    # Non-social / non-collective queries never trigger random supplements.
    assert ret.retrieve_supplements(pack=pack, state=st, query="你为什么一直打工") == []
    assert ret.retrieve_supplements(pack=pack, state=st, query="今天天气怎么样") == []


def test_budget_protection_keeps_lore_and_supplement_and_cleans_history() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config().pipeline.context_budget
    # Tight budget so group history must be sacrificed before protected lore/supplement floors.
    tight = cfg.model_copy(update={"max_total_tokens": 4200})
    ctx = ContextOrchestrator(
        budget_config=tight,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    card = assets.get_character_card("fujita_kotone")
    st = assets.get_initial_state(card.id, "s_ground_budget")
    lore = _lore_hit(assets, RANKING_Q)
    pack = assets.get_relationships("fujita_kotone")
    sup = RelationshipRetriever(RelationshipsBudgetConfig()).retrieve_supplements(
        pack=pack,
        state=st,
        query=RANKING_Q,
        context_text="\n".join(f"{e.title} {e.content}" for e in lore),
    )
    noisy = "群友日常闲聊今天排练吃什么外卖聊了好久" * 5 + "[联网检索参考] 旧网页摘要[/联网检索参考]"
    gm = [
        GroupMessageItem(
            speaker_id=f"u{i}", speaker_name=f"群友{i}", content=noisy, timestamp="2026-12-23T23:00:00"
        )
        for i in range(20)
    ]
    gc = GroupContext(
        mode="group", speaker_id="u0", speaker_name="人間の惡", mentioned_bot=True, recent_messages=gm
    )
    out = ctx.assemble(
        card=card,
        state=st,
        history=[],
        user_input=RANKING_Q,
        time_delta=TimeDeltaInfo(elapsed_seconds=0),
        time_delta_text="夜晚",
        execution_path="fast_path",
        lorebook_hits=lore,
        episodic_hits=[],
        supplement_relationship_hits=sup,
        deflect_in_character=False,
        next_turn_anchor="",
        group_context=gc,
        native_group_history=True,
        group_history_max_messages=24,
    )
    assert "所属与年级班级" in out.ephemeral_tail
    assert out.ephemeral_tail.count("本轮话题相关的人物相处印象") == 1
    # History rendered into native messages is stripped of stale research notes.
    hist_text = "\n".join(m["content"] for m in out.messages[:-1] if m["role"] == "user")
    assert "[联网检索参考]" not in hist_text
    assert any(item.startswith("group_msg:") for item in out.trimmed_items)
    assert not out.exceeds_budget

    # Even an extreme budget that cannot keep floors never yields exceeds_budget=True.
    tiny = cfg.model_copy(update={"max_total_tokens": 100})
    ctx_tiny = ContextOrchestrator(
        budget_config=tiny,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    out_tiny = ctx_tiny.assemble(
        card=card,
        state=st,
        history=[],
        user_input=RANKING_Q,
        time_delta=TimeDeltaInfo(elapsed_seconds=0),
        time_delta_text="夜晚",
        execution_path="fast_path",
        lorebook_hits=lore,
        episodic_hits=[],
        supplement_relationship_hits=sup,
        deflect_in_character=False,
        next_turn_anchor="",
    )
    assert out_tiny.trimmed_items  # floors bypassed safely under extreme pressure


def test_static_prompt_stance_paradigm_and_frozen_hash() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = ContextBudgetConfig()
    ctx = ContextOrchestrator(
        budget_config=cfg,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    card = assets.get_character_card("fujita_kotone")
    st = assets.get_initial_state(card.id, "s_ground_hash")
    common: dict[str, Any] = dict(
        card=card, state=st, history=[], time_delta=TimeDeltaInfo(elapsed_seconds=0),
        time_delta_text="夜晚", execution_path="fast_path", lorebook_hits=[], episodic_hits=[],
        deflect_in_character=False, next_turn_anchor="",
    )
    p1 = ctx.assemble(user_input=RANKING_Q, **common)
    p2 = ctx.assemble(user_input="今天有点想你", **common)
    assert p1.system_prompt_hash == p2.system_prompt_hash
    assert p1.messages[0]["content"] == p2.messages[0]["content"]
    assert "第一反应" in p1.messages[0]["content"]
