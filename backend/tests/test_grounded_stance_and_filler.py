"""Tests for general grounded-stance supply, budget protection and filler-retry loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.layer2_context_rag.relationship_retriever import RelationshipRetriever
from backend.engine.layer4_post_gate.filler_detector import detect_filler_reason
from backend.engine.shared.config import ContextBudgetConfig, RelationshipsBudgetConfig
from backend.engine.shared.models import (
    GroupContext,
    GroupMessageItem,
    TimeDeltaInfo,
)
from backend.tests.conftest import FakeEmbeddingProvider, ScriptedLLMClient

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
    tight = cfg.model_copy(update={"max_total_tokens": 4050})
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
    assert "敢给具体看法，不做空泛回避" in p1.messages[0]["content"]
    assert "敢给具体看法，不做空泛回避" not in p1.ephemeral_tail


def test_filler_detector_precision() -> None:
    gates = FileSystemAssetProvider(REPO_ROOT).get_config().gates
    assert detect_filler_reason(
        body="喂喂，排名这种事怎么能随便排啊，而且万一排错了明天怎么抬头做人",
        gates=gates, min_body_chars=14, grounding_names=["紫云清夏"],
    ) == "empty_evasion"
    # Has concrete named preference -> passes even with soft refusal wrapper.
    assert detect_filler_reason(
        body="要我全排成一二三我做不到啦……不过按最好相处排，清夏肯定第一，我最喜欢她那个性格",
        gates=gates, min_body_chars=14, grounding_names=["紫云清夏"],
    ) == ""
    # Tool report jargon -> flagged.
    assert detect_filler_reason(
        body="这个我在网上刷到过同款的标签，好像是一个限定娃娃呢",
        gates=gates, min_body_chars=14,
    ) == "tool_narration"
    # Natural colloquial "我查了下" and short banter -> never flagged.
    assert detect_filler_reason(
        body="我刚查了下，你说的那个好像是新出的吧", gates=gates, min_body_chars=14
    ) == ""
    assert detect_filler_reason(
        body="不好说哦", gates=gates, min_body_chars=14
    ) == ""


@pytest.mark.asyncio
async def test_orchestrator_group_filler_retry_no_token_leak_and_grounded_tail() -> None:
    from backend.app.main import create_app

    good_reply = "[expr:smug]全排是想害我被孤立吗……不过按谁最会照顾人排，清夏绝对第一，她老请我吃奶可丽饼"
    filler_reply = "[expr:neutral]喂喂，排名这种事怎么能随便排啊\n而且万一排错了，我明天还怎么在班里抬头做人嘛"
    llm = ScriptedLLMClient(responses=[[filler_reply], [good_reply]])
    app = create_app(
        db_path=":memory:",
        llm_client=llm,
        embedding_provider=FakeEmbeddingProvider(),
    )
    async with app.router.lifespan_context(app):
        engine = app.state.orchestrator
        store = app.state.store
        assets = app.state.assets
        cid = "fujita_kotone"
        sid = "s_group_grounding"
        await store.create_session(assets.get_initial_state(cid, sid))
        noisy = "看这个玩偶[联网检索参考] " + "外部检索来源内容" * 80 + "[/联网检索参考]"
        gc = GroupContext(
            mode="group",
            speaker_id="speaker_1",
            speaker_name="人間の惡",
            mentioned_bot=True,
            force_reply=True,
            recent_messages=[
                GroupMessageItem(speaker_id="speaker_1", speaker_name="人間の惡", content=noisy)
            ],
        )
        events = [
            ev
            async for ev in engine.run_turn_stream(
                session_id=sid, user_input=RANKING_Q, group_context=gc
            )
        ]
        replace_events = [e for e in events if e.event == "message_replace"]
        bubble_events = [e for e in events if e.event == "bubbles"]
        trace = next(e.data for e in reversed(events) if e.event == "trace_complete")
        assert trace["final_output"].strip() in good_reply
        assert replace_events and "清夏" in str(replace_events[-1].data["final_text"])
        assert "抬头做人" not in str(replace_events[-1].data["final_text"])
        assert bubble_events and "清夏" in json.dumps(bubble_events[-1].data, ensure_ascii=False)
        assert "抬头做人" not in json.dumps(bubble_events[-1].data, ensure_ascii=False)
        assert trace["post_gate"]["filler_retries"] == 1
        assert trace["post_gate"]["retries"] == 1
        assert "所属与年级班级" in trace["ephemeral_tail"]
        assert "本轮话题相关的人物相处印象" in trace["ephemeral_tail"]
        assert len(llm.recorded_messages) == 2
        second_tail = llm.recorded_messages[1][-1]["content"]
        assert "重说提醒" in second_tail
        assert json.dumps(trace, ensure_ascii=False)
        await engine.shutdown()
