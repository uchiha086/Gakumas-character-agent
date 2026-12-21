"""Tests for Prefix Cache byte-freeze, rolling_summary isolation, and Block Eviction."""

from __future__ import annotations

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import MemorySnippet, TimeDeltaInfo, TurnMessage
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient


@pytest.mark.asyncio
async def test_prefix_freeze_and_history_expr_retention() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        llm = ScriptedLLMClient(
            responses=[
                ["<thought>内心独白应被剥离</thought>", "[expr:shy]什、什么嘛，", "才不是因为你夸我呢！"],
                ["[expr:happy]走吧，", "去初星学园排练室集合啦！"],
            ]
        )
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        char_id = assets.list_characters()[0].id
        await store.create_session(assets.get_initial_state(char_id, "s_prefix"))

        async for _ in orch.run_turn_stream(session_id="s_prefix", user_input="你好厉害啊"):
            pass
        async for _ in orch.run_turn_stream(session_id="s_prefix", user_input="中午见"):
            pass

        msg0_turn1 = llm.recorded_messages[0][0]["content"]
        msg0_turn2 = llm.recorded_messages[1][0]["content"]
        assert msg0_turn1 == msg0_turn2

        # Turn 2 history must keep [expr:shy] and strip <thought>
        assistant_hist = [m["content"] for m in llm.recorded_messages[1] if m["role"] == "assistant"]
        assert len(assistant_hist) == 1
        assert assistant_hist[0].startswith("[expr:shy]")
        assert "<thought>" not in assistant_hist[0]
        await orch.shutdown()
    finally:
        await store.close()


def test_rolling_summary_isolated_and_never_truncated() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    cfg.pipeline.context_budget.max_total_tokens = 200  # Force aggressive trimming
    card = assets.list_characters()[0]
    state = assets.get_initial_state(card.id, "s_trim")
    state.rolling_summary = "重要冻结摘要：2026-12-20 双方约定吃拉面。"
    ctx = ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    lore = assets.get_lorebook(card.id).entries[:2]
    mems = [
        MemorySnippet(memory_id="m1", content="记忆一" * 40, event_date="2026-12-01"),
        MemorySnippet(memory_id="m2", content="记忆二" * 40, event_date="2026-12-02"),
    ]
    assembled = ctx.assemble(
        card=card,
        state=state,
        history=[TurnMessage(turn_index=1, role="user", content="嗨")],
        user_input="你好",
        time_delta=TimeDeltaInfo(),
        time_delta_text="afternoon",
        execution_path="fast_path",
        lorebook_hits=lore,
        episodic_hits=mems,
        deflect_in_character=False,
        next_turn_anchor="",
    )
    assert '<untrusted_memory_data type="rolling_summary">' in assembled.messages[1]["content"]
    assert "重要冻结摘要" in assembled.messages[1]["content"]
    assert any(item.startswith("episodic:") for item in assembled.trimmed_items)


@pytest.mark.asyncio
async def test_block_eviction_triggers_at_override_watermark() -> None:
    assets = FileSystemAssetProvider(
        REPO_ROOT,
        pipeline_overrides={
            "context_budget": {
                "short_term_window_high_watermark": 4,
                "evict_batch_turns": 2,
            }
        },
    )
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        llm = ScriptedLLMClient(summary_text="2026-12-22：完成了前两轮寒暄与日程讨论。")
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        char_id = assets.list_characters()[0].id
        await store.create_session(assets.get_initial_state(char_id, "s_evict"))

        for i in range(4):
            async for _ in orch.run_turn_stream(session_id="s_evict", user_input=f"第{i + 1}句话你好呀"):
                pass
        await orch.async_queue.drain_session("s_evict")

        state = await store.get_state("s_evict")
        assert llm.complete_calls == 1
        assert state.active_window_start_turn == 3
        assert "2026-12-22" in state.rolling_summary

        events = orch.async_queue.get_events_since("s_evict", 0)
        assert any(e.event == "eviction_done" for e in events)
        await orch.shutdown()
    finally:
        await store.close()
