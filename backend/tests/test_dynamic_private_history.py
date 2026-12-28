"""Dynamic private-chat history eviction and cross-account isolation."""

from __future__ import annotations

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient


@pytest.mark.asyncio
async def test_dynamic_private_history_evicts_24_of_48_turns_without_cross_account_leak() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        summary_marker = "冻结摘要标记：前二十四轮普通私聊已归档。"
        llm = ScriptedLLMClient(summary_text=summary_marker)
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        char_id = assets.list_characters()[0].id
        target_sid = "s_dynamic_private_target"
        other_sid = "s_dynamic_private_other"
        await store.create_session(assets.get_initial_state(char_id, target_sid))
        await store.create_session(assets.get_initial_state(char_id, other_sid))

        other_sentinel = "非目标账号专属暗号"
        for turn in range(1, 4):
            async for _ in orch.run_turn_stream(
                session_id=other_sid, user_input=f"{other_sentinel}{turn}"
            ):
                pass
        await orch.async_queue.drain_session(other_sid)

        other_before = await store.get_state(other_sid)
        other_messages_before = await store.get_messages(other_sid, from_turn=0)
        assert other_before.active_window_start_turn == 0
        assert other_before.rolling_summary == ""
        assert len(other_messages_before) == 6
        assert llm.complete_calls == 0

        for turn in range(1, 48):
            async for _ in orch.run_turn_stream(
                session_id=target_sid, user_input=f"第{turn}轮，你好"
            ):
                pass
        await orch.async_queue.drain_session(target_sid)

        state_47 = await store.get_state(target_sid)
        assert llm.complete_calls == 0
        assert state_47.active_window_start_turn == 0
        assert state_47.rolling_summary == ""
        assert not [
            event
            for event in orch.async_queue.get_events_since(target_sid, 0)
            if event.event == "eviction_done"
        ]

        async for _ in orch.run_turn_stream(session_id=target_sid, user_input="第48轮，你好"):
            pass
        await orch.async_queue.drain_session(target_sid)

        state_48 = await store.get_state(target_sid)
        assert llm.complete_calls == 1
        assert state_48.active_window_start_turn == 25
        assert state_48.rolling_summary == summary_marker
        assert len(llm.recorded_summaries) == 1
        eviction_prompt = llm.recorded_summaries[0]
        assert "[Turn 1]" in eviction_prompt
        assert "[Turn 24]" in eviction_prompt
        assert "[Turn 25]" not in eviction_prompt
        assert "[Turn 48]" not in eviction_prompt
        assert other_sentinel not in eviction_prompt
        eviction_events = [
            event
            for event in orch.async_queue.get_events_since(target_sid, 0)
            if event.event == "eviction_done"
        ]
        assert len(eviction_events) == 1

        async for _ in orch.run_turn_stream(session_id=target_sid, user_input="第49轮，你好"):
            pass
        await orch.async_queue.drain_session(target_sid)

        state_49 = await store.get_state(target_sid)
        assert state_49.active_window_start_turn == 25
        assert llm.complete_calls == 1
        assert llm.recorded_summaries == [eviction_prompt]
        next_turn_prompt = llm.recorded_messages[-1]
        assert any(
            '<untrusted_memory_data type="rolling_summary">' in message["content"]
            and summary_marker in message["content"]
            for message in next_turn_prompt
        )
        assert all(other_sentinel not in message["content"] for message in next_turn_prompt)

        other_after = await store.get_state(other_sid)
        other_messages_after = await store.get_messages(other_sid, from_turn=0)
        assert other_after.active_window_start_turn == 0
        assert other_after.rolling_summary == ""
        assert other_after.turn_count == other_before.turn_count
        assert [m.content for m in other_messages_after] == [
            m.content for m in other_messages_before
        ]
        assert not [
            event
            for event in orch.async_queue.get_events_since(other_sid, 0)
            if event.event == "eviction_done"
        ]
        await orch.shutdown()
    finally:
        await store.close()
