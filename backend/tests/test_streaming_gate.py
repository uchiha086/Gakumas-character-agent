"""Tests for cross-chunk StreamingBufferGate, retries, message_replace, whitelist & moderation."""

from __future__ import annotations

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer4_post_gate.streaming_gate import StreamingBufferGate
from backend.engine.orchestrator import TurnOrchestrator
from backend.tests.conftest import REPO_ROOT, ModerationLLMClient, ScriptedLLMClient


def test_cross_chunk_tags_and_no_comma_premature_flush() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    card = assets.list_characters()[0]

    gate = StreamingBufferGate(config=cfg, card=card, execution_path="deep_inline")
    assert gate.feed("<tho") == []
    assert gate.feed("ught>暗自高兴") == []
    ev = gate.feed("</thought>[ex")
    assert not any(e.event == "token" for e in ev)
    ev2 = gate.feed("pr:shy]哼，")
    # Must NOT flush early on Chinese comma!
    assert not any(e.event == "token" for e in ev2)
    ev3 = gate.feed("才不是特意为了你才这么努力练习的呢！")
    assert any(e.event == "token" for e in ev3)
    _, res = gate.finish()
    assert res.thought == "暗自高兴"
    assert res.expr_parsed == "shy"
    assert not res.expr_fallback_used
    assert not res.aborted_before_flush


def test_fast_path_silently_strips_accidental_thought() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    card = assets.list_characters()[0]

    gate = StreamingBufferGate(config=cfg, card=card, execution_path="fast_path")
    events = gate.feed("<thought>偷偷开心</thought>[expr:happy]早安呀，今天也要元气满满哦！")
    events_end, res = gate.finish()
    all_events = [*events, *events_end]
    assert res.thought_stripped_in_fast_path
    assert not res.aborted_before_flush
    assert not any(e.event == "thought_complete" for e in all_events)
    assert res.expr_parsed == "happy"


def test_unclosed_thought_capped_and_invalid_expr_fallback() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    card = assets.list_characters()[0]

    gate = StreamingBufferGate(config=cfg, card=card, execution_path="deep_inline")
    gate.feed("<thought>" + "紧张" * 130)
    _, res = gate.finish()
    assert res.thought_capped
    assert len(res.thought) <= 200

    gate2 = StreamingBufferGate(config=cfg, card=card, execution_path="fast_path")
    gate2.feed("[expr:not_a_real_expr]去排练室集合啦。")
    _, res2 = gate2.finish()
    assert res2.expr_parsed == "neutral"
    assert res2.expr_fallback_used
    assert "排练室" in res2.flushed_body


def test_long_thought_over_cap_never_leaks_to_visible_tokens() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    card = assets.list_characters()[0]

    gate = StreamingBufferGate(config=cfg, card=card, execution_path="deep_inline")
    secret_tail = "绝不能泄露的内部独白尾巴"
    raw = "<thought>" + ("思考" * 110) + secret_tail + "</tho"
    events: list = []
    for i in range(0, len(raw), 17):
        events.extend(gate.feed(raw[i : i + 17]))
    events.extend(gate.feed("ught>[expr:happy]今天排练很顺利呀！"))
    fin_events, res = gate.finish()
    all_events = [*events, *fin_events]
    tokens = "".join(e.data.get("delta", "") for e in all_events if e.event == "token")
    assert res.thought_capped
    assert len(res.thought) <= 200
    assert "思考" not in tokens
    assert secret_tail not in tokens
    assert not res.post_flush_violation
    assert not res.aborted_before_flush
    assert "今天排练很顺利呀！" in res.flushed_body


def test_stage3_message_replace_and_whitelist() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    card = assets.list_characters()[0]

    gate = StreamingBufferGate(config=cfg, card=card, execution_path="fast_path")
    # Clean opening > 16 chars flushes; violation appears in tail
    gate.feed("[expr:happy]今天天气真的特别好啊我们去喝点热可可吧，")
    gate.feed("总而言之，请问还有什么我可以帮你的吗？")
    fin_events, res = gate.finish()
    assert res.post_flush_violation
    assert any(e.event == "message_replace" for e in fin_events)
    assert res.replaced_output is not None

    # Character-level whitelist exempts global cliche
    wl_card = card.model_copy(deep=True)
    wl_card.taboos.post_gate_whitelist = ["总而言之"]
    gate_wl = StreamingBufferGate(config=cfg, card=wl_card, execution_path="fast_path")
    gate_wl.feed("[expr:neutral]总而言之，今天排练任务已经圆满完成啦！")
    _, res_wl = gate_wl.finish()
    assert not res_wl.aborted_before_flush
    assert not res_wl.post_flush_violation


@pytest.mark.asyncio
async def test_stage2_retry_then_fallback_and_moderation_fallback() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        char_id = assets.list_characters()[0].id
        # Retry succeeds on 2nd attempt
        llm_retry = ScriptedLLMClient(
            responses=[
                ["[expr:neutral]作为一个人工智能，我很乐意为您解答。"],
                ["[expr:happy]早安呀，制作人！今天排练室见哦！"],
            ]
        )
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm_retry)
        await store.create_session(assets.get_initial_state(char_id, "s_retry"))
        events = [e async for e in orch.run_turn_stream(session_id="s_retry", user_input="你好")]
        assert any(e.event == "gate_retry" for e in events)
        trace = [e.data for e in events if e.event == "trace_complete"][0]
        assert trace["post_gate"]["retries"] == 1
        assert trace["post_gate"]["used_fallback"] is False
        await orch.shutdown()

        # Retries exhausted -> fallback_lines
        llm_fail = ScriptedLLMClient(
            responses=[
                ["[expr:neutral]作为一个人工智能，我很乐意为您解答。"],
                ["[expr:neutral]作为语言模型，我无法扮演角色。"],
            ]
        )
        orch_fail = TurnOrchestrator(assets=assets, store=store, llm_client=llm_fail)
        await store.create_session(assets.get_initial_state(char_id, "s_fb"))
        ev_fb = [e async for e in orch_fail.run_turn_stream(session_id="s_fb", user_input="你好")]
        trace_fb = [e.data for e in ev_fb if e.event == "trace_complete"][0]
        assert trace_fb["post_gate"]["used_fallback"] is True
        await orch_fail.shutdown()

        # HTTP 400 moderation -> moderation_fallback_lines
        orch_mod = TurnOrchestrator(assets=assets, store=store, llm_client=ModerationLLMClient())
        await store.create_session(assets.get_initial_state(char_id, "s_mod"))
        ev_mod = [e async for e in orch_mod.run_turn_stream(session_id="s_mod", user_input="敏感测试")]
        trace_mod = [e.data for e in ev_mod if e.event == "trace_complete"][0]
        assert trace_mod["post_gate"]["used_moderation_fallback"] is True
        await orch_mod.shutdown()
    finally:
        await store.close()
