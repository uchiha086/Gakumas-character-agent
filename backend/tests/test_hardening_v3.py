"""Regression tests for state concurrency, anchor grace, group public context, and budget SSOT."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.app.main import create_app
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer4_post_gate.post_turn_analyzer import PostTurnAnalyzer
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.errors import SessionConflictError
from backend.engine.shared.models import (
    GroupContext,
    MemorySnippet,
    PostTurnAnalysisResult,
    TimeDeltaInfo,
    TurnTrace,
    UserProfileSlot,
    utc_now,
)
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient
from fastapi.testclient import TestClient


def _make_trace(session_id: str, char_id: str, turn_index: int) -> TurnTrace:
    return TurnTrace(
        trace_id=f"tr_test_{turn_index}",
        session_id=session_id,
        character_id=char_id,
        turn_index=turn_index,
        user_input="测试输入",
        final_output="测试回复",
        memory_journal=True,
    )


@pytest.mark.asyncio
async def test_nested_batch_write_savepoint_rolls_back_inner_only() -> None:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        init = store_init("s_nested")
        await store.create_session(init)
        cid = init.character_id

        # Inner batch failure is caught by outer: inner partial write must be rolled back.
        async with store.batch_write("s_nested"):
            await store.upsert_profile_slot(
                UserProfileSlot(
                    character_id=cid, session_id="s_nested", key="outer", value="保留"
                )
            )
            try:
                async with store.batch_write("s_nested"):
                    await store.upsert_profile_slot(
                        UserProfileSlot(
                            character_id=cid, session_id="s_nested", key="inner", value="丢弃"
                        )
                    )
                    raise RuntimeError("inner failure")
            except RuntimeError:
                pass

        keys = {s.key for s in await store.list_profile_slots(cid, "s_nested")}
        assert keys == {"outer"}

        # Messages / traces written inside batch_write must not commit independently.
        trace = _make_trace("s_nested", cid, 1)
        with pytest.raises(RuntimeError):
            async with store.batch_write("s_nested"):
                await store.commit_turn(trace, "[expr:happy]测试回复", {"turn_count": 1})
                raise RuntimeError("outer failure")
        assert (await store.get_state("s_nested")).turn_count == 0
        assert await store.get_messages("s_nested") == []
        assert await store.get_trace_by_turn("s_nested", 1) is None
    finally:
        await store.close()


def store_init(session_id: str) -> Any:
    assets = FileSystemAssetProvider(REPO_ROOT)
    card = assets.list_characters()[0]
    return assets.get_initial_state(card.id, session_id)


@pytest.mark.asyncio
async def test_commit_turn_conditional_merge_and_stale_turn_guard() -> None:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        init = store_init("s_cas")
        init.mood = "annoyed"
        init.next_turn_anchor = "旧锚点"
        init.next_turn_anchor_for_turn = 1
        await store.create_session(init)
        cid = init.character_id
        base_snapshot = (await store.get_state("s_cas")).model_dump(mode="json")

        # Background analyzer changes mood & writes a new anchor while turn 1 is generating.
        await store.update_state_columns(
            "s_cas", {"mood": "happy", "next_turn_anchor": "新锚点", "next_turn_anchor_for_turn": 2}
        )

        # Stale generation commits turn 1: decayed mood & anchor clear must NOT clobber newer values.
        await store.commit_turn(
            _make_trace("s_cas", cid, 1),
            "[expr:happy]好",
            {
                "turn_count": 1,
                "mood": "neutral",
                "next_turn_anchor": "",
                "next_turn_anchor_for_turn": None,
            },
            base_snapshot=base_snapshot,
        )
        st = await store.get_state("s_cas")
        assert st.mood == "happy"
        assert st.next_turn_anchor == "新锚点"
        assert st.next_turn_anchor_for_turn == 2

        # Duplicate commit for turn 1 is rejected atomically.
        with pytest.raises(SessionConflictError):
            await store.commit_turn(
                _make_trace("s_cas", cid, 1), "[expr:happy]重复", {"turn_count": 1}
            )
        assert (await store.get_state("s_cas")).turn_count == 1
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_anchor_one_turn_grace_and_expiry() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        llm = ScriptedLLMClient()
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        cid = assets.list_characters()[0].id
        init = assets.get_initial_state(cid, "s_anchor")
        await store.create_session(init)

        # Turn 1 creates for_turn=2 anchor
        await store.update_state_columns(
            "s_anchor", {"next_turn_anchor": "G1锚点", "next_turn_anchor_for_turn": 2}
        )
        # Next turn is turn 1, for_turn=2 is a FUTURE anchor -> not shown yet
        async for _ in orch.run_turn_stream(session_id="s_anchor", user_input="今天想聊点严肃的话题"):
            pass
        await orch.drain_session_jobs("s_anchor")
        assert "G1锚点" not in llm.recorded_messages[-1][-1]["content"]

        # Next turn is turn 2 (target): shown & consumed.
        async for _ in orch.run_turn_stream(session_id="s_anchor", user_input="你觉得最近怎么了"):
            pass
        await orch.drain_session_jobs("s_anchor")
        assert "G1锚点" in llm.recorded_messages[-1][-1]["content"]
        assert (await store.get_state("s_anchor")).next_turn_anchor == ""

        # Late anchor for turn 2 written after turn 2 committed -> grace on turn 3 only.
        await store.update_state_columns(
            "s_anchor", {"next_turn_anchor": "迟到宽限锚点", "next_turn_anchor_for_turn": 2}
        )
        async for _ in orch.run_turn_stream(session_id="s_anchor", user_input="再问你一件正经事"):
            pass
        await orch.drain_session_jobs("s_anchor")
        assert "迟到宽限锚点" in llm.recorded_messages[-1][-1]["content"]
        assert (await store.get_state("s_anchor")).next_turn_anchor == ""

        # Expired anchor (for_turn=2 while turn 4 is next -> past 2+1 grace) is neither shown nor left in DB.
        await store.update_state_columns(
            "s_anchor", {"next_turn_anchor": "过期作废锚点", "next_turn_anchor_for_turn": 2}
        )
        async for _ in orch.run_turn_stream(session_id="s_anchor", user_input="聊一下晚饭吃什么好呢"):
            pass
        await orch.drain_session_jobs("s_anchor")
        assert "过期作废锚点" not in llm.recorded_messages[-1][-1]["content"]
        assert (await store.get_state("s_anchor")).next_turn_anchor == ""
        await orch.shutdown()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_post_analyzer_never_writes_cross_speaker_or_stale_anchor() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        init = store_init("s_pa")
        init.turn_count = 10
        await store.create_session(init)
        cid = init.character_id
        analyzer = PostTurnAnalyzer(
            config=assets.get_config(),
            prompt_template=assets.get_prompt_template("post_turn_analyzer"),
            llm_client=ScriptedLLMClient(),
            session_store=store,
            memory_store=store,
        )
        res = PostTurnAnalysisResult()
        res.ooc_review.next_turn_anchor = "迟到的锚点"
        # turn_index=5 -> anchor_for=6, current turn_count=10 (>6) -> too late
        await analyzer.apply_analysis(
            session_id="s_pa", card=assets.get_character_card(cid),
            lorebook=assets.get_lorebook(cid), turn_index=5, analysis=res,
            now=utc_now(), speaker_id="default",
        )
        assert (await store.get_state("s_pa")).next_turn_anchor == ""

        # Group speaker != default never writes session-global anchor even if on-time.
        res2 = PostTurnAnalysisResult()
        res2.ooc_review.next_turn_anchor = "群聊他人锚点"
        await analyzer.apply_analysis(
            session_id="s_pa", card=assets.get_character_card(cid),
            lorebook=assets.get_lorebook(cid), turn_index=10, analysis=res2,
            now=utc_now(), speaker_id="member_42",
        )
        assert (await store.get_state("s_pa")).next_turn_anchor == ""
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_group_public_history_summary_and_eviction() -> None:
    assets = FileSystemAssetProvider(
        REPO_ROOT,
        pipeline_overrides={
            "context_budget": {"short_term_window_high_watermark": 2, "evict_batch_turns": 1}
        },
    )
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        llm = ScriptedLLMClient(summary_text="群公共摘要：小满和阿岚讨论了拉面和公演。")
        orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        cid = assets.list_characters()[0].id
        await store.create_session(assets.get_initial_state(cid, "room_g"))
        g_a = GroupContext(mode="group", speaker_id="spk_a", speaker_name="小满", mentioned_bot=True)
        g_b = GroupContext(mode="group", speaker_id="spk_b", speaker_name="阿岚", mentioned_bot=True)

        async for _ in orch.run_turn_stream(
            session_id="room_g", user_input="小满今天想吃拉面", group_context=g_a
        ):
            pass
        await orch.drain_session_jobs("room_g")
        async for _ in orch.run_turn_stream(
            session_id="room_g", user_input="阿岚觉得公演门票买好了", group_context=g_b
        ):
            pass
        await orch.drain_session_jobs("room_g")

        # Non-default speaker B must still see public rolling summary, and summary must include group turns.
        st = await store.get_state("room_g")
        assert st.active_window_start_turn >= 2
        assert "群公共摘要" in st.rolling_summary
        summary_prompts = "\n".join(llm.recorded_summaries)
        assert "拉面" in summary_prompts

        # Turn by B sees speaker A's earlier public dialogue history and the rolling summary msg.
        g_c = GroupContext(mode="group", speaker_id="spk_b", speaker_name="阿岚", mentioned_bot=True)
        async for _ in orch.run_turn_stream(
            session_id="room_g", user_input="阿岚还想继续聊刚说的那个话题", group_context=g_c
        ):
            pass
        await orch.drain_session_jobs("room_g")
        sent = llm.recorded_messages[-1]
        assert any("rolling_summary" in m["content"] for m in sent if m["role"] == "system")
        hist_text = "\n".join(m["content"] for m in sent if m["role"] in ("user", "assistant"))
        assert "阿岚觉得公演门票买好了" in hist_text or "小满今天想吃拉面" in hist_text
        await orch.shutdown()
    finally:
        await store.close()


def test_http_chat_stream_returns_409_before_sse_when_session_reserved(tmp_path: Path) -> None:
    app = create_app(
        root=REPO_ROOT, db_path=tmp_path / "atomic.db", llm_client=ScriptedLLMClient()
    )
    with TestClient(app) as client:
        char_id = client.get("/api/characters").json()[0]["id"]
        assert client.post(
            "/api/sessions", json={"character_id": char_id, "session_id": "race_s"}
        ).status_code == 200
        orch = app.state.orchestrator
        orch.acquire_session("race_s")
        try:
            resp = client.post(
                "/api/chat/stream", json={"session_id": "race_s", "user_input": "并发测试输入"}
            )
            assert resp.status_code == 409
        finally:
            orch.release_session("race_s")


def test_normalize_no_proxy_env_handles_bracketed_ipv6() -> None:
    from backend.app.main import normalize_no_proxy_env

    env = {"NO_PROXY": "localhost,[::1],::1,127.0.0.1", "no_proxy": "[::1]"}
    normalize_no_proxy_env(env)
    assert env["NO_PROXY"] == "localhost,::1,127.0.0.1"
    assert env["no_proxy"] == "::1"


def test_import_main_module_has_no_global_app_side_effect() -> None:
    code = (
        "import backend.app.main as m; "
        "assert 'app' not in m.__dict__, 'global app built at import time'; "
        "print('clean-import-ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "clean-import-ok" in proc.stdout


def _ctx_with_budget(budget_overrides: dict[str, Any]) -> ContextOrchestrator:
    assets = FileSystemAssetProvider(REPO_ROOT, pipeline_overrides={"context_budget": budget_overrides})
    return ContextOrchestrator(
        budget_config=assets.get_config().pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )


def test_truncation_priority_config_order_and_history_overbudget() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    card = assets.list_characters()[0]
    state = assets.get_initial_state(card.id, "s_budget")
    user_input = "我们聊聊"
    td = TimeDeltaInfo()

    # Probe baseline tail sizes with only profiles and only memories to pick a discriminating budget.
    prof = [UserProfileSlot(character_id=card.id, session_id="s_budget", key=f"k{i}", value="长文本值" * 15) for i in range(4)]
    mems = [MemorySnippet(memory_id=f"m{i}", content="回忆内容" * 20, event_date="2026-12-01") for i in range(4)]

    base_ctx = _ctx_with_budget({"max_total_tokens": 20000})
    only_prof = base_ctx.assemble(
        card=card, state=state, history=[], user_input=user_input, time_delta=td,
        time_delta_text="afternoon", execution_path="fast_path", lorebook_hits=[],
        episodic_hits=[], deflect_in_character=False, next_turn_anchor="", profile_slots=prof,
    )
    # Budget that cannot fit both profiles and memories -> custom priority decides which survives.
    mid_budget = max(1200, only_prof.estimated_tokens - 350)
    ctx_prof_first = _ctx_with_budget({
        "max_total_tokens": mid_budget,
        "truncation_priority": ["user_profile", "episodic_memory"],
    })
    out1 = ctx_prof_first.assemble(
        card=card, state=state, history=[], user_input=user_input, time_delta=td,
        time_delta_text="afternoon", execution_path="fast_path", lorebook_hits=[],
        episodic_hits=mems, deflect_in_character=False, next_turn_anchor="", profile_slots=prof,
    )
    first_trimmed = out1.trimmed_items[0]
    assert first_trimmed.startswith("profile:"), (mid_budget, out1.trimmed_items)

    ctx_mem_first = _ctx_with_budget({
        "max_total_tokens": mid_budget,
        "truncation_priority": ["episodic_memory", "user_profile"],
    })
    out2 = ctx_mem_first.assemble(
        card=card, state=state, history=[], user_input=user_input, time_delta=td,
        time_delta_text="afternoon", execution_path="fast_path", lorebook_hits=[],
        episodic_hits=mems, deflect_in_character=False, next_turn_anchor="", profile_slots=prof,
    )
    assert out2.trimmed_items[0].startswith("episodic:"), (mid_budget, out2.trimmed_items)

    # Long frozen history exceeding budget: oldest whole turns trimmed, summary untouched, under cap.
    from backend.engine.shared.models import TurnMessage
    sys_len = len(ctx_prof_first.build_static_system_prompt(card)[0])
    hist_budget = int(sys_len * 0.85) + 900
    ctx_hist = _ctx_with_budget({"max_total_tokens": hist_budget})
    hist = []
    for t in range(1, 9):
        hist.append(TurnMessage(turn_index=t, role="user", content="往事" * 120))
        hist.append(TurnMessage(turn_index=t, role="assistant", content="[expr:happy]回应" * 60))
    state.rolling_summary = "永远保留的冻结摘要"
    out3 = ctx_hist.assemble(
        card=card, state=state, history=hist, user_input="当前最新一句话", time_delta=td,
        time_delta_text="afternoon", execution_path="fast_path", lorebook_hits=[],
        episodic_hits=[], deflect_in_character=False, next_turn_anchor="",
    )
    assert out3.estimated_tokens <= hist_budget
    assert "永远保留的冻结摘要" in out3.messages[1]["content"]
    assert out3.ephemeral_tail.endswith("</user_message>")
    assert "当前最新一句话" in out3.ephemeral_tail
    assert any(item.startswith("history_turn:") for item in out3.trimmed_items)
    assert out3.history_turn_ids[0] > 1  # oldest turn 1 dropped, newest kept
