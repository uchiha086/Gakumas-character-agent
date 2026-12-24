"""V4.1 regression probes use scripted responses, not the live QQ account."""
from __future__ import annotations

import json

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.vision_caption import VisionCaptioner
from backend.app.main import create_app
from backend.engine.layer4_post_gate.state_transition_gate import StateTransitionGate
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient


def test_actual_delta_at_bounds() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    state = assets.get_initial_state("fujita_kotone", "cap")
    gate = StateTransitionGate(assets.get_config())
    for level, delta, expected in [(37, 1, 0), (36.8, 1, 0.2), (0, -1, 0)]:
        state.affection = level
        assert gate.settle_affection(state=state, proposed_delta=delta).applied_affection_delta == expected


@pytest.mark.asyncio
async def test_merch_intent() -> None:
    cap = VisionCaptioner(api_key="test", base_url="https://example.com", web_research_enabled=True)
    try:
        assert cap._should_web_research({"不确定": "是"}, "此乃何物")
    finally:
        await cap.aclose()


@pytest.mark.asyncio
async def test_price_thread_and_gate_history() -> None:
    llm = ScriptedLLMClient(json_responses=[json.dumps({"state_proposal": {
        "affection_delta": 0.5, "mood": "happy", "interaction": kind,
    }}) for kind in ["support", "casual", "support", "support"]])
    app = create_app(db_path=":memory:", llm_client=llm, embedding_provider=FakeEmbeddingProvider())
    async with app.router.lifespan_context(app):
        st = app.state.store
        engine = app.state.orchestrator
        await st.create_session(app.state.assets.get_initial_state("fujita_kotone", "case"))
        for text in ("给你500000💴，我打工挣的", "五千的茶杯你买吗", "千奈家的", "我知道你很辛苦，先休息吧"):
            async for _ in engine.run_turn_stream(session_id="case", user_input=text):
                pass
            await engine.async_queue.drain_session("case")
        traces = sorted(await st.get_traces("case", limit=4), key=lambda t: t.turn_index)
        assert traces[0].state_gate["applied_affection_delta"] == 0
        assert traces[1].state_gate["interaction"] == "casual"
        assert "心疼钱" in traces[1].ephemeral_tail
        assert "补充" in traces[2].ephemeral_tail and not traces[2].injected_canon_ids
        assert traces[3].state_gate["trust_after"] > 0


@pytest.mark.asyncio
async def test_trust_repeat_and_full_level_audit() -> None:
    llm = ScriptedLLMClient(json_responses=[json.dumps({"state_proposal": {
        "affection_delta": 1, "interaction": "support", "reason": "理解辛苦",
    }})] * 2)
    app = create_app(db_path=":memory:", llm_client=llm, embedding_provider=FakeEmbeddingProvider())
    async with app.router.lifespan_context(app):
        store, engine = app.state.store, app.state.orchestrator
        initial = app.state.assets.get_initial_state("fujita_kotone", "full")
        initial.affection = 37
        initial.affection_gate_meta.last_affection_change_at = None
        await store.create_session(initial)
        for _i in range(2):
            async for _ in engine.run_turn_stream(session_id="full", user_input="我理解你打工很辛苦"):
                pass
            await engine.async_queue.drain_session("full")
        t2, t1 = await store.get_traces("full", limit=2)
        assert t1.state_gate["applied_affection_delta"] == 0
        assert t1.state_gate["limited_delta"] == 0.5
        assert t1.state_gate["trust_after"] == 0.3
        assert t2.state_gate["trust_rule"] == "repeat"
        meta = (await store.get_state("full")).affection_gate_meta
        assert meta.by_speaker["default"].trust == 0.3
        assert meta.recent_gain_in_window == 0 and meta.last_affection_change_at is None
