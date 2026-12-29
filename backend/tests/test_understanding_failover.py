"""End-to-end understanding failures with isolated sessions and no network transports."""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import patch

import pytest
from backend.app.main import create_app
from backend.engine.shared.models import GroupContext, GroupSocial
from backend.tests.conftest import FakeEmbeddingProvider, ScriptedLLMClient

pytestmark = pytest.mark.asyncio
PRIMARY = "deepseek/deepseek-chat"
BACKUP = "opencode-go/kimi-k3.1-pro"
ANSWER = "先问问她喜欢怎么称呼吧！"


class Readers(ScriptedLLMClient):
    def __init__(self, primary: str, fallback: str = "ok") -> None:
        super().__init__(responses=[["[expr:happy]" + ANSWER] for _ in range(6)])
        self.outcomes = {PRIMARY: primary, BACKUP: fallback}
        self.requests: list[tuple[str, float, str]] = []
        self.participation = "react"
        self.cancelled: list[str] = []

    async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        model = kwargs["model"]
        body = kwargs["messages"][-1]["content"]
        self.requests.append((model, kwargs["timeout_seconds"], body))
        outcome = self.outcomes[model]
        if outcome == "hang":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled.append(model)
                raise
        if outcome == "timeout":
            raise TimeoutError("simulated deadline")
        if outcome == "unavailable":
            raise ConnectionError("simulated outage")
        return json.dumps({
            "intent": "chat", "confidence": "high", "target": "room",
            "participation": self.participation,
        }), {"prompt_tokens": 29}


@asynccontextmanager
async def offline(reader: Readers) -> AsyncIterator[Any]:
    app = create_app(
        db_path=":memory:", llm_client=reader, embedding_provider=FakeEmbeddingProvider(),
        pipeline_overrides={
            "web_search": {"enabled": False},
            "understanding": {
                "model": PRIMARY, "fallback_model": BACKUP, "timeout_seconds": 1.0,
                "private_timeout_seconds": 1.5, "fallback_timeout_seconds": 0.5,
                "failure_threshold": 2, "recovery_seconds": 30.0,
                "short_chat_bypass": False, "telemetry": True,
            },
        },
    )
    async with app.router.lifespan_context(app):
        yield app.state


async def turn(state: Any, channel: str, sid: str) -> tuple[dict[str, Any], dict[str, Any]]:
    group = None
    if channel != "private":
        group = GroupContext(
            mode="group", speaker_id="member", speaker_name="甲",
            mentioned_bot=channel == "mention", sampled=channel == "sampled",
            social=GroupSocial(target="room" if channel == "sampled" else "self"),
        )
    await state.store.create_session(state.assets.get_initial_state("fujita_kotone", sid))
    engine = state.orchestrator
    events = [ev async for ev in engine.run_turn_stream(
        session_id=sid, user_input="大家想怎么欢迎新朋友？", group_context=group,
    )]
    await engine.drain_session_jobs(sid)
    assert not [ev for ev in events if ev.event == "error"]
    if events[-1].event == "reply_skipped":
        assert not any(ev.event in {"token", "message_replace", "trace_complete"} for ev in events)
        payload = events[-1].data
        return payload, payload["resilience"]
    trace = next(ev.data for ev in events if ev.event == "trace_complete")
    audit = trace["rag_retrieval"]["retrieval_status"]["understanding"]
    return trace, audit["resilience"]


@pytest.mark.parametrize("channel", ["private", "mention", "sampled"])
@pytest.mark.parametrize("failure", ["timeout", "unavailable"])
async def test_backup_supplies_real_turn_plan(channel: str, failure: str) -> None:
    reader = Readers(failure)
    async with offline(reader) as state:
        trace, resilience = await turn(state, channel, "fallback")
    assert [call[0] for call in reader.requests] == [PRIMARY, BACKUP]
    primary, backup = reader.requests
    assert primary[1] == pytest.approx(1.5 if channel == "private" else 1.0)
    assert backup[1] == pytest.approx(0.5)
    assert primary[2] == backup[2]
    assert resilience["primary"] == PRIMARY and resilience["fallback"] == BACKUP
    assert resilience["primary_status"] == failure and resilience["fallback_status"] == "ok"
    assert resilience["route"] == "fallback" and resilience["failures"] == 1
    assert all(resilience[k] >= 0 for k in ("primary_ms", "fallback_ms", "elapsed_ms"))
    audit = trace["rag_retrieval"]["retrieval_status"]["understanding"]
    assert audit["status"] == "ok" and audit["usage"]["prompt_tokens"] == 29
    assert audit["participation"] == "react"
    assert trace["final_output"] == ANSWER and len(reader.recorded_messages) == 1
    if channel == "sampled":
        assert trace["group_willingness"]["reason"] == "organic:understood"


@pytest.mark.parametrize("channel", ["private", "mention", "sampled"])
async def test_both_readers_down_only_direct_addresses_reach_generation(channel: str) -> None:
    reader = Readers("timeout", "unavailable")
    async with offline(reader) as state:
        result, resilience = await turn(state, channel, "degraded")
    assert [call[0] for call in reader.requests] == [PRIMARY, BACKUP]
    assert resilience["primary_status"] == "timeout"
    assert resilience["fallback_status"] == "unavailable"
    assert resilience["route"] == "degraded"
    if channel == "sampled":
        assert not reader.recorded_messages
        assert not result["should_reply"] and result["participation"] == "silent"
        assert result["silence_reason"] == "understanding_failed"
    else:
        assert result["final_output"] == ANSWER and len(reader.recorded_messages) == 1


async def test_expired_reader_is_cancelled_before_backup_completes() -> None:
    reader = Readers("hang")
    async with offline(reader) as state:
        state.assets.get_config().pipeline.understanding.private_timeout_seconds = 0.05
        async with asyncio.timeout(5):
            trace, resilience = await turn(state, "private", "hanging")
    assert reader.cancelled == [PRIMARY]
    assert [call[0] for call in reader.requests] == [PRIMARY, BACKUP]
    assert resilience["route"] == "fallback" and resilience["primary_status"] == "timeout"
    assert trace["final_output"] == ANSWER and len(reader.recorded_messages) == 1


async def test_backup_can_explicitly_decline_open_group_question() -> None:
    reader = Readers("unavailable")
    reader.participation = "silent"
    async with offline(reader) as state:
        result, resilience = await turn(state, "sampled", "hold")
    assert resilience["route"] == "fallback"
    assert not reader.recorded_messages and result["silence_reason"] == "model_silent"


async def test_circuit_survives_session_change_and_probes_then_recovers() -> None:
    reader = Readers("unavailable")
    async with offline(reader) as state:
        with patch("backend.engine.layer1_perception.reader_resilience.monotonic", return_value=100.0) as clock:
            _, first = await turn(state, "private", "first")
            _, second = await turn(state, "mention", "second")
            assert first["circuit"] == "closed" and first["failures"] == 1
            assert second["circuit"] == "open" and second["failures"] == 2
            assert second["retry_after_ms"] == 30_000
            reader.outcomes[PRIMARY] = "ok"
            clock.return_value = 129.0
            _, skipped = await turn(state, "sampled", "third")
            assert skipped["primary_status"] == "open" and skipped["route"] == "fallback"
            assert skipped["retry_after_ms"] == 1_000 and not skipped["probe"]
            clock.return_value = 131.0
            _, recovered = await turn(state, "private", "fourth")
            assert recovered["probe"] and recovered["route"] == "primary"
            assert recovered["circuit"] == "closed" and not recovered["failures"]
            assert recovered["retry_after_ms"] == 0
            _, healthy = await turn(state, "mention", "fifth")
            assert not healthy["probe"] and healthy["route"] == "primary"
    assert [call[0] for call in reader.requests] == [PRIMARY, BACKUP, PRIMARY, BACKUP, BACKUP, PRIMARY, PRIMARY]
    assert len(reader.recorded_messages) == 5
