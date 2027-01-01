"""Test actual SDK-independent token, trace and stored-text paths end to end."""
from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import LlmChunk
from evals.run_v48_web import CID, assets_for
from evals.v4_c2c_replay import ReplayClient
from evals.v48_cases import DEV, FrozenPages


class SplitClient(ReplayClient):
    parts = ["[expr:happy]11月6号开放！", "门票8", "8", "元。", "等不及啦！"]

    async def stream_chat(self, **kwargs: Any) -> AsyncIterator[LlmChunk]:
        self.calls += 1
        for s in self.parts:
            yield LlmChunk(delta=s)


async def play(mode: str, *, social: bool = False) -> tuple[list[str], dict[str, Any], str]:
    user = "早上好呀！" if social else DEV[0].turns[0]
    assets = assets_for(mode)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    await store.create_session(assets.get_initial_state(CID, "test"))
    client, web = SplitClient(), FrozenPages(DEV[0])
    engine = TurnOrchestrator(assets=assets, store=store, llm_client=client, web_search=web)
    visible: list[str] = []
    tr: dict[str, Any] = {}
    try:
        async for event in engine.run_turn_stream(
            session_id="test", user_input=user, now=datetime(2026, 12, 30, tzinfo=UTC),
        ):
            if event.event == "trace_complete":
                tr = event.data
            elif event.event in {"token", "message_replace", "bubble_start", "bubble_delta", "bubble_end"}:
                visible.append(str(event.data.get("delta", event.data.get("final_text", event.data.get("text", "")))))
        await engine.drain_session_jobs("test")
        messages = await store.get_messages("test")
        assert client.calls == 1
        if social:
            assert not web.calls
        return visible, tr, messages[-1].content
    finally:
        await engine.shutdown()
        await store.close()
        await web.aclose()


@pytest.mark.asyncio
async def test_enforce_repairs_before_bubbles_and_persistence() -> None:
    visible, t, stored = await play("enforce")
    assert "88" not in "".join(visible) and not any("票8" in x for x in visible)
    assert "88" not in str(t["output_bubbles"]) and "88" not in stored
    assert t["final_output"] == "11月6号开放！等不及啦！"
    assert t["final_output"] in stored
    metrics = t["rag_retrieval"]["retrieval_status"]
    assert metrics["research"]["reliability"]["coverage"] == "partial"
    assert metrics["understanding"]["evidence"]["coverage"] == "partial"
    assert t["post_gate"]["decision"] == "repair"
    assert "本轮核对" in t["ephemeral_tail"]
    assert "本轮核对" not in stored


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks", [["两", "元。"], ["五十", "美", "元。"], ["四", "十", "块钱。"]])
async def test_chinese_currency_not_exposed_before_review(monkeypatch: Any, chunks: list[str]) -> None:
    monkeypatch.setattr(SplitClient, "parts", ["[expr:happy]诶，等一下！", "门票", *chunks, "我再看看！"])
    visible, trace, stored = await play("balanced")
    for text in ("".join(visible), trace["final_output"], stored):
        assert "".join(chunks).rstrip("。") not in text and "我再看看" in text
    assert trace["post_gate"]["decision"] == "repair"


@pytest.mark.asyncio
async def test_query_string_is_not_a_question(monkeypatch: Any) -> None:
    monkeypatch.setattr(SplitClient, "parts", [
        "[expr:happy]诶，等一下！", "地址在 https", "://example.net/t?", "foo=yes", "。等我一下！",
    ])
    visible, trace, stored = await play("balanced")
    for text in ("".join(visible), trace["final_output"], stored):
        assert "example.net" not in text and "等我一下" in text
    assert trace["post_gate"]["decision"] == "repair"


@pytest.mark.asyncio
async def test_shadow_does_not_change_prompt_or_output() -> None:
    visible, original, old = await play("off")
    observed, candidate, new = await play("observe")
    assert visible == observed and old == new and "88" in new
    for k in ("system_prompt_hash", "ephemeral_tail", "final_output", "output_bubbles"):
        assert original[k] == candidate[k]
    assert candidate["rag_retrieval"]["retrieval_status"]["research"]["reliability"]["action"] == "observe"


@pytest.mark.asyncio
async def test_guidance_preserves_voice_and_original_reply() -> None:
    _, a, _ = await play("off")
    _, b, stored = await play("guide")
    assert "88" in stored and a["system_prompt_hash"] == b["system_prompt_hash"]
    assert b["post_gate"]["decision"] == "observe"
    assert "本轮核对" in b["ephemeral_tail"]
    assert "本轮核对" not in b["ephemeral_tail"].partition("</trusted_canon_context>")[0] or (
        "<trusted_canon_context>" not in b["ephemeral_tail"]
    )


@pytest.mark.asyncio
async def test_unrelated_conversation_keeps_exact_stream() -> None:
    va, a, _ = await play("off", social=True)
    vb, b, _ = await play("enforce", social=True)
    assert va == vb
    assert a["ephemeral_tail"] == b["ephemeral_tail"]
    assert "reliability" not in b["rag_retrieval"]["retrieval_status"]["research"]
