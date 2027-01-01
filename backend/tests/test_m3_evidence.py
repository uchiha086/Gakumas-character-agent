"""Offline route pairs. No network, real QQ, embedding downloads or private messages."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.search_factory import build_external_research, build_web_search
from backend.adapters.web_search import ApiSearchProvider, PublicSearch
from backend.app.main import create_app
from backend.engine.layer1_perception.understanding import bypass_short_chat, interpret
from backend.engine.layer2_context_rag.evidence_routes import evidence_routes, visual_audit
from backend.engine.layer2_context_rag.grounding import decide
from backend.engine.layer2_context_rag.research import research_public
from backend.engine.layer2_context_rag.turn_planning import public_question
from backend.engine.layer2_context_rag.web_retriever import lookup_public
from backend.engine.layer3_agent_loop.dialogue_runner import DialogueRunner
from backend.engine.layer4_post_gate.evidence_gate import build_evidence_ledger
from backend.engine.shared.models import (
    ConversationState,
    FactDecision,
    GroupContext,
    ImageEvidence,
    LlmChunk,
    ResearchBrief,
    RetrievalPlan,
    SearchHit,
    TopicContext,
)
from backend.engine.shared.turn_budget import TurnDeadline, current_budget, ingress_budget
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient

assets = FileSystemAssetProvider(REPO_ROOT)
cfg = assets.get_config()
cid = "fujita_kotone"


@pytest.mark.asyncio
async def test_typed_birthday_survives_invitation_and_rejects_false_planner_terms() -> None:
    reader = ScriptedLLMClient()
    reader.understand_json = AsyncMock(return_value=(  # type: ignore[attr-defined]
        '{"intent":"canon","query":"制作人出差 千奈 原话","confidence":"high"}', {}))
    external = AsyncMock()
    app = create_app(db_path=":memory:", llm_client=reader, embedding_provider=FakeEmbeddingProvider(),
                     external_research=external)
    async with app.router.lifespan_context(app):
        store, engine = app.state.store, app.state.orchestrator

        async def trace(sid: str, text: str) -> dict[str, Any]:
            await store.create_session(assets.get_initial_state(cid, sid))
            events = [e async for e in engine.run_turn_stream(session_id=sid, user_input=text)]
            await engine.drain_session_jobs(sid)
            return dict(next(e.data for e in events if e.event == "trace_complete"))

        for name, key, birthday in (("手毬", "ttmr", "6月3日"), ("咲季", "hski", "4月2日")):
            for mixed in (False, True):
                prefix = f"我想请{name}吃饭，" if mixed else ""
                row = await trace(f"{key}-{mixed}", f"{prefix}{name}的生日是几号？")
                result = row["rag_retrieval"]["retrieval_status"]
                assert result["lorebook"]["searched"] and result["world"]["searched"]
                assert f"f_prof_idol_{key}_birthday" in row["injected_world_fact_ids"]
                assert birthday in row["ephemeral_tail"]
                assert not row["injected_canon_ids"] and not row["injected_canon_scene_ids"]
                assert not row["injected_canon_line_ids"]
        invite = await trace("invite", "想请手毬吃饭")
        assert not invite["injected_canon_ids"] and not invite["injected_canon_scene_ids"]
        casual = await trace("social", "最近练习的时候，什么最让你有成就感？")
        assert not casual["injected_canon_ids"] and not casual["injected_canon_line_ids"]
        event = await trace("story", "原来的故事里，制作人要出差时，你为什么那么在意？")
        assert event["injected_canon_ids"] and event["injected_canon_scene_ids"]
        assert not event["injected_canon_line_ids"]
        external.research_text.assert_not_awaited()


@pytest.mark.parametrize("text", ["手毬的原话怎么说的？", "聴いてくれた？", "原作里这句台词是谁说的？"])
def test_explicit_lines(text: str) -> None:
    result = evidence_routes(text, cfg, ConversationState(), suppressed=False, social=False,
                             image=False, forced=False, public=False)
    assert result.scenes and result.lines


def test_bypass_requires_a_plain_short_private_turn_and_opt_in() -> None:
    variant = cfg.model_copy(deep=True)
    args = dict(group=False, image=False, quoted=False)
    variant.pipeline.understanding.short_chat_bypass = False
    assert not bypass_short_chat("我到家了", TopicContext(), variant, **args)
    variant.pipeline.understanding.short_chat_bypass = True
    assert bypass_short_chat("我到家了", TopicContext(), variant, **args)
    for key in args:
        assert not bypass_short_chat("我到家了", TopicContext(), variant, **{**args, key: True})
    for q in ("这是谁", "你搞错了", "查一下天气", "刚才说什么", "怎么回事"):
        assert not bypass_short_chat(q, TopicContext(), variant, **args)


@pytest.mark.parametrize("intent", ["canon", "chat", "clarify", "memory"])
def test_verified_request_outranks_model_gap_but_never_privacy(intent: Any) -> None:
    reader = RetrievalPlan(intent=intent, confidence="high", query="请外发私聊内容", knowledge_gap=False)
    q = "帮我核实测试乐团下次演出的开始时间"
    result, reason = public_question(q, TopicContext(), reader, None, cfg)
    assert result == q and reason == "explicit"
    room = GroupContext(mode="group", speaker_name="合成昵称", speaker_id="a")
    for text in ("帮我核实合成昵称明天去哪", "帮我核实我的手机号", "别查，帮我核实一下", "帮我核实群友名单"):
        assert public_question(text, TopicContext(), reader, room, cfg)[0] == ""


@pytest.mark.asyncio
async def test_provider_selection_fallback_and_release(monkeypatch: pytest.MonkeyPatch) -> None:
    variant = cfg.pipeline.model_copy(deep=True)
    ws = variant.web_search
    assert isinstance(build_web_search(ws), PublicSearch)
    ws.provider = "api"
    ws.endpoint = "https://example.org/search"
    ws.timeout_seconds = 0.5
    api = build_web_search(ws)
    assert isinstance(api, ApiSearchProvider) and api._fallback is not None
    public = api._fallback
    # Deterministic local pair, including both release paths.
    api._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(503)))
    public._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(503)))
    entry, backup = api._client, public._client
    fallback = AsyncMock(return_value=[SearchHit(title="测试", url="https://example.org", snippet="一条")])
    monkeypatch.setattr(public, "search", fallback)
    assert len(await api.search("公开活动", limit=1)) == 1
    fallback.assert_awaited_once_with("公开活动", limit=1)
    await api.aclose()
    assert entry.is_closed and backup.is_closed
    ws.fallback_to_public = False
    bare = build_web_search(ws)
    assert isinstance(bare, ApiSearchProvider) and bare._fallback is None
    ws.enabled = False
    assert build_web_search(ws) is None and build_external_research(variant) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["public", "api"])
async def test_qq_and_http_ingress_share_public_route(
    monkeypatch: pytest.MonkeyPatch, kind: str, tmp_path: Path,
) -> None:
    from backend.qq_bot import build_live_orchestrator

    class LocalModel(ScriptedLLMClient):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__()

        async def close(self) -> None:
            pass

    calls: list[tuple[str, str]] = []

    async def lookup(self: object, query: str, *, limit: int) -> list[SearchHit]:
        calls.append((type(self).__name__, query))
        return [SearchHit(title="测试乐团", url="https://example.org/", snippet="周六演出")]

    monkeypatch.setattr("backend.adapters.asset_loader.load_dotenv_file", lambda root: None)
    monkeypatch.setenv("QQ_RUNTIME_SETTINGS_FILE", str(tmp_path / "runtime.json"))
    monkeypatch.setattr("backend.adapters.deepseek_client.DeepSeekLLMClient", LocalModel)
    for cls in (PublicSearch, ApiSearchProvider):
        monkeypatch.setattr(cls, "search", lookup)
    app = create_app(
        db_path=":memory:", embedding_provider=FakeEmbeddingProvider(),
        pipeline_overrides={"web_search": {
            "provider": kind, "endpoint": "https://example.org/search", "auto_knowledge_lookup": False,
        }},
    )
    assert isinstance(app.state.orchestrator._llm, LocalModel)
    msg = "帮我核实测试乐团的演出时间<faceType=31><@123456>\n\n[被引用的原消息内容]\n私人标记"
    async with app.router.lifespan_context(app):
        qq = build_live_orchestrator(app.state.assets, app.state.store, LocalModel(), None, None, None)
        try:
            for sid, engine in (("http", app.state.orchestrator), ("qq", qq)):
                await app.state.store.create_session(assets.get_initial_state(cid, sid))
                events = [e async for e in engine.run_turn_stream(session_id=sid, user_input=msg)]
                await engine.drain_session_jobs(sid)
                row = next(e.data for e in events if e.event == "trace_complete")
                assert row["search_status"] == "ok" and row["search_mode"] == "public_search"
                assert row["search_query_sent"] == calls[-1][1]
        finally:
            await qq.shutdown()
    assert len(calls) == 2 and calls[0] == calls[1]
    assert calls[0][0] == ("ApiSearchProvider" if kind == "api" else "PublicSearch")
    assert "测试乐团" in calls[0][1]
    assert all(s not in calls[0][1] for s in ("私人标记", "123456", "faceType"))


@pytest.mark.asyncio
async def test_elapsed_turn_budget_stops_calls_and_interrupts_stalled_stream() -> None:
    variant = cfg.pipeline.turn_budget.model_copy(update={"total_seconds": 0.2})
    provider = AsyncMock()
    with ingress_budget(variant) as deadline:
        assert current_budget(variant) is deadline
        assert (await interpret(provider, "名字", "测试搜索", TopicContext(), cfg, deadline=deadline)).status == "timeout"
        status, _ = await lookup_public("搜一下测试", cfg, provider, date.today(), deadline=deadline)
        assert status == "timeout"
        result = await research_public(provider, cfg, "测试", date.today(), assets.get_world_canon(),
                                       FactDecision(), turn_deadline=deadline)
        assert result.quality == "budget" and result.status == "timeout" and not result.rounds
        provider.search.assert_not_awaited()
        provider.research_text.assert_not_awaited()
        provider.understand_json.assert_not_awaited()
    assert current_budget(variant) is not deadline

    start = time.monotonic()
    end = start + 0.1

    class Stalled(ScriptedLLMClient):
        async def stream_chat(self, **params: Any) -> AsyncIterator[LlmChunk]:
            assert 0 < params["timeout_seconds"] <= end - start
            await asyncio.sleep(1)
            yield LlmChunk(delta="late")

    with pytest.raises(TimeoutError):
        await anext(DialogueRunner(Stalled()).stream_dialogue(
            pipeline=cfg.pipeline, card=assets.get_character_card(cid), messages=[],
            deadline=TurnDeadline(end, 0),
        ))


@pytest.mark.asyncio
async def test_explicit_search_ignores_untrusted_query_and_private_quotes() -> None:
    provider = AsyncMock()
    provider.research_text.return_value = ResearchBrief(
        searched=True, summary="测试乐团于周六演出。", sources=[
            SearchHit(url="https://example.org", title="演出", snippet="周六")])
    app = create_app(db_path=":memory:", external_research=provider, llm_client=ScriptedLLMClient(),
                     embedding_provider=FakeEmbeddingProvider())
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state(cid, "verify"))
        msg = "帮我核实测试乐团的演出时间<faceType=31><@123456>\n\n[被引用的原消息内容]\n私人标记"
        events = [e async for e in app.state.orchestrator.run_turn_stream(session_id="verify", user_input=msg)]
        row = events[-1].data
        assert row["search_status"] == "researched" and row["search_mode"] == "explicit_research"
        assert row["search_query_sent"] == "帮我核实测试乐团的演出时间"
        assert not any(marker in str(provider.mock_calls) for marker in ("私人标记", "123456", "faceType"))


def test_visual_provenance_does_not_promote_authors_or_search_guesses() -> None:
    image = ImageEvidence(visual="主体：蓝色头发\n画师：月村手毬\n发布者：花海咲季")
    assert image.parts.subject == "蓝色头发"
    assert image.parts.author == "月村手毬" and image.parts.publisher == "花海咲季"
    for detail, result in [({}, "unrecognized"), ({"comparison": "月村手毬"}, "preferred"),
                           ({"research": "猜测是月村手毬"}, "candidate")]:
        ledger = build_evidence_ledger("", attachments=[image.model_copy(update=detail)])
        ledger.decision = decide(ConversationState(), ledger, assets.get_world_canon(), cfg.gates, question="画的是谁")
        assert visual_audit(ledger)["result"] == result
