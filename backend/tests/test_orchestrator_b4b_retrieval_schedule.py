"""B4b characterization, concurrency, fault, and cancellation tests for Layer 2 scheduling."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator, _gather_layer2_retrievals
from backend.engine.shared.models import (
    CanonEpisode,
    CanonHitTrace,
    GroupContext,
    MemorySnippet,
    RagHitTrace,
    RagRetrievalMetrics,
    ResearchBrief,
    SearchHit,
    SpeakerPolicy,
    StyleExemplar,
    StyleHitTrace,
    VoiceGuidancePlan,
    VoicePolicy,
)
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient

FIXED_NOW = datetime(2026, 12, 24, 15, 30, 0, tzinfo=UTC)
CHAR_ID = "fujita_kotone"


def _strip_nondet(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_nondet(v)
            for k, v in obj.items()
            if k not in {"elapsed_ms", "trace_id", "latency_ms", "updated_at"}
        }
    if isinstance(obj, list):
        return [_strip_nondet(v) for v in obj]
    return obj


class _ConcurrencyBarrier:
    """Releases only once `expected` concurrent coroutines have entered."""

    def __init__(self, expected: int) -> None:
        self.expected = expected
        self.entered = 0
        self.max_entered = 0
        self._event = asyncio.Event()

    async def arrive(self, *, timeout: float = 2.0) -> None:
        self.entered += 1
        if self.entered > self.max_entered:
            self.max_entered = self.entered
        if self.entered >= self.expected:
            self._event.set()
        await asyncio.wait_for(self._event.wait(), timeout=timeout)


class _B4bLLMClient(ScriptedLLMClient):
    def __init__(self, reply_text: str = "[expr:happy]好的，我记下来了。") -> None:
        super().__init__(responses=[[reply_text]])

    async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        return json.dumps(
            {
                "intent": "public",
                "query": "",
                "links": [],
                "participation": "engage",
                "confidence": "high",
                "terms": [],
            }
        ), {"prompt_tokens": 100}


class _BaseSpy:
    def __init__(
        self,
        *,
        barrier: _ConcurrencyBarrier | None = None,
        error: Exception | None = None,
        hold_event: asyncio.Event | None = None,
        entered_event: asyncio.Event | None = None,
        cleanup_log: list[str] | None = None,
        name: str = "",
        db_probe: tuple[SQLiteSessionStore, str] | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self._barrier = barrier
        self._error = error
        self._hold_event = hold_event
        self._entered_event = entered_event
        self._cleanup_log = cleanup_log
        self._name = name
        self._db_probe = db_probe

    async def _hook(self) -> None:
        if self._db_probe is not None:
            store, sid = self._db_probe
            await store.get_state(sid)
        if self._entered_event is not None:
            self._entered_event.set()
        if self._barrier is not None:
            await self._barrier.arrive()
        if self._hold_event is not None:
            try:
                await self._hold_event.wait()
            finally:
                if self._cleanup_log is not None:
                    self._cleanup_log.append(self._name)
        if self._error is not None:
            raise self._error


class _SpyHybridRetriever(_BaseSpy):
    def __init__(
        self,
        hits: list[MemorySnippet] | None = None,
        metrics: RagRetrievalMetrics | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name="episodic", **kwargs)
        self._hits = list(hits or [])
        self._metrics = metrics

    async def retrieve_with_metrics(self, **kwargs: Any) -> tuple[list[MemorySnippet], RagRetrievalMetrics | None]:
        self.calls.append(dict(kwargs))
        await self._hook()
        metrics = self._metrics.model_copy(deep=True) if self._metrics is not None else None
        return list(self._hits), metrics


class _SpyCanonRetriever(_BaseSpy):
    def __init__(
        self,
        hits: list[CanonEpisode] | None = None,
        traces: list[CanonHitTrace] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name="canon", **kwargs)
        self._hits = list(hits or [])
        self._traces = list(traces or [])

    async def retrieve_with_pool(
        self, **kwargs: Any
    ) -> tuple[list[CanonEpisode], list[CanonHitTrace], list[tuple[CanonEpisode, float]]]:
        self.calls.append(dict(kwargs))
        await self._hook()
        return list(self._hits), list(self._traces), []


class _SpyStyleRetriever(_BaseSpy):
    def __init__(
        self,
        hits: list[StyleExemplar] | None = None,
        traces: list[StyleHitTrace] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name="style", **kwargs)
        self._hits = list(hits or [])
        self._traces = list(traces or [])

    async def retrieve_with_metrics(
        self, **kwargs: Any
    ) -> tuple[list[StyleExemplar], list[StyleHitTrace]]:
        self.calls.append(dict(kwargs))
        await self._hook()
        return list(self._hits), list(self._traces)


class _SpyVoiceGuidance(_BaseSpy):
    def __init__(self, plan: VoiceGuidancePlan | None = None, **kwargs: Any) -> None:
        super().__init__(name="voice", **kwargs)
        self._plan = plan

    async def plan_turn(self, **kwargs: Any) -> VoiceGuidancePlan | None:
        self.calls.append(dict(kwargs))
        await self._hook()
        return self._plan


class _SpyWebSearch(_BaseSpy):
    def __init__(self, hits: list[SearchHit] | None = None, **kwargs: Any) -> None:
        super().__init__(name="search", **kwargs)
        self._hits = list(hits or [])

    async def search(self, query: str, *, limit: int) -> list[SearchHit]:
        self.calls.append({"query": query, "limit": limit})
        await self._hook()
        return list(self._hits)


class _SpyExternalResearch:
    def __init__(self, summary: str = "外部研究摘要") -> None:
        self.calls: list[dict[str, Any]] = []
        self._summary = summary

    async def research_text(self, question: str, *, context: str = "") -> ResearchBrief:
        self.calls.append({"question": question, "context": context})
        return ResearchBrief(
            summary=self._summary,
            searched=True,
            sources=[SearchHit(title="参考来源", url="https://example.org/r", snippet="摘要片段")],
            queries=[question],
        )


def _sample_hits() -> tuple[
    list[MemorySnippet],
    RagRetrievalMetrics,
    list[CanonEpisode],
    list[CanonHitTrace],
    list[StyleExemplar],
    list[StyleHitTrace],
    VoiceGuidancePlan,
    list[SearchHit],
]:
    mem = [MemorySnippet(memory_id="M_B4B", content="喜欢热乌龙茶", raw_cosine=0.91, score=0.91)]
    mem_metrics = RagRetrievalMetrics(
        episodic_hits=[RagHitTrace(memory_id="M_B4B", raw_cosine=0.91, bm25_rank=1, score=0.91)]
    )
    canon = [
        CanonEpisode(
            id="C_B4B",
            story_id="story_b4b",
            story_category="test",
            title="剧情标题B4B",
            summary="剧情摘要B4B",
            split="train",
            enabled=True,
        )
    ]
    canon_traces = [
        CanonHitTrace(
            episode_id="C_B4B",
            story_id="story_b4b",
            title="剧情标题B4B",
            raw_cosine=0.88,
            lexical_rank=1,
            score=0.88,
        )
    ]
    style = [
        StyleExemplar(
            id="S_B4B",
            story_id="story_b4b",
            mood_gear="casual_banter",
            situation="测试情境",
            zh_exemplar="嗯，这个我懂！",
            split="train",
            enabled=True,
        )
    ]
    style_traces = [
        StyleHitTrace(
            exemplar_id="S_B4B",
            story_id="story_b4b",
            mood_gear="casual_banter",
            raw_cosine=0.85,
            lexical_rank=1,
            score=0.85,
        )
    ]
    voice = VoiceGuidancePlan(
        policy=VoicePolicy(id="VP_B4B", label="测试语气"),
        audience_key="default",
        audience_cue="自然",
    )
    web = [
        SearchHit(
            title="东京天气",
            url="https://example.org/weather",
            snippet="WEB_SNIPPET_MARKER 晴朗 12 度",
        )
    ]
    return mem, mem_metrics, canon, canon_traces, style, style_traces, voice, web


class _ConfigurableAssets:
    def __init__(self, base: FileSystemAssetProvider, *, enable_all: bool = True) -> None:
        self._base = base
        self._enable_all = enable_all

    def get_config(self) -> Any:
        cfg = self._base.get_config().model_copy(deep=True)
        if self._enable_all:
            cfg.pipeline.context_budget.style_exemplar_rag.enabled = True
            cfg.pipeline.context_budget.voice_guidance.enabled = True
            cfg.pipeline.context_budget.voice_guidance.style_rewrite_enabled = False
            cfg.pipeline.web_search.enabled = True
            cfg.pipeline.understanding.enabled = False
        return cfg

    def reload(self) -> Any:
        return self.get_config()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


async def _build_orchestrator(
    *,
    session_id: str = "b4b_sess",
    enable_all: bool = True,
    web_search: Any = None,
    external_research: Any = None,
) -> tuple[TurnOrchestrator, SQLiteSessionStore, FakeEmbeddingProvider, _B4bLLMClient]:
    base_assets = FileSystemAssetProvider(REPO_ROOT)
    assets = _ConfigurableAssets(base_assets, enable_all=enable_all)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    await store.create_session(base_assets.get_initial_state(CHAR_ID, session_id))
    llm = _B4bLLMClient()
    embed = FakeEmbeddingProvider()
    orchestrator = TurnOrchestrator(
        assets=assets,  # type: ignore[arg-type]
        store=store,
        llm_client=llm,
        memory_store=store,
        embedding_provider=embed,
        canon_store=None,
        web_search=web_search,
        external_research=external_research,
    )
    return orchestrator, store, embed, llm


def _attach_commit_and_enqueue_spies(
    orchestrator: TurnOrchestrator, store: SQLiteSessionStore
) -> tuple[list[int], list[dict[str, Any]]]:
    commits: list[int] = []
    orig_commit = store.commit_turn

    async def _spy_commit(*args: Any, **kwargs: Any) -> Any:
        commits.append(1)
        return await orig_commit(*args, **kwargs)

    store.commit_turn = _spy_commit  # type: ignore[method-assign]

    enqueues: list[dict[str, Any]] = []
    orig_enqueue = orchestrator._post_turn_jobs.enqueue

    def _spy_enqueue(*args: Any, **kwargs: Any) -> Any:
        enqueues.append({"skipped_low_info": kwargs.get("skipped_low_info")})
        return orig_enqueue(*args, **kwargs)

    orchestrator._post_turn_jobs.enqueue = _spy_enqueue  # type: ignore[method-assign]
    return commits, enqueues


async def _run_five_way_replay(
    *,
    user_input: str = "查一下今天东京天气，聊聊拉面",
    group_context: GroupContext | None = None,
    speaker_policy: SpeakerPolicy | None = None,
    with_external_research: bool = False,
    search_error: Exception | None = None,
    disconnect_in_search: bool = False,
    use_barrier: bool = False,
) -> dict[str, Any]:
    mem, mem_metrics, canon, canon_traces, style, style_traces, voice, web = _sample_hits()
    barrier = _ConcurrencyBarrier(5) if use_barrier else None
    ws = _SpyWebSearch(hits=web, barrier=barrier, error=search_error)
    ext = _SpyExternalResearch() if with_external_research else None
    orch, store, embed, _ = await _build_orchestrator(web_search=ws, external_research=ext)
    db_probe = (store, "b4b_sess") if use_barrier else None
    hyb = _SpyHybridRetriever(mem, mem_metrics, barrier=barrier, db_probe=db_probe)
    can = _SpyCanonRetriever(canon, canon_traces, barrier=barrier)
    sty = _SpyStyleRetriever(style, style_traces, barrier=barrier)
    voi = _SpyVoiceGuidance(voice, barrier=barrier)
    orch._hybrid_rag = hyb  # type: ignore[assignment]
    orch._canon_retriever = can  # type: ignore[assignment]
    orch._style_retriever = sty  # type: ignore[assignment]
    orch._voice_guidance = voi  # type: ignore[assignment]

    commits, enqueues = _attach_commit_and_enqueue_spies(orch, store)
    disconnected = asyncio.Event()
    if disconnect_in_search:
        orig_search = ws.search

        async def _disc_search(query: str, *, limit: int) -> list[SearchHit]:
            disconnected.set()
            return await orig_search(query, limit=limit)

        ws.search = _disc_search  # type: ignore[method-assign]

    events: list[tuple[str, Any]] = []
    try:
        async for evt in orch.run_turn_stream(
            session_id="b4b_sess",
            user_input=user_input,
            now=FIXED_NOW,
            disconnected=disconnected,
            group_context=group_context,
            speaker_policy=speaker_policy,
        ):
            events.append((evt.event, _strip_nondet(evt.data)))
        await orch.async_queue.drain_session("b4b_sess")
    finally:
        await store.close()

    trace = next((d for name, d in events if name == "trace_complete"), None)
    return {
        "events": events,
        "embed_query_calls": embed.query_calls,
        "call_counts": {
            "episodic": len(hyb.calls),
            "canon": len(can.calls),
            "style": len(sty.calls),
            "voice": len(voi.calls),
            "search": len(ws.calls),
            "external_research": len(ext.calls) if ext is not None else 0,
        },
        "episodic_speaker_ids": [c.get("speaker_id") for c in hyb.calls],
        "search_queries": [c.get("query") for c in ws.calls],
        "max_concurrent": barrier.max_entered if barrier is not None else None,
        "commit_calls": len(commits),
        "enqueue_calls": len(enqueues),
        "session_active_after": orch.is_session_active("b4b_sess"),
        "trace_search_status": trace.get("search_status") if isinstance(trace, dict) else None,
        "trace_voice_policy_id": (
            trace.get("rag_retrieval", {}).get("voice_policy_id") if isinstance(trace, dict) else None
        ),
        "trace_canon_ids": (
            [t["episode_id"] for t in trace.get("rag_retrieval", {}).get("canon_story_hits", [])]
            if isinstance(trace, dict)
            else None
        ),
        "trace_style_ids": (
            [t["exemplar_id"] for t in trace.get("rag_retrieval", {}).get("style_exemplar_hits", [])]
            if isinstance(trace, dict)
            else None
        ),
        "trace_episodic_ids": (
            [t["memory_id"] for t in trace.get("rag_retrieval", {}).get("episodic_hits", [])]
            if isinstance(trace, dict)
            else None
        ),
        "ephemeral_tail": trace.get("ephemeral_tail") if isinstance(trace, dict) else None,
    }


async def collect_b4b_replays() -> dict[str, Any]:
    return {
        "five_way_normal": await _run_five_way_replay(use_barrier=False),
        "group_non_owner": await _run_five_way_replay(
            group_context=GroupContext(mode="group", speaker_id="member_42", speaker_name="乙", mentioned_bot=True)
        ),
        "group_owner_private": await _run_five_way_replay(
            group_context=GroupContext(mode="group", speaker_id="owner_1", speaker_name="制作人", mentioned_bot=True),
            speaker_policy=SpeakerPolicy(is_owner=True, role_title="制作人"),
        ),
        "phatic_skip": await _run_five_way_replay(user_input="早安"),
        "external_research_boundary": await _run_five_way_replay(
            user_input="查一下新宿今晚有什么公开活动",
            with_external_research=True,
        ),
        "search_client_error": await _run_five_way_replay(search_error=RuntimeError("search_down")),
        "disconnect_discard": await _run_five_way_replay(disconnect_in_search=True),
    }


@pytest.mark.asyncio
async def test_five_way_concurrent_execution_placement_and_trust() -> None:
    r = await _run_five_way_replay(use_barrier=True)
    assert r["max_concurrent"] == 5
    assert r["call_counts"] == {
        "episodic": 1,
        "canon": 1,
        "style": 1,
        "voice": 1,
        "search": 1,
        "external_research": 0,
    }
    assert r["embed_query_calls"] == 1
    assert r["episodic_speaker_ids"] == ["default"]
    assert r["trace_search_status"] == "ok"
    assert r["trace_voice_policy_id"] == "VP_B4B"
    assert r["trace_canon_ids"] == ["C_B4B"]
    assert r["trace_style_ids"] == ["S_B4B"]
    assert r["trace_episodic_ids"] == ["M_B4B"]
    assert r["commit_calls"] == 1
    assert r["enqueue_calls"] == 1
    assert not r["session_active_after"]
    tail = str(r["ephemeral_tail"] or "")
    trusted = tail.split("</trusted_canon_context>")[0] if "</trusted_canon_context>" in tail else ""
    assert "WEB_SNIPPET_MARKER" not in trusted
    assert "WEB_SNIPPET_MARKER" in tail


@pytest.mark.asyncio
async def test_group_speaker_boundary_and_owner_privacy() -> None:
    non_owner = await _run_five_way_replay(
        group_context=GroupContext(mode="group", speaker_id="member_42", speaker_name="乙", mentioned_bot=True)
    )
    assert non_owner["episodic_speaker_ids"] == ["member_42"]
    assert non_owner["call_counts"]["episodic"] == 1

    owner = await _run_five_way_replay(
        group_context=GroupContext(mode="group", speaker_id="owner_1", speaker_name="制作人", mentioned_bot=True),
        speaker_policy=SpeakerPolicy(is_owner=True, role_title="制作人"),
    )
    assert owner["call_counts"]["episodic"] == 0


@pytest.mark.asyncio
async def test_phatic_short_circuit_skips_all_five_retrievers() -> None:
    r = await _run_five_way_replay(user_input="早安")
    assert r["embed_query_calls"] == 0
    assert all(v == 0 for v in r["call_counts"].values())
    assert r["trace_search_status"] == "not_requested"
    assert r["commit_calls"] == 1
    assert r["enqueue_calls"] == 1


@pytest.mark.asyncio
async def test_web_query_sanitization_and_external_research_boundary() -> None:
    sanitized = await _run_five_way_replay(
        user_input="今天东京天气怎么样 <@12345> <faceType=1>"
    )
    for q in sanitized["search_queries"]:
        assert "<@12345>" not in q
        assert "<faceType=1>" not in q
        assert "喜欢热乌龙茶" not in q

    ext = await _run_five_way_replay(
        user_input="查一下新宿今晚有什么公开活动",
        with_external_research=True,
    )
    assert ext["call_counts"]["search"] == 0
    assert ext["call_counts"]["external_research"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("branch", ["episodic", "canon", "style", "voice", "search"])
async def test_single_branch_error_behavior(branch: str) -> None:
    mem, mem_metrics, canon, canon_traces, style, style_traces, voice, web = _sample_hits()
    ws = _SpyWebSearch(hits=web, error=RuntimeError("search_boom") if branch == "search" else None)
    orch, store, _, _ = await _build_orchestrator(web_search=ws)
    orch._hybrid_rag = _SpyHybridRetriever(
        mem, mem_metrics, error=RuntimeError("episodic_boom") if branch == "episodic" else None
    )  # type: ignore[assignment]
    orch._canon_retriever = _SpyCanonRetriever(
        canon, canon_traces, error=RuntimeError("canon_boom") if branch == "canon" else None
    )  # type: ignore[assignment]
    orch._style_retriever = _SpyStyleRetriever(
        style, style_traces, error=RuntimeError("style_boom") if branch == "style" else None
    )  # type: ignore[assignment]
    orch._voice_guidance = _SpyVoiceGuidance(
        voice, error=RuntimeError("voice_boom") if branch == "voice" else None
    )  # type: ignore[assignment]
    commits, enqueues = _attach_commit_and_enqueue_spies(orch, store)
    events: list[tuple[str, Any]] = []
    try:
        if branch == "search":
            # lookup_public gracefully maps RuntimeError from search provider to unavailable.
            async for evt in orch.run_turn_stream(
                session_id="b4b_sess",
                user_input="查一下今天东京天气，聊聊拉面",
                now=FIXED_NOW,
            ):
                events.append((evt.event, _strip_nondet(evt.data)))
            await orch.async_queue.drain_session("b4b_sess")
            trace = next(d for n, d in events if n == "trace_complete")
            assert trace["search_status"] == "unavailable"
            assert len(commits) == 1
        else:
            with pytest.raises(RuntimeError, match=f"{branch}_boom"):
                async for evt in orch.run_turn_stream(
                    session_id="b4b_sess",
                    user_input="查一下今天东京天气，聊聊拉面",
                    now=FIXED_NOW,
                ):
                    events.append((evt.event, _strip_nondet(evt.data)))
            assert [n for n, _ in events] == ["stage_update"]
            assert events[0][1]["layer"] == "layer1_perception"
            assert not commits
            assert not enqueues
        assert not orch.is_session_active("b4b_sess")
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_timeout_propagates_verbatim_without_commit() -> None:
    mem, mem_metrics, canon, canon_traces, style, style_traces, voice, web = _sample_hits()
    orch, store, _, _ = await _build_orchestrator(web_search=_SpyWebSearch(hits=web))
    orch._hybrid_rag = _SpyHybridRetriever(mem, mem_metrics)  # type: ignore[assignment]
    orch._canon_retriever = _SpyCanonRetriever(canon, canon_traces, error=TimeoutError("canon_timeout"))  # type: ignore[assignment]
    orch._style_retriever = _SpyStyleRetriever(style, style_traces)  # type: ignore[assignment]
    orch._voice_guidance = _SpyVoiceGuidance(voice)  # type: ignore[assignment]
    commits, enqueues = _attach_commit_and_enqueue_spies(orch, store)
    try:
        with pytest.raises(TimeoutError, match="canon_timeout"):
            async for _ in orch.run_turn_stream(
                session_id="b4b_sess",
                user_input="查一下今天东京天气，聊聊拉面",
                now=FIXED_NOW,
            ):
                pass
        assert not commits
        assert not enqueues
        assert not orch.is_session_active("b4b_sess")
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_mid_gather_cancellation_runs_cleanup_and_releases_session() -> None:
    mem, mem_metrics, canon, canon_traces, style, style_traces, voice, web = _sample_hits()
    hold = asyncio.Event()
    entered_ep = asyncio.Event()
    entered_ca = asyncio.Event()
    cleanup_log: list[str] = []
    orch, store, _, _ = await _build_orchestrator(web_search=_SpyWebSearch(hits=web))
    orch._hybrid_rag = _SpyHybridRetriever(
        mem, mem_metrics, hold_event=hold, entered_event=entered_ep, cleanup_log=cleanup_log
    )  # type: ignore[assignment]
    orch._canon_retriever = _SpyCanonRetriever(
        canon, canon_traces, hold_event=hold, entered_event=entered_ca, cleanup_log=cleanup_log
    )  # type: ignore[assignment]
    orch._style_retriever = _SpyStyleRetriever(style, style_traces)  # type: ignore[assignment]
    orch._voice_guidance = _SpyVoiceGuidance(voice)  # type: ignore[assignment]
    commits, enqueues = _attach_commit_and_enqueue_spies(orch, store)

    async def _consume() -> None:
        async for _ in orch.run_turn_stream(
            session_id="b4b_sess",
            user_input="今天东京天气怎么样，你还记得拉面和排练剧情吗",
            now=FIXED_NOW,
        ):
            pass

    task = asyncio.create_task(_consume())
    try:
        await asyncio.wait_for(asyncio.gather(entered_ep.wait(), entered_ca.wait()), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert set(cleanup_log) == {"episodic", "canon"}
        assert not commits
        assert not enqueues
        assert not orch.is_session_active("b4b_sess")
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_disconnect_during_gather_discards_turn() -> None:
    r = await _run_five_way_replay(disconnect_in_search=True)
    assert r["commit_calls"] == 0
    assert r["enqueue_calls"] == 0
    assert not r["session_active_after"]


@pytest.mark.asyncio
async def test_gather_layer2_retrievals_order_concurrency_and_placement() -> None:
    mem, mem_metrics, canon, canon_traces, style, style_traces, voice, web = _sample_hits()
    barrier = _ConcurrencyBarrier(5)
    factory_order: list[str] = []

    def _make(name: str, val: Any) -> Any:
        def _factory() -> Any:
            factory_order.append(name)

            async def _coro() -> Any:
                await barrier.arrive()
                return val

            return _coro()

        return _factory

    tasks_before = len(asyncio.all_tasks())
    result = await _gather_layer2_retrievals(
        run_episodic=_make("episodic", (mem, mem_metrics)),
        run_canon=_make("canon", (canon, canon_traces)),
        run_style=_make("style", (style, style_traces)),
        run_voice=_make("voice", voice),
        run_search=_make("search", ("ok", web)),
    )
    tasks_after = len(asyncio.all_tasks())
    assert factory_order == ["episodic", "canon", "style", "voice", "search"]
    assert barrier.max_entered == 5
    assert result.episodic == (mem, mem_metrics)
    assert result.canon == (canon, canon_traces)
    assert result.style == (style, style_traces)
    assert result.voice == voice
    assert result.search == ("ok", web)
    assert result[0] == (mem, mem_metrics)
    assert result[4] == ("ok", web)
    assert tasks_after == tasks_before


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [RuntimeError("direct_boom"), TimeoutError("direct_timeout")])
async def test_gather_layer2_retrievals_propagates_exception_verbatim(exc: Exception) -> None:
    async def _ok_ep() -> tuple[list[MemorySnippet], RagRetrievalMetrics | None]:
        return [], None

    async def _ok_ca() -> tuple[list[CanonEpisode], list[CanonHitTrace]]:
        return [], []

    async def _fail_st() -> tuple[list[StyleExemplar], list[StyleHitTrace]]:
        raise exc

    async def _ok_vo() -> VoiceGuidancePlan | None:
        return None

    async def _ok_se() -> tuple[str, list[Any]]:
        return "not_requested", []

    with pytest.raises(type(exc), match=str(exc)):
        await _gather_layer2_retrievals(
            run_episodic=_ok_ep,
            run_canon=_ok_ca,
            run_style=_fail_st,
            run_voice=_ok_vo,
            run_search=_ok_se,
        )


@pytest.mark.asyncio
async def test_gather_layer2_retrievals_sync_factory_error_and_cancellation() -> None:
    called: list[str] = []

    def _ok_ep() -> Any:
        called.append("episodic")

        async def _c() -> tuple[list[MemorySnippet], RagRetrievalMetrics | None]:
            return [], None

        return _c()

    def _boom_ca() -> Any:
        called.append("canon")
        raise ValueError("factory_boom")

    def _never(name: str) -> Any:
        def _f() -> Any:
            called.append(name)

            async def _c() -> Any:
                return None

            return _c()

        return _f

    with pytest.raises(ValueError, match="factory_boom"):
        await _gather_layer2_retrievals(
            run_episodic=_ok_ep,
            run_canon=_boom_ca,
            run_style=_never("style"),
            run_voice=_never("voice"),
            run_search=_never("search"),
        )
    assert called == ["episodic", "canon"]

    # Cancellation propagates and runs child cleanup
    hold = asyncio.Event()
    entered = asyncio.Event()
    cleaned: list[str] = []

    async def _wait_ep() -> tuple[list[MemorySnippet], RagRetrievalMetrics | None]:
        entered.set()
        try:
            await hold.wait()
        finally:
            cleaned.append("episodic")
        return [], None

    async def _noop_ca() -> tuple[list[CanonEpisode], list[CanonHitTrace]]:
        return [], []

    async def _noop_st() -> tuple[list[StyleExemplar], list[StyleHitTrace]]:
        return [], []

    async def _noop_vo() -> VoiceGuidancePlan | None:
        return None

    async def _noop_se() -> tuple[str, list[Any]]:
        return "not_requested", []

    task = asyncio.create_task(
        _gather_layer2_retrievals(
            run_episodic=_wait_ep,
            run_canon=_noop_ca,
            run_style=_noop_st,
            run_voice=_noop_vo,
            run_search=_noop_se,
        )
    )
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned == ["episodic"]


if __name__ == "__main__":
    out_path = Path(sys.argv[1])
    data = asyncio.run(collect_b4b_replays())
    out_path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    print(f"Wrote {len(data)} B4b replays to {out_path}")
