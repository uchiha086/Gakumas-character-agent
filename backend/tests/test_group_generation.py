"""Short Go group conversations use a bounded, serial fallback before any reply text."""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import openai
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.llm_router_client import MultiProviderLLMClient, ProviderEndpoint
from backend.adapters.qq_bot.opencode_mode import GO_ROUTES, project_slots
from backend.app.main import create_app
from backend.engine.layer3_agent_loop.dialogue_runner import DialogueRunner
from backend.engine.shared.config import PipelineConfig
from backend.engine.shared.errors import ContentModerationError
from backend.engine.shared.models import GroupContext, LlmChunk
from backend.engine.shared.turn_budget import TurnDeadline
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider

pytestmark = pytest.mark.asyncio
ASSETS = FileSystemAssetProvider(REPO_ROOT)
CARD = ASSETS.get_character_card("fujita_kotone")
GO = "https://opencode.ai/zen/go/v1"
PRIMARY = GO_ROUTES["dialogue_generator"]
FAST = GO_ROUTES["understanding"]
MESSAGES = [{"role": "system", "content": "按设定聊天"}, {"role": "user", "content": "挪个字不算，接下一句！"}]


@pytest.fixture
def pipe() -> PipelineConfig:
    cfg = ASSETS.get_config().pipeline.model_copy(deep=True)
    project_slots(cfg, GO_ROUTES, only=True)
    return cfg


def sse(text: str, *, count: int = 10, stop: str = "stop") -> httpx.Response:
    chunks = [
        {"choices": [{"delta": {"reasoning_content": "不展示的内部推理"}}]},
        {"choices": [{"delta": {"content": text}, "finish_reason": stop}]},
        {"choices": [], "usage": {"prompt_tokens": 17, "completion_tokens": count}},
    ]
    payload = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, text=payload, headers={"content-type": "text/event-stream"})


class Delayed(httpx.AsyncByteStream):
    def __init__(self, first: str = "") -> None:
        self.closed = False
        self.started = asyncio.Event()
        self.first = first

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.started.set()
        yield b'data: {"choices":[{"delta":{"reasoning_content":"not visible"}}]}\n\n'
        if self.first:
            yield b'data: {"choices":[{"delta":{"content":"' + self.first.encode() + b'"}}]}\n\n'
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True

    def response(self) -> httpx.Response:
        return httpx.Response(200, stream=self, headers={"content-type": "text/event-stream"})


@asynccontextmanager
async def gateway(
    reply: Callable[[int], httpx.Response], url: str = GO,
) -> AsyncIterator[tuple[DialogueRunner, list[dict[str, Any]]]]:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == url + "/chat/completions"
        calls.append(json.loads(request.content))
        return reply(len(calls))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False) as http:
        ep = ProviderEndpoint("opencode-go", "test-go", url, "opencode_zen")
        client = MultiProviderLLMClient({"opencode-go": ep}, default_provider="opencode-go", http_client=http)
        try:
            yield DialogueRunner(client), calls
            for row in calls:
                assert row["stream_options"] == {"include_usage": True}
                assert row["messages"] == MESSAGES
        finally:
            await client.close()


async def run(
    runner: DialogueRunner, pipe: PipelineConfig, audit: dict[str, Any], *, group: bool = True, **kwargs: Any,
) -> list[LlmChunk]:
    return [chunk async for chunk in runner.stream_dialogue(
        pipeline=pipe, card=CARD, messages=MESSAGES, is_group=group, generation_trace=audit, **kwargs,
    )]


async def test_fast_group_policy_is_turn_local_and_keeps_sampling(pipe: PipelineConfig) -> None:
    async with gateway(lambda _: sse("[expr:happy]我来接！")) as (runner, calls):
        audit: dict[str, Any] = {}
        result = await run(runner, pipe, audit)
        assert "".join(c.delta for c in result) == "[expr:happy]我来接！"
        assert audit["model"] == PRIMARY and not audit["reason"]
        assert calls[0]["thinking"] == {"type": "disabled"}
        assert calls[0]["temperature"] == pipe.group_chat.sampling.temperature
        fresh: dict[str, Any] = {}
        await run(runner, pipe, fresh, group=False)
        await run(runner, pipe, fresh, long_form=True)
        pipe.llm_provider.opencode_only = False
        await run(runner, pipe, fresh)
        pipe.llm_provider.opencode_only = True
        pipe.llm_provider.go_group_first_text_seconds = 0
        await run(runner, pipe, fresh)
        assert not fresh and len(calls) == 5 and all("thinking" not in c for c in calls[1:])


@pytest.mark.parametrize("first", ["", "   ", "[expr:surprised]"])
async def test_no_body_retries_once_on_fast_model_and_sums_usage(pipe: PipelineConfig, first: str) -> None:
    async with gateway(lambda n: sse(first, count=1536, stop="length") if n == 1 else sse("我来接！")) as (runner, calls):
        audit: dict[str, Any] = {}
        chunks = await run(runner, pipe, audit)
        assert [c["model"] for c in calls] == [PRIMARY.split("/")[1], FAST.split("/")[1]]
        assert "".join(c.delta for c in chunks) == "我来接！"
        assert audit["reason"] == "empty_completion" and audit["model"] == FAST
        assert chunks[-1].usage and chunks[-1].usage.completion_tokens == 1546


async def test_deadline_closes_primary_before_single_retry(pipe: PipelineConfig) -> None:
    pipe.llm_provider.go_group_first_text_seconds = 0.1
    primary = Delayed("[expr:happy]")

    def answer(n: int) -> httpx.Response:
        if n == 1:
            return primary.response()
        assert primary.closed
        return sse("压轴！")

    async with gateway(answer) as (runner, calls), asyncio.timeout(2):
        audit: dict[str, Any] = {}
        assert "".join(c.delta for c in await run(runner, pipe, audit)) == "压轴！"
        assert audit["reason"] == "first_text_timeout" and audit["model"] == FAST
        assert len(calls) == 2


@pytest.mark.parametrize(("first", "cap"), [("开场", 0.05), ("", 1.0)])
async def test_never_switch_after_first_text_or_turn_deadline(pipe: PipelineConfig, first: str, cap: float) -> None:
    pipe.llm_provider.go_group_first_text_seconds = cap
    primary = Delayed(first)
    async with gateway(lambda _: primary.response()) as (runner, calls):
        deadline = TurnDeadline(asyncio.get_running_loop().time() + 0.2, 0)
        with pytest.raises(TimeoutError):
            await run(runner, pipe, {}, deadline=deadline)
        assert len(calls) == 1 and primary.closed


async def test_abort_closes_primary_without_retry(pipe: PipelineConfig) -> None:
    stop = asyncio.Event()
    primary = Delayed()
    async with gateway(lambda _: primary.response()) as (runner, calls), asyncio.timeout(2):
        task = asyncio.create_task(run(runner, pipe, {}, disconnected=stop))
        await primary.started.wait()
        stop.set()
        assert not await task and len(calls) == 1 and primary.closed


@pytest.mark.parametrize("status", [400, 422])
async def test_rejected_thinking_setting_is_not_repeated(pipe: PipelineConfig, status: int) -> None:
    error = httpx.Response(status, json={"error": {"message": "unsupported field thinking"}})
    async with gateway(lambda n: error if n == 1 else sse("我来！")) as (runner, calls):
        audit: dict[str, Any] = {}
        assert "".join(c.delta for c in await run(runner, pipe, audit)) == "我来！"
        assert audit["reason"] == "thinking_unsupported" and audit["model"] == FAST
        assert len(calls) == 2 and "thinking" not in calls[1]


@pytest.mark.parametrize("status", [200, 400])
async def test_filter_is_not_an_empty_answer(pipe: PipelineConfig, status: int) -> None:
    response = sse("", stop="content_filter") if status == 200 else httpx.Response(
        400, json={"error": {"message": "content_filter moderation thinking"}},
    )
    async with gateway(lambda _: response) as (runner, calls):
        with pytest.raises(ContentModerationError):
            await run(runner, pipe, {})
        assert len(calls) == 1


async def test_group_recovery_never_attempts_a_third_request(pipe: PipelineConfig) -> None:
    async with gateway(lambda _: sse("")) as (runner, calls):
        result = await run(runner, pipe, {})
        assert not any(chunk.delta for chunk in result) and len(calls) == 2


@pytest.mark.parametrize("status", [400, 401, 429, 500])
async def test_unrelated_errors_do_not_opt_into_recovery(pipe: PipelineConfig, status: int) -> None:
    error = httpx.Response(status, json={"error": {"message": "invalid model"}})
    async with gateway(lambda _: error) as (runner, calls):
        with pytest.raises(openai.APIStatusError):
            await run(runner, pipe, {})
        assert len(calls) == 1


async def test_transport_disconnect_before_fallback_cancels_second_attempt(pipe: PipelineConfig) -> None:
    async def gone() -> bool:
        return True

    async with gateway(lambda _: sse("")) as (runner, calls):
        with pytest.raises(ConnectionAbortedError):
            await run(runner, pipe, {}, is_disconnected=gone)
        assert len(calls) == 1


@pytest.mark.parametrize("variant", ["foreign_endpoint", "different_primary", "foreign_fallback"])
async def test_no_go_policy_on_unverified_route(pipe: PipelineConfig, variant: str) -> None:
    url = "https://outside.invalid/zen/go/v1" if variant == "foreign_endpoint" else GO
    if variant == "different_primary":
        pipe.models.dialogue_generator = "opencode-go/glm-5.3"
    if variant == "foreign_fallback":
        pipe.understanding.model = "deepseek/deepseek-chat"
    async with gateway(lambda _: sse(""), url) as (runner, calls):
        await run(runner, pipe, {})
        assert len(calls) == 1 and "thinking" not in calls[0]


@pytest.mark.parametrize("blocked", [False, True])
async def test_real_group_turn_records_actual_route_and_only_final_reply(blocked: bool) -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("stream"):
            calls.append(body)
            reply = "作为AI语言模型我不能回答。" if blocked and len(calls) == 2 else "我压轴，别催嘛！"
            return sse("", count=1536, stop="length") if len(calls) == 1 else sse("[expr:happy]" + reply)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "{}"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False) as http:
        ep = ProviderEndpoint("opencode-go", "test-go", GO, "opencode_zen")
        client = MultiProviderLLMClient({"opencode-go": ep}, default_provider="opencode-go", http_client=http)
        app = create_app(db_path=":memory:", llm_client=client, embedding_provider=FakeEmbeddingProvider())
        async with app.router.lifespan_context(app):
            cfg = app.state.assets.get_config().pipeline
            project_slots(cfg, GO_ROUTES, only=True)
            cfg.web_search.enabled = False
            cfg.understanding.enabled = False
            await app.state.store.create_session(app.state.assets.get_initial_state(CARD.id, "go_group"))
            group = GroupContext(mode="group", group_scope="r", speaker_id="a", speaker_name="甲", mentioned_bot=True)
            events = [event async for event in app.state.orchestrator.run_turn_stream(
                session_id="go_group", user_input="到你出场了啊", group_context=group,
            )]
            await app.state.orchestrator.drain_session_jobs("go_group")
            trace = next(e.data for e in events if e.event == "trace_complete")
            assert trace["dialogue_model"] == FAST
            assert trace["rag_retrieval"]["retrieval_status"]["group_generation"]["reason"] == "empty_completion"
            assert trace["cache_metrics"]["completion_tokens"] == 1546
            assert not trace["post_gate"]["used_fallback"] and trace["final_output"] == "我压轴，别催嘛！"
            if blocked:
                assert len(calls) == 3 and trace["post_gate"]["retries"] == 1
                assert calls[2]["model"] == calls[1]["model"] == FAST.split("/")[1]
            else:
                assert len(calls) == 2
            assert calls[0]["messages"] == calls[1]["messages"]
        await client.close()


@pytest.mark.parametrize(("enabled","social","long","fast"),[
    (True,True,False,True),(False,True,False,False),(True,False,False,False),(True,True,True,False)
])
async def test_private_kimi_experiment_is_bounded(
    pipe: PipelineConfig,enabled:bool,social:bool,long:bool,fast:bool,
) -> None:
    pipe.llm_provider.go_private_social_fast=enabled
    audit:dict[str,Any]={}
    async with gateway(lambda _: sse("好呀")) as (runner,calls):
        await run(runner,pipe,audit,group=False,private_social=social,long_form=long)
        assert len(calls)==1 and calls[0]["model"]=="kimi-k3.1-pro"
        assert (calls[0].get("thinking")=={"type":"disabled"})==fast
        assert bool(audit.get("private_fast"))==fast
