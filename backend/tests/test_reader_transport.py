"""Use real SDK transports with in-memory HTTP responses and no external traffic."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from time import monotonic
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.llm_router_client import MultiProviderLLMClient, ProviderEndpoint
from backend.adapters.opencode_config import ApiFormat
from backend.adapters.qq_bot.llm_provider_service import (
    LLMProviderStoredConfig,
    apply_stored_models,
)
from backend.engine.layer1_perception.reader_resilience import independent_model
from backend.engine.layer1_perception.understanding import interpret
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.errors import ContentModerationError
from backend.engine.shared.models import TopicContext
from backend.engine.shared.turn_budget import TurnDeadline
from backend.engine.shared.understanding_health import UnderstandingHealth

PRIMARY = "deepseek/deepseek-chat"
BACKUP = "opencode-go/kimi-k3.1-pro"
PAYLOAD = '{"intent":"chat","confidence":"high","participation":"react","target":"room"}'
CFG = FileSystemAssetProvider(Path(__file__).resolve().parents[2]).get_config()


def config() -> RuntimeConfig:
    cfg = CFG.model_copy(deep=True)
    apply_stored_models(
        cfg.pipeline, LLMProviderStoredConfig(
            enabled=True, slot_mode="per_slot",
            slots={"understanding": "deepseek-chat", "dialogue_generator": "kimi-k3.1-pro"},
            slot_providers={"understanding": "deepseek", "dialogue_generator": "opencode-go"},
        ), active_provider_ids={"deepseek", "opencode-go"},
    )
    return cfg


@pytest.mark.asyncio
async def test_six_incident_messages_and_real_traffic_probe() -> None:
    cfg = config()
    history: list[tuple[str, str, float]] = []
    primary_count = 0

    async def handle(request: httpx.Request) -> httpx.Response:
        nonlocal primary_count
        data = json.loads(request.content)
        host = request.url.host
        history.append((host, data["model"], request.extensions["timeout"]["read"]))
        assert request.url.path == "/chat/completions" and data["stream"] is False
        assert data["response_format"]["type"] == "json_object"
        if host == "primary.invalid":
            primary_count += 1
            if primary_count < 5:
                raise httpx.ReadTimeout("mock network stalled", request=request)
        else:
            assert host == "backup.invalid"
        return httpx.Response(200, json={
            "id":"mock","created":1,"model":data["model"],"object":"chat.completion",
            "choices":[{"index":0,"message":{"role":"assistant","content":PAYLOAD},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15},
        })

    health = UnderstandingHealth()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle), trust_env=False) as http:
        llm = MultiProviderLLMClient({
            "deepseek": ProviderEndpoint("deepseek", "mock", "https://primary.invalid"),
            "opencode-go": ProviderEndpoint("opencode-go", "mock", "https://backup.invalid", "opencode_zen"),
        }, http_client=http)
        try:
            assert independent_model(llm, cfg) == BACKUP
            with patch("backend.engine.layer1_perception.reader_resilience.monotonic") as clock:
                # The six incident timestamps, relative to the first message, plus two recovery turns.
                for i, t in enumerate([0, 9, 62, 149, 190, 198, 211, 214]):
                    clock.return_value = t
                    result = await interpret(llm, "测试角色", "大家有什么推荐的零食？",
                                             TopicContext(group_social=True), cfg, health=health)
                    d = result.resilience
                    assert result.status == "ok" and result.plan and result.plan.participation == "react"
                    assert d["primary_status"] == ("timeout" if i < 4 else "open" if i < 6 else "ok")
                    assert d["route"] == ("fallback" if i < 6 else "primary")
                    assert d["probe"] == (i in {3, 6})
                    assert d["circuit"] == ("open" if 2 <= i < 6 else "closed")
            primary = ("primary.invalid", "deepseek-chat", 4.0)
            backup = ("backup.invalid", "kimi-k3.1-pro", 5.0)
            assert history == [primary, backup] * 4 + [backup] * 2 + [primary] * 2
            cfg.pipeline.understanding.fallback_model = "missing/model"
            assert not independent_model(llm, cfg)
            cfg.pipeline.understanding.fallback_model = "deepseek/other"
            assert not independent_model(llm, cfg)
            assert cfg.pipeline.understanding.model == PRIMARY and cfg.pipeline.models.dialogue_generator == BACKUP
        finally:
            await llm.close()


class Stub:
    def __init__(self, response: str | Exception) -> None:
        self.response = response
        self.calls: list[str] = []

    async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        self.calls.append(kwargs["model"])
        if isinstance(self.response, Exception):
            raise self.response
        return self.response, {}


@pytest.mark.asyncio
@pytest.mark.parametrize("response", ['{}', ContentModerationError("blocked")])
async def test_invalid_and_moderated_input_cannot_trigger_another_provider(response):
    cfg = config()
    cfg.pipeline.understanding.fallback_model = BACKUP
    client = Stub(response)
    result = await interpret(client, "角色", "讲讲你的新计划", TopicContext(), cfg)
    assert client.calls == [PRIMARY] and result.status == "invalid"
    assert result.resilience["fallback_status"] == "skipped"


@pytest.mark.asyncio
@pytest.mark.parametrize(("fmt", "status"), [
    ("openai_chat", 400), ("openai_responses", 400), ("anthropic", 422), ("openai_chat", 403),
])
async def test_http_rejection_is_not_an_outage(fmt: ApiFormat, status: int):
    cfg = config()
    calls = []

    async def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(status, json={"error":{"message":"rejected"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        llm = MultiProviderLLMClient({
            "deepseek": ProviderEndpoint("deepseek", "mock", "https://primary.invalid", fmt),
            "opencode-go": ProviderEndpoint("opencode-go", "mock", "https://backup.invalid"),
        }, http_client=http)
        try:
            result = await interpret(llm, "角色", "讲讲你的新计划", TopicContext(), cfg)
            assert result.status == "invalid" and result.resilience["fallback_status"] == "skipped"
            assert not result.resilience["failures"] and calls == ["primary.invalid"]
        finally:
            await llm.close()


@pytest.mark.asyncio
async def test_hot_reload_removes_backup_during_a_primary_call():
    cfg = config()
    calls = []
    primary = ProviderEndpoint("deepseek", "mock", "https://primary.invalid")
    other = ProviderEndpoint("opencode-go", "mock", "https://backup.invalid")

    async def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        llm.set_providers({"deepseek":primary})
        return httpx.Response(503, json={"error":{"message":"outage"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        llm = MultiProviderLLMClient({"deepseek":primary, "opencode-go":other}, http_client=http)
        try:
            assert independent_model(llm, cfg) == BACKUP
            result = await interpret(llm, "角色", "讲讲你的新计划", TopicContext(), cfg)
            assert calls == ["primary.invalid"] and result.resilience["fallback_status"] == "disabled"
            assert result.resilience["route"] == "degraded"
            cfg.pipeline.understanding.model = "removed/reader"
            cfg.pipeline.understanding.fallback_model = PRIMARY
            assert not independent_model(llm, cfg)
        finally:
            await llm.close()


@pytest.mark.asyncio
async def test_generation_reserve_and_cancellation_do_not_trip_health():
    cfg = config()
    cfg.pipeline.understanding.fallback_model = BACKUP
    health = UnderstandingHealth()
    client = Stub(TimeoutError())
    for remaining in [0, 0.5, 0.2, 0.4]:
        result = await interpret(client, "角色", "聊聊最近的工作", TopicContext(), cfg,
                                 deadline=TurnDeadline(monotonic()+remaining+5, 5), health=health)
        assert result.resilience["primary_status"] == "budget"
        assert not result.resilience["failures"]
    assert client.calls == [PRIMARY] * 3
    with pytest.raises(asyncio.CancelledError):
        with patch.object(client, "understand_json", side_effect=asyncio.CancelledError):
            await interpret(client, "角色", "聊聊最近的工作", TopicContext(), cfg, health=health)
    assert health.snapshot(PRIMARY, now=monotonic())["failures"] == 0
