"""Drive the actual Go SDK route and reader circuit with in-memory HTTP responses."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.llm_router_client import MultiProviderLLMClient, ProviderEndpoint
from backend.engine.layer1_perception.reader_resilience import independent_model
from backend.engine.layer1_perception.understanding import interpret
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import ConversationUnderstanding, TopicContext
from backend.engine.shared.turn_budget import TurnDeadline
from backend.engine.shared.understanding_health import UnderstandingHealth

pytestmark = pytest.mark.asyncio
GO = "https://opencode.ai/zen/go/v1"
FAST = "deepseek-v4.1-flash-fast"
GLM = "glm-5.3-flash"
PRIMARY = f"opencode-go/{FAST}"
BACKUP = f"opencode-go/{GLM}"
CONFIG = FileSystemAssetProvider(Path(__file__).resolve().parents[2]).get_config()


@pytest.fixture
def cfg() -> RuntimeConfig:
    config = CONFIG.model_copy(deep=True)
    config.pipeline.llm_provider.opencode_only = True
    config.pipeline.understanding.model = PRIMARY
    config.pipeline.understanding.telemetry = True
    return config


@asynccontextmanager
async def gateway(
    *outcomes: int | str,
) -> AsyncIterator[tuple[MultiProviderLLMClient, list[httpx.Request]]]:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        outcome = outcomes[len(requests) - 1]
        if outcome == "connect":
            raise httpx.ConnectError("offline", request=request)
        if outcome == "timeout":
            raise httpx.ReadTimeout("synthetic delay", request=request)
        if isinstance(outcome, int) and outcome != 200:
            return httpx.Response(outcome, json={"error": {"message": "synthetic error"}})
        content = '{"intent":"chat","confidence":"high","participation":"react","target":"room"}'
        return httpx.Response(
            200,
            json={
                "id": "test",
                "created": 1,
                "object": "chat.completion",
                "model": json.loads(request.content)["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": {"prompt_tokens": 15, "completion_tokens": 9, "total_tokens": 24},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle), trust_env=False) as http:
        endpoint = ProviderEndpoint("opencode-go", "fake-go", GO, "opencode_zen")
        llm = MultiProviderLLMClient({"opencode-go": endpoint}, http_client=http, trust_env=False)
        try:
            assert llm.active_provider_ids() == ["opencode-go"]
            yield llm, requests
            # Check outside the transport: the SDK translates handler exceptions to connection errors.
            assert len(requests) == len(outcomes)
            for request in requests:
                assert str(request.url) == GO + "/chat/completions"
                assert request.method == "POST"
                assert request.headers["authorization"] == "Bearer fake-go"
                assert request.headers["x-opencode-session"].startswith("ses_")
                data = json.loads(request.content)
                assert data["stream"] is False and data["response_format"]["type"] == "json_object"
        finally:
            await llm.close()


def attempts(requests: list[httpx.Request]) -> list[tuple[str, float]]:
    return [(json.loads(r.content)["model"], r.extensions["timeout"]["read"]) for r in requests]


async def read(
    llm: MultiProviderLLMClient,
    cfg: RuntimeConfig,
    *,
    private: bool = False,
    health: UnderstandingHealth | None = None,
    deadline: TurnDeadline | None = None,
) -> ConversationUnderstanding:
    return await interpret(
        llm,
        "测试角色",
        "这周末大家有什么推荐的活动？",
        TopicContext(group_social=not private),
        cfg,
        private=private,
        health=health,
        deadline=deadline,
    )


@pytest.mark.parametrize("private", [False, True])
@pytest.mark.parametrize(("failure", "status"), [("timeout", "timeout"), (503, "unavailable")])
async def test_one_retry_on_glm_preserves_input_and_uses_go_caps(
    cfg: RuntimeConfig,
    private: bool,
    failure: int | str,
    status: str,
) -> None:
    async with gateway(failure, 200) as (llm, requests):
        assert independent_model(llm, cfg) == BACKUP
        result = await read(llm, cfg, private=private)
        assert attempts(requests) == [(FAST, 6.0), (GLM, 9.0)]
        first, second = (json.loads(r.content) for r in requests)
        assert first["messages"] == second["messages"]
        assert result.plan and result.plan.participation == "react"
        assert result.status == "ok" and result.usage["prompt_tokens"] == 15
        audit = result.resilience
        assert audit["primary"] == PRIMARY and audit["primary_status"] == status
        assert audit["fallback"] == BACKUP and audit["fallback_status"] == "ok"
        assert audit["route"] == "fallback" and audit["failures"] == 1


async def test_failed_probe_reopens_then_recovers_without_background_calls(
    cfg: RuntimeConfig,
) -> None:
    health = UnderstandingHealth()
    async with gateway("timeout", 200, 503, 200, 408, 200, 200, 502, 200, 200, 200, 200) as (
        llm,
        requests,
    ):
        with patch("backend.engine.layer1_perception.reader_resilience.monotonic") as clock:
            # Three incidents, cooldown, failed probe, cooldown, successful probe, healthy turn.
            for i, timestamp in enumerate([0, 1, 2, 61, 62, 121, 122, 123]):
                clock.return_value = timestamp
                result = await read(llm, cfg, health=health)
                audit = result.resilience
                assert result.status == "ok" and result.plan
                assert audit["route"] == ("fallback" if i < 6 else "primary")
                assert audit["probe"] == (i in {4, 6})
                assert audit["circuit"] == ("open" if 2 <= i < 6 else "closed")
                assert audit["failures"] == [1, 2, 3, 3, 4, 4, 0, 0][i]
                assert audit["retry_after_ms"] == [0, 0, 60000, 1000, 60000, 1000, 0, 0][i]
                if i in {3, 5}:
                    assert audit["primary_status"] == "open"
        primary, backup = (FAST, 6.0), (GLM, 9.0)
        assert attempts(requests) == [primary, backup] * 3 + [
            backup,
            primary,
            backup,
            backup,
            primary,
            primary,
        ]


@pytest.mark.parametrize(("failure", "status"), [(502, "unavailable"), ("timeout", "timeout")])
async def test_both_models_down_degrades_without_third_attempt(
    cfg: RuntimeConfig,
    failure: int | str,
    status: str,
) -> None:
    cfg.pipeline.llm_provider.go_reader_seconds = 3.5
    cfg.pipeline.llm_provider.go_backup_seconds = 7.5
    async with gateway(503, failure) as (llm, requests):
        result = await read(llm, cfg)
        assert attempts(requests) == [(FAST, 3.5), (GLM, 7.5)]
        assert result.status == status and result.plan is None
        assert result.resilience["route"] == "degraded"
        assert result.resilience["primary_status"] == "unavailable"
        assert result.resilience["fallback_status"] == status


async def test_generation_reserve_caps_backup_and_prevents_false_outage(cfg: RuntimeConfig) -> None:
    health = UnderstandingHealth()
    with patch("backend.engine.shared.turn_budget.time") as clock:
        clock.monotonic.return_value = 100.0
        async with gateway(503, 200, "timeout") as (llm, requests):
            result = await read(llm, cfg, health=health, deadline=TurnDeadline(end=117, reserve=10))
            assert result.resilience["route"] == "fallback"
            result = await read(llm, cfg, health=health, deadline=TurnDeadline(end=112, reserve=10))
            assert attempts(requests) == [(FAST, 6.0), (GLM, 7.0), (FAST, 2.0)]
            assert result.resilience["primary_status"] == "budget"
            assert result.resilience["fallback_status"] == "skipped"
            assert result.resilience["failures"] == 1


async def test_mixed_mode_keeps_its_timeouts_and_rejects_same_provider_backup(
    cfg: RuntimeConfig,
) -> None:
    cfg.pipeline.llm_provider.opencode_only = False
    cfg.pipeline.understanding.fallback_model = BACKUP
    async with gateway(503, 200) as (llm, requests):
        assert not independent_model(llm, cfg)
        group = await read(llm, cfg)
        private = await read(llm, cfg, private=True)
        assert group.resilience["fallback_status"] == "disabled"
        assert private.resilience["route"] == "primary"
        assert attempts(requests) == [(FAST, 4.0), (FAST, 5.0)]


@pytest.mark.parametrize("candidate", [PRIMARY, "deepseek/deepseek-chat", "missing/glm-5.3-flash"])
async def test_invalid_go_backup_does_not_retry_on_default(
    cfg: RuntimeConfig, candidate: str
) -> None:
    cfg.pipeline.llm_provider.go_backup_model = candidate
    async with gateway(503) as (llm, requests):
        assert not independent_model(llm, cfg)
        result = await read(llm, cfg)
        assert result.resilience["fallback_status"] == "disabled"
        assert attempts(requests) == [(FAST, 6.0)]

async def test_shared_disconnect_suppresses_new_attempts_until_probe(cfg: RuntimeConfig) -> None:
    health = UnderstandingHealth()
    async with gateway("connect", "connect", 200) as (llm, requests):
        with patch("backend.engine.layer1_perception.reader_resilience.monotonic") as clock:
            clock.return_value = 1
            failed = await read(llm, cfg, health=health)
            assert failed.resilience["gateway"] == "open"
            assert failed.resilience["primary_fault"] == "connection"
            blocked = await read(llm, cfg, health=health)
            assert blocked.status == "unavailable" and len(requests) == 2
            clock.return_value = 101
            recovered = await read(llm, cfg, health=health)
            assert recovered.status == "ok" and recovered.resilience["gateway"] == "closed"
