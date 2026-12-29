"""Shared deterministic test doubles for Phase 1A backend unit tests."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from backend.engine.shared.errors import ContentModerationError
from backend.engine.shared.models import CacheMetrics, LlmChunk

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.fixture(scope="session", autouse=True)
def offline_transports(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Keep saved model settings and real outbound HTTP out of the offline suite."""
    sync_send = httpx.HTTPTransport.handle_request
    async_send = httpx.AsyncHTTPTransport.handle_async_request

    def local_only(request: httpx.Request) -> None:
        if request.url.host not in {"localhost", "127.0.0.1", "::1"}:
            pytest.fail("External HTTP denied in offline suite. Inject a mock transport.")

    def sync(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        local_only(request)
        return sync_send(self, request)

    async def asynchronous(self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        local_only(request)
        return await async_send(self, request)

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("QQ_RUNTIME_SETTINGS_FILE", str(tmp_path_factory.mktemp("qq-offline") / "settings.json"))
        patch.setattr(httpx.HTTPTransport, "handle_request", sync)
        patch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", asynchronous)
        yield


class ScriptedLLMClient:
    """Scripted async LLM double supporting chunk lists, errors, and eviction summaries."""

    def __init__(
        self,
        responses: list[list[str] | Exception] | None = None,
        *,
        summary_text: str = "2026-12-22：双方聊了早班与排练计划。",
        json_responses: list[str] | None = None,
    ) -> None:
        self.responses: list[list[str] | Exception] = list(responses or [])
        self.summary_text = summary_text
        self.json_responses: list[str] = list(json_responses or [])
        self.recorded_messages: list[list[dict[str, str]]] = []
        self.recorded_sampling: list[dict[str, Any]] = []
        self.recorded_json_messages: list[list[dict[str, str]]] = []
        self.complete_calls: int = 0
        self.recorded_summaries: list[str] = []
        self.complete_json_calls: int = 0

    async def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        self.recorded_messages.append([dict(m) for m in messages])
        self.recorded_sampling.append(dict(sampling))
        if self.responses:
            item = self.responses.pop(0)
        else:
            item = ["[expr:happy]早安呀，", "今天也要在初星学园好好加油哦！"]
        if isinstance(item, Exception):
            raise item
        for ch in item:
            yield LlmChunk(delta=ch)
        yield LlmChunk(
            delta="",
            usage=CacheMetrics(
                prompt_tokens=1000,
                prompt_cache_hit_tokens=720,
                prompt_cache_miss_tokens=280,
                completion_tokens=20,
            ),
        )

    async def complete_text(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str:
        self.complete_calls += 1
        self.recorded_summaries.append(messages[-1]["content"])
        return self.summary_text

    async def complete_json(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str:
        # The best-effort retrieval query-expansion round must not consume the scripted
        # response queue (it would shift dialogue/analyzer call ordering in legacy tests).
        if messages and "检索查询改写器" in str(messages[0].get("content", "")):
            return "{}"
        self.complete_json_calls += 1
        self.recorded_json_messages.append([dict(m) for m in messages])
        if self.json_responses:
            return self.json_responses.pop(0)
        return "{}"


class FakeEmbeddingProvider:
    """Deterministic keyword-hash embedding double for fast unit tests."""

    def __init__(self, keyword_map: dict[str, list[float]] | None = None) -> None:
        self._map = keyword_map or {
            "拉面": [1.0, 0.0, 0.0, 0.0],
            "公演": [0.95, 0.31, 0.0, 0.0],
            "打工": [0.0, 1.0, 0.0, 0.0],
            "早班": [0.0, 0.84, 0.54, 0.0],  # cosine 0.84: passes consolidation (>=0.80), skips pre-write dedup (<0.88)
            "乌龙": [0.0, 0.0, 1.0, 0.0],
            "猫": [0.0, 0.0, 0.0, 1.0],
        }
        self.query_calls: int = 0
        self.doc_calls: int = 0

    async def warmup(self) -> None:
        return None

    def _encode(self, text: str) -> list[float]:
        for kw, vec in self._map.items():
            if kw in text:
                return list(vec)
        # Orthogonal unit vector for unrelated casual text
        return [0.0, 0.0, 0.0, 0.0]

    async def embed_query(self, query: str) -> list[float]:
        self.query_calls += 1
        return self._encode(query)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls += 1
        return [self._encode(t) for t in texts]


class ModerationLLMClient(ScriptedLLMClient):
    def __init__(self) -> None:
        super().__init__(responses=[ContentModerationError("HTTP 400 Content Exists Risk")])
