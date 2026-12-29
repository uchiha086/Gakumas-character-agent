"""Multi-provider routing LLM adapter supporting concurrent APIs (e.g. DeepSeek + OpenCode)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

import httpx

from backend.adapters.llm_client import UniversalLLMClient
from backend.adapters.opencode_config import ApiFormat
from backend.engine.shared.models import LlmChunk, ToolCall


@dataclass
class ProviderEndpoint:
    provider_id: str
    api_key: str
    base_url: str
    api_format: ApiFormat = "openai_chat"
    headers: dict[str, str] = field(default_factory=dict)


class MultiProviderLLMClient:
    """Routes each LLM call by optional ``{provider_id}/{model}`` prefix to its own endpoint."""

    def __init__(
        self,
        endpoints: dict[str, ProviderEndpoint],
        *,
        default_provider: str = "deepseek",
        max_retries: int = 2,
        trust_env: bool = True,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._max_retries = max_retries
        self._trust_env = trust_env
        self._http_client = http_client
        self._routes: dict[str, UniversalLLMClient] = {}
        self._retired: list[UniversalLLMClient] = []
        self._default_id = default_provider
        self.set_providers(endpoints, default_provider=default_provider)

    def _build_client(self, ep: ProviderEndpoint) -> UniversalLLMClient:
        return UniversalLLMClient(
            api_key=ep.api_key,
            base_url=ep.base_url,
            api_format=ep.api_format,
            headers=ep.headers,
            max_retries=self._max_retries,
            trust_env=self._trust_env,
            http_client=self._http_client,
        )

    def set_providers(
        self,
        endpoints: dict[str, ProviderEndpoint],
        *,
        default_provider: str = "",
    ) -> None:
        new_routes: dict[str, UniversalLLMClient] = {}
        for pid, ep in endpoints.items():
            clean_id = (pid or "").strip()
            if not clean_id or not ep.base_url or not ep.api_key:
                continue
            new_routes[clean_id] = self._build_client(ep)
        if not new_routes:
            raise ValueError("至少需要一个已配置 Base URL 和 API Key 的可用供应商。")
        self._retired.extend(self._routes.values())
        self._routes = new_routes
        candidate = (default_provider or self._default_id).strip()
        self._default_id = candidate if candidate in new_routes else next(iter(new_routes))

    def active_provider_ids(self) -> list[str]:
        return list(self._routes.keys())

    @property
    def default_provider(self) -> str:
        return self._default_id

    def reconfigure(
        self,
        *,
        api_key: str,
        base_url: str,
        api_format: ApiFormat,
        headers: dict[str, str] | None = None,
    ) -> None:
        target = self._routes.get(self._default_id)
        if target is not None:
            target.reconfigure(
                api_key=api_key,
                base_url=base_url,
                api_format=api_format,
                headers=headers,
            )
            return
        ep = ProviderEndpoint(
            provider_id=self._default_id,
            api_key=api_key,
            base_url=base_url,
            api_format=api_format,
            headers=dict(headers or {}),
        )
        self._routes[self._default_id] = self._build_client(ep)

    def _resolve_route(self, model: str) -> tuple[UniversalLLMClient, str]:
        raw = (model or "").strip()
        if "/" in raw:
            pid, rest = raw.split("/", 1)
            if pid in self._routes and rest:
                return self._routes[pid], rest
        if self._default_id in self._routes:
            return self._routes[self._default_id], raw
        if self._routes:
            first_key = next(iter(self._routes))
            return self._routes[first_key], raw
        raise RuntimeError("No active LLM providers configured.")

    async def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        client, target_model = self._resolve_route(model)
        async for chunk in client.stream_chat(
            messages=messages,
            model=target_model,
            sampling=sampling,
            timeout_seconds=timeout_seconds,
        ):
            yield chunk

    async def complete_text(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str:
        client, target_model = self._resolve_route(model)
        return await client.complete_text(
            messages=messages,
            model=target_model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )

    async def complete_json(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str:
        client, target_model = self._resolve_route(model)
        return await client.complete_json(
            messages=messages,
            model=target_model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )

    async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        raw_model = str(kwargs.get("model") or "")
        client, target_model = self._resolve_route(raw_model)
        forwarded = dict(kwargs)
        forwarded["model"] = target_model
        return await client.understand_json(**forwarded)

    async def plan_tool(
        self,
        *,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]],
        model: str,
        timeout_seconds: float,
        temperature: float,
        max_tokens: int,
    ) -> ToolCall | None:
        client, target_model = self._resolve_route(model)
        return await client.plan_tool(
            messages=messages,
            tools=tools,
            model=target_model,
            timeout_seconds=timeout_seconds,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def list_models(self, *, timeout_seconds: float = 8.0) -> list[str]:
        client = self._routes[self._default_id]
        return await client.list_models(timeout_seconds=timeout_seconds)

    async def test_connection(
        self, *, model: str, timeout_seconds: float = 12.0
    ) -> dict[str, Any]:
        client, target_model = self._resolve_route(model)
        return await client.test_connection(model=target_model, timeout_seconds=timeout_seconds)

    async def close(self) -> None:
        all_clients = list(self._routes.values()) + list(self._retired)
        self._routes.clear()
        self._retired.clear()
        for client in all_clients:
            with suppress(Exception):
                await client.close()
