"""DeepSeek AsyncOpenAI adapter (mandatory include_usage + HTTP 400 moderation fallback)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
from openai import AsyncOpenAI, BadRequestError, DefaultAsyncHttpxClient

from backend.adapters.usage_meter import record_usage
from backend.engine.shared.errors import ContentModerationError, ParallelToolCallsError
from backend.engine.shared.models import CacheMetrics, LlmChunk, ToolCall


def _is_content_moderation_error(exc: BadRequestError) -> bool:
    msg = str(exc).lower()
    return "content exists risk" in msg or "content_filter" in msg or "moderation" in msg


async def _observe_response(response: httpx.Response) -> None:
    if response.status_code == 429 or response.status_code >= 500:
        logging.getLogger(__name__).warning("llm_upstream_status=%d", response.status_code)


class DeepSeekLLMClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        max_retries: int = 2,
        trust_env: bool = True,
    ) -> None:
        # SDK handles Retry-After and exponential jitter before a stream starts.
        event_hooks: dict[str, list[Any]] = {"response": [_observe_response]}
        try:
            http_client = DefaultAsyncHttpxClient(trust_env=trust_env, event_hooks=event_hooks)
        except httpx.InvalidURL as exc:
            logging.getLogger(__name__).warning(
                "llm_proxy_env_invalid_fallback_direct error=%s", exc
            )
            http_client = DefaultAsyncHttpxClient(trust_env=False, event_hooks=event_hooks)
        self._client = AsyncOpenAI(
            api_key=api_key, base_url=base_url, max_retries=max_retries, http_client=http_client
        )

    async def close(self) -> None:
        await self._client.close()

    async def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        stream: Any = None
        try:
            stream = await self._client.chat.completions.create(  # type: ignore[call-overload]
                model=model,
                messages=messages,
                stream=True,
                stream_options={"include_usage": True},
                temperature=sampling.get("temperature", 1.2),
                top_p=sampling.get("top_p", 0.9),
                frequency_penalty=sampling.get("frequency_penalty", 0.25),
                presence_penalty=sampling.get("presence_penalty", 0.20),
                max_tokens=sampling.get("max_tokens", 320),
                timeout=timeout_seconds,
            )
            async for event in stream:
                usage_obj = getattr(event, "usage", None)
                if usage_obj is not None:
                    record_usage("dialogue", usage_obj, model)
                    yield LlmChunk(
                        delta="",
                        usage=CacheMetrics(
                            prompt_tokens=int(getattr(usage_obj, "prompt_tokens", 0) or 0),
                            prompt_cache_hit_tokens=int(
                                getattr(usage_obj, "prompt_cache_hit_tokens", 0) or 0
                            ),
                            prompt_cache_miss_tokens=int(
                                getattr(usage_obj, "prompt_cache_miss_tokens", 0) or 0
                            ),
                            completion_tokens=int(
                                getattr(usage_obj, "completion_tokens", 0) or 0
                            ),
                        ),
                    )
                choices = getattr(event, "choices", None)
                if not choices:
                    continue
                delta = getattr(choices[0].delta, "content", None)
                if delta:
                    yield LlmChunk(delta=str(delta))
        except BadRequestError as exc:
            if _is_content_moderation_error(exc):
                raise ContentModerationError(str(exc)) from exc
            raise
        finally:
            # Close upstream AsyncStream on early consumer exit/disconnect to avoid httpx pool leaks.
            if stream is not None:
                import inspect
                from contextlib import suppress

                closer = getattr(stream, "close", None) or getattr(stream, "aclose", None)
                if closer is not None:
                    with suppress(Exception):
                        res = closer()
                        if inspect.isawaitable(res):
                            await res

    async def plan_tool(
        self, *, messages: list[dict[str, str]], tools: list[dict[str, Any]],
        model: str, timeout_seconds: float, temperature: float, max_tokens: int,
    ) -> ToolCall | None:
        response = await self._client.chat.completions.create(  # type: ignore[call-overload]
            model=model, messages=messages, tools=tools, tool_choice="auto",
            temperature=temperature, max_tokens=max_tokens, timeout=timeout_seconds,
            stream=False,
        )
        calls = response.choices[0].message.tool_calls
        if not calls:
            return None
        if len(calls) != 1:
            raise ParallelToolCallsError("Only one tool per planning step is allowed")
        fn = calls[0].function
        return ToolCall(name=fn.name, arguments=fn.arguments)

    async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        model = str(kwargs["model"])
        timeout = kwargs.pop("timeout_seconds")
        response = await self._client.with_options(max_retries=0).chat.completions.create(
            **kwargs, timeout=timeout, stream=False, response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "disabled"}},
        )
        usage = record_usage("understanding", getattr(response, "usage", None), model)
        return str(response.choices[0].message.content or "{}"), usage

    async def complete_text(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str:
        try:
            resp: Any = await self._client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                stream=False,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout_seconds,
            )
            record_usage("text", getattr(resp, "usage", None), model)
            if not resp.choices:
                return ""
            content = resp.choices[0].message.content
            return str(content or "").strip()
        except BadRequestError as exc:
            if _is_content_moderation_error(exc):
                return ""
            raise

    async def complete_json(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str:
        try:
            resp: Any = await self._client.chat.completions.create(  # type: ignore[call-overload]
                model=model,
                messages=messages,
                stream=False,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                timeout=timeout_seconds,
            )
            record_usage("analysis_json", getattr(resp, "usage", None), model)
            if not resp.choices:
                return "{}"
            content = resp.choices[0].message.content
            text = str(content or "").strip()
            return text if text else "{}"
        except BadRequestError as exc:
            if _is_content_moderation_error(exc):
                return "{}"
            raise
