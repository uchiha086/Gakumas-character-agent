"""Bounded first-text recovery for short OpenCode Go group replies."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from typing import Any

import httpx
import openai
from openai import BadRequestError

from backend.adapters.llm_client import UniversalLLMClient, _is_content_moderation_error
from backend.engine.shared.errors import ContentModerationError
from backend.engine.shared.models import CacheMetrics, LlmChunk


def _body_started(text: str) -> bool:
    """A split expression marker alone is not a reply. Pass the first body token on immediately."""
    prefix = text.lstrip()
    if "[expr:".startswith(prefix) or (prefix.startswith("[expr:") and "]" not in prefix):
        return False
    return bool(re.sub(r"^\[expr:[a-z_]+\]", "", prefix).strip())


def _combined_usage(first: CacheMetrics, second: CacheMetrics) -> CacheMetrics:
    return CacheMetrics(
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        prompt_cache_hit_tokens=first.prompt_cache_hit_tokens + second.prompt_cache_hit_tokens,
        prompt_cache_miss_tokens=first.prompt_cache_miss_tokens + second.prompt_cache_miss_tokens,
        completion_tokens=first.completion_tokens + second.completion_tokens,
    )


async def stream_fast_group(
    client: UniversalLLMClient, *, messages: list[dict[str, str]], model: str, sampling: dict[str, Any],
    timeout_seconds: float, first_text_seconds: float, backup_model: str, audit: dict[str, Any],
    disconnected: asyncio.Event | None, is_disconnected: Callable[[], Awaitable[bool]] | None,
) -> AsyncIterator[LlmChunk]:
    """Close an empty or stalled Go stream before starting its single, same-account backup."""
    # Existing safety and filler retries belong to the same turn. Once recovered,
    # continue with its chosen route and do not restart the primary/fallback cycle.
    if audit.get("model") == backup_model and audit.get("reason"):
        retry = client._stream_openai_chat(
            messages, backup_model.split("/", 1)[1], sampling, timeout_seconds, group_attempt="backup",
        )
        async with aclosing(retry):
            async for chunk in retry:
                yield chunk
        return
    loop = asyncio.get_running_loop()
    start = loop.time()
    end = start + timeout_seconds
    audit.update(primary=model, model=model, reason="")
    primary = client._stream_openai_chat(
        messages, model.split("/", 1)[1], sampling, timeout_seconds, group_attempt="primary",
    )
    reason = "empty_completion"
    usage = CacheMetrics()
    head = ""
    async with aclosing(primary):
        try:
            async with asyncio.timeout_at(min(end, start + first_text_seconds)):
                async for chunk in primary:
                    if chunk.usage is not None:
                        usage = chunk.usage
                    head += chunk.delta
                    if _body_started(head):
                        break
        except (TimeoutError, openai.APITimeoutError, httpx.TimeoutException):
            reason = "first_text_timeout"
        except (BadRequestError, openai.UnprocessableEntityError) as exc:
            if _is_content_moderation_error(exc):
                raise ContentModerationError("content_filter") from exc
            error = str(exc).lower()
            if "thinking" not in error or not re.search(
                r"unsupported|not (?:supported|allowed|permitted)|unknown|unrecognized|invalid|不支持|不允许",
                error,
            ):
                raise
            reason = "thinking_unsupported"
        audit["primary_ms"] = round((loop.time() - start) * 1000)
        if _body_started(head):
            yield LlmChunk(delta=head, usage=usage if usage.prompt_tokens or usage.completion_tokens else None)
            async for chunk in primary:
                yield chunk
            return
    if (disconnected and disconnected.is_set()) or (is_disconnected and await is_disconnected()):
        raise ConnectionAbortedError("group disconnected before generation recovery")
    remaining = end - loop.time()
    if remaining <= 0:
        raise TimeoutError("group generation deadline")
    audit.update(model=backup_model, reason=reason)
    backup = client._stream_openai_chat(
        messages, backup_model.split("/", 1)[1], sampling, remaining, group_attempt="backup",
    )
    # Usage updates are cumulative for this stream. Preserve the primary usage
    # even if a safety gate closes the backup before its final metadata packet.
    if usage.prompt_tokens or usage.completion_tokens:
        yield LlmChunk(usage=usage)
    async with aclosing(backup):
        async for chunk in backup:
            if chunk.usage is not None:
                chunk.usage = _combined_usage(usage, chunk.usage)
            yield chunk
