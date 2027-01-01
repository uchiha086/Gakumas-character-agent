"""Layer 3 dialogue runner delegating LLM streaming to LLMClientProtocol."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from typing import Any

from backend.engine.shared.config import PipelineConfig
from backend.engine.shared.models import CharacterCard, LlmChunk
from backend.engine.shared.protocols import LLMClientProtocol
from backend.engine.shared.turn_budget import TurnDeadline, timed_chunks


async def close_async_resource(resource: Any) -> None:
    """Best-effort close/aclose of an upstream stream or async generator (tolerates test mocks)."""
    if resource is None:
        return
    closer = getattr(resource, "aclose", None) or getattr(resource, "close", None)
    if closer is None:
        return
    with suppress(Exception):
        result = closer()
        if inspect.isawaitable(result):
            await result


class DialogueRunner:
    def __init__(self, llm_client: LLMClientProtocol) -> None:
        self._llm = llm_client

    def build_sampling_params(
        self,
        *,
        pipeline: PipelineConfig,
        card: CharacterCard,
        long_form: bool = False,
        is_group: bool = False,
    ) -> dict[str, Any]:
        group_short = is_group and not long_form
        if group_short:
            gs = pipeline.group_chat.sampling
            return {
                "temperature": gs.temperature,
                "top_p": gs.top_p,
                "frequency_penalty": gs.frequency_penalty,
                "presence_penalty": gs.presence_penalty,
                "max_tokens": gs.max_tokens,
            }
        base = (
            pipeline.sampling.dialogue_generator_long
            if long_form
            else pipeline.sampling.dialogue_generator
        )
        params: dict[str, Any] = {
            "temperature": base.temperature,
            "top_p": base.top_p,
            "frequency_penalty": base.frequency_penalty,
            "presence_penalty": base.presence_penalty,
            "max_tokens": base.max_tokens,
        }
        if card.sampling_overrides is not None:
            ovr = card.sampling_overrides
            if ovr.temperature is not None:
                params["temperature"] = ovr.temperature
            if ovr.top_p is not None:
                params["top_p"] = ovr.top_p
            if ovr.frequency_penalty is not None:
                params["frequency_penalty"] = ovr.frequency_penalty
            if ovr.presence_penalty is not None:
                params["presence_penalty"] = ovr.presence_penalty
            if ovr.max_tokens is not None:
                params["max_tokens"] = ovr.max_tokens
        return params

    async def stream_dialogue(
        self,
        *,
        pipeline: PipelineConfig,
        card: CharacterCard,
        messages: list[dict[str, str]],
        disconnected: asyncio.Event | None = None,
        long_form: bool = False,
        is_group: bool = False,
        private_social: bool = False,
        temperature_override: float | None = None,
        deadline: TurnDeadline | None = None,
        generation_trace: dict[str, Any] | None = None,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[LlmChunk]:
        sampling = self.build_sampling_params(
            pipeline=pipeline, card=card, long_form=long_form, is_group=is_group
        )
        if temperature_override is not None:
            sampling["temperature"] = float(temperature_override)
        model = pipeline.models.dialogue_generator
        if (not is_group and not long_form and private_social and pipeline.llm_provider.opencode_only
                and pipeline.llm_provider.go_private_social_fast and model == "opencode-go/kimi-k3.1-pro"):
            sampling["private_fast"] = True
            if generation_trace is not None:
                generation_trace["private_fast"] = True
        timeout = pipeline.llm_provider.request_timeout_seconds
        if deadline:
            timeout = deadline.require(timeout, generating=True)
        fast_group = getattr(self._llm, "stream_group_chat", None)
        first_text = pipeline.llm_provider.go_group_first_text_seconds
        if (is_group and not long_form and pipeline.llm_provider.opencode_only
                and first_text and callable(fast_group)):
            stream = fast_group(
                messages=messages, model=model, sampling=sampling, timeout_seconds=timeout,
                first_text_seconds=first_text, backup_model=pipeline.understanding.model,
                audit=generation_trace if generation_trace is not None else {},
                disconnected=disconnected, is_disconnected=is_disconnected,
            )
        else:
            stream = self._llm.stream_chat(
                messages=messages, model=model, sampling=sampling, timeout_seconds=timeout,
            )
        upstream = until_disconnect(stream, disconnected)
        try:
            async for chunk in timed_chunks(upstream, deadline):
                if isinstance(chunk, LlmChunk):
                    yield chunk
                else:
                    yield LlmChunk.model_validate(chunk)
        finally:
            await close_async_resource(upstream)
            await close_async_resource(stream)


async def until_disconnect(
    stream: AsyncIterator[Any], disconnected: asyncio.Event | None,
) -> AsyncIterator[Any]:
    try:
        if disconnected is None:
            async for chunk in stream:
                yield chunk
            return
        stop = asyncio.create_task(disconnected.wait())
        try:
            while not disconnected.is_set():
                pending = asyncio.ensure_future(anext(stream))
                try:
                    await asyncio.wait((pending, stop), return_when=asyncio.FIRST_COMPLETED)
                    if stop.done():
                        return
                    yield pending.result()
                except StopAsyncIteration:
                    return
                finally:
                    if not pending.done():
                        pending.cancel()
                        await asyncio.gather(pending, return_exceptions=True)
        finally:
            stop.cancel()
            await asyncio.gather(stop, return_exceptions=True)
    finally:
        await close_async_resource(stream)
