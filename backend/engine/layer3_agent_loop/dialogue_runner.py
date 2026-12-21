"""Layer 3 dialogue runner delegating LLM streaming to LLMClientProtocol."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from backend.engine.shared.config import PipelineConfig
from backend.engine.shared.models import CharacterCard, LlmChunk
from backend.engine.shared.protocols import LLMClientProtocol


class DialogueRunner:
    def __init__(self, llm_client: LLMClientProtocol) -> None:
        self._llm = llm_client

    def build_sampling_params(
        self, *, pipeline: PipelineConfig, card: CharacterCard
    ) -> dict[str, Any]:
        base = pipeline.sampling.dialogue_generator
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
    ) -> AsyncIterator[LlmChunk]:
        sampling = self.build_sampling_params(pipeline=pipeline, card=card)
        model = pipeline.models.dialogue_generator
        timeout = pipeline.llm_provider.request_timeout_seconds
        async for chunk in self._llm.stream_chat(
            messages=messages,
            model=model,
            sampling=sampling,
            timeout_seconds=timeout,
        ):
            if isinstance(chunk, LlmChunk):
                yield chunk
            else:
                yield LlmChunk.model_validate(chunk)
