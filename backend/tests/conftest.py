"""Shared deterministic test doubles for Phase 1A backend unit tests."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from backend.engine.shared.errors import ContentModerationError
from backend.engine.shared.models import CacheMetrics, LlmChunk

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class ScriptedLLMClient:
    """Scripted async LLM double supporting chunk lists, errors, and eviction summaries."""

    def __init__(
        self,
        responses: list[list[str] | Exception] | None = None,
        *,
        summary_text: str = "2026-12-22：双方聊了早班与排练计划。",
    ) -> None:
        self.responses: list[list[str] | Exception] = list(responses or [])
        self.summary_text = summary_text
        self.recorded_messages: list[list[dict[str, str]]] = []
        self.complete_calls: int = 0

    async def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        self.recorded_messages.append([dict(m) for m in messages])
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
        return self.summary_text


class ModerationLLMClient(ScriptedLLMClient):
    def __init__(self) -> None:
        super().__init__(responses=[ContentModerationError("HTTP 400 Content Exists Risk")])
