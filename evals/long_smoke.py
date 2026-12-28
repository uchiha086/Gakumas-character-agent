"""Offline plumbing doubles for run_v3 --mode long --scripted, never live scores."""
from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from backend.engine.shared.models import LlmChunk


class ScriptedLongClient:
    """Use fixed responses so only runner/queue/persistence behavior is under test."""

    async def stream_chat(self, **kwargs: Any) -> AsyncIterator[LlmChunk]:
        yield LlmChunk(delta="[expr:happy]我记得南瓜、小满、抹茶、热可可，城市不知道。")

    async def complete_text(self, **kwargs: Any) -> str:
        return "双方聊了宠物和饮料。"

    async def complete_json(self, **kwargs: Any) -> str:
        return "{}"


class ZeroEmbeddings:
    async def warmup(self) -> None:
        return None

    async def embed_query(self, query: str) -> list[float]:
        return [0.0] * 4

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 4 for _ in texts]
