"""HTTP request models and the SSE response. Loaded on first HTTP use."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any

from pydantic import BaseModel, Field, model_validator
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from backend.engine.shared.models import (
    GroupContext,
    RelationshipStage,
    SceneState,
)


class TurnResponse(StreamingResponse):
    """Cancel the upstream iterator on disconnect, not the pending SQLite commit."""

    def __init__(
        self,
        events: AsyncIterator[str],
        disconnected: asyncio.Event,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(events, media_type="text/event-stream")
        self.disconnected = disconnected
        self._on_close = on_close

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def watch() -> None:
            await self.listen_for_disconnect(receive)
            self.disconnected.set()

        async def deliver(message: Any) -> None:
            if not self.disconnected.is_set():
                try:
                    await send(message)
                except (OSError, RuntimeError):
                    self.disconnected.set()

        watcher = asyncio.create_task(watch())
        try:
            await self.stream_response(deliver)
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
            if self._on_close is not None:
                self._on_close()


class CreateSessionRequest(BaseModel):
    character_id: str
    session_id: str | None = None


class ChatStreamRequest(BaseModel):
    incremental_bubbles: bool = False
    session_id: str
    user_input: str = Field(min_length=1)
    group_context: GroupContext | None = None


class RollbackRequest(BaseModel, strict=True):
    target_turn: int = Field(ge=0)


class DebugScene(SceneState, extra="forbid", strict=True):
    pass


class DebugUpdates(BaseModel, extra="forbid", strict=True):
    mood: str | None = None
    expression: str | None = None
    affection: float | None = Field(default=None, ge=0, le=100)
    relationship_stage: RelationshipStage | None = None
    scene: DebugScene | None = None
    next_turn_anchor: str | None = None
    custom_flags: dict[str, bool] | None = None
    rolling_summary: str | None = None
    last_interaction_at: None = None

    @model_validator(mode="after")
    def valid_update(self) -> DebugUpdates:
        if not self.model_fields_set or any(
            getattr(self, k) is None for k in self.model_fields_set - {"last_interaction_at"}
        ):
            raise ValueError("状态更新不能为空")
        return self


class PatchStateRequest(BaseModel, extra="forbid"):
    updates: DebugUpdates
