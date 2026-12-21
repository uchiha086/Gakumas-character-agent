"""Adapter protocols separating pure engine logic from concrete I/O SDKs."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    CharacterCard,
    CharacterState,
    Lorebook,
    MemorySnippet,
    SessionSummary,
    TurnMessage,
    TurnTrace,
)


class LLMClientProtocol(Protocol):
    def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[Any]: ...

    async def complete_text(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str: ...


class AssetProviderProtocol(Protocol):
    def get_config(self) -> RuntimeConfig: ...

    def list_characters(self) -> list[CharacterCard]: ...

    def get_character_card(self, character_id: str) -> CharacterCard: ...

    def get_lorebook(self, character_id: str) -> Lorebook: ...

    def get_initial_state(self, character_id: str, session_id: str) -> CharacterState: ...

    def get_prompt_template(self, name: str) -> str: ...

    def reload(self) -> RuntimeConfig: ...


class EpisodicRetrieverProtocol(Protocol):
    async def retrieve(
        self,
        *,
        character_id: str,
        session_id: str,
        query: str,
        top_k: int,
    ) -> list[MemorySnippet]: ...


class SessionStoreProtocol(Protocol):
    async def create_session(self, initial_state: CharacterState) -> SessionSummary: ...

    async def list_sessions(self, character_id: str | None = None) -> list[SessionSummary]: ...

    async def delete_session(self, session_id: str) -> bool: ...

    async def get_state(self, session_id: str) -> CharacterState: ...

    async def update_state_columns(self, session_id: str, fields: dict[str, Any]) -> CharacterState: ...

    async def get_messages(
        self, session_id: str, *, from_turn: int = 0
    ) -> list[TurnMessage]: ...

    async def append_turn_messages(
        self,
        session_id: str,
        *,
        turn_index: int,
        user_content: str,
        assistant_content: str,
        aborted: bool = False,
    ) -> None: ...

    async def save_trace(self, trace: TurnTrace) -> None: ...

    async def get_traces(
        self,
        session_id: str,
        *,
        execution_path: str | None = None,
        limit: int = 50,
    ) -> list[TurnTrace]: ...

    async def get_trace_by_turn(self, session_id: str, turn_index: int) -> TurnTrace | None: ...

    async def rollback_to_turn(
        self, session_id: str, target_turn: int, *, restored_state: CharacterState | None = None
    ) -> CharacterState: ...
