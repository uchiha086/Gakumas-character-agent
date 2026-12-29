"""Adapter protocols separating pure engine logic from concrete I/O SDKs."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    CanonEpisode,
    CanonEpisodesPack,
    CanonScenesPack,
    CharacterCard,
    CharacterKnowledgeView,
    CharacterState,
    ConversationProfile,
    EpisodicMemory,
    GroupPublicMemory,
    Lorebook,
    MemorySnippet,
    Milestone,
    RelationshipsPack,
    ResearchBrief,
    SearchHit,
    SessionSummary,
    StyleExemplar,
    StyleExemplarsPack,
    ToolCall,
    TurnMessage,
    TurnTrace,
    UserProfileSlot,
    VoiceAnchorsPack,
    VoiceModelPack,
    VoicePolicy,
    WorldCanonPack,
)


@runtime_checkable
class ToolPlannerProtocol(Protocol):
    async def plan_tool(
        self, *, messages: list[dict[str, str]], tools: list[dict[str, Any]],
        model: str, timeout_seconds: float, temperature: float, max_tokens: int,
    ) -> ToolCall | None: ...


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

    async def complete_json(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str: ...


class EmbeddingProviderProtocol(Protocol):
    async def warmup(self) -> None: ...

    async def embed_query(self, query: str) -> list[float]: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class TokenizerProtocol(Protocol):
    def load_character_terms(self, character_id: str, terms: list[str]) -> None: ...

    def segment_for_fts(
        self, character_id: str, text: str, *, filter_stopwords: bool = False
    ) -> list[str]: ...


@runtime_checkable
class SongIndexProtocol(Protocol):
    async def song_index(self, artist: str, utaten_id: str, jlyric_id: str) -> list[SearchHit]: ...


class WebSearchProtocol(Protocol):
    async def search(self, query: str, *, limit: int) -> list[SearchHit]: ...


class ExternalResearchProtocol(Protocol):
    """Server-side web research (distinct from deep_tool function calling)."""

    async def research_text(self, question: str, *, context: str = "") -> ResearchBrief: ...


class MemoryStoreProtocol(Protocol):
    def batch_write(self, session_id: str) -> AbstractAsyncContextManager[None]: ...
    def memory_turn(self, session_id: str, turn_index: int) -> AbstractAsyncContextManager[None]: ...

    async def upsert_profile_slot(self, slot: UserProfileSlot) -> UserProfileSlot: ...

    async def evict_lowest_profile_slot(
        self,
        character_id: str,
        session_id: str,
        *,
        speaker_id: str = "default",
        pinned_keys: list[str] | None = None,
        source_turn: int = 0,
    ) -> dict[str, Any] | None: ...

    async def mark_episodic_superseded(
        self,
        character_id: str,
        session_id: str,
        old_ids: list[str],
        superseded_by_id: str,
        *,
        speaker_id: str | None = None,
    ) -> int: ...

    async def list_profile_slots(
        self, character_id: str, session_id: str, *, speaker_id: str | None = None
    ) -> list[UserProfileSlot]: ...

    async def add_milestone(self, milestone: Milestone, *, max_pinned: int = 6) -> Milestone: ...

    async def list_milestones(self, character_id: str, session_id: str, *,
                              speaker_id: str | None = None) -> list[Milestone]: ...

    async def add_episodic_memory(
        self, memory: EpisodicMemory, embedding: list[float]
    ) -> EpisodicMemory: ...

    async def touch_episodic_memory(
        self, session_id: str, memory_id: str, *, now: datetime | None = None
    ) -> None: ...

    async def list_episodic_memories(
        self,
        character_id: str,
        session_id: str,
        *,
        include_inactive: bool = False,
        speaker_id: str | None = None,
    ) -> list[EpisodicMemory]: ...

    async def search_episodic_vectors(
        self,
        character_id: str,
        session_id: str,
        query_vector: list[float],
        *,
        top_k: int = 20,
        now: datetime | None = None,
        private_only: bool = False,
        speaker_id: str = "default",
    ) -> list[tuple[EpisodicMemory, float]]: ...

    async def search_episodic_bm25(
        self,
        character_id: str,
        session_id: str,
        query_text: str,
        *,
        top_k: int = 10,
        now: datetime | None = None,
        speaker_id: str = "default",
    ) -> list[str]: ...

    async def expire_ttl_memories(
        self, session_id: str, *, now: datetime | None = None
    ) -> int: ...

    async def consolidate_memories(
        self,
        character_id: str,
        session_id: str,
        *,
        min_cosine: float = 0.80,
    ) -> int: ...

    async def delete_profile_slot(
        self, character_id: str, session_id: str, key: str, *, speaker_id: str = "default"
    ) -> bool: ...

    async def deactivate_episodic_memories(
        self, character_id: str, session_id: str, query_text: str, *, speaker_id: str = "default"
    ) -> int: ...

    async def upsert_group_public_memory(
        self, memory: GroupPublicMemory
    ) -> GroupPublicMemory: ...

    async def list_group_public_memories(
        self,
        character_id: str,
        group_scope: str,
        *,
        now: datetime | None = None,
        include_inactive: bool = False,
        include_expired: bool = False,
    ) -> list[GroupPublicMemory]: ...

    async def delete_group_public_memory(
        self, character_id: str, group_scope: str, memory_id: str
    ) -> bool: ...

    async def clear_group_public_memories(
        self, character_id: str, group_scope: str
    ) -> int: ...

    async def prune_group_public_memories(
        self,
        character_id: str,
        group_scope: str,
        *,
        max_items: int,
        now: datetime | None = None,
    ) -> int: ...


class CanonStoreProtocol(Protocol):
    async def ensure_indexed(self, character_id: str) -> None: ...

    async def search_canon_vectors(
        self,
        character_id: str,
        query_vector: list[float],
        *,
        top_k: int = 20,
    ) -> list[tuple[CanonEpisode, float]]: ...

    async def search_canon_lexical(
        self,
        character_id: str,
        query_text: str,
        *,
        top_k: int = 10,
    ) -> list[str]: ...

    def get_canon_by_ids(
        self, character_id: str, episode_ids: list[str]
    ) -> list[CanonEpisode]: ...

    def reload_character(self, character_id: str, pack: CanonEpisodesPack) -> None: ...


class StyleExemplarStoreProtocol(Protocol):
    async def ensure_indexed(self, character_id: str) -> None: ...

    async def search_style_vectors(
        self,
        character_id: str,
        query_vector: list[float],
        *,
        top_k: int = 20,
    ) -> list[tuple[StyleExemplar, float]]: ...

    async def search_style_lexical(
        self,
        character_id: str,
        query_text: str,
        *,
        top_k: int = 10,
    ) -> list[str]: ...

    def reload_character(self, character_id: str, pack: StyleExemplarsPack) -> None: ...

    def get_pack(self, character_id: str) -> StyleExemplarsPack | None: ...


class VoiceModelStoreProtocol(Protocol):
    async def ensure_indexed(self, character_id: str) -> None: ...

    async def search_policy_vectors(
        self,
        character_id: str,
        query_vector: list[float],
        *,
        top_k: int = 14,
    ) -> list[tuple[VoicePolicy, float]]: ...

    async def search_policy_lexical(
        self,
        character_id: str,
        query_text: str,
        *,
        top_k: int = 8,
    ) -> list[str]: ...

    def get_pack(self, character_id: str) -> VoiceModelPack: ...

    def reload_character(self, character_id: str, pack: VoiceModelPack) -> None: ...


class AssetProviderProtocol(Protocol):
    def get_config(self) -> RuntimeConfig: ...

    def list_characters(self) -> list[CharacterCard]: ...

    def get_character_card(self, character_id: str) -> CharacterCard: ...

    def get_lorebook(self, character_id: str) -> Lorebook: ...

    def get_relationships(self, character_id: str) -> RelationshipsPack: ...

    def get_canon_episodes(self, character_id: str) -> CanonEpisodesPack: ...

    def get_canon_scenes(self, character_id: str) -> CanonScenesPack: ...

    def get_world_canon(self) -> WorldCanonPack: ...

    def get_knowledge_view(self, character_id: str) -> CharacterKnowledgeView: ...

    def get_style_exemplars(self, character_id: str) -> StyleExemplarsPack: ...

    def get_voice_model(self, character_id: str) -> VoiceModelPack: ...

    def get_conversation_profile(self, character_id: str) -> ConversationProfile: ...

    def get_voice_anchors(self, character_id: str) -> VoiceAnchorsPack: ...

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

    async def update_state_columns(
        self,
        session_id: str,
        fields: dict[str, Any],
        *,
        expected_min_source_turn: int | None = None,
    ) -> CharacterState: ...

    async def record_gate(self, session_id: str, turn_index: int, gate: dict[str, Any]) -> None: ...

    async def save_state_checkpoint(self, session_id: str, turn_index: int) -> None: ...

    async def get_recent_messages(self, session_id: str, limit: int = 20) -> list[TurnMessage]: ...

    async def increment_metric(self, key: str, delta: int = 1) -> int: ...

    async def get_metric(self, key: str) -> int: ...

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

    async def commit_turn(
        self,
        trace: TurnTrace,
        assistant_content: str,
        sync_fields: dict[str, Any],
        *,
        base_snapshot: dict[str, Any] | None = None,
    ) -> None: ...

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
