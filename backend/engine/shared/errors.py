"""Domain error types for the character-agnostic agent engine."""

from __future__ import annotations


class AgentError(Exception):
    """Base error for all engine/adapter errors."""


class ParallelToolCallsError(AgentError):
    """Planner returned multiple calls for a single bounded step."""


class ContentModerationError(AgentError):
    """Raised when the upstream LLM rejects content (e.g., HTTP 400 Content Exists Risk)."""


class SessionConflictError(AgentError):
    """Raised when overlapping synchronous turns target the same session."""


class SessionNotFoundError(AgentError):
    """Raised when a session ID does not exist in storage."""


class CharacterNotFoundError(AgentError):
    """Raised when a character ID cannot be found in the character packs directory."""


class ConfigValidationError(AgentError):
    """Raised when YAML/JSON configs or character assets fail schema validation."""


class SearchClientError(AgentError):
    """Web search HTTP client failed locally (e.g., malformed proxy env), not a remote outage."""
