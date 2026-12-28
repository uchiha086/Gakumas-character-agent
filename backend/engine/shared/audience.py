"""Ephemeral, adapter-verified audience. Never deserialize this from a request or a trace."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from backend.engine.shared.models_conversation import SpeakerPolicy


@dataclass(frozen=True, slots=True)
class VerifiedAudience:
    session_id: str
    actor_id: str
    channel: Literal["c2c", "group"]
    is_owner: bool
    source: Literal["qq_owner_registry"]

    def allows_private_register(self, session_id: str, policy: SpeakerPolicy | None) -> bool:
        # A display title, a missing policy, or SpeakerPolicy()'s default cannot authorize a cue.
        return (
            self.source == "qq_owner_registry"
            and self.channel == "c2c" and self.is_owner is True
            and bool(self.actor_id.strip()) and bool(session_id)
            and self.session_id == session_id
            and policy is not None and "is_owner" in policy.model_fields_set
            and policy.is_owner is True
        )
