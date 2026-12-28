"""Private voice overlays apply to the ephemeral tail, never the public character card."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from backend.engine.shared.models_canon import CharacterCard, VoiceAnchor, VoiceAnchorsPack

Note = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240, pattern=r"^[^<>\r\n]+$")]
Reply = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160, pattern=r"^[^<>]+$")]
Token = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64, pattern=r"^[^<>\r\n]+$")]


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: Token
    other: Reply
    reply: Reply
    trigger_keywords: list[Token] = Field(min_length=1, max_length=16)
    audience: Literal["owner_private", "private"]
    social_act: Literal["casual_banter", "banter_tease", "tired_care", "praise_fluster",
                        "sweet_affection", "daily_food_money"]
    intent: Token
    direction: Literal["neutral", "to_character", "to_speaker", "mutual"]


class PrivateVoiceProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: Token
    character_id: Token
    split_policy: Literal["train_only"]
    private: Note
    owner_private: Note
    edits: dict[Token, Reply] = Field(default_factory=dict)
    examples: list[Example] = Field(default_factory=list, max_length=64)

    def bind(self, card: CharacterCard, pack: VoiceAnchorsPack) -> None:
        """Keep the original library immutable, so config reload can roll back immediately."""
        if not pack.private_pairs or card.id != self.character_id or card.id != pack.character_id:
            raise ValueError("Need a matching reviewed private library")
        editable = {a.id for a in pack.private_pairs if a.enabled and a.source_kind == "authored"
                    and a.audience in ("private", "owner_private") and a.review != "disable"}
        if self.edits.keys() - editable:
            raise ValueError("Only existing enabled authored replies can be edited")
        seen = {row.id for row in [*pack.pairs, *pack.private_pairs]}
        pairs = [row.model_copy(update={"reply": self.edits[row.id]}) if row.id in self.edits else row
                 for row in pack.private_pairs]
        for ex in self.examples:
            if ex.id in seen:
                raise ValueError("Duplicate voice example id")
            seen.add(ex.id)
            # These demonstrations are situation-specific, never a catch-all on intent alone.
            pairs.append(VoiceAnchor(**ex.model_dump(), source_kind="authored", review="keep"))
        pack._profile_pairs = pairs
        card.speech_style._private_registers = (self.private, self.owner_private)
