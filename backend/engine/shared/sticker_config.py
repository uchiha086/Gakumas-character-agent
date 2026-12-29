"""Validated QQ presentation settings. Turn generation never depends on this block."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StickerControls(BaseModel):
    """Subset the local QQ operator may override without touching the character pack."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    enabled: bool = True
    learning: bool = True
    reaction_mode: Literal["off", "native", "quote"] = "native"
    reaction_probability: float = Field(default=0.05, ge=0, le=1)
    append_probability: float = Field(default=0.12, ge=0, le=1)
    strong_probability: float = Field(default=0.25, ge=0, le=1)
    solo_probability: float = Field(default=0.05, ge=0, le=1)


class StickerConfig(StickerControls):
    group_expression_enabled: bool = True
    prepend_timeout_seconds: float = Field(default=2.0, gt=0, le=5)
    group_cooldown: int = Field(default=15, ge=1)
    speaker_cooldown: int = Field(default=60, ge=1)
    reaction_hourly: int = Field(default=3, ge=1, le=60)
    sticker_hourly: int = Field(default=6, ge=1, le=60)
    repeat_seconds: int = Field(default=21600, ge=60)
    max_light_chars: int = Field(default=18, ge=1, le=80)
    max_input_chars: int = Field(default=64, ge=1, le=200)
    max_reply_chars: int = Field(default=72, ge=1, le=200)
    max_bytes: int = Field(default=4194304, ge=2048, le=4900000)
    max_pixels: int = Field(default=4194304, ge=65536, le=16000000)
    max_side: int = Field(default=512, ge=128, le=960)
    max_pending: int = Field(default=40, ge=1, le=200)
    max_items: int = Field(default=400, ge=1, le=2000)
    max_cache: int = Field(default=256, ge=8, le=4096)
    media_cache_seconds: int = Field(default=1800, ge=1, le=3600)
    timeout_seconds: float = Field(default=8.0, gt=0, le=30)
    command_cooldown: int = Field(default=10, ge=1)
    reference_seconds: int = Field(default=300, ge=10, le=1800)
