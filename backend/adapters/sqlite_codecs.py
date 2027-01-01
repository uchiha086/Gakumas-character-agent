"""Row <-> Pydantic model and embedding blob codecs shared across SQLite modules."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import aiosqlite
import numpy as np

from backend.engine.shared.models import (
    AffectionGateMeta,
    CharacterState,
    EpisodicMemory,
    SceneState,
)


def _row_to_state(row: aiosqlite.Row) -> CharacterState:
    last_raw = row["last_interaction_at"]
    return CharacterState(
        session_id=row["session_id"],
        character_id=row["character_id"],
        state_version=row["state_version"],
        active_window_start_turn=row["active_window_start_turn"],
        mood=row["mood"],
        expression=row["expression"],
        affection=row["affection"],
        relationship_stage=row["relationship_stage"],
        scene=SceneState.model_validate(json.loads(row["scene_json"])),
        turn_count=row["turn_count"],
        rolling_summary=row["rolling_summary"],
        next_turn_anchor=row["next_turn_anchor"],
        next_turn_anchor_for_turn=row["next_turn_anchor_for_turn"],
        custom_flags=json.loads(row["custom_flags_json"]),
        last_interaction_at=datetime.fromisoformat(last_raw) if last_raw else None,
        affection_gate_meta=AffectionGateMeta.model_validate(
            json.loads(row["affection_gate_meta_json"])
        ),
        state_source_turn=(row["state_source_turn"] if "state_source_turn" in row.keys() else 0),
        updated_at=datetime.fromisoformat(row["updated_at"]),
    )


def _vec_to_blob(vec: list[float]) -> bytes:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return arr.tobytes()


def _blob_to_vec(blob: bytes) -> np.ndarray[Any, np.dtype[np.float32]]:
    return np.frombuffer(blob, dtype=np.float32)


def _row_to_episodic(row: aiosqlite.Row) -> EpisodicMemory:
    row_keys = row.keys()
    return EpisodicMemory(
        id=row["id"],
        character_id=row["character_id"],
        session_id=row["session_id"],
        speaker_id=row["speaker_id"] if "speaker_id" in row_keys else "",
        scope=row["scope"],
        content=row["content"],
        category=row["category"],
        source=row["source"],
        event_date=row["event_date"],
        importance=row["importance"],
        mention_count=row["mention_count"],
        entities=json.loads(row["entities_json"]),
        status=row["status"],
        ttl_days=row["ttl_days"],
        consolidated_into_id=row["consolidated_into_id"],
        superseded_by_id=(row["superseded_by_id"] if "superseded_by_id" in row_keys else None),
        source_turn=(row["source_turn"] if "source_turn" in row_keys else 0),
        created_at=datetime.fromisoformat(row["created_at"]),
        last_accessed_at=datetime.fromisoformat(row["last_accessed_at"]),
    )
