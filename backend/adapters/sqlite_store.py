"""SQLite (aiosqlite + WAL) session store with DB-only per-session locks."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import aiosqlite

from backend.engine.shared.errors import SessionNotFoundError
from backend.engine.shared.models import (
    AffectionGateMeta,
    CharacterState,
    SceneState,
    SessionSummary,
    TurnMessage,
    TurnTrace,
    utc_now,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_states (
    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
    character_id TEXT NOT NULL,
    state_version INTEGER NOT NULL DEFAULT 0,
    active_window_start_turn INTEGER NOT NULL DEFAULT 0,
    mood TEXT NOT NULL,
    expression TEXT NOT NULL,
    affection REAL NOT NULL,
    relationship_stage TEXT NOT NULL,
    scene_json TEXT NOT NULL,
    turn_count INTEGER NOT NULL DEFAULT 0,
    rolling_summary TEXT NOT NULL DEFAULT '',
    next_turn_anchor TEXT NOT NULL DEFAULT '',
    next_turn_anchor_for_turn INTEGER,
    custom_flags_json TEXT NOT NULL DEFAULT '{}',
    last_interaction_at TEXT,
    affection_gate_meta_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    aborted INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session_turn
    ON messages(session_id, turn_index, id);

CREATE TABLE IF NOT EXISTS turn_traces (
    trace_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL,
    execution_path TEXT NOT NULL,
    aborted INTEGER NOT NULL DEFAULT 0,
    trace_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_traces_session_turn
    ON turn_traces(session_id, turn_index);
"""

_STATE_COLUMN_MAP: dict[str, tuple[str, bool]] = {
    # field_name -> (column_name, is_json)
    "active_window_start_turn": ("active_window_start_turn", False),
    "mood": ("mood", False),
    "expression": ("expression", False),
    "affection": ("affection", False),
    "relationship_stage": ("relationship_stage", False),
    "scene": ("scene_json", True),
    "turn_count": ("turn_count", False),
    "rolling_summary": ("rolling_summary", False),
    "next_turn_anchor": ("next_turn_anchor", False),
    "next_turn_anchor_for_turn": ("next_turn_anchor_for_turn", False),
    "custom_flags": ("custom_flags_json", True),
    "last_interaction_at": ("last_interaction_at", False),
    "affection_gate_meta": ("affection_gate_meta_json", True),
}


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
        updated_at=datetime.fromisoformat(row["updated_at"]),
    )


class SQLiteSessionStore:
    def __init__(self, db_path: str | Path, *, wal_mode: bool = True) -> None:
        self._db_path = Path(db_path)
        self._wal_mode = wal_mode
        self._conn: aiosqlite.Connection | None = None
        self._locks: dict[str, asyncio.Lock] = {}

    def _lock_for(self, session_id: str) -> asyncio.Lock:
        if session_id not in self._locks:
            self._locks[session_id] = asyncio.Lock()
        return self._locks[session_id]

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteSessionStore not initialized. Call initialize() first.")
        return self._conn

    async def initialize(self) -> None:
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(self._db_path))
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA foreign_keys = ON;")
        if self._wal_mode and str(self._db_path) != ":memory:":
            await conn.execute("PRAGMA journal_mode = WAL;")
        await conn.executescript(_SCHEMA_SQL)
        await conn.commit()
        self._conn = conn

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def create_session(self, initial_state: CharacterState) -> SessionSummary:
        conn = self._require_conn()
        now_iso = utc_now().isoformat()
        sid = initial_state.session_id
        async with self._lock_for(sid):
            await conn.execute(
                "INSERT INTO sessions(session_id, character_id, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (sid, initial_state.character_id, now_iso, now_iso),
            )
            await conn.execute(
                """
                INSERT INTO session_states(
                    session_id, character_id, state_version, active_window_start_turn,
                    mood, expression, affection, relationship_stage, scene_json,
                    turn_count, rolling_summary, next_turn_anchor, next_turn_anchor_for_turn,
                    custom_flags_json, last_interaction_at, affection_gate_meta_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    initial_state.character_id,
                    initial_state.state_version,
                    initial_state.active_window_start_turn,
                    initial_state.mood,
                    initial_state.expression,
                    initial_state.affection,
                    initial_state.relationship_stage,
                    json.dumps(initial_state.scene.model_dump(mode="json"), ensure_ascii=False),
                    initial_state.turn_count,
                    initial_state.rolling_summary,
                    initial_state.next_turn_anchor,
                    initial_state.next_turn_anchor_for_turn,
                    json.dumps(initial_state.custom_flags, ensure_ascii=False),
                    initial_state.last_interaction_at.isoformat()
                    if initial_state.last_interaction_at
                    else None,
                    json.dumps(
                        initial_state.affection_gate_meta.model_dump(mode="json"),
                        ensure_ascii=False,
                    ),
                    now_iso,
                ),
            )
            await conn.commit()
        return SessionSummary(
            session_id=sid,
            character_id=initial_state.character_id,
            turn_count=initial_state.turn_count,
            relationship_stage=initial_state.relationship_stage,
            affection=initial_state.affection,
            mood=initial_state.mood,
            created_at=datetime.fromisoformat(now_iso),
            updated_at=datetime.fromisoformat(now_iso),
        )

    async def list_sessions(self, character_id: str | None = None) -> list[SessionSummary]:
        conn = self._require_conn()
        sql = """
            SELECT s.session_id, s.character_id, s.created_at, s.updated_at,
                   st.turn_count, st.relationship_stage, st.affection, st.mood
            FROM sessions s
            JOIN session_states st ON s.session_id = st.session_id
        """
        params: list[Any] = []
        if character_id:
            sql += " WHERE s.character_id = ?"
            params.append(character_id)
        sql += " ORDER BY s.updated_at DESC"
        async with conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [
            SessionSummary(
                session_id=r["session_id"],
                character_id=r["character_id"],
                turn_count=r["turn_count"],
                relationship_stage=r["relationship_stage"],
                affection=r["affection"],
                mood=r["mood"],
                created_at=datetime.fromisoformat(r["created_at"]),
                updated_at=datetime.fromisoformat(r["updated_at"]),
            )
            for r in rows
        ]

    async def delete_session(self, session_id: str) -> bool:
        conn = self._require_conn()
        async with self._lock_for(session_id):
            cur = await conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            await conn.commit()
            deleted = cur.rowcount > 0
        if deleted:
            self._locks.pop(session_id, None)
        return deleted

    async def get_state(self, session_id: str) -> CharacterState:
        conn = self._require_conn()
        async with conn.execute(
            "SELECT * FROM session_states WHERE session_id = ?", (session_id,)
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            raise SessionNotFoundError(f"Session '{session_id}' not found.")
        return _row_to_state(row)

    async def update_state_columns(
        self, session_id: str, fields: dict[str, Any]
    ) -> CharacterState:
        conn = self._require_conn()
        set_clauses: list[str] = ["state_version = state_version + 1", "updated_at = ?"]
        now_iso = utc_now().isoformat()
        params: list[Any] = [now_iso]
        for key, value in fields.items():
            mapping = _STATE_COLUMN_MAP.get(key)
            if mapping is None:
                continue
            col_name, is_json = mapping
            set_clauses.append(f"{col_name} = ?")
            if is_json:
                params.append(json.dumps(value, ensure_ascii=False))
            elif isinstance(value, datetime):
                params.append(value.isoformat())
            else:
                params.append(value)
        params.append(session_id)
        sql = f"UPDATE session_states SET {', '.join(set_clauses)} WHERE session_id = ?"
        async with self._lock_for(session_id):
            cur = await conn.execute(sql, params)
            if cur.rowcount == 0:
                raise SessionNotFoundError(f"Session '{session_id}' not found.")
            await conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now_iso, session_id),
            )
            await conn.commit()
        return await self.get_state(session_id)

    async def get_messages(
        self, session_id: str, *, from_turn: int = 0
    ) -> list[TurnMessage]:
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT turn_index, role, content, aborted, created_at
            FROM messages
            WHERE session_id = ? AND turn_index >= ?
            ORDER BY turn_index ASC, id ASC
            """,
            (session_id, from_turn),
        ) as cur:
            rows = await cur.fetchall()
        return [
            TurnMessage(
                turn_index=r["turn_index"],
                role=r["role"],
                content=r["content"],
                aborted=bool(r["aborted"]),
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in rows
        ]

    async def append_turn_messages(
        self,
        session_id: str,
        *,
        turn_index: int,
        user_content: str,
        assistant_content: str,
        aborted: bool = False,
    ) -> None:
        conn = self._require_conn()
        now_iso = utc_now().isoformat()
        abort_int = 1 if aborted else 0
        async with self._lock_for(session_id):
            await conn.execute(
                """
                INSERT INTO messages(session_id, turn_index, role, content, aborted, created_at)
                VALUES (?, ?, 'user', ?, ?, ?)
                """,
                (session_id, turn_index, user_content, abort_int, now_iso),
            )
            await conn.execute(
                """
                INSERT INTO messages(session_id, turn_index, role, content, aborted, created_at)
                VALUES (?, ?, 'assistant', ?, ?, ?)
                """,
                (session_id, turn_index, assistant_content, abort_int, now_iso),
            )
            await conn.commit()

    async def save_trace(self, trace: TurnTrace) -> None:
        conn = self._require_conn()
        async with self._lock_for(trace.session_id):
            await conn.execute(
                """
                INSERT INTO turn_traces(trace_id, session_id, turn_index, execution_path, aborted, trace_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.trace_id,
                    trace.session_id,
                    trace.turn_index,
                    trace.execution_path,
                    1 if trace.aborted else 0,
                    trace.model_dump_json(),
                    trace.timestamp.isoformat(),
                ),
            )
            await conn.commit()

    async def get_traces(
        self,
        session_id: str,
        *,
        execution_path: str | None = None,
        limit: int = 50,
    ) -> list[TurnTrace]:
        conn = self._require_conn()
        sql = "SELECT trace_json FROM turn_traces WHERE session_id = ?"
        params: list[Any] = [session_id]
        if execution_path:
            sql += " AND execution_path = ?"
            params.append(execution_path)
        sql += " ORDER BY turn_index DESC LIMIT ?"
        params.append(limit)
        async with conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [TurnTrace.model_validate_json(r["trace_json"]) for r in rows]

    async def get_trace_by_turn(self, session_id: str, turn_index: int) -> TurnTrace | None:
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT trace_json FROM turn_traces
            WHERE session_id = ? AND turn_index = ?
            ORDER BY created_at DESC LIMIT 1
            """,
            (session_id, turn_index),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        return TurnTrace.model_validate_json(row["trace_json"])

    async def rollback_to_turn(
        self,
        session_id: str,
        target_turn: int,
        *,
        restored_state: CharacterState | None = None,
    ) -> CharacterState:
        conn = self._require_conn()
        now_iso = utc_now().isoformat()
        async with self._lock_for(session_id):
            await conn.execute(
                "DELETE FROM messages WHERE session_id = ? AND turn_index > ?",
                (session_id, target_turn),
            )
            await conn.execute(
                "DELETE FROM turn_traces WHERE session_id = ? AND turn_index > ?",
                (session_id, target_turn),
            )
            if restored_state is not None:
                await conn.execute(
                    """
                    UPDATE session_states SET
                        state_version = state_version + 1,
                        active_window_start_turn = ?,
                        mood = ?,
                        expression = ?,
                        affection = ?,
                        relationship_stage = ?,
                        scene_json = ?,
                        turn_count = ?,
                        rolling_summary = ?,
                        next_turn_anchor = ?,
                        next_turn_anchor_for_turn = ?,
                        custom_flags_json = ?,
                        last_interaction_at = ?,
                        affection_gate_meta_json = ?,
                        updated_at = ?
                    WHERE session_id = ?
                    """,
                    (
                        restored_state.active_window_start_turn,
                        restored_state.mood,
                        restored_state.expression,
                        restored_state.affection,
                        restored_state.relationship_stage,
                        json.dumps(restored_state.scene.model_dump(mode="json"), ensure_ascii=False),
                        target_turn,
                        restored_state.rolling_summary,
                        restored_state.next_turn_anchor,
                        restored_state.next_turn_anchor_for_turn,
                        json.dumps(restored_state.custom_flags, ensure_ascii=False),
                        restored_state.last_interaction_at.isoformat()
                        if restored_state.last_interaction_at
                        else None,
                        json.dumps(
                            restored_state.affection_gate_meta.model_dump(mode="json"),
                            ensure_ascii=False,
                        ),
                        now_iso,
                        session_id,
                    ),
                )
            else:
                await conn.execute(
                    "UPDATE session_states SET state_version = state_version + 1, turn_count = ?, updated_at = ? WHERE session_id = ?",
                    (target_turn, now_iso, session_id),
                )
            await conn.commit()
        return await self.get_state(session_id)
