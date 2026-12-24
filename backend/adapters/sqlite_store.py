"""SQLite (aiosqlite + WAL) session store with DB-only per-session locks."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import aiosqlite
import numpy as np

from backend.engine.layer2_context_rag.web_retriever import without_image_research
from backend.engine.shared.errors import SessionConflictError, SessionNotFoundError
from backend.engine.shared.models import (
    AffectionGateMeta,
    CharacterState,
    EpisodicMemory,
    GroupPublicMemory,
    Milestone,
    SceneState,
    SessionSummary,
    TurnMessage,
    TurnTrace,
    UserProfileSlot,
    utc_now,
)
from backend.engine.shared.protocols import TokenizerProtocol

logger = logging.getLogger(__name__)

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
    state_source_turn INTEGER NOT NULL DEFAULT 0,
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

CREATE TABLE IF NOT EXISTS user_profile_slots (
    character_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    speaker_id TEXT NOT NULL DEFAULT 'default',
    scope TEXT NOT NULL DEFAULT 'session',
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.8,
    source_turn INTEGER NOT NULL DEFAULT 0,
    supersedes TEXT,
    updated_at TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.5,
    canonical_key TEXT,
    updated_source_turn INTEGER NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (character_id, session_id, speaker_id, key)
);

CREATE TABLE IF NOT EXISTS milestones (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'session',
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    trigger_turn INTEGER NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS episodic_memories (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    speaker_id TEXT NOT NULL DEFAULT 'default',
    scope TEXT NOT NULL DEFAULT 'session',
    content TEXT NOT NULL,
    category TEXT NOT NULL,
    source TEXT NOT NULL,
    event_date TEXT,
    importance REAL NOT NULL DEFAULT 0.6,
    mention_count INTEGER NOT NULL DEFAULT 1,
    entities_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'active',
    ttl_days INTEGER,
    consolidated_into_id TEXT,
    superseded_by_id TEXT,
    source_turn INTEGER NOT NULL DEFAULT 0,
    embedding_blob BLOB NOT NULL,
    created_at TEXT NOT NULL,
    last_accessed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_episodic_lookup
    ON episodic_memories(character_id, session_id, status);

CREATE VIRTUAL TABLE IF NOT EXISTS episodic_fts
    USING fts5(memory_id UNINDEXED, character_id UNINDEXED, session_id UNINDEXED, body);

CREATE TABLE IF NOT EXISTS group_public_memories (
    id TEXT PRIMARY KEY,
    character_id TEXT NOT NULL,
    group_scope TEXT NOT NULL,
    content TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'group_fact',
    confidence REAL NOT NULL DEFAULT 0.6,
    keywords_json TEXT NOT NULL DEFAULT '[]',
    source_message_ids_json TEXT NOT NULL DEFAULT '[]',
    source_speaker_ids_json TEXT NOT NULL DEFAULT '[]',
    mention_count INTEGER NOT NULL DEFAULT 1,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT,
    dedup_key TEXT NOT NULL DEFAULT ''
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_group_public_memory_dedup
    ON group_public_memories(character_id, group_scope, dedup_key);
CREATE INDEX IF NOT EXISTS idx_group_public_memory_lookup
    ON group_public_memories(character_id, group_scope, active);

-- Record only changed rows, never duplicate embedding blobs or whole histories.
CREATE TABLE IF NOT EXISTS memory_undo (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL,
    kind TEXT NOT NULL,
    item TEXT NOT NULL,
    previous TEXT
);
CREATE INDEX IF NOT EXISTS idx_memory_undo ON memory_undo(session_id, turn_index);
CREATE TEMP TABLE IF NOT EXISTS memory_writer(session_id TEXT PRIMARY KEY, turn_index INTEGER);

CREATE TABLE IF NOT EXISTS state_checkpoints (
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL,
    state_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (session_id, turn_index)
);

CREATE TABLE IF NOT EXISTS metric_counters (
    key TEXT PRIMARY KEY,
    value INTEGER NOT NULL DEFAULT 0
);
"""

# All memory mutations from a session's FIFO worker are tagged with its own turn,
# even if another foreground turn has already advanced session_states.turn_count.
_JOURNAL_FIELDS = {
    "user_profile_slots": (
        "key",
        "value,confidence,source_turn,supersedes,updated_at,importance,canonical_key,updated_source_turn,pinned",
    ),
    "milestones": ("id", "pinned"),
    "episodic_memories": (
        "id",
        "mention_count,last_accessed_at,status,consolidated_into_id,superseded_by_id,source_turn",
    ),
}

_SCHEMA_VERSION = 2


def _journal_schema() -> str:
    sql = ""
    for table, (key, fields) in _JOURNAL_FIELDS.items():
        item = "json_array(NEW.speaker_id, NEW.key)" if table == "user_profile_slots" else f"NEW.{key}"
        previous = "json_array(" + ",".join("OLD." + f for f in fields.split(",")) + ")"
        for op, value in (("INSERT", "NULL"), ("UPDATE", previous)):
            sql += f"""
            CREATE TEMP TRIGGER IF NOT EXISTS journal_{table}_{op}
            AFTER {op} ON {table} WHEN NEW.scope='session'
            BEGIN
                INSERT INTO memory_undo(session_id, turn_index, kind, item, previous)
                SELECT session_id, turn_index, '{table}', {item}, {value}
                FROM memory_writer WHERE session_id=NEW.session_id;
            END;
            """
    sql += """
    CREATE TEMP TRIGGER IF NOT EXISTS journal_user_profile_slots_DELETE
    AFTER DELETE ON user_profile_slots WHEN OLD.scope='session'
    BEGIN
        INSERT INTO memory_undo(session_id, turn_index, kind, item, previous)
        SELECT session_id, turn_index, 'user_profile_slots_delete', OLD.key,
               json_array(OLD.character_id, OLD.speaker_id, OLD.scope, OLD.value, OLD.confidence, OLD.source_turn, OLD.supersedes, OLD.updated_at, OLD.importance, OLD.canonical_key, OLD.updated_source_turn, OLD.pinned)
        FROM memory_writer WHERE session_id=OLD.session_id;
    END;
    """
    return sql


def _online_backup_sync(db_path: Path, backup_dir: Path) -> Path:
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = utc_now().strftime("%Y%m%d_%H%M%S")
    target = backup_dir / f"{db_path.stem}_pre_v2_{ts}.db"
    seq = 0
    while target.exists():
        seq += 1
        target = backup_dir / f"{db_path.stem}_pre_v2_{ts}_{seq}.db"
    src = sqlite3.connect(str(db_path))
    try:
        dst = sqlite3.connect(str(target))
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()
    return target


async def _migrate_schema(conn: aiosqlite.Connection) -> None:
    async with conn.execute("PRAGMA user_version") as cur:
        row = await cur.fetchone()
        version = int(row[0]) if row else 0
    if version > _SCHEMA_VERSION:
        raise RuntimeError("SQLite database is newer than this engine")
    if version < 1:
        async with conn.execute("PRAGMA table_info(user_profile_slots)") as cur:
            cols = {str(r[1]) for r in await cur.fetchall()}
        if cols and "speaker_id" not in cols:
            await conn.executescript(
                """
                BEGIN IMMEDIATE;
                CREATE TABLE user_profile_slots_v1 (
                    character_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    speaker_id TEXT NOT NULL DEFAULT 'default',
                    scope TEXT NOT NULL DEFAULT 'session',
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.8,
                    source_turn INTEGER NOT NULL DEFAULT 0,
                    supersedes TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (character_id, session_id, speaker_id, key)
                );
                INSERT INTO user_profile_slots_v1(
                    character_id, session_id, speaker_id, scope, key, value,
                    confidence, source_turn, supersedes, updated_at
                )
                SELECT character_id, session_id, 'default', scope, key, value,
                       confidence, source_turn, supersedes, updated_at
                FROM user_profile_slots;
                DROP TABLE user_profile_slots;
                ALTER TABLE user_profile_slots_v1 RENAME TO user_profile_slots;
                """
            )
        async with conn.execute("PRAGMA table_info(episodic_memories)") as cur:
            mcols = {str(r[1]) for r in await cur.fetchall()}
        if mcols and "speaker_id" not in mcols:
            await conn.execute(
                "ALTER TABLE episodic_memories ADD COLUMN speaker_id TEXT NOT NULL DEFAULT 'default'"
            )
    for table in ("messages", "milestones"):
        columns = await conn.execute_fetchall(f"PRAGMA table_info({table})")
        if not any(row[1] == "speaker_id" for row in columns):
            await conn.execute(f"ALTER TABLE {table} ADD COLUMN speaker_id TEXT NOT NULL DEFAULT 'default'")
    for table in ("user_profile_slots", "episodic_memories"):
        await conn.execute(f"UPDATE {table} SET speaker_id='default' WHERE speaker_id='' AND scope='session'")
    if version < 2:
        async def _add_col(table: str, col: str, ddl: str) -> None:
            rows = await conn.execute_fetchall(f"PRAGMA table_info({table})")
            if not any(r[1] == col for r in rows):
                await conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")

        await _add_col("session_states", "state_source_turn", "state_source_turn INTEGER NOT NULL DEFAULT 0")
        await _add_col("user_profile_slots", "importance", "importance REAL NOT NULL DEFAULT 0.5")
        await _add_col("user_profile_slots", "canonical_key", "canonical_key TEXT")
        await _add_col("user_profile_slots", "updated_source_turn", "updated_source_turn INTEGER NOT NULL DEFAULT 0")
        await _add_col("user_profile_slots", "pinned", "pinned INTEGER NOT NULL DEFAULT 0")
        await _add_col("episodic_memories", "superseded_by_id", "superseded_by_id TEXT")
        await _add_col("episodic_memories", "source_turn", "source_turn INTEGER NOT NULL DEFAULT 0")
        await conn.execute("UPDATE user_profile_slots SET canonical_key=key WHERE canonical_key IS NULL")
        await conn.execute(
            "UPDATE user_profile_slots SET updated_source_turn=source_turn "
            "WHERE updated_source_turn=0 AND source_turn>0"
        )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_episodic_active_supersede "
            "ON episodic_memories(character_id, session_id, speaker_id, status, superseded_by_id)"
        )
    await conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
    await conn.commit()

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
    "state_source_turn": ("state_source_turn", False),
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


class SQLiteSessionStore:
    def __init__(
        self,
        db_path: str | Path,
        *,
        wal_mode: bool = True,
        tokenizer: TokenizerProtocol | None = None,
        max_cached_sessions: int = 256,
    ) -> None:
        self._db_path = Path(db_path)
        self.last_migration_backup: Path | None = None
        self._wal_mode = wal_mode
        self._tokenizer = tokenizer
        self._max_cached_sessions = max(16, max_cached_sessions)
        self._conn: aiosqlite.Connection | None = None
        self._read_conn: aiosqlite.Connection | None = None
        self._locks: OrderedDict[str, asyncio.Lock] = OrderedDict()
        self._writer = asyncio.Lock()
        self._batch_owner: asyncio.Task[Any] | None = None
        self._batch_session: str | None = None
        self._savepoint_seq = 0
        self._cache_epoch = 0
        # Bounded LRU single-worker in-memory vector cache:
        # (char_id, session_id) -> (list[EpisodicMemory], normalized matrix (N, D) float32)
        self._vec_cache: OrderedDict[
            tuple[str, str], tuple[list[EpisodicMemory], np.ndarray[Any, np.dtype[np.float32]]]
        ] = OrderedDict()

    @asynccontextmanager
    async def _lock_for(self, session_id: str) -> AsyncIterator[None]:
        if self._batch_owner is asyncio.current_task():
            if session_id != self._batch_session:
                raise RuntimeError("Cross-session write in memory batch")
            yield
            return
        lock = self._locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[session_id] = lock
            while len(self._locks) > self._max_cached_sessions:
                oldest_key, oldest_lock = next(iter(self._locks.items()))
                if oldest_lock.locked():
                    break
                self._locks.pop(oldest_key, None)
        else:
            self._locks.move_to_end(session_id)
        # The writer connection is shared: a commit from B must not split A's undo transaction.
        async with lock, self._writer:
            try:
                yield
            except BaseException:
                await self._require_conn().rollback()
                raise

    @asynccontextmanager
    async def batch_write(self, session_id: str) -> AsyncIterator[None]:
        """Defer intermediate commits so multi-table post-turn updates commit atomically.

        Nested batches use a SAVEPOINT so a caught inner failure cannot commit partial inner writes.
        """
        async with self._lock_for(session_id):
            if self._batch_owner is asyncio.current_task():
                if session_id != self._batch_session:
                    raise RuntimeError("Cross-session write in memory batch")
                conn = self._require_conn()
                self._savepoint_seq += 1
                sp = f"sp_batch_{self._savepoint_seq}"
                await conn.execute(f"SAVEPOINT {sp}")
                try:
                    yield
                    await conn.execute(f"RELEASE SAVEPOINT {sp}")
                except BaseException:
                    await conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                    await conn.execute(f"RELEASE SAVEPOINT {sp}")
                    raise
                return
            conn = self._require_conn()
            await conn.execute("BEGIN IMMEDIATE")
            self._batch_owner = asyncio.current_task()
            self._batch_session = session_id
            try:
                yield
                await conn.commit()
            finally:
                self._batch_owner = None
                self._batch_session = None
                self._invalidate_vec_cache(None, session_id)

    async def _maybe_commit(self, session_id: str) -> None:
        if self._batch_owner is not asyncio.current_task():
            await self._require_conn().commit()

    @asynccontextmanager
    async def memory_turn(self, session_id: str, turn_index: int) -> AsyncIterator[None]:
        conn = self._require_conn()
        async with self._lock_for(session_id):
            await conn.execute("INSERT OR REPLACE INTO memory_writer VALUES (?, ?)", (session_id, turn_index))
            await conn.commit()
        try:
            yield
        finally:
            async with self._lock_for(session_id):
                await conn.execute("DELETE FROM memory_writer WHERE session_id=?", (session_id,))
                await conn.commit()

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteSessionStore not initialized. Call initialize() first.")
        return self._conn

    def _require_read_conn(self) -> aiosqlite.Connection:
        if self._batch_owner is asyncio.current_task():
            return self._require_conn()
        if self._read_conn is not None:
            return self._read_conn
        return self._require_conn()

    async def initialize(self) -> None:
        is_file = str(self._db_path) != ":memory:"
        if is_file:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(self._db_path))
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA foreign_keys = ON;")
        if self._wal_mode and is_file:
            await conn.execute("PRAGMA journal_mode = WAL;")
        if is_file:
            async with conn.execute("PRAGMA user_version") as ucur:
                urow = await ucur.fetchone()
            pre_version = int(urow[0]) if urow else 0
            if pre_version < _SCHEMA_VERSION:
                existing_tables = await conn.execute_fetchall(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='session_states'"
                )
                if existing_tables:
                    self.last_migration_backup = await asyncio.to_thread(
                        _online_backup_sync, self._db_path, self._db_path.parent / "backups"
                    )
                    logger.info("pre-v2 online DB backup created: %s", self.last_migration_backup)
        await conn.executescript(_SCHEMA_SQL)
        try:
            await _migrate_schema(conn)
        except BaseException:
            await conn.rollback()
            await conn.close()
            raise
        await conn.executescript(_journal_schema())
        self._vec_cache.clear()
        await conn.commit()
        self._conn = conn
        if is_file and self._wal_mode:
            rconn = await aiosqlite.connect(str(self._db_path))
            rconn.row_factory = aiosqlite.Row
            await rconn.execute("PRAGMA query_only = ON;")
            self._read_conn = rconn
        else:
            self._read_conn = None

    async def close(self) -> None:
        if self._read_conn is not None:
            await self._read_conn.close()
            self._read_conn = None
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def create_session(self, initial_state: CharacterState) -> SessionSummary:
        conn = self._require_conn()
        now_iso = utc_now().isoformat()
        sid = initial_state.session_id
        async with self._lock_for(sid):
            inserted = await conn.execute(
                "INSERT OR IGNORE INTO sessions(session_id, character_id, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (sid, initial_state.character_id, now_iso, now_iso),
            )
            if not inserted.rowcount:
                raise SessionConflictError("会话 ID 已存在")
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
            await self._maybe_commit(sid)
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
            await conn.execute("DELETE FROM user_profile_slots WHERE session_id = ?", (session_id,))
            await conn.execute("DELETE FROM milestones WHERE session_id = ?", (session_id,))
            await conn.execute("DELETE FROM episodic_memories WHERE session_id = ?", (session_id,))
            await conn.execute("DELETE FROM episodic_fts WHERE session_id = ?", (session_id,))
            cur = await conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            await self._maybe_commit(session_id)
            deleted = cur.rowcount > 0
        if deleted:
            self._locks.pop(session_id, None)
            self._invalidate_vec_cache(None, session_id)
        return deleted

    async def get_state(self, session_id: str) -> CharacterState:
        conn = self._require_read_conn()
        async with conn.execute(
            "SELECT * FROM session_states WHERE session_id = ?", (session_id,)
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            raise SessionNotFoundError(f"Session '{session_id}' not found.")
        return _row_to_state(row)

    async def update_state_columns(
        self,
        session_id: str,
        fields: dict[str, Any],
        *,
        expected_min_source_turn: int | None = None,
    ) -> CharacterState:
        async with self._lock_for(session_id):
            await self._write_state(
                session_id, fields, expected_min_source_turn=expected_min_source_turn
            )
            await self._maybe_commit(session_id)
        async with self._require_conn().execute(
            "SELECT * FROM session_states WHERE session_id = ?", (session_id,)
        ) as cur:
            row = await cur.fetchone()
        if row is not None:
            return _row_to_state(row)
        raise SessionNotFoundError(f"Session '{session_id}' not found.")

    async def _write_state(
        self,
        session_id: str,
        fields: dict[str, Any],
        *,
        expected_min_source_turn: int | None = None,
    ) -> bool:
        conn = self._require_conn()
        work = dict(fields)
        where_extra = ""
        if expected_min_source_turn is not None:
            work["state_source_turn"] = max(
                int(work.get("state_source_turn", 0)), expected_min_source_turn
            )
            where_extra = " AND state_source_turn <= ?"
        set_clauses: list[str] = ["state_version = state_version + 1", "updated_at = ?"]
        now_iso = utc_now().isoformat()
        params: list[Any] = [now_iso]
        for key, value in work.items():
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
        if len(set_clauses) == 2:
            return True
        params.append(session_id)
        if where_extra:
            params.append(expected_min_source_turn)
        sql = f"UPDATE session_states SET {', '.join(set_clauses)} WHERE session_id = ?{where_extra}"
        cur = await conn.execute(sql, params)
        if cur.rowcount == 0:
            rows = await conn.execute_fetchall(
                "SELECT 1 FROM session_states WHERE session_id = ?", (session_id,)
            )
            if not rows:
                raise SessionNotFoundError(f"Session '{session_id}' not found.")
            return False
        await conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now_iso, session_id)
        )
        return True

    async def get_messages(
        self, session_id: str, *, from_turn: int = 0
    ) -> list[TurnMessage]:
        conn = self._require_read_conn()
        async with conn.execute(
            """
            SELECT turn_index, role, content, aborted, created_at, speaker_id
            FROM messages
            WHERE session_id = ? AND turn_index >= ?
            ORDER BY turn_index ASC, id ASC
            """,
            (session_id, from_turn),
        ) as cur:
            rows = await cur.fetchall()
        return [
            TurnMessage(
                speaker_id=r["speaker_id"],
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
        async with self._lock_for(session_id):
            await self._insert_messages(session_id, turn_index, user_content, assistant_content, aborted)
            await self._maybe_commit(session_id)

    async def _insert_messages(self, sid: str, turn: int, user: str, assistant: str, aborted: bool,
                               speaker_id: str = "default") -> None:
        now = utc_now().isoformat()
        await self._require_conn().executemany(
            "INSERT INTO messages(session_id, turn_index, role, content, aborted, created_at, speaker_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(sid, turn, role, text, int(aborted), now, speaker_id)
             for role, text in (("user", user), ("assistant", assistant))],
        )

    async def save_trace(self, trace: TurnTrace) -> None:
        async with self._lock_for(trace.session_id):
            await self._insert_trace(trace)
            await self._maybe_commit(trace.session_id)

    async def _insert_trace(self, trace: TurnTrace) -> None:
        await self._require_conn().execute(
            "INSERT INTO turn_traces(trace_id, session_id, turn_index, execution_path, aborted, trace_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (trace.trace_id, trace.session_id, trace.turn_index, trace.execution_path,
             int(trace.aborted), trace.model_dump_json(), trace.timestamp.isoformat()),
        )

    async def commit_turn(
        self,
        trace: TurnTrace,
        assistant_content: str,
        sync_fields: dict[str, Any],
        *,
        base_snapshot: dict[str, Any] | None = None,
    ) -> None:
        """Commit turn atomically with optimistic turn check and optional base-snapshot merge.

        When base_snapshot is given, fields that a background async analyzer changed since the
        turn started (mood, next_turn_anchor) are not overwritten with stale values.
        """
        async with self._lock_for(trace.session_id):
            conn = self._require_conn()
            cur = await conn.execute(
                "SELECT turn_count, mood, next_turn_anchor FROM session_states WHERE session_id = ?",
                (trace.session_id,),
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                raise SessionNotFoundError(f"Session '{trace.session_id}' not found.")
            if int(row["turn_count"]) != trace.turn_index - 1:
                raise SessionConflictError(
                    f"轮次冲突：当前 turn_count={row['turn_count']}，拒绝提交 turn_index={trace.turn_index}"
                )
            fields = dict(sync_fields)
            if base_snapshot is not None:
                if "mood" in fields and row["mood"] != base_snapshot.get("mood"):
                    fields.pop("mood", None)
                anchor_touched = (
                    "next_turn_anchor" in fields or "next_turn_anchor_for_turn" in fields
                )
                if anchor_touched and row["next_turn_anchor"] != base_snapshot.get("next_turn_anchor"):
                    fields.pop("next_turn_anchor", None)
                    fields.pop("next_turn_anchor_for_turn", None)
            # Preserve the original payload only in the trace for replay, never in frozen dialogue.
            await self._insert_messages(trace.session_id, trace.turn_index, without_image_research(trace.user_input),
                                        assistant_content, trace.aborted,
                                        trace.group_context.memory_owner if trace.group_context else "default")
            await self._write_state(trace.session_id, fields)
            await self._insert_trace(trace)
            await self._save_state_checkpoint_row(conn, trace.session_id, trace.turn_index)
            await self._maybe_commit(trace.session_id)

    async def get_traces(
        self,
        session_id: str,
        *,
        execution_path: str | None = None,
        limit: int = 50,
    ) -> list[TurnTrace]:
        conn = self._require_read_conn()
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
        conn = self._require_read_conn()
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

    async def _save_state_checkpoint_row(
        self, conn: aiosqlite.Connection, session_id: str, turn_index: int
    ) -> None:
        async with conn.execute(
            "SELECT * FROM session_states WHERE session_id = ?", (session_id,)
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return
        st = _row_to_state(row)
        st.turn_count = turn_index
        await conn.execute(
            "INSERT OR REPLACE INTO state_checkpoints(session_id, turn_index, state_json, updated_at) "
            "VALUES (?, ?, ?, ?)",
            (session_id, turn_index, st.model_dump_json(), utc_now().isoformat()),
        )

    async def record_gate(self, session_id: str, turn_index: int, gate: dict[str, Any]) -> None:
        """Join the existing analysis batch. Do not replace other trace fields."""
        async with self._lock_for(session_id):
            await self._require_conn().execute(
                "UPDATE turn_traces SET trace_json=json_set(trace_json, '$.state_gate', json(?)) "
                "WHERE session_id=? AND turn_index=? AND aborted=0",
                (json.dumps(gate, ensure_ascii=False, allow_nan=False), session_id, turn_index),
            )
            await self._maybe_commit(session_id)

    async def save_state_checkpoint(self, session_id: str, turn_index: int) -> None:
        async with self._lock_for(session_id):
            await self._save_state_checkpoint_row(self._require_conn(), session_id, turn_index)
            await self._maybe_commit(session_id)

    async def get_recent_messages(self, session_id: str, limit: int = 20) -> list[TurnMessage]:
        conn = self._require_read_conn()
        rows = await conn.execute_fetchall(
            """
            SELECT turn_index, role, content, aborted, created_at, speaker_id
            FROM (SELECT * FROM messages WHERE session_id=? ORDER BY turn_index DESC, id DESC LIMIT ?)
            ORDER BY turn_index ASC, id ASC
            """,
            (session_id, limit),
        )
        return [
            TurnMessage(
                speaker_id=r["speaker_id"],
                turn_index=r["turn_index"],
                role=r["role"],
                content=r["content"],
                aborted=bool(r["aborted"]),
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in rows
        ]

    async def increment_metric(self, key: str, delta: int = 1) -> int:
        conn = self._require_conn()
        in_batch = self._batch_owner is asyncio.current_task()
        if in_batch:
            await conn.execute(
                "INSERT INTO metric_counters(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = value + excluded.value",
                (key, delta),
            )
        else:
            async with self._writer:
                await conn.execute(
                    "INSERT INTO metric_counters(key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = value + excluded.value",
                    (key, delta),
                )
                await conn.commit()
        rows = list(await conn.execute_fetchall("SELECT value FROM metric_counters WHERE key=?", (key,)))
        return int(rows[0][0]) if rows else 0

    async def get_metric(self, key: str) -> int:
        conn = self._require_conn() if self._batch_owner is asyncio.current_task() else self._require_read_conn()
        rows = list(await conn.execute_fetchall("SELECT value FROM metric_counters WHERE key=?", (key,)))
        return int(rows[0][0]) if rows else 0

    @property
    def db_file_path(self) -> Path | None:
        return None if str(self._db_path) == ":memory:" else self._db_path

    async def _undo_memory(self, session_id: str, target_turn: int) -> None:
        conn = self._require_conn()
        rows = await conn.execute_fetchall(
            "SELECT * FROM memory_undo WHERE session_id=? AND turn_index>? ORDER BY seq DESC",
            (session_id, target_turn),
        )
        for row in rows:
            table = row["kind"]
            if table == "user_profile_slots_delete":
                vals = json.loads(row["previous"])
                char_id, spk_id, scope, val, conf, src_turn, sup, upd_at = vals[:8]
                imp = vals[8] if len(vals) > 8 else 0.5
                ckey = (vals[9] if len(vals) > 9 else None) or row["item"]
                uturn = vals[10] if len(vals) > 10 else src_turn
                pinn = vals[11] if len(vals) > 11 else 0
                await conn.execute(
                    """
                    INSERT OR REPLACE INTO user_profile_slots(
                        character_id, session_id, speaker_id, scope, key, value,
                        confidence, source_turn, supersedes, updated_at,
                        importance, canonical_key, updated_source_turn, pinned
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (char_id, session_id, spk_id or "default", scope, row["item"], val, conf, src_turn, sup, upd_at,
                     imp, ckey, uturn, pinn),
                )
                continue
            key, fields = _JOURNAL_FIELDS[table]
            where = f"WHERE session_id=? AND {key}=? AND scope='session'"
            args: tuple[Any, ...] = (session_id, row["item"])
            if table == "user_profile_slots":
                item = row["item"]
                owner, slot = json.loads(item) if item.startswith("[") else ("default", item)
                where += " AND speaker_id=?"
                args = (session_id, slot, owner)
            if row["previous"] is None:
                await conn.execute(f"DELETE FROM {table} {where}", args)
                if table == "episodic_memories":
                    await conn.execute(
                        "DELETE FROM episodic_fts WHERE session_id=? AND memory_id=?", args
                    )
            else:
                prev_vals = json.loads(row["previous"])
                field_list = fields.split(",")[:len(prev_vals)]
                setters = ",".join(f"{field}=?" for field in field_list)
                await conn.execute(f"UPDATE {table} SET {setters} {where}",
                                   (*prev_vals, *args))
                if table == "episodic_memories" and prev_vals[2] == "active":
                    async with conn.execute(
                        "SELECT id, character_id, session_id, content, entities_json FROM episodic_memories WHERE id=?",
                        (row["item"],),
                    ) as mcur:
                        mrow = await mcur.fetchone()
                    if mrow is not None:
                        await conn.execute(
                            "DELETE FROM episodic_fts WHERE session_id=? AND memory_id=?", args
                        )
                        ents = json.loads(mrow["entities_json"])
                        fts_body = " ".join(
                            self._segment_text(
                                mrow["character_id"],
                                f"{mrow['content']} {' '.join(ents)}",
                                filter_stopwords=False,
                            )
                        )
                        await conn.execute(
                            "INSERT INTO episodic_fts(memory_id, character_id, session_id, body) VALUES (?, ?, ?, ?)",
                            (mrow["id"], mrow["character_id"], mrow["session_id"], fts_body),
                        )
        await conn.execute("DELETE FROM memory_undo WHERE session_id=? AND turn_index>?",
                           (session_id, target_turn))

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
            current = await self.get_state(session_id)
            if not 0 <= target_turn <= current.turn_count:
                raise ValueError("目标轮次超出当前会话范围")
            await self._undo_memory(session_id, target_turn)
            await conn.execute(
                "DELETE FROM messages WHERE session_id = ? AND turn_index > ?",
                (session_id, target_turn),
            )
            await conn.execute(
                "DELETE FROM turn_traces WHERE session_id = ? AND turn_index > ?",
                (session_id, target_turn),
            )
            base_state: CharacterState | None = None
            cp_rows = list(await conn.execute_fetchall(
                "SELECT state_json FROM state_checkpoints WHERE session_id=? AND turn_index<=? "
                "ORDER BY turn_index DESC LIMIT 1",
                (session_id, target_turn),
            ))
            if cp_rows:
                base_state = CharacterState.model_validate_json(cp_rows[0]["state_json"])
            elif restored_state is not None:
                base_state = restored_state

            if base_state is not None:
                anchor_text = base_state.next_turn_anchor
                anchor_for = base_state.next_turn_anchor_for_turn
                if anchor_for is not None and anchor_for <= target_turn:
                    anchor_text, anchor_for = "", None
                elif anchor_for is None and cp_rows and int(json.loads(cp_rows[0]["state_json"])["turn_count"]) != target_turn:
                    anchor_text, anchor_for = "", None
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
                        state_source_turn = ?,
                        updated_at = ?
                    WHERE session_id = ?
                    """,
                    (
                        min(base_state.active_window_start_turn, target_turn),
                        base_state.mood,
                        base_state.expression,
                        base_state.affection,
                        base_state.relationship_stage,
                        json.dumps(base_state.scene.model_dump(mode="json"), ensure_ascii=False),
                        target_turn,
                        base_state.rolling_summary,
                        anchor_text,
                        anchor_for,
                        json.dumps(base_state.custom_flags, ensure_ascii=False),
                        base_state.last_interaction_at.isoformat() if base_state.last_interaction_at else None,
                        json.dumps(base_state.affection_gate_meta.model_dump(mode="json"), ensure_ascii=False),
                        min(base_state.state_source_turn, target_turn),
                        now_iso,
                        session_id,
                    ),
                )
            elif restored_state is not None:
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
            await conn.execute(
                "DELETE FROM state_checkpoints WHERE session_id=? AND turn_index>?",
                (session_id, target_turn),
            )
            await self._maybe_commit(session_id)
        self._invalidate_vec_cache(None, session_id)
        return await self.get_state(session_id)

    # ---- MemoryStoreProtocol (Phase 2) ----

    def _invalidate_vec_cache(self, character_id: str | None, session_id: str) -> None:
        self._cache_epoch += 1
        if not session_id:
            for k in list(self._vec_cache):
                if character_id is None or k[0] == character_id:
                    self._vec_cache.pop(k)
        elif character_id is not None:
            self._vec_cache.pop((character_id, session_id), None)
        else:
            for k in [k for k in self._vec_cache if k[1] == session_id]:
                self._vec_cache.pop(k, None)

    def _segment_text(self, character_id: str, text: str, *, filter_stopwords: bool) -> list[str]:
        if self._tokenizer is not None:
            return self._tokenizer.segment_for_fts(
                character_id, text, filter_stopwords=filter_stopwords
            )
        return [tok.strip().lower() for tok in text.split() if tok.strip()]

    async def upsert_profile_slot(self, slot: UserProfileSlot) -> UserProfileSlot:
        conn = self._require_conn()
        sid = "" if slot.scope == "character_global" else slot.session_id or ""
        now_iso = utc_now().isoformat()
        supersedes: str | None = None
        importance = slot.importance
        canonical_key = slot.canonical_key or slot.key
        updated_source_turn = slot.updated_source_turn or slot.source_turn
        skipped_stale = False
        async with self._lock_for(sid):
            async with conn.execute(
                """
                SELECT value, supersedes, importance, updated_source_turn, pinned
                FROM user_profile_slots
                WHERE character_id = ? AND session_id = ? AND speaker_id = ? AND key = ?
                """,
                (slot.character_id, sid, slot.speaker_id, canonical_key),
            ) as cur:
                existing = await cur.fetchone()
            pinned_val = 1 if slot.pinned else 0
            if existing is not None:
                pinned_val = max(pinned_val, int(existing["pinned"]))
                importance = max(importance, float(existing["importance"]))
                if int(existing["updated_source_turn"]) > slot.source_turn and slot.source_turn > 0:
                    skipped_stale = True
                else:
                    supersedes = existing["value"] if existing["value"] != slot.value else existing["supersedes"]
            if not skipped_stale:
                await conn.execute(
                    """
                    INSERT INTO user_profile_slots(
                        character_id, session_id, speaker_id, scope, key, value, confidence,
                        source_turn, supersedes, updated_at,
                        importance, canonical_key, updated_source_turn, pinned
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(character_id, session_id, speaker_id, key) DO UPDATE SET
                        value = excluded.value,
                        confidence = excluded.confidence,
                        source_turn = excluded.source_turn,
                        supersedes = excluded.supersedes,
                        updated_at = excluded.updated_at,
                        importance = excluded.importance,
                        canonical_key = excluded.canonical_key,
                        updated_source_turn = excluded.updated_source_turn,
                        pinned = excluded.pinned
                    """,
                    (
                        slot.character_id,
                        sid,
                        slot.speaker_id,
                        slot.scope,
                        canonical_key,
                        slot.value,
                        slot.confidence,
                        slot.source_turn,
                        supersedes,
                        now_iso,
                        importance,
                        canonical_key,
                        updated_source_turn,
                        pinned_val,
                    ),
                )
                await self._maybe_commit(sid)
        if skipped_stale and existing is not None:
            return slot.model_copy(update={"value": existing["value"], "supersedes": existing["supersedes"]})
        return slot.model_copy(
            update={
                "key": canonical_key,
                "canonical_key": canonical_key,
                "supersedes": supersedes,
                "importance": importance,
                "updated_source_turn": updated_source_turn,
                "pinned": bool(pinned_val),
                "updated_at": datetime.fromisoformat(now_iso),
            }
        )

    async def evict_lowest_profile_slot(
        self,
        character_id: str,
        session_id: str,
        *,
        speaker_id: str = "default",
        pinned_keys: list[str] | None = None,
        source_turn: int = 0,
    ) -> dict[str, Any] | None:
        conn = self._require_conn()
        pinned_set = set(pinned_keys or [])
        async with self._lock_for(session_id):
            rows = await conn.execute_fetchall(
                """
                SELECT key, value, importance, updated_at, source_turn, pinned
                FROM user_profile_slots
                WHERE character_id=? AND session_id=? AND speaker_id=? AND scope='session' AND pinned=0
                """,
                (character_id, session_id, speaker_id),
            )
            rows = list(rows)
            candidates = [r for r in rows if r["key"] not in pinned_set]
            if not candidates:
                return None
            candidates.sort(key=lambda r: (float(r["importance"]), str(r["updated_at"]), int(r["source_turn"])))
            victim = candidates[0]
            # If outside memory_turn, journal the delete explicitly so rollback can restore it.
            mw = list(await conn.execute_fetchall(
                "SELECT 1 FROM memory_writer WHERE session_id=?", (session_id,)
            ))
            if not mw:
                # Use full row columns for exact restore fidelity
                full_rows = list(await conn.execute_fetchall(
                    "SELECT * FROM user_profile_slots WHERE character_id=? AND session_id=? AND speaker_id=? AND key=?",
                    (character_id, session_id, speaker_id, victim["key"]),
                ))
                full = full_rows[0]
                prev_json = json.dumps([
                    full["character_id"], full["speaker_id"], full["scope"], full["value"],
                    full["confidence"], full["source_turn"], full["supersedes"], full["updated_at"],
                    full["importance"], full["canonical_key"], full["updated_source_turn"], full["pinned"],
                ], ensure_ascii=False)
                await conn.execute(
                    "INSERT INTO memory_undo(session_id, turn_index, kind, item, previous) VALUES (?,?,?,?,?)",
                    (session_id, source_turn, "user_profile_slots_delete", victim["key"], prev_json),
                )
            await conn.execute(
                "DELETE FROM user_profile_slots WHERE character_id=? AND session_id=? AND speaker_id=? AND key=? AND scope='session'",
                (character_id, session_id, speaker_id, victim["key"]),
            )
            await self._maybe_commit(session_id)
        return {"key": victim["key"], "value": victim["value"], "importance": victim["importance"]}

    async def list_profile_slots(
        self, character_id: str, session_id: str, *, speaker_id: str | None = None
    ) -> list[UserProfileSlot]:
        conn = self._require_read_conn()
        if speaker_id is not None:
            sql = """
                SELECT * FROM user_profile_slots
                WHERE character_id = ? AND (session_id = ? OR scope = 'character_global')
                  AND (speaker_id = ? OR scope='character_global')
                ORDER BY updated_at DESC
            """
            params: tuple[Any, ...] = (character_id, session_id, speaker_id)
        else:
            sql = """
                SELECT * FROM user_profile_slots
                WHERE character_id = ? AND (session_id = ? OR scope = 'character_global')
                ORDER BY updated_at DESC
            """
            params = (character_id, session_id)
        async with conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [
            UserProfileSlot(
                character_id=r["character_id"],
                session_id=r["session_id"] or None,
                speaker_id=r["speaker_id"] if "speaker_id" in r.keys() else "",
                scope=r["scope"],
                key=r["key"],
                value=r["value"],
                confidence=r["confidence"],
                source_turn=r["source_turn"],
                supersedes=r["supersedes"],
                importance=r["importance"] if "importance" in r.keys() else 0.5,
                canonical_key=(r["canonical_key"] if "canonical_key" in r.keys() else None) or r["key"],
                updated_source_turn=(r["updated_source_turn"] if "updated_source_turn" in r.keys() else r["source_turn"]),
                pinned=bool(r["pinned"]) if "pinned" in r.keys() else False,
                updated_at=datetime.fromisoformat(r["updated_at"]),
            )
            for r in rows
        ]

    async def add_milestone(self, milestone: Milestone, *, max_pinned: int = 6) -> Milestone:
        conn = self._require_conn()
        sid = "" if milestone.scope == "character_global" else milestone.session_id or ""
        async with self._lock_for(sid):
            await conn.execute(
                """
                INSERT INTO milestones(
                    id, character_id, session_id, scope, title, summary,
                    trigger_turn, pinned, created_at, speaker_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    milestone.id,
                    milestone.character_id,
                    sid,
                    milestone.scope,
                    milestone.title,
                    milestone.summary,
                    milestone.trigger_turn,
                    1 if milestone.pinned else 0,
                    milestone.created_at.isoformat(),
                    milestone.speaker_id,
                ),
            )
            # Keep at most max_pinned newest milestones pinned
            await conn.execute(
                """
                UPDATE milestones SET pinned = 0
                WHERE character_id = ? AND session_id = ? AND speaker_id=? AND pinned=1 AND id NOT IN (
                    SELECT id FROM milestones
                    WHERE character_id = ? AND session_id = ? AND speaker_id=?
                    ORDER BY created_at DESC LIMIT ?
                )
                """,
                (milestone.character_id, sid, milestone.speaker_id,
                 milestone.character_id, sid, milestone.speaker_id, max_pinned),
            )
            await self._maybe_commit(sid)
        return milestone

    async def delete_profile_slot(
        self, character_id: str, session_id: str, key: str, *, speaker_id: str = "default"
    ) -> bool:
        conn = self._require_conn()
        async with self._lock_for(session_id):
            cur = await conn.execute(
                "DELETE FROM user_profile_slots WHERE character_id = ? AND session_id = ? AND speaker_id = ? AND key = ? AND scope = 'session'",
                (character_id, session_id, speaker_id, key),
            )
            await self._maybe_commit(session_id)
            return cur.rowcount > 0

    async def deactivate_episodic_memories(
        self, character_id: str, session_id: str, query_text: str, *, speaker_id: str = "default"
    ) -> int:
        needle = query_text.strip()
        if not needle:
            return 0
        conn = self._require_conn()
        tokens = [
            t.replace('"', "")
            for t in self._segment_text(character_id, needle, filter_stopwords=True)
            if len(t.replace('"', "")) >= 2
        ]
        async with self._lock_for(session_id):
            async with conn.execute(
                """
                SELECT id, content FROM episodic_memories
                WHERE character_id = ? AND session_id = ? AND speaker_id = ? AND scope = 'session' AND status = 'active'
                """,
                (character_id, session_id, speaker_id),
            ) as cur:
                rows = await cur.fetchall()
            matched_ids: set[str] = set()
            for r in rows:
                content = str(r["content"])
                if needle in content or (tokens and all(tok in content for tok in tokens[:2])):
                    matched_ids.add(str(r["id"]))
            if not matched_ids:
                return 0
            placeholders = ",".join("?" for _ in matched_ids)
            ids_tuple = tuple(matched_ids)
            await conn.execute(
                f"UPDATE episodic_memories SET status = 'forgotten' WHERE id IN ({placeholders}) AND scope = 'session'",
                ids_tuple,
            )
            await conn.execute(
                f"DELETE FROM episodic_fts WHERE memory_id IN ({placeholders}) AND session_id = ?",
                (*ids_tuple, session_id),
            )
            await self._maybe_commit(session_id)
        self._invalidate_vec_cache(character_id, session_id)
        return len(matched_ids)

    async def list_milestones(self, character_id: str, session_id: str, *,
                              speaker_id: str | None = None) -> list[Milestone]:
        conn = self._require_read_conn()
        async with conn.execute(
            """
            SELECT * FROM milestones
            WHERE character_id = ? AND (session_id = ? OR scope = 'character_global')
            AND (? IS NULL OR speaker_id=? OR scope='character_global')
            ORDER BY pinned DESC, created_at DESC
            """,
            (character_id, session_id, speaker_id, speaker_id),
        ) as cur:
            rows = await cur.fetchall()
        return [
            Milestone(
                speaker_id=r["speaker_id"],
                id=r["id"],
                character_id=r["character_id"],
                session_id=r["session_id"] or None,
                scope=r["scope"],
                title=r["title"],
                summary=r["summary"],
                trigger_turn=r["trigger_turn"],
                pinned=bool(r["pinned"]),
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in rows
        ]

    async def add_episodic_memory(
        self, memory: EpisodicMemory, embedding: list[float]
    ) -> EpisodicMemory:
        conn = self._require_conn()
        sid = "" if memory.scope == "character_global" else memory.session_id or ""
        blob = _vec_to_blob(embedding)
        fts_body = " ".join(
            self._segment_text(
                memory.character_id,
                f"{memory.content} {' '.join(memory.entities)}",
                filter_stopwords=False,
            )
        )
        async with self._lock_for(sid):
            await conn.execute(
                """
                INSERT INTO episodic_memories(
                    id, character_id, session_id, speaker_id, scope, content, category, source,
                    event_date, importance, mention_count, entities_json, status,
                    ttl_days, consolidated_into_id, superseded_by_id, source_turn,
                    embedding_blob, created_at, last_accessed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory.id,
                    memory.character_id,
                    sid,
                    memory.speaker_id,
                    memory.scope,
                    memory.content,
                    memory.category,
                    memory.source,
                    memory.event_date,
                    memory.importance,
                    memory.mention_count,
                    json.dumps(memory.entities, ensure_ascii=False),
                    memory.status,
                    memory.ttl_days,
                    memory.consolidated_into_id,
                    memory.superseded_by_id,
                    memory.source_turn,
                    blob,
                    memory.created_at.isoformat(),
                    memory.last_accessed_at.isoformat(),
                ),
            )
            if memory.status == "active" and not memory.superseded_by_id:
                await conn.execute(
                    "INSERT INTO episodic_fts(memory_id, character_id, session_id, body) VALUES (?, ?, ?, ?)",
                    (memory.id, memory.character_id, sid, fts_body),
                )
            await self._maybe_commit(sid)
        self._invalidate_vec_cache(memory.character_id, sid)
        return memory

    async def touch_episodic_memory(
        self, session_id: str, memory_id: str, *, now: datetime | None = None
    ) -> None:
        conn = self._require_conn()
        ts = (now or utc_now()).isoformat()
        async with self._lock_for(session_id):
            await conn.execute(
                """
                UPDATE episodic_memories
                SET mention_count = mention_count + 1, last_accessed_at = ?
                WHERE id = ? AND session_id = ? AND scope='session'
                """,
                (ts, memory_id, session_id),
            )
            await self._maybe_commit(session_id)
        self._invalidate_vec_cache(None, session_id)

    async def mark_episodic_superseded(
        self,
        character_id: str,
        session_id: str,
        old_ids: list[str],
        superseded_by_id: str,
        *,
        speaker_id: str | None = None,
    ) -> int:
        if not old_ids:
            return 0
        conn = self._require_conn()
        placeholders = ",".join("?" for _ in old_ids)
        async with self._lock_for(session_id):
            params: list[Any] = [superseded_by_id, character_id, *old_ids]
            spk_sql = ""
            if speaker_id is not None:
                spk_sql = " AND speaker_id=?"
                params.append(speaker_id)
            cur = await conn.execute(
                f"UPDATE episodic_memories SET status='superseded', superseded_by_id=? "
                f"WHERE character_id=? AND id IN ({placeholders}) AND status='active'{spk_sql}",
                tuple(params),
            )
            # FTS table has memory_id, character_id, session_id (no speaker_id column); delete by id only
            await conn.execute(
                f"DELETE FROM episodic_fts WHERE session_id=? AND memory_id IN ({placeholders})",
                (session_id, *old_ids),
            )
            await self._maybe_commit(session_id)
            n = int(cur.rowcount or 0)
        self._invalidate_vec_cache(character_id, session_id)
        return n

    async def list_episodic_memories(
        self,
        character_id: str,
        session_id: str,
        *,
        include_inactive: bool = False,
        speaker_id: str | None = None,
    ) -> list[EpisodicMemory]:
        conn = self._require_read_conn()
        if include_inactive:
            sql = """
                SELECT * FROM episodic_memories
                WHERE character_id = ? AND (session_id = ? OR scope = 'character_global')
                ORDER BY last_accessed_at DESC
            """
        else:
            sql = """
                SELECT * FROM episodic_memories
                WHERE character_id = ? AND (session_id = ? OR scope = 'character_global')
                  AND status = 'active' AND superseded_by_id IS NULL
                ORDER BY last_accessed_at DESC
            """
        async with conn.execute(sql, (character_id, session_id)) as cur:
            rows = await cur.fetchall()
        now = utc_now()
        return [m for m in map(_row_to_episodic, rows)
                if (include_inactive or not m.expired_at(now)) and
                (speaker_id is None or m.visible_to(speaker_id))]

    async def _load_vec_entries(
        self, character_id: str, session_id: str
    ) -> tuple[list[EpisodicMemory], np.ndarray[Any, np.dtype[np.float32]]]:
        key = (character_id, session_id)
        epoch = self._cache_epoch
        in_batch = self._batch_owner is asyncio.current_task()
        cached = None if in_batch else self._vec_cache.get(key)
        if cached is not None:
            self._vec_cache.move_to_end(key)
            return cached
        conn = self._require_read_conn()
        async with conn.execute(
            """
            SELECT * FROM episodic_memories
            WHERE character_id = ? AND (session_id = ? OR scope = 'character_global')
              AND status = 'active' AND superseded_by_id IS NULL
            """,
            (character_id, session_id),
        ) as cur:
            rows = await cur.fetchall()
        mems: list[EpisodicMemory] = []
        vecs: list[np.ndarray[Any, np.dtype[np.float32]]] = []
        for r in rows:
            mems.append(_row_to_episodic(r))
            vecs.append(_blob_to_vec(r["embedding_blob"]))
        if vecs:
            dim = vecs[0].shape[0]
            if all(v.shape[0] == dim for v in vecs):
                mat = np.vstack(vecs).astype(np.float32, copy=False)
            else:
                mat = np.zeros((0, 0), dtype=np.float32)
        else:
            mat = np.zeros((0, 0), dtype=np.float32)
        bundle = (mems, mat)
        if not in_batch and epoch == self._cache_epoch:
            self._vec_cache[key] = bundle
            while len(self._vec_cache) > self._max_cached_sessions:
                self._vec_cache.popitem(last=False)
        return bundle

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
    ) -> list[tuple[EpisodicMemory, float]]:
        mems, mat = await self._load_vec_entries(character_id, session_id)
        if not mems or mat.size == 0 or not query_vector:
            return []
        q = np.asarray(query_vector, dtype=np.float32)
        if q.shape[0] != mat.shape[1]:
            return []
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0:
            q = q / q_norm
        # Single vectorized BLAS matvec instead of Python dot-product loop
        sims = mat @ q
        current = now or utc_now()
        scored: list[tuple[EpisodicMemory, float]] = []
        for idx, mem in enumerate(mems):
            if mem.superseded_by_id or mem.expired_at(current) or not mem.visible_to(speaker_id):
                continue
            if private_only and (mem.scope != "session" or mem.speaker_id != speaker_id):
                continue
            scored.append((mem, float(sims[idx])))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    async def search_episodic_bm25(
        self,
        character_id: str,
        session_id: str,
        query_text: str,
        *,
        top_k: int = 10,
        now: datetime | None = None,
        speaker_id: str = "default",
    ) -> list[str]:
        tokens = self._segment_text(character_id, query_text, filter_stopwords=True)
        safe = [t.replace('"', "") for t in tokens if t.replace('"', "")]
        if not safe:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in safe)
        conn = self._require_read_conn()
        try:
            async with conn.execute(
                """
                SELECT f.memory_id
                FROM episodic_fts f
                JOIN episodic_memories m ON m.id = f.memory_id
                WHERE episodic_fts MATCH ?
                  AND f.character_id = ?
                  AND (f.session_id = ? OR m.scope = 'character_global')
                  AND (m.scope='character_global' OR m.speaker_id=? OR (m.speaker_id='*' AND ?!='default'))
                  AND m.status = 'active' AND m.superseded_by_id IS NULL
                  AND (m.ttl_days IS NULL OR julianday(m.created_at)+m.ttl_days > julianday(?))
                ORDER BY bm25(episodic_fts)
                LIMIT ?
                """,
                (fts_query, character_id, session_id, speaker_id, speaker_id, (now or utc_now()).isoformat(), top_k),
            ) as cur:
                rows = await cur.fetchall()
            return [str(r["memory_id"]) for r in rows]
        except Exception:
            return []

    async def expire_ttl_memories(
        self, session_id: str, *, now: datetime | None = None
    ) -> int:
        conn = self._require_conn()
        current = now or utc_now()
        async with conn.execute(
            """
            SELECT id, ttl_days, created_at FROM episodic_memories
            WHERE (session_id = ? OR scope='character_global') AND status = 'active' AND ttl_days IS NOT NULL
            """,
            (session_id,),
        ) as cur:
            rows = await cur.fetchall()
        expired_ids: list[str] = []
        for r in rows:
            created = datetime.fromisoformat(r["created_at"])
            if current >= created + timedelta(days=int(r["ttl_days"])):
                expired_ids.append(str(r["id"]))
        if not expired_ids:
            return 0
        placeholders = ",".join("?" for _ in expired_ids)
        async with self._lock_for(session_id):
            await conn.execute(
                f"UPDATE episodic_memories SET status = 'expired' WHERE id IN ({placeholders})",
                expired_ids,
            )
            await self._maybe_commit(session_id)
        self._invalidate_vec_cache(None, "")
        return len(expired_ids)

    async def consolidate_memories(
        self,
        character_id: str,
        session_id: str,
        *,
        min_cosine: float = 0.80,
    ) -> int:
        mems, mat = await self._load_vec_entries(character_id, session_id)
        keep_idx = [
            i for i, m in enumerate(mems) if m.scope == "session" and m.session_id == session_id
        ]
        if len(keep_idx) < 2 or mat.size == 0:
            return 0
        # Sort newest/highest-mention first so newer/stronger memories become canonical targets
        keep_idx.sort(
            key=lambda i: (mems[i].mention_count, mems[i].last_accessed_at),
            reverse=True,
        )
        sub_mat = mat[keep_idx]
        sim_mat = sub_mat @ sub_mat.T
        merged_pairs: list[tuple[str, str]] = []  # (loser_id, target_id)
        removed: set[int] = set()
        n = len(keep_idx)
        for i in range(n):
            if i in removed:
                continue
            target_mem = mems[keep_idx[i]]
            for j in range(i + 1, n):
                if j in removed:
                    continue
                if mems[keep_idx[j]].speaker_id != target_mem.speaker_id:
                    continue
                if float(sim_mat[i, j]) >= min_cosine:
                    removed.add(j)
                    merged_pairs.append((mems[keep_idx[j]].id, target_mem.id))
        if not merged_pairs:
            return 0
        conn = self._require_conn()
        async with self._lock_for(session_id):
            for loser_id, target_id in merged_pairs:
                await conn.execute(
                    """
                    UPDATE episodic_memories
                    SET status = 'consolidated', consolidated_into_id = ?
                    WHERE id = ?
                    """,
                    (target_id, loser_id),
                )
                await conn.execute(
                    "UPDATE episodic_memories SET mention_count = mention_count + 1 WHERE id = ?",
                    (target_id,),
                )
            await self._maybe_commit(session_id)
        self._invalidate_vec_cache(character_id, session_id)
        return len(merged_pairs)

    async def delete_milestone(self, session_id: str, milestone_id: str) -> bool:
        conn = self._require_conn()
        async with self._lock_for(session_id):
            cur = await conn.execute(
                "DELETE FROM milestones WHERE id = ? AND session_id = ?",
                (milestone_id, session_id),
            )
            await conn.commit()
            return bool(cur.rowcount)

    async def update_episodic_memory(
        self,
        session_id: str,
        memory_id: str,
        *,
        content: str,
        category: str | None = None,
        event_date: str | None = None,
        importance: float | None = None,
        entities: list[str] | None = None,
        status: str | None = None,
        embedding: list[float] | None = None,
    ) -> EpisodicMemory | None:
        conn = self._require_conn()
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("Episodic memory content cannot be empty.")
        async with self._lock_for(session_id):
            async with conn.execute(
                "SELECT * FROM episodic_memories WHERE id = ? AND session_id = ?",
                (memory_id, session_id),
            ) as cur:
                row = await cur.fetchone()
            if row is None:
                return None
            existing = _row_to_episodic(row)
            new_category = category if category is not None else existing.category
            new_event_date = event_date if event_date is not None else existing.event_date
            new_importance = (
                min(1.0, max(0.0, float(importance)))
                if importance is not None
                else existing.importance
            )
            new_entities = entities if entities is not None else existing.entities
            new_status = status if status is not None else existing.status
            blob = _vec_to_blob(embedding) if embedding is not None else row["embedding_blob"]
            now_iso = utc_now().isoformat()
            fts_body = " ".join(
                self._segment_text(
                    existing.character_id,
                    f"{clean_content} {' '.join(new_entities)}",
                    filter_stopwords=False,
                )
            )
            await conn.execute(
                """
                UPDATE episodic_memories
                SET content = ?, category = ?, event_date = ?, importance = ?,
                    entities_json = ?, status = ?, embedding_blob = ?, last_accessed_at = ?
                WHERE id = ? AND session_id = ?
                """,
                (
                    clean_content,
                    new_category,
                    new_event_date,
                    new_importance,
                    json.dumps(new_entities, ensure_ascii=False),
                    new_status,
                    blob,
                    now_iso,
                    memory_id,
                    session_id,
                ),
            )
            await conn.execute(
                "DELETE FROM episodic_fts WHERE memory_id = ? AND session_id = ?",
                (memory_id, session_id),
            )
            await conn.execute(
                "INSERT INTO episodic_fts(memory_id, character_id, session_id, body) VALUES (?, ?, ?, ?)",
                (memory_id, existing.character_id, session_id, fts_body),
            )
            await conn.commit()
            async with conn.execute(
                "SELECT * FROM episodic_memories WHERE id = ? AND session_id = ?",
                (memory_id, session_id),
            ) as cur:
                updated_row = await cur.fetchone()
        self._invalidate_vec_cache(existing.character_id, session_id)
        return _row_to_episodic(updated_row) if updated_row is not None else None

    async def delete_episodic_memory(self, session_id: str, memory_id: str) -> bool:
        conn = self._require_conn()
        async with self._lock_for(session_id):
            cur = await conn.execute(
                "DELETE FROM episodic_memories WHERE id = ? AND session_id = ?",
                (memory_id, session_id),
            )
            await conn.execute(
                "DELETE FROM episodic_fts WHERE memory_id = ? AND session_id = ?",
                (memory_id, session_id),
            )
            await conn.commit()
            deleted = bool(cur.rowcount)
        if deleted:
            self._invalidate_vec_cache(None, session_id)
        return deleted

    async def get_trace_by_id(self, trace_id: str) -> TurnTrace | None:
        if not trace_id:
            return None
        conn = self._require_read_conn()
        async with conn.execute(
            "SELECT trace_json FROM turn_traces WHERE trace_id = ? LIMIT 1", (trace_id,)
        ) as cur:
            row = await cur.fetchone()
        return TurnTrace.model_validate_json(row["trace_json"]) if row is not None else None

    async def set_milestone_pinned(
        self, session_id: str, milestone_id: str, pinned: bool
    ) -> bool:
        conn = self._require_conn()
        async with self._lock_for(session_id):
            cur = await conn.execute(
                "UPDATE milestones SET pinned = ? WHERE session_id = ? AND id = ?",
                (1 if pinned else 0, session_id, milestone_id),
            )
            await self._maybe_commit(session_id)
            return cur.rowcount > 0

    async def selective_clear_session(
        self, session_id: str, scopes: set[str]
    ) -> None:
        """Selectively clear session data scopes under one session lock (no DDL)."""
        allowed = {"history", "episodic", "milestones", "profile", "flags"}
        bad = scopes - allowed
        if bad:
            raise ValueError(f"不支持的清理范围: {', '.join(sorted(bad))}")
        if not scopes:
            return
        conn = self._require_conn()
        async with self._lock_for(session_id):
            if "episodic" in scopes:
                await conn.execute(
                    "DELETE FROM episodic_memories WHERE session_id = ?", (session_id,)
                )
                await conn.execute(
                    "DELETE FROM episodic_fts WHERE session_id = ?", (session_id,)
                )
            if "milestones" in scopes:
                await conn.execute(
                    "DELETE FROM milestones WHERE session_id = ?", (session_id,)
                )
            if "profile" in scopes:
                await conn.execute(
                    "DELETE FROM user_profile_slots WHERE session_id = ? AND scope = 'session'",
                    (session_id,),
                )
            if "history" in scopes:
                await conn.execute(
                    "DELETE FROM messages WHERE session_id = ?", (session_id,)
                )
                await conn.execute(
                    "DELETE FROM turn_traces WHERE session_id = ?", (session_id,)
                )
                await conn.execute(
                    "DELETE FROM state_checkpoints WHERE session_id = ?", (session_id,)
                )
                await conn.execute(
                    "DELETE FROM memory_undo WHERE session_id = ?", (session_id,)
                )
            state_fields: dict[str, Any] = {}
            if "history" in scopes:
                state_fields.update({
                    "turn_count": 0,
                    "active_window_start_turn": 0,
                    "rolling_summary": "",
                    "next_turn_anchor": "",
                    "next_turn_anchor_for_turn": None,
                    "state_source_turn": 0,
                })
            if "flags" in scopes:
                state_fields["custom_flags"] = {}
            if state_fields:
                await self._write_state(session_id, state_fields)
            await self._maybe_commit(session_id)
        if "history" in scopes or "episodic" in scopes:
            self._invalidate_vec_cache(None, session_id)

    @staticmethod
    def _group_public_memory_from_row(row: aiosqlite.Row) -> GroupPublicMemory:
        return GroupPublicMemory(
            id=row["id"],
            character_id=row["character_id"],
            group_scope=row["group_scope"],
            content=row["content"],
            category=row["category"],
            confidence=float(row["confidence"]),
            keywords=list(json.loads(row["keywords_json"] or "[]")),
            source_message_ids=list(json.loads(row["source_message_ids_json"] or "[]")),
            source_speaker_ids=list(json.loads(row["source_speaker_ids_json"] or "[]")),
            mention_count=int(row["mention_count"]),
            active=bool(row["active"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            expires_at=(
                datetime.fromisoformat(row["expires_at"]) if row["expires_at"] else None
            ),
            dedup_key=row["dedup_key"],
        )

    async def upsert_group_public_memory(self, memory: GroupPublicMemory) -> GroupPublicMemory:
        if not memory.character_id.strip():
            raise ValueError("group public memory requires character_id")
        if not memory.group_scope.strip():
            raise ValueError("group public memory requires group_scope")
        if not memory.content.strip():
            raise ValueError("group public memory requires content")
        conn = self._require_conn()
        scope = memory.group_scope.strip()
        lock_key = f"group_public:{memory.character_id}:{scope}"
        dedup_key = (memory.dedup_key or " ".join(memory.content.split()).lower()).strip()
        async with self._lock_for(lock_key):
            cur = await conn.execute(
                "SELECT * FROM group_public_memories "
                "WHERE character_id = ? AND group_scope = ? AND dedup_key = ?",
                (memory.character_id, scope, dedup_key),
            )
            row = await cur.fetchone()
            now = memory.updated_at or utc_now()
            if row is not None:
                keywords = list(dict.fromkeys([
                    *json.loads(row["keywords_json"] or "[]"), *memory.keywords,
                ]))
                source_ids = list(dict.fromkeys([
                    *json.loads(row["source_message_ids_json"] or "[]"),
                    *memory.source_message_ids,
                ]))
                source_speakers = list(dict.fromkeys([
                    *json.loads(row["source_speaker_ids_json"] or "[]"),
                    *memory.source_speaker_ids,
                ]))
                item = GroupPublicMemory(
                    id=row["id"],
                    character_id=row["character_id"],
                    group_scope=row["group_scope"],
                    content=memory.content.strip(),
                    category=memory.category or row["category"],
                    confidence=max(float(row["confidence"]), float(memory.confidence)),
                    keywords=keywords,
                    source_message_ids=source_ids,
                    source_speaker_ids=source_speakers,
                    mention_count=int(row["mention_count"]) + max(1, memory.mention_count),
                    active=memory.active,
                    created_at=datetime.fromisoformat(row["created_at"]),
                    updated_at=now,
                    expires_at=memory.expires_at,
                    dedup_key=dedup_key,
                )
                await conn.execute(
                    """
                    UPDATE group_public_memories
                    SET content = ?, category = ?, confidence = ?, keywords_json = ?,
                        source_message_ids_json = ?, source_speaker_ids_json = ?,
                        mention_count = ?, active = ?, updated_at = ?, expires_at = ?
                    WHERE id = ?
                    """,
                    (
                        item.content,
                        item.category,
                        item.confidence,
                        json.dumps(item.keywords, ensure_ascii=False),
                        json.dumps(item.source_message_ids, ensure_ascii=False),
                        json.dumps(item.source_speaker_ids, ensure_ascii=False),
                        item.mention_count,
                        int(item.active),
                        item.updated_at.isoformat(),
                        item.expires_at.isoformat() if item.expires_at else None,
                        item.id,
                    ),
                )
            else:
                item = memory.model_copy(
                    update={
                        "id": memory.id or f"gpm_{uuid.uuid4().hex[:16]}",
                        "character_id": memory.character_id,
                        "group_scope": scope,
                        "content": memory.content.strip(),
                        "dedup_key": dedup_key,
                        "updated_at": now,
                    }
                )
                await conn.execute(
                    """
                    INSERT INTO group_public_memories(
                        id, character_id, group_scope, content, category, confidence,
                        keywords_json, source_message_ids_json, source_speaker_ids_json,
                        mention_count, active, created_at, updated_at, expires_at, dedup_key
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.id,
                        item.character_id,
                        item.group_scope,
                        item.content,
                        item.category,
                        item.confidence,
                        json.dumps(item.keywords, ensure_ascii=False),
                        json.dumps(item.source_message_ids, ensure_ascii=False),
                        json.dumps(item.source_speaker_ids, ensure_ascii=False),
                        item.mention_count,
                        int(item.active),
                        item.created_at.isoformat(),
                        item.updated_at.isoformat(),
                        item.expires_at.isoformat() if item.expires_at else None,
                        item.dedup_key,
                    ),
                )
            await self._maybe_commit(lock_key)
        return item

    async def list_group_public_memories(
        self,
        character_id: str,
        group_scope: str,
        *,
        now: datetime | None = None,
        include_inactive: bool = False,
        include_expired: bool = False,
    ) -> list[GroupPublicMemory]:
        if not character_id.strip() or not group_scope.strip():
            return []
        conn = self._require_read_conn()
        sql = (
            "SELECT * FROM group_public_memories "
            "WHERE character_id = ? AND group_scope = ?"
        )
        if not include_inactive:
            sql += " AND active = 1"
        cur = await conn.execute(sql, (character_id, group_scope.strip()))
        rows = await cur.fetchall()
        reference = now or utc_now()
        items = [self._group_public_memory_from_row(r) for r in rows]
        if not include_expired:
            items = [m for m in items if not m.is_expired(reference)]
        items.sort(key=lambda m: (m.confidence, m.updated_at), reverse=True)
        return items

    async def delete_group_public_memory(
        self, character_id: str, group_scope: str, memory_id: str
    ) -> bool:
        if not memory_id.strip():
            return False
        conn = self._require_conn()
        lock_key = f"group_public:{character_id}:{group_scope.strip()}"
        async with self._lock_for(lock_key):
            cur = await conn.execute(
                "DELETE FROM group_public_memories "
                "WHERE id = ? AND character_id = ? AND group_scope = ?",
                (memory_id, character_id, group_scope.strip()),
            )
            await self._maybe_commit(lock_key)
            return int(cur.rowcount or 0) > 0

    async def clear_group_public_memories(
        self, character_id: str, group_scope: str
    ) -> int:
        conn = self._require_conn()
        lock_key = f"group_public:{character_id}:{group_scope.strip()}"
        async with self._lock_for(lock_key):
            cur = await conn.execute(
                "DELETE FROM group_public_memories "
                "WHERE character_id = ? AND group_scope = ?",
                (character_id, group_scope.strip()),
            )
            await self._maybe_commit(lock_key)
            return int(cur.rowcount or 0)

    async def prune_group_public_memories(
        self,
        character_id: str,
        group_scope: str,
        *,
        max_items: int,
        now: datetime | None = None,
    ) -> int:
        conn = self._require_conn()
        scope = group_scope.strip()
        lock_key = f"group_public:{character_id}:{scope}"
        reference = now or utc_now()
        async with self._lock_for(lock_key):
            cur = await conn.execute(
                "DELETE FROM group_public_memories "
                "WHERE character_id = ? AND group_scope = ? "
                "AND expires_at IS NOT NULL AND expires_at <= ?",
                (character_id, scope, reference.isoformat()),
            )
            removed = int(cur.rowcount or 0)
            cur = await conn.execute(
                "SELECT id FROM group_public_memories "
                "WHERE character_id = ? AND group_scope = ? AND active = 1 "
                "ORDER BY confidence DESC, updated_at DESC",
                (character_id, scope),
            )
            ids = [r["id"] for r in await cur.fetchall()]
            keep = max(1, int(max_items))
            stale = ids[keep:]
            if stale:
                placeholders = ",".join("?" for _ in stale)
                cur = await conn.execute(
                    f"DELETE FROM group_public_memories WHERE id IN ({placeholders})",
                    tuple(stale),
                )
                removed += int(cur.rowcount or 0)
            await self._maybe_commit(lock_key)
        return removed

    async def create_online_backup(self, label: str = "manual") -> Path:
        db_path = self.db_file_path
        if db_path is None:
            raise ValueError("内存数据库不支持整库文件备份，请使用会话导出")
        import re as _re

        safe_label = _re.sub(r"[^A-Za-z0-9_-]+", "_", label.strip() or "manual")[:32] or "manual"
        backup_dir = db_path.parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        ts = utc_now().strftime("%Y%m%d_%H%M%S")
        target = backup_dir / f"{db_path.stem}_{safe_label}_{ts}.db"
        seq = 1
        while target.exists():
            target = backup_dir / f"{db_path.stem}_{safe_label}_{ts}_{seq}.db"
            seq += 1

        def _run() -> None:
            src = sqlite3.connect(str(db_path))
            dst = sqlite3.connect(str(target))
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()

        await asyncio.to_thread(_run)
        return target
