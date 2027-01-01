"""SQLite DDL schema constants for SQLiteSessionStore (user_version=2, frozen)."""

from __future__ import annotations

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
