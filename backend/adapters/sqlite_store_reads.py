"""Read-only query mixin extracted from SQLiteSessionStore (B9a)."""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from datetime import datetime
from typing import TYPE_CHECKING, Any

import aiosqlite
import numpy as np

from backend.adapters import sqlite_group_sources as groups
from backend.engine.shared.errors import SessionNotFoundError
from backend.engine.shared.models import (
    CharacterState,
    EpisodicMemory,
    GroupPublicMemory,
    Milestone,
    SessionSummary,
    TurnMessage,
    TurnTrace,
    UserProfileSlot,
    utc_now,
)

logger = logging.getLogger(__name__)


class _SQLiteReadMixin:
    """Mixin holding read-only query methods for SQLiteSessionStore."""

    if TYPE_CHECKING:
        _batch_owner: asyncio.Task[Any] | None
        _cache_epoch: int
        _vec_cache: OrderedDict[
            tuple[str, str],
            tuple[list[EpisodicMemory], np.ndarray[Any, np.dtype[np.float32]]],
        ]
        _max_cached_sessions: int
        def _require_conn(self) -> aiosqlite.Connection: ...
        def _require_read_conn(self) -> aiosqlite.Connection: ...
        def _segment_text(self, character_id: str, text: str, *, filter_stopwords: bool) -> list[str]: ...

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

    async def get_state(self, session_id: str) -> CharacterState:
        from backend.adapters.sqlite_store import _row_to_state
        conn = self._require_read_conn()
        async with conn.execute(
            "SELECT * FROM session_states WHERE session_id = ?", (session_id,)
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            raise SessionNotFoundError(f"Session '{session_id}' not found.")
        return _row_to_state(row)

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

    async def get_metric(self, key: str) -> int:
        conn = self._require_conn() if self._batch_owner is asyncio.current_task() else self._require_read_conn()
        rows = list(await conn.execute_fetchall("SELECT value FROM metric_counters WHERE key=?", (key,)))
        return int(rows[0][0]) if rows else 0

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

    async def list_episodic_memories(
        self,
        character_id: str,
        session_id: str,
        *,
        include_inactive: bool = False,
        speaker_id: str | None = None,
    ) -> list[EpisodicMemory]:
        from backend.adapters.sqlite_store import _row_to_episodic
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
        from backend.adapters.sqlite_store import _blob_to_vec, _row_to_episodic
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

    async def get_trace_by_id(self, trace_id: str) -> TurnTrace | None:
        if not trace_id:
            return None
        conn = self._require_read_conn()
        async with conn.execute(
            "SELECT trace_json FROM turn_traces WHERE trace_id = ? LIMIT 1", (trace_id,)
        ) as cur:
            row = await cur.fetchone()
        return TurnTrace.model_validate_json(row["trace_json"]) if row is not None else None

    async def blocked_group_sources(self, character_id: str, group_scope: str, messages: list[str]) -> set[str]:
        return await groups.blocked(self._require_read_conn(), character_id, group_scope.strip(), messages)

    async def is_group_source_revoked(self, session_id: str, turn_index: int) -> bool:
        rows = await self._require_read_conn().execute_fetchall(
            "SELECT 1 FROM turn_traces WHERE session_id=? AND turn_index=? "
            "AND json_extract(trace_json,'$.rag_retrieval.retrieval_status.source_revoked')=1",
            (session_id, turn_index),
        )
        return bool(rows)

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
            "WHERE character_id = ? AND group_scope = ? AND category<>?"
        )
        if not include_inactive:
            sql += " AND active = 1"
        cur = await conn.execute(sql, (character_id, group_scope.strip(), groups.MASK))
        rows = await cur.fetchall()
        reference = now or utc_now()
        items = [groups.visible(r, reference, include_expired) for r in rows]
        if not include_inactive:
            items = [m for m in items if m.active]
        if not include_expired:
            items = [m for m in items if not m.is_expired(reference)]
        items.sort(key=lambda m: (m.confidence, m.updated_at), reverse=True)
        return items
