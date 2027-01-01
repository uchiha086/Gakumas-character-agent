"""Memory, profile, milestone, and group-memory write mixin extracted from SQLiteSessionStore (B9b)."""

from __future__ import annotations

import json
import logging
from contextlib import AbstractAsyncContextManager
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import aiosqlite

from backend.adapters import sqlite_group_sources as groups
from backend.adapters.sqlite_codecs import _row_to_episodic, _vec_to_blob
from backend.engine.shared.models import (
    EpisodicMemory,
    GroupPublicMemory,
    Milestone,
    UserProfileSlot,
    utc_now,
)

logger = logging.getLogger(__name__)


class _SQLiteWriteMixin:
    """Mixin holding memory/profile/milestone/group-memory write methods for SQLiteSessionStore."""

    if TYPE_CHECKING:
        _memory_turn: Any
        def _require_conn(self) -> aiosqlite.Connection: ...
        def _require_read_conn(self) -> aiosqlite.Connection: ...
        def _lock_for(self, session_id: str) -> AbstractAsyncContextManager[None]: ...
        def _invalidate_vec_cache(self, character_id: str | None, session_id: str) -> None: ...
        def _segment_text(self, character_id: str, text: str, *, filter_stopwords: bool) -> list[str]: ...
        async def _maybe_commit(self, session_id: str) -> None: ...
        async def _write_state(
            self,
            session_id: str,
            fields: dict[str, Any],
            *,
            expected_min_source_turn: int | None = None,
        ) -> bool: ...
        async def _load_vec_entries(self, character_id: str, session_id: str) -> tuple[list[EpisodicMemory], Any]: ...
        async def get_state(self, session_id: str) -> Any: ...
        async def list_episodic_memories(self, character_id: str, session_id: str, *, include_inactive: bool = False, speaker_id: str | None = None) -> list[EpisodicMemory]: ...
        async def list_group_public_memories(
            self,
            character_id: str,
            group_scope: str,
            *,
            now: datetime | None = None,
            include_inactive: bool = False,
            include_expired: bool = False,
        ) -> list[GroupPublicMemory]: ...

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

    async def expire_ttl_memories(
        self, session_id: str, *, now: datetime | None = None
    ) -> int:
        read_conn = self._require_read_conn()
        current = now or utc_now()
        async with read_conn.execute(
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
        conn = self._require_conn()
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
            await self._maybe_commit(session_id)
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
            if new_status == "active":
                await conn.execute(
                    "INSERT INTO episodic_fts(memory_id, character_id, session_id, body) VALUES (?, ?, ?, ?)",
                    (memory_id, existing.character_id, session_id, fts_body),
                )
            await self._maybe_commit(session_id)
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
            await self._maybe_commit(session_id)
            deleted = bool(cur.rowcount)
        if deleted:
            self._invalidate_vec_cache(None, session_id)
        return deleted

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

    async def commit_public_delivery(
        self, session: str, turn: int, key: str, batch: list[GroupPublicMemory], limit: int, now: datetime,
    ) -> list[GroupPublicMemory]:
        """Commit all candidates and the phase marker together. No LLM work inside this lock."""
        async with self._lock_for(session):
            conn = self._require_conn()
            result = await conn.execute(
                """UPDATE turn_traces SET trace_json=json_set(trace_json, '$.delivery_phases', json('["public"]'))
                   WHERE session_id=? AND turn_index=? AND json_extract(trace_json,'$.delivery_key')=?
                   AND json_array_length(trace_json,'$.delivery_phases')=0""", (session, turn, key))
            if not result.rowcount:
                await self._maybe_commit(session)
                return []
            items = [await groups.upsert(conn, m) for m in batch]
            if batch:
                await groups.prune(conn, batch[0].character_id, batch[0].group_scope, now, limit)
            await self._maybe_commit(session)
            return [m for m in items if m.active]

    async def upsert_group_public_memory(self, memory: GroupPublicMemory) -> GroupPublicMemory:
        key = f"group_public:{memory.character_id}:{memory.group_scope.strip()}"
        async with self._lock_for(key):
            saved = await groups.upsert(self._require_conn(), memory)
            await self._maybe_commit(key)
            return saved

    async def revoke_group_source(
        self, character_id: str, group_scope: str, message_id: str, *,
        actor: str = "", admin: bool = False,
    ) -> int:
        cid, scope, mid = character_id.strip(), group_scope.strip(), message_id.strip()
        key = f"group_public:{cid}:{scope}"
        async with self._lock_for(key):
            count = await groups.revoke(self._require_conn(), cid, scope, {mid}, actor=actor, admin=admin)
            affected = await groups.hide_source_history(self._require_conn(), cid, scope, mid)
            await self._maybe_commit(key)
            for sid in affected:
                self._invalidate_vec_cache(cid, sid)
            return count

    async def delete_group_public_memory(self, character_id: str, group_scope: str, memory_id: str) -> bool:
        if not memory_id.strip():
            return False
        key = f"group_public:{character_id}:{group_scope.strip()}"
        async with self._lock_for(key):
            removed = await groups.erase(self._require_conn(), character_id, group_scope.strip(), memory_id)
            await self._maybe_commit(key)
            return bool(removed)

    async def clear_group_public_memories(self, character_id: str, group_scope: str) -> int:
        key = f"group_public:{character_id}:{group_scope.strip()}"
        async with self._lock_for(key):
            removed = await groups.erase(self._require_conn(), character_id, group_scope.strip())
            await self._maybe_commit(key)
            return removed

    async def prune_group_public_memories(
        self, character_id: str, group_scope: str, *, max_items: int, now: datetime | None = None,
    ) -> int:
        key = f"group_public:{character_id}:{group_scope.strip()}"
        async with self._lock_for(key):
            removed = await groups.prune(self._require_conn(), character_id, group_scope.strip(), now or utc_now(), max_items)
            await self._maybe_commit(key)
            return removed
