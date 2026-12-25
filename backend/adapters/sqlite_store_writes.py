"""Memory, profile, milestone, and group-memory write mixin extracted from SQLiteSessionStore (B9b)."""

from __future__ import annotations

import json
import logging
import uuid
from contextlib import AbstractAsyncContextManager
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import aiosqlite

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
        @staticmethod
        def _group_public_memory_from_row(row: aiosqlite.Row) -> GroupPublicMemory: ...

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
        from backend.adapters.sqlite_store import _vec_to_blob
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
        from backend.adapters.sqlite_store import _row_to_episodic, _vec_to_blob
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
