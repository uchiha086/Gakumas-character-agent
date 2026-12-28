"""Isolated local regeneration. Copy this session only, including FTS and undo state."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from backend.engine.shared.errors import SessionConflictError
from backend.engine.shared.models import CharacterState, TurnTrace

if TYPE_CHECKING:
    from backend.adapters.sqlite_store import SQLiteSessionStore


@asynccontextmanager
async def preview_session(store: SQLiteSessionStore, session: str) -> AsyncIterator[SQLiteSessionStore]:
    from backend.adapters.sqlite_store import SQLiteSessionStore

    copy = SQLiteSessionStore(":memory:", tokenizer=store._tokenizer)
    await copy.initialize()
    try:
        dst = copy._require_conn()
        async with store._lock_for(session):
            src = store._require_conn()
            for table in (
                "sessions", "session_states", "messages", "turn_traces", "user_profile_slots",
                "milestones", "episodic_memories", "episodic_fts", "memory_undo", "state_checkpoints",
            ):
                # Name columns explicitly. Migrated and new databases can have different orders.
                columns = [row[1] for row in await dst.execute_fetchall(f"PRAGMA table_info({table})")]
                names = ",".join(columns)
                async with src.execute(f"SELECT {names} FROM {table} WHERE session_id=?", (session,)) as cur:
                    while rows := await cur.fetchmany(128):
                        await dst.executemany(
                            f"INSERT INTO {table} ({names}) VALUES ({','.join('?' for _ in columns)})", rows)
        await dst.commit()
        yield copy
    finally:
        await copy.close()


async def replace_turn(store: SQLiteSessionStore, before: CharacterState, old: TurnTrace, new: TurnTrace,
                       assistant: str, sync: dict[str, object]) -> None:
    session = old.session_id
    async with store.batch_write(session):
        live = await store.get_trace_by_turn(session, old.turn_index)
        if (live != old or await store.get_state(session) != before or new.session_id != session
                or new.turn_index != old.turn_index or new.aborted or new.delivery_key or old.delivery_key):
            raise SessionConflictError("会话已变更，已保留原轮次")
        await store.rollback_to_turn(session, old.turn_index - 1,
                                     restored_state=CharacterState.model_validate(old.state_snapshot))
        await store.commit_turn(new, assistant, sync, base_snapshot=new.state_snapshot)
