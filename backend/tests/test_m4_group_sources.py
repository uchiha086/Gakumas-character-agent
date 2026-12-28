"""Reversible public-source support, stale work, and retained index isolation."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer1_perception.public_history import mask_public_sources
from backend.engine.layer4_post_gate.group_memory_extractor import GroupMemoryExtractor
from backend.engine.shared.models import (
    EpisodicMemory,
    GroupContext,
    GroupImageItem,
    GroupMessageItem,
    GroupPublicMemory,
    TurnTrace,
)
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient

assets = FileSystemAssetProvider(REPO_ROOT)
cid, room = "fujita_kotone", "only-here"
now = datetime(2026, 12, 27, tzinfo=UTC)


def fact(mid: str, actor: str, day: int = 0, *, content: str = "周六在广场集合") -> GroupPublicMemory:
    start = now + timedelta(days=day)
    return GroupPublicMemory(
        character_id=cid, group_scope=room, content=content,
        source_message_ids=[mid], source_speaker_ids=[actor],
        keywords=[mid], confidence=0.5 + day / 10, created_at=start, updated_at=start,
        expires_at=start + timedelta(days=2),
    )


def context(mid: str = "current") -> GroupContext:
    return GroupContext(
        mode="group", group_scope=room, trigger_message_id=mid, speaker_id="a", speaker_name="甲",
        reply_to_message_id="idx", reply_to_excerpt="屏蔽测试",
        recent_messages=[
            GroupMessageItem(message_id="msg1", msg_idx="idx", speaker_id="a", speaker_name="甲", content="屏蔽测试"),
            GroupMessageItem(message_id="msg2", reply_to_message_id="idx", speaker_id="b", speaker_name="乙", content="转引"),
            GroupMessageItem(message_id="msg3", speaker_id="b", speaker_name="乙", content="保留测试"),
        ],
        recent_images=[GroupImageItem(msg_id="msg1", image_id="old", caption="标记")],
    )


async def turn(store: SQLiteSessionStore, sid: str, mid: str) -> None:
    await store.create_session(assets.get_initial_state(cid, sid))
    trace = TurnTrace(
        trace_id=sid, character_id=cid, session_id=sid, turn_index=1, group_context=context(mid),
        memory_journal=True, user_input="屏蔽测试", final_output="消息测试",
    )
    await store.commit_turn(trace, "消息测试", {"turn_count": 1})


@pytest.mark.asyncio
async def test_duplicate_speaker_scope_expiry_and_restart(tmp_path: Path) -> None:
    path = tmp_path / "g3.db"
    store = SQLiteSessionStore(path)
    await store.initialize()
    try:
        saved = await store.upsert_group_public_memory(fact("msg1", "a"))
        again = await store.upsert_group_public_memory(fact("msg1", "a", day=1))
        assert saved == again
        independent = await store.upsert_group_public_memory(fact("msg2", "b", day=1))
        assert independent.mention_count == 2
        with pytest.raises(ValueError):
            await store.upsert_group_public_memory(fact("msg2", "wrong", day=1))
        with pytest.raises(PermissionError):
            await store.revoke_group_source(cid, room, "msg1", actor="b")
        assert await store.revoke_group_source(cid, room, "msg2", actor="b") == 1
        rows = await store.list_group_public_memories(cid, room, now=now)
        assert rows == [saved]
        assert not await store.list_group_public_memories(cid, room, now=now + timedelta(days=2))
        assert await store.prune_group_public_memories(cid, room, now=now + timedelta(days=2), max_items=10) == 1
    finally:
        await store.close()
    store = SQLiteSessionStore(path)
    await store.initialize()
    try:
        for mid, author in (("msg2", "b"), ("msg1", "a")):
            assert not (await store.upsert_group_public_memory(fact(mid, author, day=3))).active
        assert not (await store.upsert_group_public_memory(fact("msg2", "b", content="改写的旧事实"))).active
        assert not await store.list_group_public_memories(cid, room, include_inactive=True, include_expired=True)
        for update in ({"character_id": "other"}, {"group_scope": "other"}):
            assert (await store.upsert_group_public_memory(fact("msg2", "b").model_copy(update=update))).active
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_conjunction_repeated_speaker_and_independent_corroboration() -> None:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        combined = fact("msg1", "a")
        combined.source_message_ids = ["msg1", "msg2", "msg3"]
        combined.source_speaker_ids = ["a", "b", "a"]
        await store.upsert_group_public_memory(combined)
        await store.upsert_group_public_memory(fact("msg4", "a", 1))
        assert await store.revoke_group_source(cid, room, "msg3", actor="a") == 1
        row, = await store.list_group_public_memories(cid, room, now=now + timedelta(days=1))
        assert row.source_message_ids == ["msg4"] and row.keywords == ["msg4"] and row.mention_count == 1
        await store.revoke_group_source(cid, room, "msg4", actor="a")
        assert not await store.list_group_public_memories(cid, room, now=now)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_legacy_ambiguous_pairs_are_quarantined() -> None:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        row = await store.upsert_group_public_memory(fact("msg1", "a"))
        conn = store._require_conn()
        await conn.execute(
            "UPDATE group_public_memories SET source_message_ids_json=?,source_speaker_ids_json=? WHERE id=?",
            ('["old1","old2"]', '["a","b"]', row.id),
        )
        await conn.commit()
        assert not await store.list_group_public_memories(cid, room, now=now)
        assert not (await store.upsert_group_public_memory(fact("new", "a"))).active
        assert await store.delete_group_public_memory(cid, room, row.id)
        assert not (await store.upsert_group_public_memory(fact("old2", "a"))).active
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_dependent_quote_backfill_is_trimmed_before_and_after_revocation() -> None:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        for sid in ("early", "late"):
            await store.create_session(assets.get_initial_state(cid, sid))
            ctx = context(sid).model_copy(update={"reply_to_message_id": "msg1"})
            trace = TurnTrace(
                trace_id=sid, character_id=cid, session_id=sid, turn_index=1, group_context=ctx,
                user_input="自己的话\n[被引用的原消息内容]\n- 不应留在历史里", final_output="回复",
            )
            await store.commit_turn(trace, "回复", {"turn_count": 1})
            if sid == "early":
                await store.revoke_group_source(cid, room, "msg1", admin=True)
            assert [m.content for m in await store.get_messages(sid)] == ["自己的话", "回复"]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_revoke_clears_both_indices_and_filters_quoted_evidence() -> None:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        await store.upsert_group_public_memory(fact("msg1", "a"))
        for sid, mid in (("session", "msg1"), ("other", "msg2")):
            await turn(store, sid, mid)
            await store.add_episodic_memory(EpisodicMemory(
                id=sid, character_id=cid, session_id=sid, speaker_id="a", source_turn=1, content="redaction",
            ), [1.0, 0.0])
            assert await store.search_episodic_vectors(cid, sid, [1.0, 0.0], top_k=2, speaker_id="a")
            assert await store.search_episodic_bm25(cid, sid, "redaction", speaker_id="a")
        await store.revoke_group_source(cid, room, "msg1", admin=True)
        assert await store.is_group_source_revoked("session", 1)
        assert not await store.get_messages("session")
        assert await store.get_messages("other")
        assert not await store.search_episodic_vectors(cid, "session", [1., 0.], top_k=2, speaker_id="a")
        assert not await store.search_episodic_bm25(cid, "session", "redaction", speaker_id="a")
        assert await store.search_episodic_bm25(cid, "other", "redaction", speaker_id="a")
        ctx, skipped, quoted = await mask_public_sources(store, cid, context())
        assert quoted and not skipped
        assert not ctx.reply_to_excerpt and not ctx.recent_images
        assert [m.message_id for m in ctx.recent_messages] == ["msg3"]
        assert (await mask_public_sources(store, cid, context("msg1")))[1]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_rollback_keeps_other_support_and_holds_off_late_extraction() -> None:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        await turn(store, "rollback", "msg1")
        await store.upsert_group_public_memory(fact("msg1", "a"))
        await store.upsert_group_public_memory(fact("msg3", "b", day=1))
        await store.rollback_to_turn("rollback", 0)
        survivor, = await store.list_group_public_memories(cid, room, now=now + timedelta(days=1))
        assert survivor.source_message_ids == ["msg3"]
        assert not (await store.upsert_group_public_memory(fact("msg1", "a"))).active
        assert await store.delete_group_public_memory(cid, room, survivor.id)
        assert not (await store.upsert_group_public_memory(fact("msg3", "b"))).active
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_revoked_while_reader_is_running_does_not_return_after_completion() -> None:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    started, resume = asyncio.Event(), asyncio.Event()

    class Reader(ScriptedLLMClient):
        async def complete_json(self, **kwargs: Any) -> str:
            started.set()
            await resume.wait()
            return json.dumps({"memories": [{"content": "广场集合", "source_message_ids": ["msg1"]}]})

    try:
        extractor = GroupMemoryExtractor(
            llm_client=Reader(), memory_store=store, get_config=assets.get_config, prompt_template="test",
        )
        work = asyncio.create_task(extractor.extract_and_store(
            card=assets.get_character_card(cid), group_context=context(), user_input="还有谁来？",
        ))
        await asyncio.wait_for(started.wait(), timeout=2)
        await store.revoke_group_source(cid, room, "msg1", admin=True)
        resume.set()
        assert not await work
        assert not await store.list_group_public_memories(cid, room)
    finally:
        resume.set()
        await store.close()
