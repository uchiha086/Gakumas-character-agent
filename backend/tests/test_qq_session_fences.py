"""Fault injection for QQ session mutation, upload receipts and admission order."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from backend.adapters.qq_bot.bridge import _QueuedMessage
from backend.adapters.qq_bot.delivery_ledger import message_key
from backend.adapters.qq_bot.session_router import QQAliasStore, QQBindingStore
from backend.engine.shared.errors import SessionConflictError
from backend.tests.test_qq_group_image_share import Vision, photo
from backend.tests.test_qq_group_rhythm import _group_msg
from backend.tests.test_qq_sticker_bridge import chat as chat
from backend.tests.test_qq_sticker_private import private, run

pytestmark = pytest.mark.asyncio
SID = "qq_c2c_alice"


@pytest.mark.parametrize("action", ["reset", "roundtrip"])
async def test_private_receipts_do_not_cross_generations(chat: Any, action: str) -> None:
    b, sender, _ = chat
    original = b.resolve_character_id(SID)
    await run(b, private("发个笑的表情包"))
    await run(b, private("发了吗", "before"))
    assert "收到发送确认" in sender.sent[-1]
    ledger = b.delivery.db
    assert {(r[0], r[1]) for r in ledger.execute("SELECT kind,status FROM parts")} >= {
        ("media.request.upload", "uploaded"), ("media.request", "confirmed"),
    }
    await run(b, private("发个表情", "other", user="bob"))
    if action == "reset":
        await run(b, private("/reset", "reset"))
        assert "已重置" in sender.sent[-1]
    else:
        target = next(card.id for card in b.assets.list_characters() if card.id != original)
        await b.switch_session_character(SID, target)
        await b.switch_session_character(SID, original)
    await run(b, private("发了吗", "after"))
    assert "没有" in sender.sent[-1]
    await run(b, private("发了吗", "check", user="bob"))
    assert "收到发送确认" in sender.sent[-1]
    await run(b, private("发个笑的表情包"))  # original delivery ID, still deduplicated
    assert len(sender.api.calls) == 2
    assert b.session_generation(SID) == (1 if action == "reset" else 2)


@pytest.mark.parametrize("action", ["revoke", "reset"])
async def test_inflight_upload_cannot_post_after_invalidation(chat: Any, action: str) -> None:
    b, sender, _ = chat
    await b.set_owner_openid("alice", True)
    started, proceed = asyncio.Event(), asyncio.Event()

    async def upload(*args: Any) -> str:
        started.set()
        await proceed.wait()
        return "uploaded"

    sender.stickers._file.side_effect = upload
    await b.handle_incoming(private("发个表情"))
    await asyncio.wait_for(started.wait(), 5)
    await b.handle_incoming(private("发了吗", "queued"))
    change = asyncio.create_task(
        b.reset_session(SID) if action == "reset" else b.set_owner_openid("alice", False)
    )
    try:
        await asyncio.sleep(0)
        assert SID in b.sessions.changing or not b.is_owner_openid("alice")
    finally:
        proceed.set()
        await asyncio.wait_for(change, 5)
    await b.drain_all()
    assert not sender.api.calls and not sender.sent
    await run(b, private("发了吗", "after"))
    assert "没有" in sender.sent[-1]
    assert not b.delivery.db.execute(
        "SELECT 1 FROM parts WHERE kind='media.request' AND status='confirmed'"
    ).fetchall()


async def test_revoke_clamps_all_verified_scopes_not_the_supplied_target(chat: Any, tmp_path: Path) -> None:
    b, _, _ = chat
    b.aliases = QQAliasStore(tmp_path / "acl.json")
    b.config.group_session_scope = "per_user"
    await b.set_owner_openid("alice", True)
    foreign = "qq_c2c_bob"
    sessions = [SID, "qq_grp_one_alice", "qq_grp_two_alice"]
    for room in ("one", "two"):
        b.aliases.record_session_meta(
            f"qq_grp_{room}_alice", channel_type="group", group_openid=room, actor_openid="alice",
        )
    for sid in sessions + [foreign]:
        await b.store.create_session(b.assets.get_initial_state(b.resolve_character_id(sid), sid))
        await b.store.update_state_columns(sid, {"affection": 30.0})
    ticket = _QueuedMessage(private("test"), SID, "", 0)
    ticket.audit.auth_version = b.auth_version("alice")
    assert b.ticket_current(ticket)
    result = await b.set_owner_openid("alice", False, session_id=foreign)
    assert result["clamped"] and not b.ticket_current(ticket)
    for sid in sessions:
        assert (await b.store.get_state(sid)).affection == 20.0
    assert (await b.store.get_state(foreign)).affection == 30.0
    await b.set_owner_openid("alice", True)
    assert not b.ticket_current(ticket)
    assert QQAliasStore(tmp_path / "acl.json").auth_version("alice") == 3


async def test_interrupted_switch_reconciles_against_committed_store(
    chat: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    b, _, _ = chat
    old = b.resolve_character_id(SID)
    new = next(card.id for card in b.assets.list_characters() if card.id != old)
    path = tmp_path / "bindings.json"

    def reopen() -> QQBindingStore:
        return QQBindingStore(default_character_id=old, bindings_file=path)

    b.bindings = reopen()
    await b.store.create_session(b.assets.get_initial_state(old, SID))
    await b.store.update_state_columns(SID, {"affection": 11.0})
    with monkeypatch.context() as patch:
        patch.setattr(b.store, "create_session", AsyncMock(side_effect=RuntimeError("fault")))
        with pytest.raises(RuntimeError, match="fault"):
            await b.switch_session_character(SID, new)
    assert (await b.store.get_state(SID)).affection == 11.0
    b.bindings = reopen()
    assert b.resolve_character_id(SID) == old and b.session_generation(SID) == 1
    with monkeypatch.context() as patch:
        def interrupt(*args: Any) -> None:
            raise OSError("binding write failed")

        patch.setattr(b.bindings, "reconcile", interrupt)
        with pytest.raises(OSError, match="binding write failed"):
            await b.switch_session_character(SID, new)
    b.bindings = reopen()
    assert b.bindings.pending(SID) == new
    await b.sessions.reconcile(SID)
    assert (await b.store.get_state(SID)).character_id == b.resolve_character_id(SID) == new
    assert reopen().generation(SID) == 2 and not reopen().pending_sessions()


async def test_timeout_never_confirms_reset(chat: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    b, sender, turns = chat
    original = b.resolve_character_id(SID)
    await b.store.create_session(b.assets.get_initial_state(original, SID))
    await b.store.update_state_columns(SID, {"affection": 9.0})
    monkeypatch.setattr(turns.async_queue, "drain_session", AsyncMock(side_effect=TimeoutError))
    with pytest.raises(SessionConflictError, match="处理中"):
        await b.reset_session(SID)
    await run(b, private("/reset"))
    assert "处理中" in sender.sent[-1] and "已重置" not in sender.sent[-1]
    assert (await b.store.get_state(SID)).affection == 9.0
    assert b.session_generation(SID) == 0


async def test_group_direct_image_reserves_worker_before_caption(chat: Any) -> None:
    b, _, turns = chat
    b.config.group_session_scope = "per_user"
    b.config.vision_enabled = True
    b.config.max_queue_depth = 1
    cap = Vision()
    cap.resume.clear()
    b._vision_captioner = cap
    try:
        await asyncio.wait_for(b.handle_incoming(photo("first", "是什么", mentioned=True)), 5)
        await asyncio.wait_for(cap.started.wait(), 5)
        await b.handle_incoming(_group_msg("next", "说说颜色"))
        await b.handle_incoming(_group_msg("extra", "再补充"))
        await b.handle_incoming(_group_msg("extra2", "又补充"))
        assert b.telemetry.get_stats().overflow_count == 2
        assert b.social.snapshot()[-1]["detail"] == "queue_full"
        assert sum(r["reply_sent"] for r in b.telemetry.get_snapshot()["records"] if r["kind"] == "overflow") == 1
        assert not turns.calls
    finally:
        cap.resume.set()
    await b.drain_all()
    assert len(turns.calls) == 2
    assert turns.calls[0]["group_context"].trigger_message_id == "first"
    assert not turns.calls[0]["group_context"].recent_messages
    assert turns.calls[1]["group_context"].trigger_message_id == "next"


async def test_idle_queues_retire_without_losing_next_turn(chat: Any) -> None:
    b, _, turns = chat
    b.assets.get_config().pipeline.understanding.qq_worker_idle_seconds = 0.02
    await b.handle_incoming(private("最近怎么样"))
    worker = b._workers[SID]
    await asyncio.wait_for(worker, 5)
    assert SID not in b._workers and SID not in b._queues
    await run(b, private("今天也辛苦了", "two"))
    assert len(turns.calls) == 2


async def test_forget_keeps_relationship_and_shared_group_is_protected(chat: Any) -> None:
    b, sender, _ = chat
    await b.store.create_session(b.assets.get_initial_state(b.resolve_character_id(SID), SID))
    await b.store.update_state_columns(SID, {"affection": 7.0, "rolling_summary": "private"})
    await run(b, private("/forget"))
    assert "保留关系" in sender.sent[-1]
    state = await b.store.get_state(SID)
    assert state.affection == 7.0 and not state.rolling_summary
    await run(b, _group_msg("shared", "/forget"))
    assert "共享群" in sender.sent[-1]
    assert b.session_generation("qq_grp_g_rhythm") == 0


async def test_late_duplicate_cannot_finalize_the_active_delivery(chat: Any) -> None:
    b, sender, _ = chat
    started, release = asyncio.Event(), asyncio.Event()
    msg = private("发个表情")

    async def hold(*args: Any) -> str:
        started.set()
        await release.wait()
        return "uploaded"

    def status() -> str:
        row = b.delivery.db.execute("SELECT status FROM events WHERE k=?", (message_key(msg),)).fetchone()
        return str(row[0])

    sender.stickers._file.side_effect = hold
    try:
        await b.handle_incoming(msg)
        await asyncio.wait_for(started.wait(), 5)
        await b.handle_incoming(msg)
        assert status() == "admitted"
    finally:
        release.set()
    await b.drain_all()
    assert status() == "confirmed"
    await b.handle_incoming(msg)
    assert status() == "confirmed" and len(sender.api.calls) == 1


async def test_inactive_image_urls_expire_without_a_followup(chat: Any) -> None:
    b, _, _ = chat
    b.config.recent_image_ttl_seconds = 0.03
    b.config.random_reply_enabled = False
    await run(b, photo("old"))
    assert b._recent_images.get("g_rhythm")
    await asyncio.sleep(0.08)
    assert not b._recent_images


async def test_reset_has_one_control_slot_when_queue_full(chat: Any) -> None:
    b, sender, _ = chat
    b.config.max_queue_depth = 1
    started, proceed = asyncio.Event(), asyncio.Event()

    async def hold(*args: Any) -> str:
        started.set()
        await proceed.wait()
        return "uploaded"

    sender.stickers._file.side_effect = hold
    await b.handle_incoming(private("发个表情"))
    await asyncio.wait_for(started.wait(), 5)
    await b.handle_incoming(private("发了吗", "queued"))
    request = asyncio.create_task(b.handle_incoming(private("/reset", "reset")))
    try:
        await asyncio.sleep(0)
        assert SID in b.sessions.changing
    finally:
        proceed.set()
        await asyncio.wait_for(request, 5)
    await b.drain_all()
    assert not sender.api.calls and len(sender.sent) == 1 and "已重置" in sender.sent[0]
    assert b.session_generation(SID) == 1
