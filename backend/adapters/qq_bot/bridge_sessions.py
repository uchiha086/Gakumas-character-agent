"""QQ admission fences and exclusive operations. No DB transaction spans a model or socket await."""

from __future__ import annotations

import asyncio
import time
from collections import Counter, OrderedDict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

from backend.adapters.qq_bot.group_social import Decision
from backend.adapters.qq_bot.session_router import (
    QQIncomingMessage,
    build_session_id,
    parse_slash_command,
)
from backend.adapters.qq_bot.social_entry import is_bot_author
from backend.adapters.qq_bot.telemetry import QQInvocationRecord
from backend.engine.shared.errors import SessionConflictError, SessionNotFoundError
from backend.engine.shared.models import STAGE_ORDER, CharacterState

if TYPE_CHECKING:
    from backend.adapters.qq_bot.bridge import QQBotBridge


class SessionCoordinator:
    def __init__(self, bridge: QQBotBridge) -> None:
        self.bridge = bridge
        self.changing: set[str] = set()
        self._admission: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._work: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._owners: dict[str, asyncio.Task[Any] | None] = {}
        self._slots: Counter[str] = Counter()
        self._overflow: set[str] = set()
        self._bursts: OrderedDict[tuple[str, str], deque[float]] = OrderedDict()
        self.clock = time.monotonic
        self._warned: set[tuple[str, str]] = set()

    def valid(self, sid: str, actor: str, generation: int, version: int) -> bool:
        b = self.bridge
        return (
            sid not in self.changing and not b.bindings.pending(sid)
            and b.session_generation(sid) == generation and b.auth_version(actor) == version
        )

    async def reconcile(self, sid: str) -> None:
        """On restart the SQL transaction, not an incomplete binding write, decides."""
        b = self.bridge
        if not b.bindings.pending(sid):
            return
        try:
            char = (await b.store.get_state(sid)).character_id
        except SessionNotFoundError:
            char = ""
        if char:
            b.assets.get_character_card(char)
        b.bindings.reconcile(sid, char)

    async def admit(self, msg: QQIncomingMessage, audit: Decision) -> None:
        """Reserve before awaiting route checks, moderation, or image resolution."""
        b = self.bridge
        sid = build_session_id(msg, b.config.group_session_scope)
        if sid in self.changing:
            audit.skip("session_changing")
            return
        queue = b._queues.get(sid)
        # Keep one control slot accessible to an explicit private reset even if
        # a slow caption occupies the worker and ordinary messages fill the FIFO.
        command = parse_slash_command(msg.content) if msg.channel_type == "c2c" else None
        control = bool(command and command.name in {"reset", "switch", "forget", "status"})
        if self._slots[sid] + (queue.qsize() if queue else 0) >= b.config.max_queue_depth + int(control):
            await self.overflow(sid, msg, audit, msg.content)
            return
        self._slots[sid] += 1
        try:
            async with self._admission.setdefault(sid, asyncio.Lock()):
                if sid not in self.changing:
                    await self.reconcile(sid)
                if b._closing or not self.valid(sid, msg.actor_openid, audit.generation, audit.auth_version):
                    audit.skip("stale")
                    return
                await b._admit(msg, audit)
        finally:
            self._slots[sid] -= 1
            if not self._slots[sid]:
                del self._slots[sid]
                if sid not in b._queues:
                    self._overflow.discard(sid)

    async def overflow(
        self, sid: str, msg: QQIncomingMessage, audit: Decision, text: str,
    ) -> None:
        b = self.bridge
        audit.skip("queue_full")
        announce = (
            sid not in self._overflow and (msg.channel_type == "c2c" or msg.mentioned)
            and not msg.author_is_bot and b.config.reply_enabled and not b._is_expired(msg)
        )
        sent = False
        if announce:
            self._overflow.add(sid)
            sent = await self.notice(msg, b.config.queue_full_reply_text, 1, "queue", audit)
        char = b.resolve_character_id(sid)
        b.telemetry.record(QQInvocationRecord(
            event_id=b.telemetry.next_event_id(), channel_type=msg.channel_type,
            session_id=sid, group_openid=msg.group_openid, actor_openid=msg.actor_openid,
            msg_id=msg.msg_id, character_id=char, kind="overflow", user_input=text,
            reply_segments_count=int(sent), reply_sent=sent,
            reply_preview=b.config.queue_full_reply_text if sent else "",
        ))
        b._update_queue_telemetry(sid, msg, char)

    def capacity_available(self, sid: str) -> None:
        self._overflow.discard(sid)

    async def notice(
        self, msg: QQIncomingMessage, text: str, seq: int, kind: str, audit: Decision | None = None,
        *, receipts: list[str] | None = None,
    ) -> bool:
        """Auxiliary replies have their own receipts and never confirm a primary task."""
        b = self.bridge
        if receipts is None:
            receipts = []
        failures: list[str] = []
        b.delivery.notice(msg, kind, seq, "sending")
        if audit:
            audit.metrics.attempts += 1
        ok = await b._safe_send(msg, text, seq, receipts=receipts, failures=failures)
        status = "confirmed" if ok else failures[0] if failures else "unknown"
        b.delivery.notice(msg, kind, seq, status, receipts[0] if receipts else "")
        if audit and ok:
            if "first_notice_ack" not in audit.metrics.ms:
                audit.metrics.offset("first_notice_ack")
            audit.metrics.offset("last_notice_ack")
            audit.metrics.acknowledge("last_notice_ack")
        return ok

    async def burst_limited(self, msg: QQIncomingMessage, audit: Decision) -> bool:
        """Limit short mention bursts. Peer bots are skipped silently without warning notices."""
        b = self.bridge
        if msg.simulated or not msg.mentioned or b.is_owner_openid(msg.actor_openid):
            return False
        now = self.clock()
        opt = b.assets.get_config().pipeline.understanding
        key = msg.group_openid, msg.actor_openid
        times = self._bursts.setdefault(key, deque())
        self._bursts.move_to_end(key)
        while len(self._bursts) > opt.social_audit_size:
            oldest, _ = self._bursts.popitem(last=False)
            self._warned.discard(oldest)
        while times and times[0] <= now - opt.direct_burst_seconds:
            times.popleft()
        if len(times) >= opt.direct_burst_limit:
            audit.skip("human_burst_limit")
            if (
                key not in self._warned
                and not b._is_expired(msg)
                and b.config.reply_enabled
                and not is_bot_author(b, msg)
            ):
                self._warned.add(key)
                sent = await self.notice(msg, "这条先没接到，等几秒把要补充的合成一条再发吧。", 1, "rate", audit)
                audit.feedback = "sent" if sent else "unknown"
            return True
        self._warned.discard(key)
        times.append(now)
        return False

    @asynccontextmanager
    async def work(self, sid: str) -> AsyncIterator[None]:
        """The same task may invalidate itself from a media callback."""
        if sid in self._owners and self._owners[sid] is asyncio.current_task():
            yield
            return
        lock = self._work.setdefault(sid, asyncio.Lock())
        try:
            async with asyncio.timeout(self.bridge.config.passive_reply_ttl_seconds):
                await lock.acquire()
        except TimeoutError as exc:
            raise SessionConflictError("原操作仍在处理中，请稍后核对状态。") from exc
        self._owners[sid] = asyncio.current_task()
        try:
            yield
        finally:
            self._owners.pop(sid, None)
            lock.release()

    def forget_volatile(self, sid: str) -> None:
        b = self.bridge
        b.social.invalidate(sid)
        meta = b.aliases.get_session_meta(sid) or {}
        room = meta.get("group_openid", "")
        actor = b._resolve_actor_openid_for_session(sid)
        b.stickers.invalidate(room, actor)
        b.repeats.invalidate(room)
        if not room:
            return
        pending = b._pending_group_turns.get(room)
        if pending and pending.item.session_id == sid:
            if pending.timer:
                pending.timer.cancel()
            pending.item.audit.skip("stale")
            b._finish_sample(pending.item.msg, pending.item.audit)
            b._pending_group_turns.pop(room, None)
        if bucket := b._recent_images.get(room):
            b._recent_images[room] = deque(
                (im for im in bucket if im.speaker_id != actor), maxlen=bucket.maxlen,
            )

    def forget_public_history(self, sid: str, *, origin: str | None = None) -> None:
        """Retire only this member's local rows and the replies to those exact messages."""
        b = self.bridge
        meta = b.aliases.get_session_meta(sid) or {}
        actor, room = meta.get("actor_openid"), meta.get("group_openid", "")
        history = b._group_history.get(room)
        if not actor or not room or not history or b.is_shared_session(sid):
            return
        ids = {
            row.message_id for row in history
            if row.speaker_id == actor and (origin is None or origin == row.message_id)
        }
        if origin:
            ids.add(origin)
        ids.discard("")
        b._group_history[room] = deque(
            (row for row in history if row.message_id not in ids and row.origin_id not in ids),
            maxlen=history.maxlen,
        )

    async def restrict_restored(self, sid: str, state: CharacterState) -> CharacterState:
        """The current ACL outranks affection and correction hints from an old snapshot."""
        b = self.bridge
        actor = b._resolve_actor_openid_for_session(sid)
        policy = b.build_speaker_policy(actor)
        if policy is None or policy.is_owner or b.is_shared_session(sid):
            return state
        affection, stage = state.affection, state.relationship_stage
        if policy.max_affection is not None:
            affection = min(affection, float(policy.max_affection))
        if policy.max_stage and STAGE_ORDER.index(stage) > STAGE_ORDER.index(policy.max_stage):
            stage = policy.max_stage
        if (affection == state.affection and stage == state.relationship_stage
                and not state.next_turn_anchor and state.next_turn_anchor_for_turn is None):
            return state
        return await b.store.update_state_columns(sid, {
            "affection": affection, "relationship_stage": stage,
            "next_turn_anchor": "", "next_turn_anchor_for_turn": None,
        })

    async def rollback(self, sid: str, target: int, current: int) -> CharacterState:
        b = self.bridge
        batch = getattr(b.store, "batch_write", None)
        if batch is None:
            raise SessionConflictError("当前存储不支持原子回退。")
        # change() already fenced the FIFO and drained its jobs. The transaction
        # covers the local undo and ACL repair, never a provider or platform call.
        async with batch(sid):
            last = await b.store.get_trace_by_turn(sid, current)
            state = await b.orchestrator.rollback_session(sid, target)
            state = await self.restrict_restored(sid, state)
        if last and last.group_context and last.group_context.trigger_message_id:
            self.forget_public_history(sid, origin=last.group_context.trigger_message_id)
        return state

    @asynccontextmanager
    async def change(self, sid: str, *, target: str = "", reserve: bool = True) -> AsyncIterator[None]:
        """Fence first, then settle the worker and post-turn writers before mutation."""
        b = self.bridge
        b.require_individual_session(sid)
        if sid in self.changing:
            raise SessionConflictError("会话正在处理中，请稍后核对状态。")
        self.changing.add(sid)
        try:
            async with self.work(sid):
                await self.reconcile(sid)
                await b.delivery.recover(b, sid)
                reservation = getattr(b.orchestrator, "reserve_session", None)
                with reservation(sid) if reserve and reservation else nullcontext():
                    try:
                        await b.orchestrator.async_queue.drain_session(sid)
                    except TimeoutError as exc:
                        raise SessionConflictError("后台任务仍在处理中，请稍后再试。") from exc
                    b.bindings.advance(sid, target)
                    self.forget_volatile(sid)
                    try:
                        yield
                    finally:
                        if target:
                            await self.reconcile(sid)
        finally:
            self.changing.discard(sid)

    async def replace(self, sid: str, character: str) -> None:
        b = self.bridge
        b.assets.get_character_card(character)
        initial = b.assets.get_initial_state(character, sid)
        async with self.change(sid, target=character):
            batch = getattr(b.store, "batch_write", None)
            if batch is None:
                raise SessionConflictError("当前存储不支持原子重置。")
            async with batch(sid):
                await b.store.delete_session(sid)
                await b.store.create_session(initial)
                if (await b.store.get_state(sid)).character_id != character:
                    raise SessionConflictError("重置后的角色与请求不一致。")
            self.forget_public_history(sid)
            retire = getattr(b.orchestrator, "retire_session_jobs", None)
            if retire:
                await retire(sid)
        if b.resolve_character_id(sid) != character:
            raise SessionConflictError("会话角色绑定仍在对账。")

    async def owner(self, actor: str, enabled: bool, sid: str | None) -> dict[str, Any]:
        b = self.bridge
        aid = actor.strip()
        if not aid:
            raise ValueError("actor_openid 不能为空")
        # Invalidate every in-flight ticket immediately. Do not trust the caller's
        # session_id as evidence that a group member owns the supplied route.
        b.aliases.set_owner(aid, enabled, env_owners=b._env_owners())
        clamped = False
        if not enabled and b.config.owner_lock_enabled:
            version = b.auth_version(aid)
            for session in sorted(b.aliases.actor_sessions(aid), key=lambda s: (s != sid, s)):
                self.forget_volatile(session)
                async with self.work(session):
                    await b.orchestrator.async_queue.drain_session(session)
                    try:
                        state = await b.store.get_state(session)
                    except SessionNotFoundError:
                        continue
                    policy = b.build_speaker_policy(aid)
                    if b.auth_version(aid) != version or policy is None or policy.is_owner:
                        continue
                    after = await self.restrict_restored(session, state)
                    clamped |= (after.affection, after.relationship_stage) != (state.affection, state.relationship_stage)
        return {
            "actor_openid": aid, "is_owner": b.is_owner_openid(aid),
            "clamped": clamped, "owner_openids": b.list_owner_openids(),
        }
