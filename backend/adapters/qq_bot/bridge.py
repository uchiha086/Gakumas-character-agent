"""Core QQ Bot Bridge: Choice B per-session bounded serial queue + TurnOrchestrator + telemetry."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Protocol

from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.formatter import (
    sanitize_for_qq,
    split_qq_segments,
    strip_qq_at_prefix,
)
from backend.adapters.qq_bot.safety_filter import QQPlatformSafetyFilter
from backend.adapters.qq_bot.session_router import (
    QQAliasStore,
    QQBindingStore,
    QQIncomingMessage,
    build_session_id,
    parse_session_id,
    parse_slash_command,
)
from backend.adapters.qq_bot.telemetry import QQInvocationRecord, QQTelemetryHub
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.errors import SessionNotFoundError
from backend.engine.shared.models import STAGE_ORDER, CharacterState, TurnTrace
from backend.engine.shared.protocols import (
    AssetProviderProtocol,
    MemoryStoreProtocol,
    SessionStoreProtocol,
)

_STAGE_RANK = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}
_ALLOWED_PATCH_FIELDS = frozenset(
    {
        "mood",
        "expression",
        "affection",
        "relationship_stage",
        "scene",
        "next_turn_anchor",
        "custom_flags",
    }
)


class ReplySenderProtocol(Protocol):
    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> None: ...


@dataclass
class _QueuedMessage:
    msg: QQIncomingMessage
    session_id: str
    clean_text: str
    enqueued_at: float


class NoopReplySender:
    """Used in --mock / console simulation mode to capture outbound replies."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, int, str]] = []

    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> None:
        self.sent.append((msg.msg_id, msg_seq, text))


class QQBotBridge:
    """Connects QQ events to TurnOrchestrator with bounded per-session FIFO queues."""

    def __init__(
        self,
        *,
        config: QQBotConfig,
        assets: AssetProviderProtocol,
        store: SessionStoreProtocol,
        orchestrator: TurnOrchestrator,
        sender: ReplySenderProtocol,
        memory_store: MemoryStoreProtocol | None = None,
        bindings: QQBindingStore | None = None,
        aliases: QQAliasStore | None = None,
        safety_filter: QQPlatformSafetyFilter | None = None,
        telemetry: QQTelemetryHub | None = None,
    ) -> None:
        self.config = config
        self.assets = assets
        self.store = store
        self.memory_store = memory_store
        self.orchestrator = orchestrator
        self.sender = sender
        self.bindings = bindings or QQBindingStore(
            default_character_id=config.default_character_id,
            bindings_file=config.bindings_file,
        )
        self.aliases = aliases or QQAliasStore(config.aliases_file or None)
        self.safety_filter = safety_filter or QQPlatformSafetyFilter(
            config.safety_words_file or None
        )
        self.telemetry = telemetry or QQTelemetryHub()

        self._queues: dict[str, asyncio.Queue[_QueuedMessage | None]] = {}
        self._workers: dict[str, asyncio.Task[None]] = {}
        self._in_flight: set[str] = set()
        self._closing = False

    def _available_char_ids(self) -> list[str]:
        return [c.id for c in self.assets.list_characters()]

    def resolve_character_id(self, session_id: str) -> str:
        return self.bindings.get_character_id(session_id, self._available_char_ids())

    async def _ensure_session_exists(self, session_id: str, character_id: str) -> CharacterState:
        try:
            state = await self.store.get_state(session_id)
            return state
        except SessionNotFoundError:
            init_state = self.assets.get_initial_state(character_id, session_id)
            await self.store.create_session(init_state)
            return init_state

    def _update_queue_telemetry(self, session_id: str, msg: QQIncomingMessage, char_id: str) -> None:
        q = self._queues.get(session_id)
        depth = q.qsize() if q is not None else 0
        self.telemetry.update_session_queue(
            session_id=session_id,
            channel_type=msg.channel_type,
            group_openid=msg.group_openid,
            actor_openid=msg.actor_openid,
            character_id=char_id,
            queue_depth=depth,
            in_flight=session_id in self._in_flight,
        )

    def _is_expired(self, msg: QQIncomingMessage) -> bool:
        elapsed = time.monotonic() - (
            time.monotonic() - max(0.0, (time.time() - msg.received_at.timestamp()))
        )
        return elapsed > self.config.passive_reply_ttl_seconds

    async def handle_incoming(self, msg: QQIncomingMessage) -> None:
        """Non-blocking entrypoint called from botpy event handlers or simulator."""
        if self._closing:
            return
        clean_text = strip_qq_at_prefix(msg.content) if msg.channel_type == "group" else msg.content.strip()
        if not clean_text:
            return
        session_id = build_session_id(msg, self.config.group_session_scope)
        char_id = self.resolve_character_id(session_id)
        self.aliases.record_session_meta(
            session_id,
            channel_type=msg.channel_type,
            group_openid=msg.group_openid,
            actor_openid=msg.actor_openid,
        )

        # Slash commands execute immediately without waiting behind LLM turns
        cmd = parse_slash_command(clean_text)
        if cmd is not None:
            reply_text = await self._execute_command(session_id, cmd.name, cmd.arg)
            if not self._is_expired(msg):
                for seq, seg in split_qq_segments(reply_text, self.config.max_segment_chars):
                    await self.sender.send_reply(msg, seg, seq)
            self.telemetry.record(
                QQInvocationRecord(
                    event_id=self.telemetry.next_event_id(),
                    channel_type=msg.channel_type,
                    session_id=session_id,
                    group_openid=msg.group_openid,
                    actor_openid=msg.actor_openid,
                    msg_id=msg.msg_id,
                    character_id=self.resolve_character_id(session_id),
                    kind="command",
                    user_input=clean_text,
                    reply_segments_count=1,
                    reply_preview=reply_text[:120],
                )
            )
            return

        # Choice B: per-session bounded serial queue
        if session_id not in self._queues:
            self._queues[session_id] = asyncio.Queue(maxsize=self.config.max_queue_depth)
            self._workers[session_id] = asyncio.create_task(self._worker_loop(session_id))

        queue = self._queues[session_id]
        if queue.full():
            if not self._is_expired(msg):
                await self.sender.send_reply(msg, self.config.queue_full_reply_text, 1)
            self.telemetry.record(
                QQInvocationRecord(
                    event_id=self.telemetry.next_event_id(),
                    channel_type=msg.channel_type,
                    session_id=session_id,
                    group_openid=msg.group_openid,
                    actor_openid=msg.actor_openid,
                    msg_id=msg.msg_id,
                    character_id=char_id,
                    kind="overflow",
                    user_input=clean_text,
                    reply_segments_count=1,
                    reply_preview=self.config.queue_full_reply_text,
                )
            )
            self._update_queue_telemetry(session_id, msg, char_id)
            return

        queue.put_nowait(
            _QueuedMessage(
                msg=msg,
                session_id=session_id,
                clean_text=clean_text,
                enqueued_at=time.perf_counter(),
            )
        )
        self._update_queue_telemetry(session_id, msg, char_id)

    async def _worker_loop(self, session_id: str) -> None:
        queue = self._queues[session_id]
        while True:
            item = await queue.get()
            try:
                if item is None:
                    return
                await self._process_item(item)
            finally:
                queue.task_done()

    async def _process_item(self, item: _QueuedMessage) -> None:
        msg = item.msg
        session_id = item.session_id
        char_id = self.resolve_character_id(session_id)
        queue_wait_ms = round((time.perf_counter() - item.enqueued_at) * 1000.0, 1)

        # Check passive reply TTL before burning LLM tokens
        if self._is_expired(msg):
            self.telemetry.record(
                QQInvocationRecord(
                    event_id=self.telemetry.next_event_id(),
                    channel_type=msg.channel_type,
                    session_id=session_id,
                    group_openid=msg.group_openid,
                    actor_openid=msg.actor_openid,
                    msg_id=msg.msg_id,
                    character_id=char_id,
                    kind="expired",
                    user_input=item.clean_text,
                    queue_wait_ms=queue_wait_ms,
                    error="passive_reply_ttl_expired_before_llm",
                )
            )
            self._update_queue_telemetry(session_id, msg, char_id)
            return

        self._in_flight.add(session_id)
        self._update_queue_telemetry(session_id, msg, char_id)
        try:
            await self._ensure_session_exists(session_id, char_id)
            card = self.assets.get_character_card(char_id)

            token_parts: list[str] = []
            bubble_texts: list[str] = []
            reply_skipped = False
            replaced_text: str | None = None
            thought_seen = ""
            expr_seen = ""
            trace_obj: TurnTrace | None = None

            async for evt in self.orchestrator.run_turn_stream(
                session_id=session_id,
                user_input=item.clean_text,
            ):
                if evt.event == "token":
                    token_parts.append(str(evt.data.get("delta", "")))
                elif evt.event == "bubbles":
                    raw_bubbles = evt.data.get("bubbles")
                    if isinstance(raw_bubbles, list):
                        bubble_texts = [
                            str(b.get("text", "")).strip()
                            for b in raw_bubbles
                            if isinstance(b, dict) and str(b.get("text", "")).strip()
                        ]
                elif evt.event == "reply_skipped":
                    reply_skipped = True
                elif evt.event == "message_replace":
                    replaced_text = str(evt.data.get("final_text", ""))
                elif evt.event == "thought_complete":
                    thought_seen = str(evt.data.get("thought", ""))
                elif evt.event == "expression":
                    expr_seen = str(evt.data.get("expression", ""))
                elif evt.event == "trace_complete":
                    trace_obj = TurnTrace.model_validate(evt.data)

            if reply_skipped:
                self.telemetry.record(
                    QQInvocationRecord(
                        event_id=self.telemetry.next_event_id(),
                        channel_type=msg.channel_type,
                        session_id=session_id,
                        group_openid=msg.group_openid,
                        actor_openid=msg.actor_openid,
                        msg_id=msg.msg_id,
                        character_id=char_id,
                        kind="reply",
                        user_input=item.clean_text,
                        execution_path=trace_obj.execution_path if trace_obj else "",
                        queue_wait_ms=queue_wait_ms,
                        total_ms=trace_obj.latency_ms.total if trace_obj else 0,
                        reply_segments_count=0,
                        reply_preview="[skipped by group willingness]",
                    ),
                    turn_count=trace_obj.turn_index if trace_obj else None,
                )
                return

            if replaced_text is not None:
                raw_reply = replaced_text
            elif bubble_texts:
                raw_reply = "\n".join(bubble_texts)
            else:
                raw_reply = "".join(token_parts)
            clean_reply = sanitize_for_qq(raw_reply)
            if not clean_reply:
                clean_reply = sanitize_for_qq(card.fallback_lines[0])

            blocked, matched_rule = self.safety_filter.check(clean_reply)
            if blocked:
                fallback = (
                    card.moderation_fallback_lines[0]
                    if card.moderation_fallback_lines
                    else card.fallback_lines[0]
                )
                clean_reply = sanitize_for_qq(fallback)

            if self._is_expired(msg):
                self.telemetry.record(
                    QQInvocationRecord(
                        event_id=self.telemetry.next_event_id(),
                        channel_type=msg.channel_type,
                        session_id=session_id,
                        group_openid=msg.group_openid,
                        actor_openid=msg.actor_openid,
                        msg_id=msg.msg_id,
                        character_id=char_id,
                        kind="expired",
                        user_input=item.clean_text,
                        queue_wait_ms=queue_wait_ms,
                        qq_safety_blocked=blocked,
                        qq_safety_rule=matched_rule,
                        error="passive_reply_ttl_expired_after_llm",
                    )
                )
                return

            segments = split_qq_segments(clean_reply, self.config.max_segment_chars)
            for seq, seg in segments:
                await self.sender.send_reply(msg, seg, seq)

            turn_count = trace_obj.turn_index if trace_obj else None
            self.telemetry.record(
                QQInvocationRecord(
                    event_id=self.telemetry.next_event_id(),
                    channel_type=msg.channel_type,
                    session_id=session_id,
                    group_openid=msg.group_openid,
                    actor_openid=msg.actor_openid,
                    msg_id=msg.msg_id,
                    character_id=char_id,
                    kind="reply",
                    user_input=item.clean_text,
                    execution_path=trace_obj.execution_path if trace_obj else "",
                    queue_wait_ms=queue_wait_ms,
                    visible_ttft_ms=trace_obj.latency_ms.visible_ttft_ms if trace_obj else 0,
                    total_ms=trace_obj.latency_ms.total if trace_obj else 0,
                    prompt_tokens=trace_obj.cache_metrics.prompt_tokens if trace_obj else 0,
                    prompt_cache_hit_tokens=(
                        trace_obj.cache_metrics.prompt_cache_hit_tokens if trace_obj else 0
                    ),
                    prompt_cache_miss_tokens=(
                        trace_obj.cache_metrics.prompt_cache_miss_tokens if trace_obj else 0
                    ),
                    completion_tokens=trace_obj.cache_metrics.completion_tokens if trace_obj else 0,
                    thought_chars=len(thought_seen)
                    or (len(trace_obj.inner_monologue) if trace_obj else 0),
                    thought_stripped=bool(
                        thought_seen or (trace_obj and trace_obj.inner_monologue)
                    ),
                    expression=expr_seen
                    or (
                        trace_obj.streaming_buffer_gate.expr_parsed or ""
                        if trace_obj
                        else ""
                    ),
                    lorebook_hits=list(trace_obj.lorebook_hits) if trace_obj else [],
                    gate_retries=trace_obj.post_gate.retries if trace_obj else 0,
                    post_flush_replaced=(
                        replaced_text is not None
                        or (
                            trace_obj.streaming_buffer_gate.post_flush_violation
                            if trace_obj
                            else False
                        )
                    ),
                    pre_gate_deflected=bool(
                        trace_obj and trace_obj.pre_gate.get("deflect_in_character")
                    ),
                    qq_safety_blocked=blocked,
                    qq_safety_rule=matched_rule,
                    reply_segments_count=len(segments),
                    reply_preview=clean_reply[:160],
                ),
                turn_count=turn_count,
            )
        except Exception as exc:
            self.telemetry.record(
                QQInvocationRecord(
                    event_id=self.telemetry.next_event_id(),
                    channel_type=msg.channel_type,
                    session_id=session_id,
                    group_openid=msg.group_openid,
                    actor_openid=msg.actor_openid,
                    msg_id=msg.msg_id,
                    character_id=char_id,
                    kind="error",
                    user_input=item.clean_text,
                    queue_wait_ms=queue_wait_ms,
                    error=str(exc),
                )
            )
            if not self._is_expired(msg):
                await self.sender.send_reply(msg, self.config.busy_reply_text, 1)
        finally:
            self._in_flight.discard(session_id)
            self._update_queue_telemetry(session_id, msg, char_id)

    async def _execute_command(self, session_id: str, name: str, arg: str) -> str:
        chars = self.assets.list_characters()
        if name == "help":
            return (
                "可用指令：\n"
                "/characters — 查看可用角色\n"
                "/switch <角色ID或名称> — 切换当前会话角色并重置\n"
                "/reset — 重置当前会话记忆与状态\n"
                "/status — 查看当前角色与关系状态"
            )
        if name == "characters":
            lines = [f"- {c.name} ({c.id})" for c in chars]
            return "可选角色列表：\n" + "\n".join(lines)
        if name == "switch":
            target = arg.strip()
            matched = next(
                (c for c in chars if c.id == target or c.name == target),
                None,
            )
            if matched is None:
                return f"没找到角色「{target}」。发送 /characters 查看列表。"
            await self.switch_session_character(session_id, matched.id)
            return f"已切换为「{matched.name}」，会话记忆已重新开始。"
        if name == "reset":
            await self.reset_session(session_id)
            cur = self.assets.get_character_card(self.resolve_character_id(session_id))
            return f"已重置当前「{cur.name}」会话。"
        if name == "status":
            char_id = self.resolve_character_id(session_id)
            card = self.assets.get_character_card(char_id)
            try:
                st = await self.store.get_state(session_id)
                return (
                    f"角色：{card.name} ({card.id})\n"
                    f"轮次：{st.turn_count} | 阶段：{st.relationship_stage} | "
                    f"好感：{st.affection} | 心情：{st.mood}"
                )
            except SessionNotFoundError:
                return f"角色：{card.name} ({card.id}) | 尚未开始对话。"
        return "未知指令，发送 /help 查看说明。"

    async def reset_session(self, session_id: str) -> None:
        await self.orchestrator.async_queue.drain_session(session_id)
        char_id = self.resolve_character_id(session_id)
        await self.store.delete_session(session_id)
        await self.store.create_session(self.assets.get_initial_state(char_id, session_id))

    async def switch_session_character(self, session_id: str, character_id: str) -> None:
        # Validates character exists before mutating binding
        self.assets.get_character_card(character_id)
        self.bindings.set_character_id(session_id, character_id)
        await self.reset_session(session_id)

    async def drain_all(self, timeout_seconds: float = 15.0) -> None:
        for q in list(self._queues.values()):
            await asyncio.wait_for(q.join(), timeout=timeout_seconds)

    async def shutdown(self, timeout_seconds: float = 15.0) -> None:
        self._closing = True
        for q in list(self._queues.values()):
            await q.put(None)
        workers = list(self._workers.values())
        if workers:
            await asyncio.wait_for(
                asyncio.gather(*workers, return_exceptions=True),
                timeout=timeout_seconds,
            )
        self._queues.clear()
        self._workers.clear()

    def _resolve_session_identity(
        self, session_id: str, live_map: dict[str, dict[str, Any]]
    ) -> tuple[str, str, str]:
        meta = self.aliases.get_session_meta(session_id)
        if meta:
            return (
                meta.get("channel_type", "c2c"),
                meta.get("group_openid", ""),
                meta.get("actor_openid", ""),
            )
        live = live_map.get(session_id)
        if live:
            return (
                str(live.get("channel_type", "c2c")),
                str(live.get("group_openid", "")),
                str(live.get("actor_openid", "")),
            )
        return parse_session_id(session_id, self.config.group_session_scope)

    async def list_grouped_sessions(self) -> dict[str, Any]:
        """Merge persisted SQLite QQ sessions with live queue/token telemetry, grouped by group_openid."""
        snap = self.telemetry.get_snapshot(limit=1)
        live_map: dict[str, dict[str, Any]] = {
            str(s["session_id"]): s for s in snap.get("sessions", [])
        }
        persisted = await self.store.list_sessions()
        persisted_qq = [
            s for s in persisted if s.session_id.startswith(("qq_grp_", "qq_c2c_"))
        ]
        all_ids: list[str] = []
        seen: set[str] = set()
        for s in persisted_qq:
            all_ids.append(s.session_id)
            seen.add(s.session_id)
        for sid in live_map:
            if sid not in seen:
                all_ids.append(sid)
                seen.add(sid)

        char_names = {c.id: c.name for c in self.assets.list_characters()}
        groups_map: dict[str, dict[str, Any]] = {}
        c2c_list: list[dict[str, Any]] = []

        for sid in all_ids:
            ch_type, gid, aid = self._resolve_session_identity(sid, live_map)
            live = live_map.get(sid, {})
            try:
                st = await self.store.get_state(sid)
                char_id = st.character_id
                mood = st.mood
                expression = st.expression
                affection = st.affection
                stage = st.relationship_stage
                turn_count = st.turn_count
                scene = st.scene.model_dump(mode="json")
                last_active = (
                    st.updated_at.isoformat()
                    if st.updated_at
                    else str(live.get("last_active_at", ""))
                )
            except SessionNotFoundError:
                char_id = str(live.get("character_id") or self.resolve_character_id(sid))
                mood = "neutral"
                expression = "neutral"
                affection = 0.0
                stage = "stranger"
                turn_count = int(live.get("turn_count", 0))
                scene = {"location": "", "time_of_day": "afternoon", "activity": ""}
                last_active = str(live.get("last_active_at", ""))

            prompt_tok = int(live.get("prompt_tokens", 0))
            hit_tok = int(live.get("cache_hit_tokens", 0))
            entry: dict[str, Any] = {
                "session_id": sid,
                "channel_type": ch_type,
                "group_openid": gid,
                "group_alias": self.aliases.get_group_alias(gid) if gid else "",
                "actor_openid": aid,
                "member_alias": self.aliases.get_member_alias(aid) if aid else "",
                "character_id": char_id,
                "character_name": char_names.get(char_id, char_id),
                "mood": mood,
                "expression": expression,
                "affection": affection,
                "relationship_stage": stage,
                "turn_count": turn_count,
                "scene": scene,
                "in_flight": bool(live.get("in_flight", sid in self._in_flight)),
                "queue_depth": int(live.get("queue_depth", 0)),
                "total_calls": int(live.get("total_calls", 0)),
                "total_tokens": int(live.get("total_tokens", 0)),
                "prompt_tokens": prompt_tok,
                "cache_hit_tokens": hit_tok,
                "cache_hit_rate": round(hit_tok / prompt_tok, 4) if prompt_tok > 0 else 0.0,
                "overflow_count": int(live.get("overflow_count", 0)),
                "last_active_at": last_active,
            }
            if ch_type == "group":
                grp = groups_map.get(gid)
                if grp is None:
                    grp = {
                        "group_openid": gid,
                        "group_alias": self.aliases.get_group_alias(gid),
                        "member_count": 0,
                        "total_calls": 0,
                        "total_tokens": 0,
                        "in_flight_count": 0,
                        "last_active_at": "",
                        "members": [],
                    }
                    groups_map[gid] = grp
                grp["members"].append(entry)
                grp["member_count"] += 1
                grp["total_calls"] += entry["total_calls"]
                grp["total_tokens"] += entry["total_tokens"]
                grp["in_flight_count"] += int(entry["in_flight"])
                if last_active > grp["last_active_at"]:
                    grp["last_active_at"] = last_active
            else:
                c2c_list.append(entry)

        groups = sorted(groups_map.values(), key=lambda g: g["last_active_at"], reverse=True)
        for g in groups:
            g["members"].sort(key=lambda m: m["last_active_at"], reverse=True)
        c2c_list.sort(key=lambda m: m["last_active_at"], reverse=True)
        return {
            "groups": groups,
            "c2c": c2c_list,
            "aliases": self.aliases.dump_aliases(),
        }

    async def get_member_detail(
        self, session_id: str, *, knowledge_query: str = ""
    ) -> dict[str, Any]:
        """Return full member state, affection, recent messages, 3-tier memories, Lorebook & KB."""
        state = await self.store.get_state(session_id)
        char_id = state.character_id
        card = self.assets.get_character_card(char_id)
        snap = self.telemetry.get_snapshot(limit=1)
        live_map: dict[str, dict[str, Any]] = {
            str(s["session_id"]): s for s in snap.get("sessions", [])
        }
        ch_type, gid, aid = self._resolve_session_identity(session_id, live_map)

        messages = await self.store.get_messages(session_id)
        recent_messages = [m.model_dump(mode="json") for m in messages[-20:]]
        traces = await self.store.get_traces(session_id, limit=5)
        last_rag = (
            traces[0].rag_retrieval.model_dump(mode="json")
            if traces
            else None
        )

        # 3-tier memories
        profile_slots: list[dict[str, Any]] = []
        milestones: list[dict[str, Any]] = []
        episodic_memories: list[dict[str, Any]] = []
        if self.memory_store is not None:
            slots = await self.memory_store.list_profile_slots(char_id, session_id)
            profile_slots = [s.model_dump(mode="json") for s in slots]
            ms = await self.memory_store.list_milestones(char_id, session_id)
            milestones = [m.model_dump(mode="json") for m in ms]
            eps = await self.memory_store.list_episodic_memories(
                char_id, session_id, include_inactive=True
            )
            episodic_memories = [e.model_dump(mode="json") for e in eps]

        # Lorebook unlocked vs locked for this member's current stage & custom_flags
        lore_pack = self.assets.get_lorebook(char_id)
        cur_rank = _STAGE_RANK.get(state.relationship_stage, 0)
        lore_entries: list[dict[str, Any]] = []
        unlocked_count = 0
        for entry in lore_pack.entries:
            req_rank = _STAGE_RANK.get(entry.min_relationship_stage, 0)
            missing_flags = [f for f in entry.required_flags if not bool(state.custom_flags.get(f))]
            reasons: list[str] = []
            if not entry.enabled:
                reasons.append("disabled")
            if cur_rank < req_rank:
                reasons.append(f"stage>={entry.min_relationship_stage}")
            if missing_flags:
                reasons.append(f"flags:{','.join(missing_flags)}")
            unlocked = len(reasons) == 0
            if unlocked:
                unlocked_count += 1
            lore_entries.append(
                {
                    "id": entry.id,
                    "title": entry.title,
                    "triggers": entry.triggers,
                    "content": entry.content,
                    "priority": entry.priority,
                    "min_relationship_stage": entry.min_relationship_stage,
                    "required_flags": entry.required_flags,
                    "enabled": entry.enabled,
                    "unlocked": unlocked,
                    "lock_reason": " & ".join(reasons) if reasons else None,
                }
            )

        # Static character knowledge base (relationships, canon stories, style exemplars)
        q = knowledge_query.strip().lower()
        rel_pack = self.assets.get_relationships(char_id)
        rel_entries = [
            {
                "id": r.id,
                "target_name": r.target_name,
                "aliases": r.aliases,
                "relation_type": r.relation_type,
                "affiliation": r.affiliation,
                "attitude_and_vibe": r.attitude_and_vibe,
                "min_relationship_stage": r.min_relationship_stage,
            }
            for r in rel_pack.entries
            if not q
            or q in r.target_name.lower()
            or q in r.relation_type.lower()
            or q in r.attitude_and_vibe.lower()
            or any(q in a.lower() for a in r.aliases)
        ]

        canon_pack = self.assets.get_canon_episodes(char_id)
        canon_filtered = [
            {
                "id": ep.id,
                "story_id": ep.story_id,
                "story_category": ep.story_category,
                "title": ep.title,
                "summary": ep.summary,
                "participants": ep.participants,
                "keywords": ep.keywords,
                "min_relationship_stage": ep.min_relationship_stage,
            }
            for ep in canon_pack.episodes
            if not q
            or q in ep.title.lower()
            or q in ep.summary.lower()
            or any(q in k.lower() for k in ep.keywords)
            or any(q in p.lower() for p in ep.participants)
        ]

        style_pack = self.assets.get_style_exemplars(char_id)
        style_filtered = [
            {
                "id": ex.id,
                "mood_gear": ex.mood_gear,
                "situation": ex.situation,
                "zh_exemplar": ex.zh_exemplar,
                "trigger_keywords": ex.trigger_keywords,
            }
            for ex in style_pack.exemplars
            if not q
            or q in ex.situation.lower()
            or q in ex.zh_exemplar.lower()
            or q in ex.mood_gear.lower()
            or any(q in k.lower() for k in ex.trigger_keywords)
        ]

        return {
            "session_id": session_id,
            "channel_type": ch_type,
            "group_openid": gid,
            "group_alias": self.aliases.get_group_alias(gid) if gid else "",
            "actor_openid": aid,
            "member_alias": self.aliases.get_member_alias(aid) if aid else "",
            "character": {
                "id": card.id,
                "name": card.name,
                "expressions": card.expressions,
            },
            "state": state.model_dump(mode="json"),
            "recent_messages": recent_messages,
            "memories": {
                "profile_slots": profile_slots,
                "milestones": milestones,
                "episodic_memories": episodic_memories,
            },
            "lorebook": {
                "unlocked_count": unlocked_count,
                "total_count": len(lore_entries),
                "entries": lore_entries,
            },
            "knowledge_base": {
                "relationships_total": len(rel_pack.entries),
                "relationships": rel_entries[:40],
                "canon_episodes_total": len(canon_pack.episodes),
                "canon_episodes": canon_filtered[:40],
                "style_exemplars_total": len(style_pack.exemplars),
                "style_exemplars": style_filtered[:30],
                "last_turn_rag_hits": last_rag,
            },
        }

    async def patch_member_state(
        self, session_id: str, updates: dict[str, Any]
    ) -> CharacterState:
        """Safely apply debug state overrides after draining any queued async work."""
        await self.orchestrator.async_queue.drain_session(session_id)
        current = await self.store.get_state(session_id)
        clean: dict[str, Any] = {}
        for k, v in updates.items():
            if k not in _ALLOWED_PATCH_FIELDS or v is None:
                continue
            if k == "affection":
                clean["affection"] = max(0.0, min(100.0, float(v)))
            elif k == "relationship_stage":
                if v not in _STAGE_RANK:
                    raise ValueError(f"Invalid relationship_stage: {v}")
                clean["relationship_stage"] = v
            elif k == "scene" and isinstance(v, dict):
                clean["scene"] = {**current.scene.model_dump(mode="json"), **v}
            elif k == "custom_flags" and isinstance(v, dict):
                clean["custom_flags"] = v
            else:
                clean[k] = v
        if not clean:
            raise ValueError("No valid state fields to update.")
        return await self.store.update_state_columns(session_id, clean)

    def get_extra_info(self) -> dict[str, Any]:
        return {
            "group_session_scope": self.config.group_session_scope,
            "max_queue_depth": self.config.max_queue_depth,
            "passive_reply_ttl_seconds": self.config.passive_reply_ttl_seconds,
            "max_segment_chars": self.config.max_segment_chars,
            "safety_rule_count": self.safety_filter.rule_count,
            "bindings": self.bindings.list_bindings(),
            "characters": [
                {"id": c.id, "name": c.name} for c in self.assets.list_characters()
            ],
        }
