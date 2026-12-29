"""Core QQ Bot Bridge: Choice B per-session bounded serial queue + TurnOrchestrator + telemetry."""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol
from weakref import WeakValueDictionary

from backend.adapters.qq_bot import social_entry
from backend.adapters.qq_bot.audience import speaker_policy_for_actor, verified_qq_audience
from backend.adapters.qq_bot.bridge_admin import _BridgeAdminMixin
from backend.adapters.qq_bot.bridge_delivery import PlatformRejected, TextDelivery, is_fallback_text
from backend.adapters.qq_bot.bridge_media import (
    _INTERACTION_TAG,
    _BridgeMediaMixin,
    _RecentImage,
    quoted_reply_words,
)
from backend.adapters.qq_bot.bridge_sessions import SessionCoordinator
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.delivery_ledger import DeliveryLedger
from backend.adapters.qq_bot.formatter import (
    group_reply_text,
    split_qq_segments,
)
from backend.adapters.qq_bot.group_repeats import GroupRepeats, RepeatCheck
from backend.adapters.qq_bot.group_social import Decision, SocialTracker
from backend.adapters.qq_bot.message_content import (
    ParsedQQMessage,
    attachment_evidence,
    format_model_user_input,
    parse_qq_message,
)
from backend.adapters.qq_bot.participation import Participation
from backend.adapters.qq_bot.performance import outcome
from backend.adapters.qq_bot.safety_filter import QQPlatformSafetyFilter
from backend.adapters.qq_bot.session_router import (
    QQAliasStore,
    QQBindingStore,
    QQIncomingMessage,
    build_session_id,
    compatible_group_route,
    confirmed_member_route,
    parse_session_id,
    parse_slash_command,
)
from backend.adapters.qq_bot.sticker_service import StickerService
from backend.adapters.qq_bot.telemetry import QQInvocationRecord, QQTelemetryHub
from backend.adapters.usage_meter import collect_usage
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.errors import SessionConflictError, SessionNotFoundError
from backend.engine.shared.models import (
    CharacterState,
    GroupContext,
    GroupImageItem,
    GroupMessageItem,
    ImageEvidence,
    SpeakerPolicy,
    TurnTrace,
)
from backend.engine.shared.protocols import (
    AssetProviderProtocol,
    EmbeddingProviderProtocol,
    LLMClientProtocol,
    MemoryStoreProtocol,
    SessionStoreProtocol,
    TokenizerProtocol,
)
from backend.engine.shared.turn_budget import ingress_budget

_FACT_CHECK_PATTERNS = re.compile(
    r"(真的吗|真的假的|帮我查|查一下|查查|核实|确认一下|是哪位|到底是谁|"
    r"是不是真的|认真问你|说正经的|严肃点|别开玩笑)"
)
_PLAYFUL_PATTERNS = re.compile(
    r"(猜猜|像不像|是不是你同学|你同学|cos|玩梗|梗|哈哈|笑死|假装|扮演|"
    r"如果是你|离谱|什么鬼)"
)
_IMAGE_REFERENCE_PATTERNS = re.compile(
    r"(刚才.{0,4}图|刚发.{0,4}图|上面.{0,4}图|那张图|这张图|最新.{0,2}图|"
    r"前一张|上一张|上一个呢|图里|图中|图片里|这个.{0,3}(?:是什么|是谁|哪)|"
    r"那个.{0,3}(?:是什么|是谁|哪))"
)
_IMAGE_HINT = re.compile(r"你同学|你的同学|再想想|再仔细看看|再看看|你确定|这只|那只|这个多少钱|那这个呢|眼熟吗")
_IMAGE_NAMED_SENDER_PATTERN = re.compile(
    r"(?P<name>[\u4e00-\u9fffA-Za-z0-9_]{1,12})(?:发|拍|上传)的"
)
_ALLOWED_PATCH_FIELDS = frozenset(
    {
        "mood",
        "expression",
        "affection",
        "relationship_stage",
        "scene",
        "next_turn_anchor",
        "next_turn_anchor_for_turn",
        "custom_flags",
    }
)


class ReplySenderProtocol(Protocol):
    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> str | None: ...


def _quoted_self(recent: list[GroupMessageItem], ref: str, excerpt: str,
                 author: str = "", bot_id: str = "") -> bool:
    """Only resolve against this room. A known ID wins over copied text."""
    by_id = [item for item in recent if item.matches_reference(ref)]
    if by_id:
        return len(by_id) == 1 and by_id[0].is_self
    if author and bot_id:
        return author == bot_id
    words = quoted_reply_words(excerpt)
    matching = [item for item in recent if words and item.content.split() == words]
    return len(matching) == 1 and matching[0].is_self


@dataclass
class _QueuedMessage:
    msg: QQIncomingMessage
    session_id: str
    clean_text: str
    enqueued_at: float
    audit: Decision = field(default_factory=Decision)
    group_recent: list[GroupMessageItem] = field(default_factory=list)
    random_trigger: bool = False
    reaction_only: bool = False
    solo_only: bool = False
    sticker_decided: bool = False
    prepend_attempted: bool = False
    repeat: RepeatCheck | None = None
    request_tag: str = ""
    quote_author_id: str = ""
    reply_to_speaker_fallback: str = ""
    reply_to_excerpt: str = ""
    interaction_target: str = ""
    interaction_target_openid: str = ""
    original_text: str = ""
    pending_image: ParsedQQMessage | None = None
    attachments: list[ImageEvidence] = field(default_factory=list)
    recent_images: list[GroupImageItem] = field(default_factory=list)
    image_reference_missing: bool = False
    playful_mode: bool = False
    fact_check_mode: bool = False

    @property
    def generation(self) -> int:
        return self.audit.generation

    @property
    def auth_version(self) -> int:
        return self.audit.auth_version


@dataclass
class _PendingGroupTurn:
    item: _QueuedMessage
    timer: asyncio.Task[None] | None = None


class NoopReplySender:
    """Used in --mock / console simulation mode to capture outbound replies."""

    def __init__(self, config: QQBotConfig | None = None) -> None:
        self.config = config
        self.sent: list[tuple[str, int, str]] = []

    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> str:
        if msg.channel_type == "group":
            text = group_reply_text(text, msg.reply_mention_openid, self.config, mention=msg.group_reply_mention)
        self.sent.append((msg.msg_id, msg_seq, text))
        return f"sim-{msg.msg_id}-{msg_seq}"


class QQBotBridge(_BridgeMediaMixin, _BridgeAdminMixin):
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
        embedding_provider: EmbeddingProviderProtocol | None = None,
        tokenizer: TokenizerProtocol | None = None,
        bindings: QQBindingStore | None = None,
        aliases: QQAliasStore | None = None,
        safety_filter: QQPlatformSafetyFilter | None = None,
        telemetry: QQTelemetryHub | None = None,
        rng: Callable[[], float] | None = None,
        vision_captioner: Any | None = None,
        sticker_llm: LLMClientProtocol | None = None,
    ) -> None:
        self.config = config
        self.assets = assets
        self.store = store
        self.delivery = DeliveryLedger(
            getattr(store, "db_file_path", None), assets.get_config().pipeline.understanding.qq_receipt_window_hours,
        )
        self.memory_store = memory_store
        self.embedding_provider = embedding_provider
        self.tokenizer = tokenizer
        self.orchestrator = orchestrator
        self.sender = sender
        if isinstance(sender, NoopReplySender):
            sender.config = config
        self._sim_sender = NoopReplySender(config)
        self.bindings = bindings or QQBindingStore(
            default_character_id=config.default_character_id,
            bindings_file=config.bindings_file,
        )
        self.aliases = aliases or QQAliasStore(config.aliases_file or None)
        self.safety_filter = safety_filter or QQPlatformSafetyFilter(
            config.safety_words_file or None
        )
        self.telemetry = telemetry or QQTelemetryHub(diagnostic_body_hours=config.diagnostic_body_hours)

        self._queues: dict[str, asyncio.Queue[_QueuedMessage | None]] = {}
        self._workers: dict[str, asyncio.Task[None]] = {}
        self._in_flight: set[str] = set()
        self._closing = False
        self._group_history: dict[str, deque[GroupMessageItem]] = {}
        self._participation = Participation()
        self.social = SocialTracker()
        self.stickers = StickerService(self, sticker_llm)
        self.repeats = GroupRepeats(self)
        self._room_character: dict[str, str] = {}
        self.sessions = SessionCoordinator(self)
        self._pending_group_turns: dict[str, _PendingGroupTurn] = {}
        self._group_in_flight: dict[str, tuple[str, float]] = {}
        self._group_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._preempted_msg_ids: set[str] = set()
        self._recent_images: dict[str, deque[_RecentImage]] = {}
        self._known_bot_openids: set[str] = set()
        self._self_bot_id: str = ""
        self._self_bot_name: str = ""
        self._rng: Callable[[], float] = rng if rng is not None else random.random
        self._vision_captioner = vision_captioner
        self._owns_vision_captioner = False
        self._known_entity_terms_cache: set[str] | None = None
        self._ops: Any = None

    @property
    def ops(self) -> Any:
        if self._ops is None:
            from backend.adapters.qq_bot.console_ops import ConsoleOps

            self._ops = ConsoleOps(self)
        return self._ops

    def set_bot_identity(self, bot_id: str = "", bot_name: str = "") -> None:
        bid = bot_id.strip()
        bname = bot_name.strip()
        if bid:
            self._self_bot_id = bid
            self._known_bot_openids.add(bid)
        if bname:
            self._self_bot_name = bname

    def _is_self_mention(self, openid: str, resolved_name: str, card_name: str) -> bool:
        if self._self_bot_id and openid and openid == self._self_bot_id:
            return True
        self_names = {n for n in (card_name, self._self_bot_name) if n}
        return bool(resolved_name and resolved_name in self_names)

    def get_runtime_settings(self) -> dict[str, Any]:
        return {**self.config.runtime_settings(), "group_repeat_probability": self.repeat_probability}

    @property
    def repeat_probability(self) -> float:
        rate = self.config.group_repeat_probability
        return rate if rate is not None else self.assets.get_config().pipeline.understanding.group_repeat_probability

    def update_runtime_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        self.repeats.settings_changed(self.config.apply_runtime_settings(updates))
        return self.get_runtime_settings()

    def _learn_mentions(self, msg: QQIncomingMessage) -> None:
        if msg.author_is_bot and msg.actor_openid:
            self._known_bot_openids.add(msg.actor_openid)
        for m in msg.mentions:
            if m.is_bot and m.openid:
                self._known_bot_openids.add(m.openid)
        history = self._group_history.get(msg.group_openid)
        if history and (msg.author_is_bot or msg.mentions):
            for index, row in enumerate(history):
                if not row.is_bot and row.speaker_id in self._known_bot_openids:
                    history[index] = row.model_copy(update={"is_bot": True})

    def _available_char_ids(self) -> list[str]:
        return [c.id for c in self.assets.list_characters()]

    def resolve_character_id(self, session_id: str) -> str:
        return self.bindings.get_character_id(session_id, self._available_char_ids())

    def is_shared_session(self, session_id: str) -> bool:
        if not session_id.startswith("qq_grp_"):
            return False
        # Protect both shared and unresolved legacy routes, even after a scope switch.
        return self.config.group_session_scope == "shared_group" or not confirmed_member_route(
            session_id, self.aliases.get_session_meta(session_id)
        )

    def require_individual_session(self, session_id: str) -> None:
        if self.is_shared_session(session_id):
            raise SessionConflictError("共享群会话或未核验的群会话不能重置、切换或修改资料。")

    def _env_owners(self) -> set[str]:
        return {x.strip() for x in self.config.owner_openids if x.strip()}

    def is_owner_openid(self, actor_openid: str) -> bool:
        return self.aliases.is_owner(actor_openid, self._env_owners())

    def list_owner_openids(self) -> list[str]:
        revoked = set(self.aliases.get_revoked_env_owners())
        merged = (self._env_owners() - revoked) | set(self.aliases.get_owner_openids())
        return sorted(merged)

    async def set_owner_openid(
        self,
        actor_openid: str,
        is_owner: bool,
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        return await self.sessions.owner(actor_openid, is_owner, session_id)

    def session_generation(self, session_id: str) -> int:
        return self.bindings.generation(session_id)

    def auth_version(self, actor_openid: str) -> int:
        # A changed environment grant or disabled policy at restart must not
        # resurrect a previously privileged settlement ticket.
        return (4 * self.aliases.auth_version(actor_openid)
                + 2 * int(not self.config.owner_lock_enabled) + int(self.is_owner_openid(actor_openid)))

    def ticket_current(self, item: _QueuedMessage) -> bool:
        return self.sessions.valid(item.session_id, item.msg.actor_openid, item.generation, item.auth_version)

    def build_speaker_policy(
        self, actor_openid: str, *, member_alias: str = ""
    ) -> SpeakerPolicy | None:
        if not self.config.owner_lock_enabled:
            return None
        return speaker_policy_for_actor(
            is_owner=self.is_owner_openid(actor_openid),
            role_title=self.config.owner_role_title,
            member_alias=member_alias,
            allow_long_term_memory=self.config.non_owner_allow_long_term_memory,
        )

    def _reload_jieba_for_character(self, character_id: str) -> None:
        if self.tokenizer is None:
            return
        lore = self.assets.get_lorebook(character_id)
        terms: list[str] = []
        for entry in lore.entries:
            terms.append(entry.title)
            terms.extend(entry.triggers)
        rel_pack = self.assets.get_relationships(character_id)
        for rel in rel_pack.entries:
            terms.append(rel.target_name)
            terms.extend(a for a in rel.aliases if len(a.strip()) >= 2)
        canon_pack = self.assets.get_canon_episodes(character_id)
        for ep in canon_pack.episodes:
            terms.append(ep.title)
            terms.extend(ep.entities)
            terms.extend(ep.keywords)
            terms.extend(ep.participants)
        style_pack = self.assets.get_style_exemplars(character_id)
        for ex in style_pack.exemplars:
            terms.extend(ex.trigger_keywords)
        self.tokenizer.load_character_terms(character_id, terms)

    async def _embed_single(self, text: str) -> list[float]:
        if self.embedding_provider is not None:
            vecs = await self.embedding_provider.embed_documents([text])
            if vecs and vecs[0]:
                return vecs[0]
        return [0.0]

    def _resolve_actor_openid_for_session(self, session_id: str) -> str:
        meta = self.aliases.get_session_meta(session_id)
        if meta:
            return meta.get("actor_openid", "")
        _, _, aid = parse_session_id(session_id, self.config.group_session_scope)
        return aid

    async def _ensure_session_exists(self, session_id: str, character_id: str) -> CharacterState:
        try:
            state = await self.store.get_state(session_id)
            if state.character_id != character_id:
                raise SessionConflictError("会话角色与当前绑定不一致，请先核对绑定。")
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

    async def _safe_send(
        self,
        msg: QQIncomingMessage,
        text: str,
        msg_seq: int,
        receipts: list[str] | None = None,
        failures: list[str] | None = None,
    ) -> bool:
        """Send via the real sender, or the capture sender for console-simulated messages.

        Send failures (e.g. platform 404 invalid group_id) are recorded and swallowed
        so they can never kill the session worker or raise into console endpoints.
        """
        if msg.channel_type == "group" and (social_entry.is_self_bot_author(self, msg) or (not msg.mentioned and social_entry.is_bot_author(self, msg))):
            return False
        sender = self._sim_sender if msg.simulated else self.sender
        try:
            remaining = self.config.passive_reply_ttl_seconds - (time.time() - msg.received_at.timestamp())
            cap = self.assets.get_config().pipeline.understanding.qq_delivery_timeout_seconds
            if remaining <= 0:
                return False
            async with asyncio.timeout(min(cap, remaining)):
                receipt = await sender.send_reply(msg, text, msg_seq)
            if not isinstance(receipt, str) or not receipt.strip():
                return False
            if receipts is not None:
                if receipt.strip() in receipts:
                    return False
                receipts.append(receipt.strip())
            return True
        except Exception as exc:
            if failures is not None:
                failures.append("rejected" if isinstance(exc, PlatformRejected) else "unknown")
            self.telemetry.record(
                QQInvocationRecord(
                    event_id=self.telemetry.next_event_id(),
                    channel_type=msg.channel_type,
                    session_id=build_session_id(msg, self.config.group_session_scope),
                    group_openid=msg.group_openid,
                    actor_openid=msg.actor_openid,
                    msg_id=msg.msg_id,
                    kind="error",
                    reply_preview=text[:120],
                    error=f"send_reply_failed: {exc}",
                )
            )
            return False

    def _group_rhythm_active(self, group_openid: str) -> bool:
        if not self.config.group_rhythm_enabled:
            return False
        canary = self.config.group_rhythm_canary_groups
        return not canary or group_openid in canary

    def _recent_image_index_active(self, group_openid: str) -> bool:
        if not self.config.recent_image_index_enabled:
            return False
        canary = self.config.group_rhythm_canary_groups
        return not canary or group_openid in canary

    def _maybe_abort_group_flight(
        self, msg: QQIncomingMessage, random_trigger: bool
    ) -> None:
        if msg.channel_type != "group" or not self._group_rhythm_active(msg.group_openid):
            return
        flight = self._group_in_flight.get(msg.group_openid)
        if flight is None:
            return
        old_msg_id, started_at = flight
        if old_msg_id == msg.msg_id:
            return
        age = time.perf_counter() - started_at
        if (msg.mentioned and not random_trigger) or age > float(
            self.config.group_in_flight_max_age_seconds
        ):
            self._preempted_msg_ids.add(old_msg_id)
            self.ops.abort_msg(old_msg_id)

    async def _enqueue_item(self, item: _QueuedMessage) -> None:
        if self._closing or not self.ticket_current(item):
            item.audit.skip("stale")
            self._finish_sample(item.msg, item.audit)
            return
        session_id = item.session_id
        msg = item.msg
        char_id = self.resolve_character_id(session_id)
        if session_id not in self._queues:
            self._queues[session_id] = asyncio.Queue(maxsize=self.config.max_queue_depth)
            self._workers[session_id] = asyncio.create_task(self._worker_loop(session_id))
        queue = self._queues[session_id]
        if queue.full():
            await self.sessions.overflow(session_id, msg, item.audit, item.original_text or item.clean_text)
            self._finish_sample(item.msg, item.audit)
            return
        item.audit.metrics.queued = True
        item.audit.metrics.offset("admission")
        if item.repeat:
            item.repeat.enqueue()
        queue.put_nowait(item)
        self._update_queue_telemetry(session_id, msg, char_id)

    def _merge_group_turns(self, existing: _QueuedMessage, newer: _QueuedMessage) -> None:
        existing.audit.skip("merged")
        self._finish_sample(existing.msg, existing.audit)
        existing.audit = newer.audit
        existing.group_recent = newer.group_recent
        existing.clean_text = f"{existing.clean_text}\n{newer.clean_text}".strip()
        existing.original_text = f"{existing.original_text}\n{newer.original_text}".strip()
        existing.msg = newer.msg
        existing.enqueued_at = newer.enqueued_at
        existing.random_trigger = existing.random_trigger and newer.random_trigger
        existing.attachments.extend(newer.attachments)
        existing.recent_images = self._merge_image_items(
            existing.recent_images, newer.recent_images
        )
        existing.image_reference_missing = bool(
            newer.image_reference_missing
            or (existing.image_reference_missing and not newer.recent_images)
        )
        if newer.fact_check_mode:
            existing.fact_check_mode = True
            existing.playful_mode = False
        elif not existing.fact_check_mode and newer.playful_mode:
            existing.playful_mode = True
        if newer.interaction_target:
            existing.interaction_target = newer.interaction_target
            existing.interaction_target_openid = newer.interaction_target_openid
        if newer.reply_to_excerpt:
            existing.reply_to_excerpt = newer.reply_to_excerpt
            existing.quote_author_id = newer.quote_author_id
        if newer.reply_to_speaker_fallback:
            existing.reply_to_speaker_fallback = newer.reply_to_speaker_fallback

    async def _buffer_group_turn(self, item: _QueuedMessage, *, mention: bool) -> None:
        item.audit.metrics.queued = True
        gid = item.msg.group_openid
        pending = self._pending_group_turns.get(gid)
        # A passive image has its own eligibility, evidence and quota. Never transfer
        # its authority or attachment to the next text/mention during coalescing.
        if pending is not None and (pending.item.msg.actor_openid != item.msg.actor_openid
                                    or pending.item.pending_image or item.pending_image):
            await self._flush_pending_group_turn(gid)
            pending = None
        if pending is None:
            pending = _PendingGroupTurn(item=item)
            self._pending_group_turns[gid] = pending
        else:
            if pending.timer is not None:
                pending.timer.cancel()
            self._merge_group_turns(pending.item, item)
        if mention:
            await self._flush_pending_group_turn(gid)
        else:
            pending.timer = asyncio.create_task(self._group_window_timer(gid, pending))

    async def _flush_pending_group_turn(self, group_openid: str) -> None:
        pending = self._pending_group_turns.pop(group_openid, None)
        if pending is None:
            return
        if pending.timer is not None and pending.timer is not asyncio.current_task():
            pending.timer.cancel()
        await self._enqueue_item(pending.item)

    async def _group_window_timer(self, group_openid: str, pending: _PendingGroupTurn) -> None:
        try:
            await asyncio.sleep(float(self.config.group_observation_window_seconds))
        except asyncio.CancelledError:
            return
        if self._pending_group_turns.get(group_openid) is pending:
            self._pending_group_turns.pop(group_openid, None)
            await self._enqueue_item(pending.item)

    def _finish_sample(self, msg: QQIncomingMessage, audit: Decision) -> None:
        try:
            self.delivery.finish_inbound(msg, audit.key, outcome(audit))
        except Exception as exc:
            self.delivery.paused.add(build_session_id(msg, self.config.group_session_scope))
            audit.mark("failed", "journal_conflict")
            logging.getLogger(__name__).error("QQ receipt journal unavailable (%s)", type(exc).__name__)
        self.telemetry.performance.finish(audit, msg.channel_type, self.assets.get_config().pipeline.understanding)

    async def handle_incoming(self, msg: QQIncomingMessage) -> None:
        """Non-blocking entrypoint called from botpy event handlers or simulator."""
        if self._closing:
            return
        if msg.simulated and getattr(self.store, "db_file_path", None) is not None:
            raise SessionConflictError("模拟消息不能写入正式会话")
        audit = self.social.begin(msg, self.assets.get_config()) if msg.channel_type == "group" else Decision()
        audit.simulated = msg.simulated
        if audit.status == "skipped":
            if audit.action == "sticker":
                self.stickers.note("request", msg.group_openid, "duplicate")
            self._finish_sample(msg, audit)
            return
        try:
            sid = build_session_id(msg, self.config.group_session_scope)
            audit.generation = self.session_generation(sid)
            audit.auth_version = self.auth_version(msg.actor_openid)
            inbound = _QueuedMessage(msg, sid, "", time.perf_counter(), audit=audit)
            if not await self.delivery.admit(self, inbound):
                return
            await self.sessions.admit(msg, audit)
        except Exception:
            audit.mark("failed", "admission")
            raise
        finally:
            if not audit.metrics.queued:
                self._finish_sample(msg, audit)

    async def _admit(self, msg: QQIncomingMessage, audit: Decision) -> None:
        room_bot_id = msg.room_bot_id(self._self_bot_id)
        parsed = parse_qq_message(
            msg,
            alias_lookup=self.aliases.get_member_name,
            is_bot_openid=lambda oid: oid in (room_bot_id, self._self_bot_id),
        )
        clean_text = parsed.text
        if msg.channel_type == "group" and self._is_expired(msg):
            session = build_session_id(msg, self.config.group_session_scope)
            self._record_expiry(msg, audit, session, self.resolve_character_id(session), clean_text, 0)
            return
        session_id = build_session_id(msg, self.config.group_session_scope)
        if msg.channel_type == "group" and not await compatible_group_route(self.store, self.aliases, session_id, msg):
            logging.getLogger(__name__).warning("qq_group_route_unverified")
            audit.skip("route_unverified")
            return
        if not self.sessions.valid(session_id, msg.actor_openid, audit.generation, audit.auth_version):
            audit.skip("stale")
            return
        char_id = self.resolve_character_id(session_id)
        repeat = self.repeats.observe(msg, parsed, char_id)
        if await self.stickers.intake(msg, clean_text, audit):
            if audit.status == "observed":
                audit.skip("sticker_intake")
            return
        if not parsed.has_any_content and not repeat:
            audit.skip("empty")
            return
        self.aliases.record_member_name(msg.actor_openid, msg.sender_name)
        self.aliases.record_session_meta(
            session_id,
            channel_type=msg.channel_type,
            group_openid=msg.group_openid,
            actor_openid=msg.actor_openid,
            sender_name=msg.sender_name,
        )

        group_recent: list[GroupMessageItem] = []
        random_trigger = False
        interaction_target = interaction_target_openid = ""
        if msg.channel_type == "group":
            self._learn_mentions(msg)
            room = msg.group_openid
            self.social.bind(audit, msg, session_id, char_id)
            if self._room_character.get(room, char_id) != char_id:
                self._group_history.pop(room, None)
            self._room_character[room] = char_id
            self._participation.stats["observed"] += 1
            if msg.mentioned:
                self._participation.unanswered[room] = 0
            # Snapshot history BEFORE the trigger itself enters the buffer
            group_recent = list(self._group_history.get(msg.group_openid, ()))
            quoted_self = _quoted_self(
                group_recent, msg.ref_msg_idx, parsed.quote_excerpt, parsed.quote_author_openid, room_bot_id
            )
            if msg.mentioned and not social_entry.is_bot_author(self, msg):
                try:
                    self_name = self.assets.get_character_card(char_id).name or char_id
                except Exception:
                    self_name = char_id
                interaction_target, interaction_target_openid = self._detect_group_interaction_target(
                    msg, clean_text, self_name
                )
                if (parsed.quote_author_openid and parsed.quote_author_openid != interaction_target_openid
                        and not quoted_self):
                    interaction_target, interaction_target_openid = "", ""
                if interaction_target_openid:
                    # The only inline token may be our own room ID for a reversed invitation.
                    clean_text = parsed.text = re.sub(
                        _INTERACTION_TAG, lambda _: interaction_target, clean_text, count=1,
                    )
            # Never place the transient sticker's filename or signed link in history.
            live_sticker = bool(repeat and repeat.url)
            history_text = "[群聊表情]" if live_sticker else parsed.group_history_text()
            self._observe_group(msg, history_text, event_key=audit.key)
            if live_sticker:
                path, tag = "repeat", ""
            else:
                path, tag = social_entry.choose_path(
                    self, msg, parsed, group_recent, audit, session_id, char_id,
                    quoted_self, repeat=repeat is not None,
                )
            if parsed.images:
                img_text, gates = parsed.image_text or clean_text, self.assets.get_config().gates
                directed = bool(
                    msg.mentions or msg.raw_mentions or ((msg.ref_msg_idx or parsed.quote_excerpt) and not quoted_self)
                )
                rejected = audit.detail in {
                    "image_not_public", "directed_elsewhere", "bot_author", "other_question",
                    "other_bot_question", "other_bot", "other_or_disabled", "ambiguous", "muted",
                } or bool(audit.social and audit.social.target == "other")
                blocked = not msg.mentioned and (
                    directed or msg.author_is_bot or msg.actor_openid in self._known_bot_openids
                    or not msg.actor_openid or not msg.msg_id or msg.simulated or msg.message_type == 103
                    or bool(msg.ark_data or parsed.quote_lines or parsed.extra_notes)
                    or any(im.origin != "current" or not im.url for im in parsed.images)
                    or self.safety_filter.check(img_text)[0] or bool(img_text and (
                        re.search(gates.web_search_sensitive, img_text)
                        or re.search(gates.group_visual_unsafe, img_text)
                        or any(re.search(p, img_text) for p in gates.pre_gate.prompt_injection_patterns)
                    ))
                )
                if not rejected and not blocked:
                    self._remember_images(msg, parsed, [], clean_text)
            if not path:
                return
            random_trigger = not msg.mentioned
            if path != "text":
                await self._enqueue_item(_QueuedMessage(
                    msg=msg, session_id=session_id, clean_text=clean_text, audit=audit,
                    enqueued_at=time.perf_counter(), group_recent=group_recent,
                    request_tag=tag, random_trigger=random_trigger, reaction_only=path == "reaction",
                    solo_only=path == "solo",
                    repeat=repeat if path == "repeat" else None,
                ))
                return
        elif not (parsed.images or parsed.quote_lines or parsed.extra_notes):
            tag = self.stickers.explicit(msg, clean_text)
            if tag:
                await self._enqueue_item(_QueuedMessage(
                    msg=msg, session_id=session_id, clean_text=clean_text, audit=audit,
                    enqueued_at=time.perf_counter(), request_tag=tag,
                ))
                return

        # Destructive commands fence queued work and settle current sends.
        # (never parse commands from randomly sampled plain group chatter or peer bots)
        cmd = parse_slash_command(clean_text) if not random_trigger and not social_entry.is_bot_author(self, msg) else None
        if cmd is not None:
            audit.mark("selected", "command", "command")
            try:
                reply_text = await self._execute_command(session_id, cmd.name, cmd.arg)
            except (SessionConflictError, TimeoutError):
                reply_text = "上个操作还在处理中，暂未确认完成。请稍后用 /status 核对。"
            post_generation = self.session_generation(session_id)
            audit.skip("expired")
            if not self._is_expired(msg):
                cmd_seq = 0
                for _, seg in split_qq_segments(reply_text, self.config.max_segment_chars):
                    if not self.sessions.valid(session_id, msg.actor_openid, post_generation, audit.auth_version):
                        audit.skip("stale")
                        break
                    cmd_seq += 1
                    if not await self.sessions.notice(msg, seg, cmd_seq, "command", audit):
                        audit.mark("unknown", "partial" if audit.segments else "command_delivery")
                        break
                    audit.segments += 1
                    audit.mark("sent", "command")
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
                    reply_segments_count=audit.segments,
                    reply_sent=bool(audit.segments),
                    delivery_result=outcome(audit),
                    timings_ms=audit.metrics.ms,
                    reply_preview=reply_text[:120],
                )
            )
            return

        if msg.channel_type == "group":
            self._maybe_abort_group_flight(msg, random_trigger)

        interaction_excerpt = ""
        if msg.channel_type == "group" and not random_trigger:
            if interaction_target_openid and not (parsed.quote_excerpt or msg.ref_msg_idx):
                for recent in reversed(group_recent):
                    if (
                        recent.speaker_id == interaction_target_openid
                        and not recent.is_bot
                        and recent.content.strip()
                    ):
                        interaction_excerpt = recent.content[:160]
                        break

        if msg.channel_type == "group" and await self.sessions.burst_limited(msg, audit):
            return

        model_text = clean_text
        recent_image_items: list[GroupImageItem] = []
        image_reference_missing = False
        playful_mode = False
        fact_check_mode = False
        # Process unsolicited images after queue, cooldown and freshness checks.
        shared_image = bool(audit.social and audit.social.reason == "image_share")
        if shared_image:
            parsed.text = model_text = clean_text = parsed.image_text
        pending_image = parsed if parsed.images else None
        captions: list[str] = []
        image_statuses: list[str] = []
        if pending_image is None and (parsed.quote_lines or parsed.extra_notes):
            model_text = format_model_user_input(parsed, captions)

        if msg.channel_type == "group":
            if self._group_rhythm_active(msg.group_openid):
                playful_mode, fact_check_mode = self._detect_group_modes(clean_text)
            if parsed.images:
                self._remember_images(msg, parsed, captions, clean_text)
            elif self._recent_image_index_active(msg.group_openid) and (
                parsed.quote_excerpt or msg.ref_msg_idx or _IMAGE_REFERENCE_PATTERNS.search(clean_text)
                or _IMAGE_HINT.search(clean_text)
            ):
                selected = self._resolve_recent_images(
                    msg.group_openid, clean_text, speaker=msg.actor_openid,
                    reference=msg.ref_msg_idx, quote=parsed.quote_excerpt, quote_is_self=quoted_self,
                )
                if selected:
                    card_name = char_id
                    try:
                        card_name = self.assets.get_character_card(char_id).name or char_id
                    except Exception:
                        pass
                    with collect_usage(audit.metrics.usage), audit.metrics.duration("vision"):
                        await self._ensure_recent_image_captions(
                            msg, card_name, clean_text, group_recent, selected
                        )
                    recent_image_items = [
                        GroupImageItem(
                            image_id=img.image_id,
                            msg_id=img.msg_id,
                            speaker_id=img.speaker_id,
                            speaker_name=img.speaker_name,
                            caption=img.caption,
                            entities=img.entities,
                            timestamp=img.timestamp,
                            origin=img.origin,
                            url="",  # never persist signed attachment URLs in traces
                        )
                        for img in selected
                    ]
                elif _IMAGE_REFERENCE_PATTERNS.search(clean_text):
                    image_reference_missing = True

        # Offer only a directly adjacent, already captioned image to semantic corrections.
        # The engine drops this candidate before retrieval unless L1 confirms the intent.
        if (msg.channel_type == "group" and not parsed.images and not recent_image_items
                and not msg.ref_msg_idx and not parsed.quote_excerpt and not image_reference_missing
                and self._recent_image_index_active(msg.group_openid)
                and group_recent and group_recent[-1].is_self):
            last = group_recent[-1].origin_id or group_recent[-1].message_id
            recent_image_items = [
                GroupImageItem(image_id=im.image_id, msg_id=im.msg_id, speaker_id=im.speaker_id,
                               speaker_name=im.speaker_name, caption=im.caption,
                               timestamp=im.timestamp, origin="adjacent")
                for im in self._recent_images_for_group(msg.group_openid)
                if im.speaker_id == msg.actor_openid and im.caption
                and (im.msg_id == last or last in im.reply_ids)
            ]

        if (msg.channel_type == "group" and msg.mentioned and not random_trigger
                and not parsed.images and not msg.attachments and not recent_image_items
                and not image_reference_missing and not msg.ref_msg_idx
                and not parsed.quote_excerpt and not parsed.quote_lines):
            recent_image_items = self._resolve_public_image_followup(
                msg, clean_text, group_recent, char_id,
            )

        queued = _QueuedMessage(
            msg=msg,
            audit=audit,
            session_id=session_id,
            clean_text=model_text,
            enqueued_at=time.perf_counter(),
            group_recent=group_recent,
            random_trigger=random_trigger,
            quote_author_id=parsed.quote_author_openid,
            reply_to_speaker_fallback=parsed.quote_author_name or "",
            reply_to_excerpt=parsed.quote_excerpt or interaction_excerpt,
            interaction_target=interaction_target,
            interaction_target_openid=interaction_target_openid,
            original_text=clean_text,
            pending_image=pending_image,
            attachments=attachment_evidence(parsed, captions, image_statuses) if not pending_image else [],
            recent_images=recent_image_items,
            image_reference_missing=image_reference_missing,
            playful_mode=playful_mode,
            fact_check_mode=fact_check_mode,
        )
        if msg.channel_type == "group" and self._group_rhythm_active(msg.group_openid):
            await self._buffer_group_turn(
                queued, mention=bool(msg.mentioned and not random_trigger)
            )
        else:
            await self._enqueue_item(queued)

    def _observe_group(
        self,
        msg: QQIncomingMessage,
        content: str,
        *,
        is_bot: bool = False,
        speaker_name: str = "",
        speaker_id: str = "",
        event_key: str = "",
        receipt: str = "",
    ) -> GroupMessageItem:
        """Append a group message to the per-group in-memory ring buffer (context only)."""
        gid = msg.group_openid
        opt = self.assets.get_config().pipeline.understanding
        buf = self._group_history.setdefault(gid, deque(maxlen=opt.history_size if opt.enabled else 20))
        actor = speaker_id or msg.actor_openid
        effective_is_bot = is_bot or msg.author_is_bot or (actor in self._known_bot_openids)
        name = speaker_name or self._member_display_name(actor, msg.sender_name)
        row = GroupMessageItem(
            addressed_ids=() if is_bot else msg.mentioned_peers(self._self_bot_id),
            addressed_self=not is_bot and msg.mentioned,
            speaker_id=actor, speaker_name=name, content=content,
            timestamp=(datetime.now(UTC) if is_bot else msg.received_at).isoformat(),
            is_bot=effective_is_bot, authored_by_self=is_bot,
            source="delivered" if is_bot else "live",
            event_key=event_key or Decision().key, origin_id=msg.msg_id,
            message_id=receipt if is_bot else msg.msg_id, msg_idx="" if is_bot else msg.msg_idx,
            reply_to_message_id=msg.msg_id if is_bot else msg.ref_msg_idx,
        )
        if msg.simulated:
            return row
        buf.append(row)
        return row

    async def _worker_loop(self, session_id: str) -> None:
        queue = self._queues[session_id]
        while True:
            try:
                async with asyncio.timeout(self.assets.get_config().pipeline.understanding.qq_worker_idle_seconds):
                    item = await queue.get()
            except TimeoutError:
                if not queue.empty():
                    continue
                self._queues.pop(session_id, None)
                self._workers.pop(session_id, None)
                return
            self.sessions.capacity_available(session_id)
            try:
                if item is None:
                    return
                if self.ops.consume_cancelled(item.msg.msg_id):
                    self._record_cancelled_turn(
                        item.msg,
                        session_id,
                        self.resolve_character_id(session_id),
                        item,
                        round((time.perf_counter() - item.enqueued_at) * 1000.0, 1),
                    )
                    continue
                with (
                    ingress_budget(self.assets.get_config().pipeline.turn_budget),
                    collect_usage(item.audit.metrics.usage),
                ):
                    await self._process_item(item)
            except Exception as exc:
                # Last-resort guard: one failed turn must never kill the session worker
                if item:
                    item.audit.mark("failed", "worker_failure")
                self.telemetry.record(
                    QQInvocationRecord(
                        event_id=self.telemetry.next_event_id(),
                        channel_type=item.msg.channel_type if item else "c2c",
                        session_id=session_id,
                        msg_id=item.msg.msg_id if item else "",
                        kind="error",
                        user_input=item.clean_text if item else "",
                        error=f"worker_loop: {exc}",
                    )
                )
            finally:
                if item and item.audit.status == "selected":
                    item.audit.skip("cancelled_or_unavailable")
                if item:
                    if item.repeat:
                        item.repeat.finish()
                        # Observation-only and sampled-out items never enter a flight.
                        self._update_queue_telemetry(session_id, item.msg, "")
                    self._finish_sample(item.msg, item.audit)
                queue.task_done()

    def _record_cancelled_turn(
        self,
        msg: QQIncomingMessage,
        session_id: str,
        char_id: str,
        item: _QueuedMessage,
        queue_wait_ms: float,
        trace_obj: TurnTrace | None = None,
    ) -> None:
        item.audit.skip("cancelled")
        self.telemetry.record(
            QQInvocationRecord(
                event_id=self.telemetry.next_event_id(),
                channel_type=msg.channel_type,
                session_id=session_id,
                group_openid=msg.group_openid,
                actor_openid=msg.actor_openid,
                msg_id=msg.msg_id,
                character_id=char_id,
                kind="cancelled",
                cancelled=True,
                preempted=msg.msg_id in self._preempted_msg_ids,
                user_input=item.clean_text,
                execution_path=trace_obj.execution_path if trace_obj else "",
                queue_wait_ms=queue_wait_ms,
                total_ms=trace_obj.latency_ms.total if trace_obj else 0,
                reply_segments_count=0,
                reply_preview="[cancelled by newer message]",
                reply_sent=False,
            ),
            turn_count=trace_obj.turn_index if trace_obj else None,
        )

    async def _process_item(self, item: _QueuedMessage) -> None:
        if item.repeat:
            await item.repeat.wait_turn()
        async with self.sessions.work(item.session_id):
            if not self.ticket_current(item):
                item.audit.skip("stale")
                return
            await self._process_in_room(item)

    async def _process_in_room(self, item: _QueuedMessage) -> None:
        msg = item.msg
        lock: asyncio.Lock | None = None
        if msg.channel_type == "group" and self._group_rhythm_active(msg.group_openid):
            lock = self._group_locks.setdefault(msg.group_openid, asyncio.Lock())
        if lock is None:
            await self._process_item_locked(item)
            return
        async with lock:
            if self.ops.consume_cancelled(msg.msg_id):
                return
            await self._process_item_locked(item)

    def _record_expiry(
        self, msg: QQIncomingMessage, audit: Decision, session: str, char: str, text: str, wait_ms: float,
    ) -> None:
        audit.skip("expired")
        self.telemetry.record(QQInvocationRecord(
            event_id=self.telemetry.next_event_id(), channel_type=msg.channel_type, session_id=session,
            group_openid=msg.group_openid, actor_openid=msg.actor_openid, msg_id=msg.msg_id,
            character_id=char, kind="expired", user_input=text, queue_wait_ms=wait_ms,
            error="passive_reply_ttl_expired_before_llm",
        ))
        self._update_queue_telemetry(session, msg, char)

    async def _process_item_locked(self, item: _QueuedMessage) -> None:
        msg = item.msg
        session_id = item.session_id
        await self.delivery.recover(self, session_id)
        if not self.ticket_current(item):
            item.audit.skip("stale")
            return
        char_id = self.resolve_character_id(session_id)
        queue_wait_ms = round((time.perf_counter() - item.enqueued_at) * 1000.0, 1)
        item.audit.metrics.ms["queue"] = queue_wait_ms

        # Check passive reply TTL before burning LLM tokens
        if self._is_expired(msg):
            self._record_expiry(msg, item.audit, session_id, char_id, item.clean_text, queue_wait_ms)
            return

        opt = self.assets.get_config().pipeline.understanding
        if item.repeat and not await self.repeats.prepare(item.repeat, item):
            return
        organic = bool(item.repeat or item.reaction_only or (item.random_trigger and opt.enabled and opt.social_enabled))
        audit = item.audit
        priority = bool(audit.social and audit.social.priority)
        if msg.channel_type == "group" and not social_entry.social_current(self, item, char_id):
            audit.skip("stale")
            return
        if organic:
            if self._participation.blocked(msg.group_openid, opt):
                audit.skip(self._participation.last_decision)
                return
            self._participation.pending.add(msg.group_openid)
        self._in_flight.add(session_id)
        abort_event = self.ops.begin_flight(session_id, msg.msg_id)
        if msg.channel_type == "group" and self._group_rhythm_active(msg.group_openid):
            self._group_in_flight[msg.group_openid] = (msg.msg_id, time.perf_counter())
        self._update_queue_telemetry(session_id, msg, char_id)
        delivery = TextDelivery(self, item, char_id, abort_event)
        try:
            if item.repeat:
                await self.repeats.deliver(item.repeat, item, abort_event)
                return
            if item.request_tag:
                await self.stickers.requested(item,char_id,abort_event)
                return
            if item.random_trigger and not priority:
                if await self.stickers.light(item, char_id, abort_event):
                    return
            if item.solo_only:
                # A declined picture never grants permission to generate unsolicited text.
                audit.skip("solo_declined")
                return
            state = await self._ensure_session_exists(session_id, char_id)
            card = self.assets.get_character_card(char_id)
            if not await self._prepare_pending_image(item, char_id, state.turn_count, abort_event):
                return
            if not self.ticket_current(item) or (priority and not social_entry.social_current(self, item, char_id)):
                audit.skip("stale")
                return

            token_parts: list[str] = []
            bubbles: list[dict[str, Any]] = []
            reply_skipped = False
            reader_usage: dict[str, int] = {}
            replaced_text: str | None = None
            thought_seen = ""
            expr_seen = ""
            trace_obj: TurnTrace | None = None

            policy = self.build_speaker_policy(
                msg.actor_openid,
                member_alias=self.aliases.get_member_alias(msg.actor_openid),
            )
            group_context: GroupContext | None = None
            if msg.channel_type == "group":
                mentioned_names = self._resolve_mentioned_names(msg, card.name)
                if item.interaction_target and item.interaction_target not in mentioned_names:
                    mentioned_names.append(item.interaction_target)
                group_context = GroupContext(
                    mode="group", social=audit.social,
                    group_name=self.aliases.get_group_alias(msg.group_openid),
                    group_scope=msg.group_openid,
                    speaker_id=msg.actor_openid,
                    speaker_name=self._member_display_name(msg.actor_openid, msg.sender_name),
                    interaction_target=item.interaction_target if item.interaction_target_openid else "",
                    reply_to_speaker=(
                        item.interaction_target
                        or self._resolve_reply_to_speaker(msg, card.name)
                        or item.reply_to_speaker_fallback
                    ),
                    reply_to_excerpt=item.reply_to_excerpt,
                    reply_to_message_id=next(
                        (im.msg_id for im in item.recent_images if im.origin != "adjacent"), msg.ref_msg_idx
                    ),
                    mentioned_names=mentioned_names,
                    mentioned_ids=list(dict.fromkeys(
                        m.openid for m in msg.mentions if m.openid and not m.matches_self(
                            self._self_bot_id, self._self_bot_name, card.name)
                    )),
                    mentioned_bot=not item.random_trigger,
                    sampled=item.random_trigger,
                    reply_to_is_bot=_quoted_self(
                        item.group_recent, msg.ref_msg_idx, item.reply_to_excerpt,
                        item.quote_author_id, msg.room_bot_id(self._self_bot_id),
                    ),
                    recent_messages=item.group_recent,
                    recent_images=item.recent_images,
                    image_reference_missing=item.image_reference_missing,
                    trigger_message_id=msg.msg_id,
                    playful_mode=item.playful_mode,
                    fact_check_mode=item.fact_check_mode,
                )
            policy = self.ops.effective_speaker_policy(session_id, policy)
            turn_overrides = self.ops.turn_overrides_for_session(session_id)
            async for evt in self.orchestrator.run_turn_stream(
                session_id=session_id,
                user_input=item.clean_text,
                attachments=item.attachments,
                speaker_policy=policy,
                verified_audience=verified_qq_audience(
                    msg, session_id=session_id, owner_lock=self.config.owner_lock_enabled,
                    owner_match=self.is_owner_openid(msg.actor_openid),
                ),
                group_context=group_context,
                disconnected=abort_event,
                overrides=turn_overrides, delivery=delivery,
            ):
                if evt.event == "token":
                    token_parts.append(str(evt.data.get("delta", "")))
                elif evt.event == "bubbles":
                    raw_bubbles = evt.data.get("bubbles")
                    if isinstance(raw_bubbles, list):
                        bubbles = [
                            {
                                "text": str(b.get("text", "")).strip(),
                                "delay_ms": max(0, int(b.get("delay_ms", 0) or 0)),
                            }
                            for b in raw_bubbles
                            if isinstance(b, dict) and str(b.get("text", "")).strip()
                        ]
                elif evt.event == "reply_skipped":
                    reply_skipped = True
                    audit.declined(evt.data)
                    reader_usage = evt.data.get("understanding_usage", {})
                    if organic:
                        self._participation.stats[str(evt.data.get("reason", "silent"))] += 1
                        if evt.data.get("understanding") == "ok":
                            self._participation.stats["analyzed"] += 1
                elif evt.event == "error" and evt.data.get("code") != "delivery_unconfirmed":
                    audit.mark("failed", "generation")
                    return
                elif evt.event == "message_replace":
                    delivery.replaced = True
                    replaced_text = str(evt.data.get("final_text", ""))
                elif evt.event == "thought_complete":
                    thought_seen = str(evt.data.get("thought", ""))
                elif evt.event == "expression":
                    expr_seen = str(evt.data.get("expression", ""))
                elif evt.event == "trace_complete":
                    trace_obj = TurnTrace.model_validate(evt.data)

            if abort_event.is_set() or self.ops.consume_cancelled(msg.msg_id):
                self._record_cancelled_turn(
                    msg, session_id, char_id, item, queue_wait_ms, trace_obj
                )
                return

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
                        total_ms=trace_obj.latency_ms.total if trace_obj else audit.elapsed_ms,
                        prompt_tokens=reader_usage.get("prompt_tokens", 0),
                        prompt_cache_hit_tokens=reader_usage.get("prompt_cache_hit_tokens", 0),
                        prompt_cache_miss_tokens=reader_usage.get("prompt_cache_miss_tokens", 0),
                        completion_tokens=reader_usage.get("completion_tokens", 0),
                        reply_segments_count=0,
                        reply_preview=audit.skip_summary(),
                        delivery_result="silent",
                        timings_ms=audit.metrics.ms,
                        group_skipped=True,
                        resilience=audit.resilience if opt.telemetry else {},
                        group_decision=audit.public() if opt.telemetry else {},
                    ),
                    turn_count=trace_obj.turn_index if trace_obj else None,
                )
                return

            audit.generated = True
            if trace_obj:
                info = trace_obj.rag_retrieval.retrieval_status.get("understanding", {})
                audit.assessed(trace_obj.group_willingness or {}, info)
            if replaced_text is not None:
                raw_reply = replaced_text
            elif bubbles:
                raw_reply = "\n".join(str(b["text"]) for b in bubbles)
            else:
                raw_reply = "".join(token_parts)
            # Scripted streams may omit the engine's confirmation barrier.
            if delivery.turn is None:
                await delivery.send(raw_reply, bubbles, trace_obj)
            receipts = delivery.receipts
            sent_count = len(delivery.confirmed)
            mid_send_expired, complete = delivery.expired, delivery.complete
            guarded, blocked, matched_rule = delivery.guarded, delivery.blocked, delivery.rule
            clean_reply = "\n".join(delivery.confirmed)
            if mid_send_expired and not sent_count:
                self._record_expiry(msg, audit, session_id, char_id, item.clean_text, queue_wait_ms)
                return
            if not delivery.attempted and not delivery.valid():
                audit.skip("stale_before_send")
                return
            audit.segments = sent_count
            audit.mark("sent" if complete else "unknown",
                       "delivered" if complete else ("partial" if sent_count else "unconfirmed"), "text")

            if sent_count > 0 and msg.channel_type == "group":
                if organic:
                    self._participation.delivered(msg.group_openid)
                    if trace_obj and trace_obj.rag_retrieval.retrieval_status.get("understanding", {}).get("status") == "ok":
                        self._participation.stats["analyzed"] += 1
                # Keep the confirmed prefix as public history. Only complete offers can invite a follow-up.
                if delivery.current() and self.social.current(audit, session_id, msg.group_openid, char_id):
                    row = self._observe_group(
                        msg, clean_reply, is_bot=True, speaker_name=card.name,
                        speaker_id=f"bot:{char_id}", receipt=receipts[-1] if receipts else "",
                        event_key=audit.key + ".text",
                    )
                    if (complete and not guarded and not blocked and not is_fallback_text(clean_reply, card)
                            and not (trace_obj and trace_obj.post_gate.used_fallback)):
                        self.social.delivered(audit, msg, session_id, char_id, row, self.assets.get_config())
                # Keep a short reply chain linked even if a later user quotes our follow-up.
                if item.recent_images:
                    for cached in self._recent_images_for_group(msg.group_openid):
                        if any(im.origin != "adjacent" and im.image_id == cached.image_id for im in item.recent_images):
                            cached.reply_ids = [*cached.reply_ids, msg.msg_id, *receipts][-8:]

            # Only a complete, confirmed text reply may be followed by optional media.
            if (complete and sent_count and not guarded and not blocked
                    and not is_fallback_text(clean_reply, card)):
                try:
                    await self.stickers.after_text(
                        item, char_id, clean_reply, expr_seen, trace_obj, sent_count, abort_event
                    )
                except Exception:
                    # A media error must never replay the already delivered text.
                    self.stickers.note("append", self.stickers.scope(msg), "error")
            elif not guarded and not msg.simulated and self.stickers.controls.enabled:
                self.stickers.note("append", self.stickers.scope(msg), "text_incomplete")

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
                    review_decision=trace_obj.post_gate.decision if trace_obj else "",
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
                    reply_sent=sent_count > 0,
                    delivery_result=("confirmed" if complete else "partial" if sent_count else
                                     audit.metrics.rejection or audit.detail),
                    timings_ms=audit.metrics.ms,
                    reply_segments_count=sent_count,
                    reply_preview=clean_reply[:160],
                    resilience=audit.resilience if opt.telemetry else {},
                    group_decision=audit.public() if opt.telemetry and msg.channel_type == "group" else {},
                    raw_content=msg.content,
                    raw_mentions=msg.raw_mentions,
                    search_status=trace_obj.search_status if trace_obj else "",
                    search_reason=trace_obj.search_reason if trace_obj else "",
                    trimmed_items=list(trace_obj.trimmed_items) if trace_obj else [],
                    injected_context_counts=(
                        dict(trace_obj.injected_context_counts) if trace_obj else {}
                    ),
                    injected_canon_ids=(
                        list(trace_obj.injected_canon_ids) if trace_obj else []
                    ),
                    injected_world_fact_ids=(
                        list(trace_obj.injected_world_fact_ids) if trace_obj else []
                    ),
                    search_sources=(
                        [s.model_dump(mode="json") for s in trace_obj.search_sources]
                        if trace_obj
                        else []
                    ),
                    trace_id=trace_obj.trace_id if trace_obj else "",
                    trace_turn_index=trace_obj.turn_index if trace_obj else 0,
                    is_owner=bool(policy and policy.is_owner),
                    speaker_role_label=(policy.role_label if policy else ""),
                    error="passive_reply_ttl_expired_mid_send" if mid_send_expired else "",
                ),
                turn_count=turn_count,
            )
        except Exception as exc:
            if not audit.segments:
                audit.mark("failed", "processing")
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
            if (not delivery.attempted and not item.random_trigger and not audit.segments and not self._is_expired(msg)
                    and social_entry.social_current(self, item, char_id)):
                await self.sessions.notice(msg, self.config.busy_reply_text, 1, "busy", audit)
        finally:
            if organic:
                self._participation.pending.discard(msg.group_openid)
            self._in_flight.discard(session_id)
            flight = self._group_in_flight.get(msg.group_openid)
            if flight is not None and flight[0] == msg.msg_id:
                self._group_in_flight.pop(msg.group_openid, None)
            self._preempted_msg_ids.discard(msg.msg_id)
            self.ops.end_flight(session_id, msg.msg_id)
            self._update_queue_telemetry(session_id, msg, char_id)

    async def _execute_command(self, session_id: str, name: str, arg: str) -> str:
        shared = self.is_shared_session(session_id)
        if shared and name in ("switch", "reset", "forget"):
            return "共享群会话暂不支持重置或切换角色，你可以在私聊中管理自己的会话。"
        chars = self.assets.list_characters()
        if name == "help":
            if shared:
                return ("共享群会话只读，不能在这里重置、遗忘或切换。请在私聊管理自己的会话。\n"
                        "/characters — 查看可用角色\n/status — 查看当前角色\n"
                        "图片发在群里会对群成员可见，敏感信息请先遮挡。")
            return (
                "可用指令：\n"
                "/characters — 查看可用角色\n"
                "/switch <角色ID或名称> — 切换当前会话角色并重置\n"
                "/reset — 重置本会话记忆与关系\n"
                "/forget — 删除本会话历史、画像、个人记忆与标记，保留关系\n"
                "/status — 查看角色、关系及处理状态\n"
                "群内仅限本人在本群的会话，不删除群公共事件、平台原消息或备份。\n"
                "发图时带上问题，换图请重发。私聊可发 /发表情 标签，或追问“发了吗”。"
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
        if name == "forget":
            try:
                await self.ops.selective_reset(session_id, ["history", "profile", "episodic", "milestones", "flags"])
            except SessionNotFoundError:
                self.sessions.forget_public_history(session_id)
                return "当前会话还没有个人记录。"
            return "已清除本会话历史、画像、个人记忆与标记。保留关系、群公共事件、平台原消息和已有备份。"
        if name == "status":
            char_id = self.resolve_character_id(session_id)
            card = self.assets.get_character_card(char_id)
            queue = self._queues.get(session_id)
            status = "处理中" if session_id in self._in_flight or (queue and not queue.empty()) else "空闲"
            if shared:
                return f"角色：{card.name} ({card.id}) | {status}\n共享群会话的关系只读，不展示个人好感。"
            try:
                st = await self.store.get_state(session_id)
                return (
                    f"角色：{card.name} ({card.id}) | {status}\n"
                    f"轮次：{st.turn_count} | 阶段：{st.relationship_stage} | "
                    f"好感：{st.affection} | 心情：{st.mood}"
                )
            except SessionNotFoundError:
                return f"角色：{card.name} ({card.id}) | {status} | 尚未开始对话。"
        return "未知指令，发送 /help 查看说明。"

    async def reset_session(self, session_id: str) -> None:
        await self.sessions.replace(session_id, self.resolve_character_id(session_id))

    async def switch_session_character(self, session_id: str, character_id: str) -> None:
        await self.sessions.replace(session_id, character_id)

    async def drain_all(self, timeout_seconds: float = 15.0) -> None:
        for q in list(self._queues.values()):
            await asyncio.wait_for(q.join(), timeout=timeout_seconds)

    async def shutdown(self, timeout_seconds: float = 15.0) -> None:
        self._closing = True
        self.repeats.rooms.clear()
        timers = []
        for pending in self._pending_group_turns.values():
            pending.item.audit.skip("shutdown")
            self._finish_sample(pending.item.msg, pending.item.audit)
            if pending.timer:
                pending.timer.cancel()
                timers.append(pending.timer)
        self._pending_group_turns.clear()
        if timers:
            await asyncio.gather(*timers, return_exceptions=True)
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
        if self._expiry:
            self._expiry.cancel()
            self._expiry = None
        self._recent_images.clear()
        if self._owns_vision_captioner and self._vision_captioner is not None:
            try:
                await self._vision_captioner.aclose()
            except Exception:
                pass
            self._vision_captioner = None
        await self.stickers.diagnostics.flush()

    # ---- Member Memory CRUD (Profile / Milestone / Episodic) ----

    # ---- Character Knowledge Base CRUD (Lorebook / Relationships) ----
