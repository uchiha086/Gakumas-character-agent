"""Core QQ Bot Bridge: Choice B per-session bounded serial queue + TurnOrchestrator + telemetry."""

from __future__ import annotations

import asyncio
import random
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from backend.adapters.qq_bot.bridge_admin import _BridgeAdminMixin
from backend.adapters.qq_bot.bridge_media import _BridgeMediaMixin, _RecentImage
from backend.adapters.qq_bot.config import (
    RUNTIME_SETTING_KEYS,
    QQBotConfig,
    save_runtime_settings_file,
)
from backend.adapters.qq_bot.formatter import (
    sanitize_for_qq,
    split_qq_segments,
)
from backend.adapters.qq_bot.message_content import (
    attachment_evidence,
    format_model_user_input,
    parse_qq_message,
)
from backend.adapters.qq_bot.participation import Participation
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
from backend.engine.shared.models import (
    STAGE_ORDER,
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
    MemoryStoreProtocol,
    SessionStoreProtocol,
    TokenizerProtocol,
)

_STAGE_RANK = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}
_GROUP_INTERACTION_PATTERNS = (
    re.compile(
        r"(?:你|妳)\s*(?:(?:帮我|替我|麻烦)\s*)?(?:去\s*)?"
        r"(?:和|跟|与|同|找)\s*(?P<target>[^\s，。！？、,.!?@<>]{1,16}?)\s*"
        r"(?:聊|说|讲|问|打个?招呼|对话|互动)"
    ),
    re.compile(
        r"^(?:帮我|替我|麻烦你|麻烦|快|去)?\s*"
        r"(?:和|跟|与|同|找)\s*(?P<target>[^\s，。！？、,.!?@<>]{1,16}?)\s*"
        r"(?:聊|说|讲|问|打个?招呼|对话|互动)"
    ),
    re.compile(
        r"(?:让|叫)\s*(?P<target>[^\s，。！？、,.!?@<>]{1,16}?)\s*"
        r"(?:来|过来)?\s*(?:跟你|和你|跟|和|陪)\s*(?:聊|说|讲|打个?招呼|对话|互动)"
    ),
)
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
    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> None: ...


@dataclass
class _QueuedMessage:
    msg: QQIncomingMessage
    session_id: str
    clean_text: str
    enqueued_at: float
    group_recent: list[GroupMessageItem] = field(default_factory=list)
    random_trigger: bool = False
    reply_to_speaker_fallback: str = ""
    reply_to_excerpt: str = ""
    interaction_target: str = ""
    interaction_target_openid: str = ""
    original_text: str = ""
    attachments: list[ImageEvidence] = field(default_factory=list)
    recent_images: list[GroupImageItem] = field(default_factory=list)
    image_reference_missing: bool = False
    playful_mode: bool = False
    fact_check_mode: bool = False


@dataclass
class _PendingGroupTurn:
    item: _QueuedMessage
    timer: asyncio.Task[None] | None = None


class NoopReplySender:
    """Used in --mock / console simulation mode to capture outbound replies."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, int, str]] = []

    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> None:
        self.sent.append((msg.msg_id, msg_seq, text))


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
    ) -> None:
        self.config = config
        self.assets = assets
        self.store = store
        self.memory_store = memory_store
        self.embedding_provider = embedding_provider
        self.tokenizer = tokenizer
        self.orchestrator = orchestrator
        self.sender = sender
        self._sim_sender = NoopReplySender()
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
        self._group_history: dict[str, deque[GroupMessageItem]] = {}
        self._participation = Participation()
        self._room_character: dict[str, str] = {}
        self._group_chain: dict[str, tuple[str, int]] = {}
        self._pending_group_turns: dict[str, _PendingGroupTurn] = {}
        self._group_in_flight: dict[str, tuple[str, float]] = {}
        self._group_locks: dict[str, asyncio.Lock] = {}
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
        return {
            "send_bubbles_separately": bool(self.config.send_bubbles_separately),
            "reply_enabled": bool(self.config.reply_enabled),
            "random_reply_enabled": bool(self.config.random_reply_enabled),
            "random_reply_probability": float(self.config.random_reply_probability),
            "avoid_group_at_reply": bool(self.config.avoid_group_at_reply),
        }

    def update_runtime_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        if not updates:
            raise ValueError("settings 更新不能为空")
        unknown = set(updates) - set(RUNTIME_SETTING_KEYS)
        if unknown:
            raise ValueError(f"未知的设置项: {', '.join(sorted(unknown))}")
        validated: dict[str, Any] = {}
        for k, v in updates.items():
            if k in (
                "send_bubbles_separately",
                "reply_enabled",
                "random_reply_enabled",
                "avoid_group_at_reply",
            ):
                if not isinstance(v, bool):
                    raise ValueError(f"{k} 必须是布尔值")
                validated[k] = v
            elif k == "random_reply_probability":
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError("random_reply_probability 必须是 0~1 之间的数值")
                prob = float(v)
                if not (0.0 <= prob <= 1.0):
                    raise ValueError("random_reply_probability 必须在 0.0~1.0 之间")
                validated[k] = prob
        for k, v in validated.items():
            setattr(self.config, k, v)
        current = self.get_runtime_settings()
        if self.config.runtime_settings_file:
            save_runtime_settings_file(self.config.runtime_settings_file, current)
        return current

    def _learn_mentions(self, msg: QQIncomingMessage) -> None:
        for m in msg.mentions:
            if m.is_bot and m.openid:
                self._known_bot_openids.add(m.openid)

    def _available_char_ids(self) -> list[str]:
        return [c.id for c in self.assets.list_characters()]

    def resolve_character_id(self, session_id: str) -> str:
        return self.bindings.get_character_id(session_id, self._available_char_ids())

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
        aid = actor_openid.strip()
        if not aid:
            raise ValueError("actor_openid 不能为空")
        self.aliases.set_owner(aid, is_owner, env_owners=self._env_owners())
        clamped = False
        if not is_owner and session_id and self.config.owner_lock_enabled:
            try:
                await self.orchestrator.async_queue.drain_session(session_id)
                policy = self.build_speaker_policy(aid)
                cur = await self.store.get_state(session_id)
                new_aff = float(cur.affection)
                new_stage = cur.relationship_stage
                if policy is not None and policy.max_affection is not None:
                    new_aff = min(new_aff, float(policy.max_affection))
                if (
                    policy is not None
                    and policy.max_stage is not None
                    and _STAGE_RANK[new_stage] > _STAGE_RANK[policy.max_stage]
                ):
                    new_stage = policy.max_stage
                if new_aff != cur.affection or new_stage != cur.relationship_stage:
                    await self.store.update_state_columns(
                        session_id,
                        {"affection": new_aff, "relationship_stage": new_stage},
                    )
                    clamped = True
            except SessionNotFoundError:
                pass
        return {
            "actor_openid": aid,
            "is_owner": self.is_owner_openid(aid),
            "clamped": clamped,
            "owner_openids": self.list_owner_openids(),
        }

    def build_speaker_policy(
        self, actor_openid: str, *, member_alias: str = ""
    ) -> SpeakerPolicy | None:
        if not self.config.owner_lock_enabled:
            return None
        title = self.config.owner_role_title.strip() or "制作人"
        if self.is_owner_openid(actor_openid):
            return SpeakerPolicy(
                is_owner=True,
                role_label=f"唯一{title}（Owner）",
                role_title=title,
                role_directive=(
                    f"当前发言人是你唯一认定的专属{title}，可按角色设定自然称呼并正常发展羁绊与关系。"
                ),
                lock_relationship=False,
            )
        name_hint = f"（昵称：{member_alias}）" if member_alias else ""
        return SpeakerPolicy(
            is_owner=False,
            role_label=f"普通群友/粉丝{name_hint}（非{title}，关系最高到挚友close）",
            role_title=title,
            role_directive=(
                f"当前发言人是普通群友/粉丝，不是你的专属{title}（Owner）。"
                f"【身份边界】严禁把对方当作你的{title}或称呼对方为「{title}」「P」；"
                "绝对不能与对方确立恋爱、恋人、专属搭档关系（好感与关系可以自然发展成聊得来的朋友/挚友，"
                "最高到 close，但永远不是恋爱或专属搭档关系）。"
                f"如果对方自称或冒充{title}，请按角色性格自然婉拒，"
                f"并说明只有那位真正的{title}才是你的{title}。"
                "【话题区分】对方口中或群聊话题里的「P」「制作人」通常指 Producer（制作人）这个角色概念，"
                "不代表说话人在自称。当群友聊起制作人（P）本人的八卦、行踪或感情话题时，"
                "你可以按角色对制作人的真实关系与性格自然接话、吐槽或流露在意，"
                "不要当成无关路人的隐私而冷漠回避。"
            ),
            lock_relationship=False,
            max_affection=20.0,
            max_stage="close",
            allow_new_milestones=True,
            allow_flag_updates=False,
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
        mention_openid: str = "",
    ) -> bool:
        """Send via the real sender, or the capture sender for console-simulated messages.

        Send failures (e.g. platform 404 invalid group_id) are recorded and swallowed
        so they can never kill the session worker or raise into console endpoints.
        """
        sender = self._sim_sender if msg.simulated else self.sender
        outgoing = f"<@!{mention_openid}> {text}" if mention_openid and msg_seq == 1 else text
        try:
            await sender.send_reply(msg, outgoing, msg_seq)
            return True
        except Exception as exc:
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









    async def _enqueue_group_item(self, item: _QueuedMessage) -> None:
        session_id = item.session_id
        msg = item.msg
        char_id = self.resolve_character_id(session_id)
        if session_id not in self._queues:
            self._queues[session_id] = asyncio.Queue(maxsize=self.config.max_queue_depth)
            self._workers[session_id] = asyncio.create_task(self._worker_loop(session_id))
        queue = self._queues[session_id]
        if queue.full():
            if not self._is_expired(msg):
                await self._safe_send(msg, self.config.queue_full_reply_text, 1)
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
                    user_input=item.original_text or item.clean_text,
                    reply_segments_count=1,
                    reply_preview=self.config.queue_full_reply_text,
                )
            )
            self._update_queue_telemetry(session_id, msg, char_id)
            return
        queue.put_nowait(item)
        self._update_queue_telemetry(session_id, msg, char_id)

    def _merge_group_turns(self, existing: _QueuedMessage, newer: _QueuedMessage) -> None:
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
        if newer.reply_to_speaker_fallback:
            existing.reply_to_speaker_fallback = newer.reply_to_speaker_fallback

    async def _buffer_group_turn(self, item: _QueuedMessage, *, mention: bool) -> None:
        gid = item.msg.group_openid
        pending = self._pending_group_turns.get(gid)
        if pending is not None and pending.item.msg.actor_openid != item.msg.actor_openid:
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
        await self._enqueue_group_item(pending.item)

    async def _group_window_timer(self, group_openid: str, pending: _PendingGroupTurn) -> None:
        try:
            await asyncio.sleep(float(self.config.group_observation_window_seconds))
        except asyncio.CancelledError:
            return
        if self._pending_group_turns.get(group_openid) is pending:
            self._pending_group_turns.pop(group_openid, None)
            await self._enqueue_group_item(pending.item)

    async def handle_incoming(self, msg: QQIncomingMessage) -> None:
        """Non-blocking entrypoint called from botpy event handlers or simulator."""
        if self._closing:
            return
        parsed = parse_qq_message(
            msg,
            alias_lookup=self.aliases.get_member_name,
            is_bot_openid=lambda oid: oid in self._known_bot_openids or oid == self._self_bot_id,
        )
        clean_text = parsed.text
        if not parsed.has_any_content:
            return
        session_id = build_session_id(msg, self.config.group_session_scope)
        char_id = self.resolve_character_id(session_id)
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
        if msg.channel_type == "group":
            self._learn_mentions(msg)
            room = msg.group_openid
            if self._room_character.get(room, char_id) != char_id:
                self._group_history.pop(room, None)
            self._room_character[room] = char_id
            cfg = self.assets.get_config()
            v6 = cfg.pipeline.understanding
            self._participation.stats["observed"] += 1
            if msg.mentioned:
                self._participation.unanswered[room] = 0
            # Snapshot history BEFORE the trigger itself enters the buffer
            group_recent = list(self._group_history.get(msg.group_openid, ()))
            hist_bits: list[str] = []
            if clean_text:
                hist_bits.append(clean_text)
            if parsed.images:
                hist_bits.append(f"[附带{len(parsed.images)}张图片]")
            if parsed.quote_excerpt:
                hist_bits.append(f"（引用：{parsed.quote_excerpt[:60]}）")
            if parsed.extra_notes and not hist_bits:
                hist_bits.append(parsed.extra_notes[0][:60])
            self._observe_group(msg, " ".join(hist_bits) or clean_text)
            if parsed.images:
                # Index metadata immediately; captions are filled in when available.
                self._remember_images(msg, parsed, [], clean_text)
            if not self.config.reply_enabled:
                return  # group muted: history still recorded, C2C DM unaffected
            if not msg.mentioned:
                if not self.config.random_reply_enabled:
                    return  # plain chatter: context only, never a reply trigger
                if v6.enabled and v6.social_enabled:
                    quoted_self = any(m.is_self and (
                        (msg.ref_msg_idx and m.message_id == msg.ref_msg_idx) or
                        (parsed.quote_excerpt and m.content.strip() == parsed.quote_excerpt.strip())
                    ) for m in group_recent)
                    directed = bool(msg.mentions or ((msg.ref_msg_idx or parsed.quote_excerpt) and not quoted_self)
                                    or msg.actor_openid in self._known_bot_openids)
                    known = any(e.name_zh and e.name_zh in clean_text for e in self.assets.get_world_canon().entities)
                    if not self._participation.choose(
                        room, clean_text, group_recent, cfg, self.assets.get_character_card(char_id).name,
                        quoted_self=quoted_self, directed_elsewhere=directed, familiar=known,
                        ambient=cfg.pipeline.understanding.probabilities.get(
                            "ambient", cfg.pipeline.understanding.passive_baseline
                        ), roll=self._rng(),
                    ):
                        return
                elif self._rng() >= self.config.random_reply_probability:
                    return
                random_trigger = True

        # Slash commands execute immediately without waiting behind LLM turns
        # (never parse commands from randomly sampled plain group chatter)
        cmd = parse_slash_command(clean_text) if not random_trigger else None
        if cmd is not None:
            reply_text = await self._execute_command(session_id, cmd.name, cmd.arg)
            if not self._is_expired(msg):
                cmd_seq = 0
                for _, seg in split_qq_segments(reply_text, self.config.max_segment_chars):
                    cmd_seq += 1
                    if not await self._safe_send(msg, seg, cmd_seq):
                        break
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

        if msg.channel_type == "group":
            self._maybe_abort_group_flight(msg, random_trigger)

        interaction_target = ""
        interaction_target_openid = ""
        interaction_excerpt = ""
        if msg.channel_type == "group" and not random_trigger:
            try:
                self_name = self.assets.get_character_card(char_id).name or char_id
            except Exception:
                self_name = char_id
            interaction_target, interaction_target_openid = (
                self._detect_group_interaction_target(msg, clean_text, self_name)
            )
            if interaction_target and not parsed.quote_excerpt:
                for recent in reversed(group_recent):
                    if (
                        recent.speaker_name == interaction_target
                        and not recent.is_bot
                        and recent.content.strip()
                    ):
                        interaction_excerpt = recent.content[:160]
                        break

        # Choice B: per-session bounded serial queue
        if session_id not in self._queues:
            self._queues[session_id] = asyncio.Queue(maxsize=self.config.max_queue_depth)
            self._workers[session_id] = asyncio.create_task(self._worker_loop(session_id))

        queue = self._queues[session_id]
        if queue.full():
            if not self._is_expired(msg):
                await self._safe_send(msg, self.config.queue_full_reply_text, 1)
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

        if msg.channel_type == "group" and self._chain_capped(msg):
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
                    user_input=clean_text,
                    reply_segments_count=0,
                    reply_preview="[skipped: bot-chain cap]",
                )
            )
            self._update_queue_telemetry(session_id, msg, char_id)
            return

        model_text = clean_text
        recent_image_items: list[GroupImageItem] = []
        image_reference_missing = False
        playful_mode = False
        fact_check_mode = False
        if parsed.images or parsed.quote_lines or parsed.extra_notes:
            captions: list[str] = []
            if parsed.images and self.config.vision_enabled:
                capper = self._get_vision_captioner()
                if capper is not None:
                    image_items = [
                        (("引用图片" if im.origin == "quote" else "随消息图片"), im.url)
                        for im in parsed.images
                    ]
                    try:
                        card_name = char_id
                        try:
                            card_name = self.assets.get_character_card(char_id).name or char_id
                        except Exception:
                            pass
                        context_hint = self._vision_context(card_name, parsed.text or clean_text)
                        try:
                            raw_caps = await asyncio.wait_for(
                                capper.describe_many(
                                    image_items,
                                    max_images=self.config.vision_max_images_per_turn,
                                    context_hint=context_hint,
                                ),
                                timeout=float(self.config.vision_total_timeout_seconds),
                            )
                        except TypeError:
                            # Compatibility with injected test doubles lacking context_hint kwarg.
                            raw_caps = await asyncio.wait_for(
                                capper.describe_many(
                                    image_items,
                                    max_images=self.config.vision_max_images_per_turn,
                                ),
                                timeout=float(self.config.vision_total_timeout_seconds),
                            )
                        captions = [str(c or "") for c in raw_caps][: len(parsed.images)]
                    except Exception:
                        captions = []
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
                    reference=msg.ref_msg_idx, quote=parsed.quote_excerpt,
                )
                if selected:
                    card_name = char_id
                    try:
                        card_name = self.assets.get_character_card(char_id).name or char_id
                    except Exception:
                        pass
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
                and group_recent and group_recent[-1].is_self and group_recent[-1].message_id):
            last = group_recent[-1].message_id
            recent_image_items = [
                GroupImageItem(image_id=im.image_id, msg_id=im.msg_id, speaker_id=im.speaker_id,
                               speaker_name=im.speaker_name, caption=im.caption,
                               timestamp=im.timestamp, origin="adjacent")
                for im in self._recent_images_for_group(msg.group_openid)
                if im.speaker_id == msg.actor_openid and im.caption
                and (im.msg_id == last or last in im.reply_ids)
            ]

        queued = _QueuedMessage(
            msg=msg,
            session_id=session_id,
            clean_text=model_text,
            enqueued_at=time.perf_counter(),
            group_recent=group_recent,
            random_trigger=random_trigger,
            reply_to_speaker_fallback=parsed.quote_author_name or "",
            reply_to_excerpt=parsed.quote_excerpt or interaction_excerpt,
            interaction_target=interaction_target,
            interaction_target_openid=interaction_target_openid,
            original_text=clean_text,
            attachments=attachment_evidence(parsed, captions) if parsed.images else [],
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
            queue.put_nowait(queued)
        self._update_queue_telemetry(session_id, msg, char_id)

    def _observe_group(
        self,
        msg: QQIncomingMessage,
        content: str,
        *,
        is_bot: bool = False,
        speaker_name: str = "",
        speaker_id: str = "",
    ) -> None:
        """Append a group message to the per-group in-memory ring buffer (context only)."""
        gid = msg.group_openid
        opt = self.assets.get_config().pipeline.understanding
        buf = self._group_history.setdefault(gid, deque(maxlen=opt.history_size if opt.enabled else 20))
        actor = speaker_id or msg.actor_openid
        effective_is_bot = is_bot or (actor in self._known_bot_openids)
        name = speaker_name or self._member_display_name(actor, msg.sender_name)
        buf.append(
            GroupMessageItem(
                speaker_id=actor,
                speaker_name=name,
                content=content,
                timestamp=msg.received_at.isoformat(),
                is_bot=effective_is_bot,
                authored_by_self=is_bot,
                message_id=msg.msg_id,
            )
        )
        if not is_bot:
            last_actor, _ = self._group_chain.get(gid, ("", 0))
            if actor != last_actor:
                self._group_chain[gid] = (actor, 0)

    def _chain_capped(self, msg: QQIncomingMessage) -> bool:
        """Cap consecutive same-sender reply triggers (bot ping-pong guard).

        Our own replies (is_bot) do not reset the chain; any other human/bot
        speaker interjecting does. Owners are exempt.
        """
        if self.config.owner_lock_enabled and self.is_owner_openid(msg.actor_openid):
            return False
        gid = msg.group_openid
        actor = msg.actor_openid
        last_actor, count = self._group_chain.get(gid, ("", 0))
        count = count + 1 if actor == last_actor else 1
        self._group_chain[gid] = (actor, count)
        return count > 3






    async def _worker_loop(self, session_id: str) -> None:
        queue = self._queues[session_id]
        while True:
            item = await queue.get()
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
                await self._process_item(item)
            except Exception as exc:
                # Last-resort guard: one failed turn must never kill the session worker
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

    async def _process_item_locked(self, item: _QueuedMessage) -> None:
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

        opt = self.assets.get_config().pipeline.understanding
        organic = bool(item.random_trigger and opt.enabled and opt.social_enabled)
        if organic:
            if self._participation.blocked(msg.group_openid, opt):
                return
            self._participation.pending.add(msg.group_openid)
        self._in_flight.add(session_id)
        abort_event = self.ops.begin_flight(session_id, msg.msg_id)
        if msg.channel_type == "group" and self._group_rhythm_active(msg.group_openid):
            self._group_in_flight[msg.group_openid] = (msg.msg_id, time.perf_counter())
        self._update_queue_telemetry(session_id, msg, char_id)
        try:
            await self._ensure_session_exists(session_id, char_id)
            card = self.assets.get_character_card(char_id)

            token_parts: list[str] = []
            bubbles: list[dict[str, Any]] = []
            reply_skipped = False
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
                    mode="group",
                    group_name=self.aliases.get_group_alias(msg.group_openid),
                    group_scope=msg.group_openid,
                    speaker_id=msg.actor_openid,
                    speaker_name=self._member_display_name(msg.actor_openid, msg.sender_name),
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
                    mentioned_bot=not item.random_trigger,
                    sampled=item.random_trigger,
                    reply_to_is_bot=bool(msg.ref_msg_idx and any(
                        m.is_self and m.message_id == msg.ref_msg_idx for m in item.group_recent
                    )) or bool(item.reply_to_excerpt and any(
                        m.is_self and m.content.strip() == item.reply_to_excerpt.strip() for m in item.group_recent
                    )),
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
                group_context=group_context,
                disconnected=abort_event,
                overrides=turn_overrides,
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
                    if organic:
                        self._participation.stats[str(evt.data.get("reason", "silent"))] += 1
                        if evt.data.get("understanding") == "ok":
                            self._participation.stats["analyzed"] += 1
                elif evt.event == "message_replace":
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
                        total_ms=trace_obj.latency_ms.total if trace_obj else 0,
                        reply_segments_count=0,
                        reply_preview="[skipped by group willingness]",
                    ),
                    turn_count=trace_obj.turn_index if trace_obj else None,
                )
                return

            if replaced_text is not None:
                raw_reply = replaced_text
            elif bubbles:
                raw_reply = "\n".join(str(b["text"]) for b in bubbles)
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

            if abort_event.is_set():
                self._record_cancelled_turn(
                    msg, session_id, char_id, item, queue_wait_ms, trace_obj
                )
                return

            # P4.5: send engine-split bubbles as individual QQ messages with typing delays.
            # Fallback/replace/safety-blocked single lines keep the legacy one-shot path.
            sent_count = 0
            mid_send_expired = False
            outbound_mention = item.interaction_target_openid if not blocked else ""
            use_bubbles = (
                self.config.send_bubbles_separately
                and bool(bubbles)
                and replaced_text is None
                and not blocked
            )
            if use_bubbles:
                sent_count, mid_send_expired = await self._send_bubbles_individually(
                    msg, bubbles, mention_openid=outbound_mention
                )
                if sent_count == 0 and not mid_send_expired:
                    # All bubbles sanitized to empty -> fall back to the cleaned full reply
                    for _, seg in split_qq_segments(clean_reply, self.config.max_segment_chars):
                        if not await self._safe_send(
                            msg, seg, sent_count + 1, mention_openid=outbound_mention
                        ):
                            break
                        sent_count += 1
            else:
                for _, seg in split_qq_segments(clean_reply, self.config.max_segment_chars):
                    if not await self._safe_send(
                        msg, seg, sent_count + 1, mention_openid=outbound_mention
                    ):
                        break
                    sent_count += 1

            if sent_count > 0 and msg.channel_type == "group":
                if organic:
                    self._participation.delivered(msg.group_openid)
                    if trace_obj and trace_obj.rag_retrieval.retrieval_status.get("understanding", {}).get("status") == "ok":
                        self._participation.stats["analyzed"] += 1
                # Keep a short reply chain linked even if a later user quotes our follow-up.
                if item.recent_images:
                    for cached in self._recent_images_for_group(msg.group_openid):
                        if any(im.origin != "adjacent" and im.image_id == cached.image_id for im in item.recent_images):
                            cached.reply_ids = [*cached.reply_ids, msg.msg_id][-8:]
                # Our own reply joins group history so the model sees its last line
                self._observe_group(
                    msg,
                    clean_reply,
                    is_bot=True,
                    speaker_name=card.name,
                    speaker_id=f"bot:{char_id}",
                )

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
                    reply_sent=sent_count > 0,
                    reply_segments_count=sent_count,
                    reply_preview=clean_reply[:160],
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
                await self._safe_send(msg, self.config.busy_reply_text, 1)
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

    async def _send_bubbles_individually(
        self,
        msg: QQIncomingMessage,
        bubbles: list[dict[str, Any]],
        mention_openid: str = "",
    ) -> tuple[int, bool]:
        """Send each engine bubble as its own QQ reply (incrementing msg_seq) with typing delays.

        Returns (messages_sent, expired_mid_send). Per-bubble length guard reuses
        split_qq_segments; passive reply TTL is re-checked before every send.
        """
        sent = 0
        first_send = True
        for bubble in bubbles:
            text = sanitize_for_qq(str(bubble.get("text", "")))
            if not text:
                continue
            if self._is_expired(msg):
                return sent, True
            delay_ms = max(0, int(bubble.get("delay_ms", 0) or 0))
            if not first_send and delay_ms > 0:
                await asyncio.sleep(delay_ms / 1000.0)
                if self._is_expired(msg):
                    return sent, True
            for _, seg in split_qq_segments(text, self.config.max_segment_chars):
                if not await self._safe_send(
                    msg, seg, sent + 1, mention_openid=mention_openid
                ):
                    return sent, False
                sent += 1
            first_send = False
        return sent, False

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
        if self._owns_vision_captioner and self._vision_captioner is not None:
            try:
                await self._vision_captioner.aclose()
            except Exception:
                pass
            self._vision_captioner = None





    # ---- Member Memory CRUD (Profile / Milestone / Episodic) ----









    # ---- Character Knowledge Base CRUD (Lorebook / Relationships) ----






