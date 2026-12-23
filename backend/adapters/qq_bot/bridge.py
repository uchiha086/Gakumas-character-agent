"""Core QQ Bot Bridge: Choice B per-session bounded serial queue + TurnOrchestrator + telemetry."""

from __future__ import annotations

import asyncio
import os
import random
import re
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

from backend.adapters.qq_bot.config import (
    RUNTIME_SETTING_KEYS,
    QQBotConfig,
    save_runtime_settings_file,
)
from backend.adapters.qq_bot.formatter import (
    sanitize_for_qq,
    split_qq_segments,
)
from backend.adapters.qq_bot.message_content import format_model_user_input, parse_qq_message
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
    EpisodicCategory,
    EpisodicMemory,
    EpisodicSource,
    GroupContext,
    GroupMessageItem,
    Lorebook,
    LorebookEntry,
    MemoryScope,
    Milestone,
    RelationshipEntry,
    RelationshipsPack,
    SpeakerPolicy,
    TurnTrace,
    UserProfileSlot,
    utc_now,
)
from backend.engine.shared.protocols import (
    AssetProviderProtocol,
    EmbeddingProviderProtocol,
    MemoryStoreProtocol,
    SessionStoreProtocol,
    TokenizerProtocol,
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
        self._group_chain: dict[str, tuple[str, int]] = {}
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

    def _known_world_entity_terms(self) -> set[str]:
        if self._known_entity_terms_cache is not None:
            return self._known_entity_terms_cache
        terms: set[str] = set()
        try:
            pack = self.assets.get_world_canon()
            for ent in pack.entities:
                for n in (ent.name_zh, ent.name_ja, ent.code, *ent.aliases):
                    if n and len(n.strip()) >= 2:
                        terms.add(n.strip())
        except Exception:
            pass
        self._known_entity_terms_cache = terms
        return terms

    def _get_vision_captioner(self) -> Any | None:
        if self._vision_captioner is not None:
            return self._vision_captioner
        if not self.config.vision_enabled:
            return None
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key or api_key.startswith("sk-replace"):
            return None
        from backend.adapters.qq_bot.vision_caption import VisionCaptioner

        base_url = os.environ.get("DEEPSEEK_BASE_URL", "").strip() or "https://api.deepseek.com"
        cap = VisionCaptioner(
            api_key=api_key,
            base_url=base_url,
            model=self.config.vision_model,
            timeout_seconds=float(self.config.vision_timeout_seconds),
            web_research_enabled=self.config.vision_web_research_enabled,
            web_research_timeout_seconds=float(
                self.config.vision_web_research_timeout_seconds
            ),
            known_entity_terms=self._known_world_entity_terms(),
        )
        self._vision_captioner = cap
        self._owns_vision_captioner = True
        return cap

    def _member_display_name(self, actor_openid: str, sender_name: str = "") -> str:
        return (
            self.aliases.get_member_alias(actor_openid)
            or (sender_name or "").strip()
            or f"群友{actor_openid[:6]}"
        )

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

    async def _safe_send(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> bool:
        """Send via the real sender, or the capture sender for console-simulated messages.

        Send failures (e.g. platform 404 invalid group_id) are recorded and swallowed
        so they can never kill the session worker or raise into console endpoints.
        """
        sender = self._sim_sender if msg.simulated else self.sender
        try:
            await sender.send_reply(msg, text, msg_seq)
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

    async def handle_incoming(self, msg: QQIncomingMessage) -> None:
        """Non-blocking entrypoint called from botpy event handlers or simulator."""
        if self._closing:
            return
        parsed = parse_qq_message(
            msg,
            alias_lookup=self.aliases.get_member_alias,
            is_bot_openid=lambda oid: oid in self._known_bot_openids or oid == self._self_bot_id,
        )
        clean_text = parsed.text
        if not parsed.has_any_content:
            return
        session_id = build_session_id(msg, self.config.group_session_scope)
        char_id = self.resolve_character_id(session_id)
        self.aliases.record_session_meta(
            session_id,
            channel_type=msg.channel_type,
            group_openid=msg.group_openid,
            actor_openid=msg.actor_openid,
        )

        group_recent: list[GroupMessageItem] = []
        random_trigger = False
        if msg.channel_type == "group":
            self._learn_mentions(msg)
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
            if not self.config.reply_enabled:
                return  # group muted: history still recorded, C2C DM unaffected
            if not msg.mentioned:
                if not self.config.random_reply_enabled:
                    return  # plain chatter: context only, never a reply trigger
                if self._rng() >= self.config.random_reply_probability:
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
                        recent_txt = " / ".join(
                            gm.content[:50] for gm in group_recent[-3:] if gm.content.strip()
                        )[:140]
                        context_hint = (
                            f"当前聊天机器人角色：{card_name}。\n"
                            f"用户本轮说的话：{parsed.text or clean_text}\n"
                            f"公开引用/近期群聊上下文：{(parsed.quote_text_joined()[:160] + ' ' + recent_txt).strip()}"
                        )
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

        queue.put_nowait(
            _QueuedMessage(
                msg=msg,
                session_id=session_id,
                clean_text=model_text,
                enqueued_at=time.perf_counter(),
                group_recent=group_recent,
                random_trigger=random_trigger,
                reply_to_speaker_fallback=parsed.quote_author_name or "",
                reply_to_excerpt=parsed.quote_excerpt or "",
            )
        )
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
        buf = self._group_history.setdefault(gid, deque(maxlen=20))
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
            )
        )
        if not effective_is_bot:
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

    def _resolve_mention_name(self, openid: str, fallback_name: str) -> str:
        return (self.aliases.get_member_alias(openid) if openid else "") or fallback_name.strip()

    def _resolve_reply_to_speaker(self, msg: QQIncomingMessage, self_name: str) -> str:
        """Prefer first non-self mention from structured mentions, then fall back to raw markup."""
        for m in msg.mentions:
            resolved = self._resolve_mention_name(m.openid, m.name)
            if resolved and not self._is_self_mention(m.openid, resolved, self_name):
                return resolved
        return self._leading_other_mention(msg.content, self_name)

    def _resolve_mentioned_names(self, msg: QQIncomingMessage, self_name: str) -> list[str]:
        """Deduplicated display names of non-self mentions for GroupContext (keeps user_input pure)."""
        if not msg.mentions:
            return []
        names: list[str] = []
        seen: set[str] = set()
        for m in msg.mentions:
            resolved = self._resolve_mention_name(m.openid, m.name)
            if (
                resolved
                and not self._is_self_mention(m.openid, resolved, self_name)
                and resolved not in seen
            ):
                seen.add(resolved)
                names.append(resolved)
        return names

    def _leading_other_mention(self, raw: str, self_name: str) -> str:
        """First leading @ target that is not us, for GroupContext.reply_to_speaker."""
        text = raw.strip()
        names: list[str] = []
        while True:
            m = re.match(r"<@!?([A-Za-z0-9_]+)>\s*", text)
            if m:
                oid = m.group(1)
                if self._self_bot_id and oid == self._self_bot_id:
                    text = text[m.end() :]
                    continue
                alias = self.aliases.get_member_alias(oid)
                if alias:
                    names.append(alias)
                text = text[m.end() :]
                continue
            m = re.match(r"@([^\s]+)\s*", text)
            if m:
                names.append(m.group(1))
                text = text[m.end() :]
                continue
            break
        self_names = {n for n in (self_name, self._self_bot_name) if n}
        for n in names:
            if n not in self_names:
                return n
        return ""

    async def _worker_loop(self, session_id: str) -> None:
        queue = self._queues[session_id]
        while True:
            item = await queue.get()
            try:
                if item is None:
                    return
                if self.ops.consume_cancelled(item.msg.msg_id):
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
        abort_event = self.ops.begin_flight(session_id, msg.msg_id)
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
                group_context = GroupContext(
                    mode="group",
                    group_name=self.aliases.get_group_alias(msg.group_openid),
                    speaker_id=msg.actor_openid,
                    speaker_name=self._member_display_name(msg.actor_openid, msg.sender_name),
                    reply_to_speaker=(
                        self._resolve_reply_to_speaker(msg, card.name)
                        or item.reply_to_speaker_fallback
                    ),
                    reply_to_excerpt=item.reply_to_excerpt,
                    mentioned_names=self._resolve_mentioned_names(msg, card.name),
                    mentioned_bot=not item.random_trigger,
                    force_reply=item.random_trigger,
                    recent_messages=item.group_recent,
                )
            policy = self.ops.effective_speaker_policy(session_id, policy)
            turn_overrides = self.ops.turn_overrides_for_session(session_id)
            async for evt in self.orchestrator.run_turn_stream(
                session_id=session_id,
                user_input=item.clean_text,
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

            # P4.5: send engine-split bubbles as individual QQ messages with typing delays.
            # Fallback/replace/safety-blocked single lines keep the legacy one-shot path.
            sent_count = 0
            mid_send_expired = False
            use_bubbles = (
                self.config.send_bubbles_separately
                and bool(bubbles)
                and replaced_text is None
                and not blocked
            )
            if use_bubbles:
                sent_count, mid_send_expired = await self._send_bubbles_individually(msg, bubbles)
                if sent_count == 0 and not mid_send_expired:
                    # All bubbles sanitized to empty -> fall back to the cleaned full reply
                    for _, seg in split_qq_segments(clean_reply, self.config.max_segment_chars):
                        if not await self._safe_send(msg, seg, sent_count + 1):
                            break
                        sent_count += 1
            else:
                for _, seg in split_qq_segments(clean_reply, self.config.max_segment_chars):
                    if not await self._safe_send(msg, seg, sent_count + 1):
                        break
                    sent_count += 1

            if sent_count > 0 and msg.channel_type == "group":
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
            self._in_flight.discard(session_id)
            self.ops.end_flight(session_id, msg.msg_id)
            self._update_queue_telemetry(session_id, msg, char_id)

    async def _send_bubbles_individually(
        self, msg: QQIncomingMessage, bubbles: list[dict[str, Any]]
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
                if not await self._safe_send(msg, seg, sent + 1):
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
            is_owner = self.is_owner_openid(aid)
            sp_pol = self.build_speaker_policy(aid) if aid else None
            entry: dict[str, Any] = {
                "session_id": sid,
                "channel_type": ch_type,
                "group_openid": gid,
                "group_alias": self.aliases.get_group_alias(gid) if gid else "",
                "actor_openid": aid,
                "member_alias": self.aliases.get_member_alias(aid) if aid else "",
                "is_owner": is_owner,
                "relationship_locked": bool(sp_pol.lock_relationship) if sp_pol else False,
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
                "address_forms": r.address_forms.model_dump(mode="json"),
                "how_met_or_interacted": r.how_met_or_interacted,
                "explicit_boundaries": r.explicit_boundaries,
                "attitude_and_vibe": r.attitude_and_vibe,
                "key_shared_moments": r.key_shared_moments,
                "min_relationship_stage": r.min_relationship_stage,
                "required_flags": r.required_flags,
                "priority": r.priority,
                "enabled": r.enabled,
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

        is_owner = self.is_owner_openid(aid)
        sp_pol = self.build_speaker_policy(aid) if aid else None
        return {
            "session_id": session_id,
            "channel_type": ch_type,
            "group_openid": gid,
            "group_alias": self.aliases.get_group_alias(gid) if gid else "",
            "actor_openid": aid,
            "member_alias": self.aliases.get_member_alias(aid) if aid else "",
            "is_owner": is_owner,
            "relationship_locked": bool(sp_pol.lock_relationship) if sp_pol else False,
            "owner_role_title": self.config.owner_role_title,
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
                "relationships": rel_entries[:200],
                "canon_episodes_total": len(canon_pack.episodes),
                "canon_episodes": canon_filtered[:40],
                "style_exemplars_total": len(style_pack.exemplars),
                "style_exemplars": style_filtered[:30],
                "last_turn_rag_hits": last_rag,
            },
        }

    async def patch_member_state(
        self, session_id: str, updates: dict[str, Any], *, force: bool = False
    ) -> CharacterState:
        """Safely apply debug state overrides after draining any queued async work."""
        await self.orchestrator.async_queue.drain_session(session_id)
        current = await self.store.get_state(session_id)
        actor_openid = self._resolve_actor_openid_for_session(session_id)
        non_owner = self.config.owner_lock_enabled and not self.is_owner_openid(actor_openid)
        guest_policy = self.build_speaker_policy(actor_openid) if non_owner else None
        hard_aff_max = float(self.assets.get_config().pipeline.state_transition_gate.affection_max)
        aff_ceiling = hard_aff_max
        stage_ceiling_rank = len(_STAGE_RANK) - 1
        if guest_policy is not None:
            if guest_policy.max_affection is not None:
                aff_ceiling = min(aff_ceiling, float(guest_policy.max_affection))
            if guest_policy.max_stage is not None:
                stage_ceiling_rank = min(
                    stage_ceiling_rank, _STAGE_RANK[guest_policy.max_stage]
                )
        clean: dict[str, Any] = {}
        for k, v in updates.items():
            if k not in _ALLOWED_PATCH_FIELDS or v is None:
                continue
            if k == "affection":
                aff_val = max(0.0, min(hard_aff_max, float(v)))
                if non_owner and not force and aff_val > aff_ceiling:
                    raise ValueError(
                        f"非{self.config.owner_role_title}好感最高到 {aff_ceiling:g}（亲爱度 Lv.20 / close 上限）；"
                        "如需突破请勾选强制覆写。"
                    )
                clean["affection"] = aff_val
            elif k == "relationship_stage":
                if v not in _STAGE_RANK:
                    raise ValueError(f"Invalid relationship_stage: {v}")
                if non_owner and not force and _STAGE_RANK[v] > stage_ceiling_rank:
                    raise ValueError(
                        f"非{self.config.owner_role_title}关系阶段最高到 close；"
                        "如需突破请勾选强制覆写。"
                    )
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

    # ---- Member Memory CRUD (Profile / Milestone / Episodic) ----

    def _require_mem(self) -> Any:
        if self.memory_store is None:
            raise RuntimeError("Memory store is not configured.")
        return self.memory_store

    async def upsert_member_profile_slot(
        self,
        session_id: str,
        *,
        key: str,
        value: str,
        confidence: float = 1.0,
        pinned: bool = False,
    ) -> UserProfileSlot:
        mem = self._require_mem()
        await self.orchestrator.async_queue.drain_session(session_id)
        state = await self.store.get_state(session_id)
        clean_key = key.strip()
        clean_val = value.strip()
        if not clean_key or not clean_val:
            raise ValueError("key 和 value 不能为空")
        res = await mem.upsert_profile_slot(
            UserProfileSlot(
                character_id=state.character_id,
                session_id=session_id,
                scope="session",
                key=clean_key,
                value=clean_val[:50],
                confidence=min(1.0, max(0.0, float(confidence))),
                source_turn=state.turn_count,
                updated_at=utc_now(),
                pinned=bool(pinned),
            )
        )
        return cast(UserProfileSlot, res)

    async def delete_member_profile_slot(self, session_id: str, key: str) -> bool:
        mem = self._require_mem()
        await self.orchestrator.async_queue.drain_session(session_id)
        state = await self.store.get_state(session_id)
        return bool(await mem.delete_profile_slot(state.character_id, session_id, key))

    async def add_member_milestone(
        self,
        session_id: str,
        *,
        title: str,
        summary: str,
        pinned: bool = True,
        force: bool = False,
    ) -> Milestone:
        mem = self._require_mem()
        await self.orchestrator.async_queue.drain_session(session_id)
        state = await self.store.get_state(session_id)
        actor_openid = self._resolve_actor_openid_for_session(session_id)
        if (
            self.config.owner_lock_enabled
            and not self.is_owner_openid(actor_openid)
            and not force
        ):
            raise ValueError(
                f"该成员不是唯一{self.config.owner_role_title}，禁止新增羁绊里程碑；"
                f"如需强行添加，请先设为{self.config.owner_role_title}或勾选强制覆写。"
            )
        clean_title = title.strip()
        clean_summary = summary.strip()
        if not clean_title or not clean_summary:
            raise ValueError("title 和 summary 不能为空")
        max_pinned = self.assets.get_config().pipeline.context_budget.milestones.max_pinned
        res = await mem.add_milestone(
            Milestone(
                id=f"ms_{uuid.uuid4().hex[:10]}",
                character_id=state.character_id,
                session_id=session_id,
                scope="session",
                title=clean_title,
                summary=clean_summary,
                trigger_turn=state.turn_count,
                pinned=pinned,
                created_at=utc_now(),
            ),
            max_pinned=max_pinned,
        )
        return cast(Milestone, res)

    async def delete_member_milestone(self, session_id: str, milestone_id: str) -> bool:
        mem = self._require_mem()
        await self.orchestrator.async_queue.drain_session(session_id)
        return bool(await mem.delete_milestone(session_id, milestone_id))

    async def add_member_episodic_memory(
        self,
        session_id: str,
        *,
        content: str,
        category: str = "shared_event",
        event_date: str | None = None,
        importance: float = 0.7,
        entities: list[str] | None = None,
        ttl_days: int | None = None,
        speaker_id: str = "default",
        scope: str = "session",
    ) -> EpisodicMemory:
        mem = self._require_mem()
        await self.orchestrator.async_queue.drain_session(session_id)
        state = await self.store.get_state(session_id)
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("content 不能为空")
        valid_cats: set[str] = {
            "user_profile",
            "shared_event",
            "promise",
            "preference",
            "emotional_milestone",
        }
        cat_raw = category.strip() or "shared_event"
        if cat_raw not in valid_cats:
            raise ValueError(f"无效的记忆类别: {cat_raw}")
        cat = cast(EpisodicCategory, cat_raw)
        src: EpisodicSource = "mutual_promise" if cat == "promise" else "user_fact"
        vec = await self._embed_single(clean_content)
        now = utc_now()
        scope_raw = scope if scope in {"session", "character_global"} else "session"
        entry = EpisodicMemory(
            id=f"mem_{uuid.uuid4().hex[:10]}",
            character_id=state.character_id,
            session_id=session_id,
            scope=cast(MemoryScope, scope_raw),
            content=clean_content,
            category=cat,
            source=src,
            event_date=event_date.strip() if event_date and event_date.strip() else None,
            importance=min(1.0, max(0.0, float(importance))),
            entities=[e.strip() for e in (entities or []) if e.strip()],
            created_at=now,
            last_accessed_at=now,
            ttl_days=(int(ttl_days) if ttl_days and int(ttl_days) > 0 else None),
            speaker_id=(speaker_id.strip() or "default"),
        )
        res = await mem.add_episodic_memory(entry, vec)
        return cast(EpisodicMemory, res)

    async def update_member_episodic_memory(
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
    ) -> EpisodicMemory | None:
        mem = self._require_mem()
        await self.orchestrator.async_queue.drain_session(session_id)
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("content 不能为空")
        vec = await self._embed_single(clean_content) if self.embedding_provider else None
        res = await mem.update_episodic_memory(
            session_id,
            memory_id,
            content=clean_content,
            category=category,
            event_date=event_date,
            importance=importance,
            entities=entities,
            status=status,
            embedding=vec,
        )
        return cast(EpisodicMemory | None, res)

    async def delete_member_episodic_memory(self, session_id: str, memory_id: str) -> bool:
        mem = self._require_mem()
        await self.orchestrator.async_queue.drain_session(session_id)
        return bool(await mem.delete_episodic_memory(session_id, memory_id))

    # ---- Character Knowledge Base CRUD (Lorebook / Relationships) ----

    def _assets_writer(self) -> Any:
        if not hasattr(self.assets, "save_lorebook") or not hasattr(
            self.assets, "save_relationships"
        ):
            raise RuntimeError("Current asset provider does not support saving KB files.")
        return self.assets

    def upsert_lorebook_entry(
        self, character_id: str, entry_data: dict[str, Any]
    ) -> LorebookEntry:
        writer = self._assets_writer()
        pack: Lorebook = self.assets.get_lorebook(character_id)
        raw = dict(entry_data)
        if not str(raw.get("id", "")).strip():
            raw["id"] = f"lore_{uuid.uuid4().hex[:8]}"
        entry = LorebookEntry.model_validate(raw)
        entries = list(pack.entries)
        replaced = False
        for i, existing in enumerate(entries):
            if existing.id == entry.id:
                entries[i] = entry
                replaced = True
                break
        if not replaced:
            entries.append(entry)
        updated = Lorebook(lorebook_version=pack.lorebook_version, entries=entries)
        writer.save_lorebook(character_id, updated)
        self.orchestrator.reload_config()
        self._reload_jieba_for_character(character_id)
        return entry

    def delete_lorebook_entry(self, character_id: str, entry_id: str) -> bool:
        writer = self._assets_writer()
        pack: Lorebook = self.assets.get_lorebook(character_id)
        entries = [e for e in pack.entries if e.id != entry_id]
        if len(entries) == len(pack.entries):
            return False
        updated = Lorebook(lorebook_version=pack.lorebook_version, entries=entries)
        writer.save_lorebook(character_id, updated)
        self.orchestrator.reload_config()
        self._reload_jieba_for_character(character_id)
        return True

    def upsert_relationship_entry(
        self, character_id: str, entry_data: dict[str, Any]
    ) -> RelationshipEntry:
        writer = self._assets_writer()
        pack: RelationshipsPack = self.assets.get_relationships(character_id)
        raw = dict(entry_data)
        if not str(raw.get("id", "")).strip():
            raw["id"] = f"rel_{uuid.uuid4().hex[:8]}"
        entry = RelationshipEntry.model_validate(raw)
        entries = list(pack.entries)
        replaced = False
        for i, existing in enumerate(entries):
            if existing.id == entry.id:
                entries[i] = entry
                replaced = True
                break
        if not replaced:
            entries.append(entry)
        updated = RelationshipsPack(
            version=pack.version,
            character_id=pack.character_id or character_id,
            split_policy=pack.split_policy,
            entries=entries,
        )
        writer.save_relationships(character_id, updated)
        self.orchestrator.reload_config()
        self._reload_jieba_for_character(character_id)
        return entry

    def delete_relationship_entry(self, character_id: str, entry_id: str) -> bool:
        writer = self._assets_writer()
        pack: RelationshipsPack = self.assets.get_relationships(character_id)
        entries = [e for e in pack.entries if e.id != entry_id]
        if len(entries) == len(pack.entries):
            return False
        updated = RelationshipsPack(
            version=pack.version,
            character_id=pack.character_id or character_id,
            split_policy=pack.split_policy,
            entries=entries,
        )
        writer.save_relationships(character_id, updated)
        self.orchestrator.reload_config()
        self._reload_jieba_for_character(character_id)
        return True

    def get_extra_info(self) -> dict[str, Any]:
        return {
            "group_session_scope": self.config.group_session_scope,
            "max_queue_depth": self.config.max_queue_depth,
            "passive_reply_ttl_seconds": self.config.passive_reply_ttl_seconds,
            "max_segment_chars": self.config.max_segment_chars,
            "send_bubbles_separately": self.config.send_bubbles_separately,
            "reply_enabled": self.config.reply_enabled,
            "random_reply_enabled": self.config.random_reply_enabled,
            "random_reply_probability": self.config.random_reply_probability,
            "avoid_group_at_reply": self.config.avoid_group_at_reply,
            "safety_rule_count": self.safety_filter.rule_count,
            "owner_lock_enabled": self.config.owner_lock_enabled,
            "owner_role_title": self.config.owner_role_title,
            "owner_openids": self.list_owner_openids(),
            "bindings": self.bindings.list_bindings(),
            "characters": [
                {"id": c.id, "name": c.name} for c in self.assets.list_characters()
            ],
        }
