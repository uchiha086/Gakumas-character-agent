"""QQBotBridge vision, recent-image index, and group-mention/mode helpers (B8a)."""

from __future__ import annotations

import asyncio
import inspect
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.message_content import (
    ParsedQQMessage,
    attachment_evidence,
    format_model_user_input,
)
from backend.adapters.qq_bot.public_image_followup import resolve_public_image_followup
from backend.adapters.qq_bot.session_router import (
    QQAliasStore,
    QQIncomingMessage,
    build_session_id,
    confirmed_member_route,
)
from backend.adapters.qq_bot.telemetry import QQTelemetryHub
from backend.engine.shared.models import (
    GroupImageItem,
    GroupMessageItem,
)
from backend.engine.shared.protocols import (
    AssetProviderProtocol,
    EmbeddingProviderProtocol,
    MemoryStoreProtocol,
    SessionStoreProtocol,
    TokenizerProtocol,
)
from backend.engine.shared.turn_budget import current_budget
from backend.engine.shared.visual_text import split_caption

if TYPE_CHECKING:
    from backend.adapters.qq_bot.bridge import _QueuedMessage
    from backend.adapters.qq_bot.safety_filter import QQPlatformSafetyFilter
    from backend.engine.orchestrator import TurnOrchestrator

_INTERACTION_TAG = r"<@!?([A-Za-z0-9_-]{1,160})>"
_INTERACTION_MEMBER = r"(?:<@!?(?P<oid>[A-Za-z0-9_-]{1,160})>|(?P<target>[^\s，。！？、,.!?@<>]{1,16}?))\s*"
_GROUP_PING = re.compile(
    r"(?:(?:请|麻烦)\s*)?(?:[你妳]\s*)?(?:(?:帮我|替我|快)\s*)?(?:(?:重新|再)\s*)?(?:去\s*)?"
    r"(?:艾特\s*(?:一下|下)?\s*[＠@]?|[＠@]|(?=<@))\s*"
    rf"{_INTERACTION_MEMBER}(?:(?:一下|一次|下)\s*)?"
    r"(?:(?:试试(?:看)?|试一下|看看)[呢呀啊吧呗嘛啦]?[？?]?|[呢呀啊吧呗嘛啦]?)[。！!]*"
)
_GROUP_INTERACTION_PATTERNS = (
    re.compile(
        r"^(?:请|麻烦|能不能|可以)?\s*[你妳]?\s*(?:能不能|可以|能|帮我|替我|麻烦|快)?\s*"
        r"(?:重新|再)?\s*(?:去\s*)?(?:和|跟|与|同|找|给|向)\s*"
        rf"{_INTERACTION_MEMBER}(?:重新|再)?\s*(?:聊|说|讲|问好|问|打个?招呼|对话|互动)"
    ),
    re.compile(
        r"^(?:请|麻烦)?\s*[你妳]?\s*(?:帮我|替我)?\s*(?:让|叫)\s*"
        rf"{_INTERACTION_MEMBER}(?:来|过来)?\s*(?:跟|和|陪)你?\s*(?:聊|说|讲|打个?招呼|对话|互动)"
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


def quoted_reply_words(excerpt: str) -> list[str]:
    """QQ adds the recipient to the start of a quoted, previously delivered reply."""
    return re.sub(r"^\s*\[@[^\]\r\n]{1,80}\]\s*", "", excerpt).split()


@dataclass
class _RecentImage:
    image_id: str
    msg_id: str
    speaker_id: str
    speaker_name: str
    url: str
    caption: str
    entities: list[str]
    timestamp: str
    origin: str
    seen_at: float
    reply_ids: list[str] = field(default_factory=list)
    msg_idx: str = ""


class _BridgeMediaMixin:
    """Mixin holding media/vision indexing and group-mention parsing methods."""

    _expiry: asyncio.TimerHandle | None = None

    if TYPE_CHECKING:
        config: QQBotConfig
        picture_flights: dict[str, _QueuedMessage]
        assets: AssetProviderProtocol
        orchestrator: TurnOrchestrator
        store: SessionStoreProtocol
        memory_store: MemoryStoreProtocol | None
        embedding_provider: EmbeddingProviderProtocol | None
        tokenizer: TokenizerProtocol | None
        aliases: QQAliasStore
        safety_filter: QQPlatformSafetyFilter
        telemetry: QQTelemetryHub
        _vision_captioner: Any
        _vision_captioner_key: Any
        _recent_images: dict[str, Any]
        _recent_groups: dict[str, Any]
        _group_history: dict[str, Any]
        _known_entity_terms_cache: set[str] | None
        _self_bot_id: str
        _self_bot_name: str
        _known_bot_openids: set[str]
        _bot_openids: set[str]
        _bot_names: set[str]
        _known_names: dict[str, str]
        _resolve_mention_name_fn: Any

        def _is_self_mention(
            self, openid: str, resolved_name: str, card_name: str
        ) -> bool: ...
        def _recent_image_index_active(self, group_openid: str) -> bool: ...
        def _group_rhythm_active(self, group_openid: str) -> bool: ...
        def ticket_current(self, item: _QueuedMessage) -> bool: ...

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

    def _native_image_research_allowed(self) -> bool:
        # A YAML reload replaces the pipeline while the cached captioner stays alive.
        pipe = self.assets.get_config().pipeline
        return (
            self.config.vision_web_research_enabled
            and not pipe.llm_provider.opencode_only
            and pipe.web_search.enabled
            and pipe.web_search._strategy == "auto"
        )

    def _get_vision_captioner(self) -> Any | None:
        if self._vision_captioner is not None:
            return self._vision_captioner
        if not self.config.vision_enabled:
            return None
        cfg = self.assets.get_config()
        go_only = cfg.pipeline.llm_provider.opencode_only
        headers: dict[str, str] = {}
        if go_only:
            from backend.adapters.llm_router_client import GO_VISION_MODEL, is_go_url

            resolve = getattr(getattr(self.orchestrator, "_llm", None), "get_opencode_endpoint", None)
            endpoint = resolve() if callable(resolve) else None
            if (
                endpoint is None
                or not is_go_url(endpoint.base_url)
                or endpoint.api_format not in {"openai_chat", "opencode_zen"}
            ):
                return None
            api_key = endpoint.api_key.strip()
            base_url = endpoint.base_url.strip().rstrip("/")
            headers = dict(endpoint.headers)
            model = GO_VISION_MODEL
        else:
            api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
            base_url = os.environ.get("DEEPSEEK_BASE_URL", "").strip() or "https://api.deepseek.com"
            model = self.config.vision_model
        if not api_key or api_key.startswith("sk-replace"):
            return None
        from backend.adapters.qq_bot.vision_caption import VisionCaptioner
        from backend.adapters.qq_bot.visual_index import VisualIndex

        visual_index = None
        visual_config = cfg.pipeline.visual_match
        if visual_config.enabled:
            try:
                visual_index = VisualIndex(getattr(self.assets, "root", Path.cwd()), visual_config)
            except (FileNotFoundError, ValueError, KeyError, OSError):
                # An installation without the optional gallery retains baseline vision.
                visual_index = None
        # Keep exclusion and sensitivity checks separate (patterns may carry inline flags).
        cap = VisionCaptioner(
            research_block_patterns=(cfg.gates.web_search_exclude, cfg.gates.web_search_sensitive,
                                     cfg.gates.web_subjective, cfg.gates.web_personal_skip),
            visual_root=getattr(self.assets, "root", Path.cwd()) if visual_config.enabled else None,
            visual_index=visual_index, max_pixels=cfg.pipeline.vision_max_pixels,
            api_key=api_key,
            base_url=base_url,
            model=model,
            provider_headers=headers,
            timeout_seconds=float(self.config.vision_timeout_seconds),
            # A Go client must never use its credentials for native image research.
            web_research_enabled=False if go_only else self._native_image_research_allowed,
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
            or self.aliases.get_member_name(actor_openid)
            or "群成员"
        )

    def _recent_images_for_group(self, group_openid: str) -> list[_RecentImage]:
        dq = self._recent_images.get(group_openid)
        if not dq:
            return []
        cutoff = time.monotonic() - float(self.config.recent_image_ttl_seconds)
        while dq and dq[0].seen_at <= cutoff:
            dq.popleft()
        if not dq:
            self._recent_images.pop(group_openid, None)
        return [img for img in dq if img.seen_at > cutoff]

    def _expire_images(self) -> None:
        """Release signed URLs even if an inactive group never sends another message."""
        self._expiry = None
        for room in tuple(self._recent_images):
            self._recent_images_for_group(room)
        oldest = min((bucket[0].seen_at for bucket in self._recent_images.values() if bucket), default=None)
        if oldest is not None:
            delay = max(0.0, oldest + self.config.recent_image_ttl_seconds - time.monotonic())
            self._expiry = asyncio.get_running_loop().call_later(delay, self._expire_images)

    def _extract_image_entities(self, text: str) -> list[str]:
        haystack = split_caption(text).subject.lower()
        if not haystack:
            return []
        hits: list[str] = []
        for term in sorted(self._known_world_entity_terms(), key=len, reverse=True):
            if term.lower() in haystack:
                hits.append(term)
            if len(hits) >= 6:
                break
        return hits

    def _remember_images(
        self,
        msg: QQIncomingMessage,
        parsed: Any,
        captions: list[str],
        text: str,
    ) -> None:
        if msg.channel_type != "group" or not self._recent_image_index_active(msg.group_openid):
            return
        if not parsed.images:
            return
        dq = self._recent_images.setdefault(
            msg.group_openid,
            deque(maxlen=self.config.recent_image_max_per_group),
        )
        now = time.monotonic()
        speaker_name = self._member_display_name(msg.actor_openid, msg.sender_name)
        for idx, image in enumerate(parsed.images):
            image_id = f"{msg.msg_id}:{idx}"
            caption = str(captions[idx]) if idx < len(captions) and captions[idx] else ""
            combined = f"{text}\n{caption}"
            entry = _RecentImage(
                image_id=image_id,
                msg_idx=msg.msg_idx,
                msg_id=msg.msg_id,
                speaker_id=msg.actor_openid,
                speaker_name=speaker_name,
                url=str(getattr(image, "url", "") or ""),
                caption=caption,
                entities=self._extract_image_entities(combined),
                timestamp=msg.received_at.isoformat(),
                origin=str(getattr(image, "origin", "message") or "message"),
                seen_at=now,
            )
            replaced = False
            for existing in dq:
                if existing.image_id == image_id:
                    existing.caption = caption or existing.caption
                    existing.entities = entry.entities or existing.entities
                    replaced = True
                    break
            if not replaced:
                dq.append(entry)
        if self._expiry is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            self._expiry = loop.call_later(self.config.recent_image_ttl_seconds, self._expire_images)

    def _merge_image_items(
        self, existing: list[GroupImageItem], newer: list[GroupImageItem]
    ) -> list[GroupImageItem]:
        merged: dict[str, GroupImageItem] = {img.image_id: img for img in existing}
        for img in newer:
            merged[img.image_id] = img
        return list(merged.values())[-6:]

    def _resolve_recent_images(
        self, group_openid: str, text: str, *, speaker: str = "", reference: str = "",
        quote: str = "", quote_is_self: bool | None = None,
    ) -> list[_RecentImage]:
        images = self._recent_images_for_group(group_openid)
        if not images:
            return []
        # The transport may quote a bot bubble rather than the original attachment.
        # Map the exact public reply back to its triggering message, not to the latest image.
        direct = [img for img in images if reference and (reference in (img.msg_id, img.msg_idx) or reference in img.reply_ids)]
        if direct:
            return direct if len({im.msg_id for im in direct}) == 1 else []
        if quote or reference:
            history = self._group_history.get(group_openid, ())
            matches = [m for m in history if m.matches_reference(reference)]
            if not matches:
                if quote_is_self is False:
                    return []
                words = quoted_reply_words(quote)
                if not words:
                    return []
                # Use a unique full reply, or the exact prefix clipped by parse_qq_message.
                target = " ".join(words)
                matches = [
                    m for m in history if " ".join(m.content.split()) == target
                    or (len(quote) == 120 and " ".join(m.content.split()).startswith(target))
                ]
            if len(matches) != 1 or not matches[0].is_self or matches[0].source != "delivered":
                return []
            key = matches[0].origin_id
            linked = [im for im in images if key and (im.msg_id == key or key in im.reply_ids)]
            return linked if len({im.msg_id for im in linked}) == 1 else []
        if not _IMAGE_REFERENCE_PATTERNS.search(text):
            if speaker and _IMAGE_HINT.search(text):
                own = [img for img in images if img.speaker_id == speaker]
                recent = self._group_history.get(group_openid, ())
                last_bot = next((m.origin_id or m.message_id for m in reversed(recent) if m.is_self), "")
                if own and own[-1].msg_id == images[-1].msg_id and (
                    not last_bot or last_bot == own[-1].msg_id or last_bot in own[-1].reply_ids
                ):
                    return [img for img in own if img.msg_id == own[-1].msg_id]
            return []
        named = [img for img in reversed(images) if img.speaker_name and img.speaker_name in text]
        if named:
            return [named[0]]
        match = _IMAGE_NAMED_SENDER_PATTERN.search(text)
        if match:
            name = match.group("name")
            candidates = [
                img
                for img in reversed(images)
                if img.speaker_name and (name in img.speaker_name or img.speaker_name in name)
            ]
            if candidates:
                return [candidates[0]]
        if "前一张" in text or "上一张" in text:
            return [images[-2]] if len(images) >= 2 else []
        if speaker and not re.search(r"上面|刚才|刚发|最新|这张图|那张图|图里|图中", text):
            if images[-1].speaker_id != speaker:
                return []
        return [img for img in images if img.msg_id == images[-1].msg_id]

    def _resolve_public_image_followup(
        self,
        msg: QQIncomingMessage,
        clean_text: str,
        group_recent: list[GroupMessageItem],
        char_id: str,
    ) -> list[GroupImageItem]:
        """Narrow fallback for an explicit-mention data question about the preceding public single image."""
        text = clean_text.strip()
        if (
            not text
            or not msg.group_openid
            or not self.config.vision_enabled
            or not self._recent_image_index_active(msg.group_openid)
            or not group_recent
        ):
            return []
        images = self._recent_images_for_group(msg.group_openid)
        if not images:
            return []
        return resolve_public_image_followup(
            text=text,
            group_recent=group_recent,
            recent_images=images,
            char_id=char_id,
            cfg=self.assets.get_config(),
            safety_filter=self.safety_filter,
            known_bot_openids=self._known_bot_openids,
            tokenizer=self.tokenizer,
        )

    async def _recent_image_question(self, sid: str, turn: int) -> bool:
        """Only pass the task category to vision. No previous message text leaves this session."""
        if turn < 1:
            return False
        previous = await self.store.get_trace_by_turn(sid, turn)
        if (not previous or previous.session_id != sid or previous.turn_index != turn
                or previous.group_context or previous.aborted or previous.dry_run):
            return False
        cfg = self.assets.get_config()
        age = (datetime.now(UTC) - previous.timestamp.astimezone(UTC)).total_seconds()
        if not 0 <= age <= cfg.pipeline.understanding.topic_ttl:
            return False
        conv = previous.rag_retrieval.retrieval_status.get("conversation", {})
        return bool((previous.has_image or conv.get("image_reference"))
                    and re.search(cfg.gates.image_identify, previous.user_input.split("\n", 1)[0]))

    async def _prepare_pending_image(
        self, item: _QueuedMessage, char_id: str, turn: int, abort: asyncio.Event,
    ) -> bool:
        parsed = item.pending_image
        if parsed is None:
            return True
        group = item.msg.channel_type == "group"
        shared = bool(group and item.audit.social and item.audit.social.reason == "image_share")
        recent = not group and not parsed.text and await self._recent_image_question(item.session_id, turn)
        from .field_review import begin_image

        room = item.msg.group_openid
        seconds = begin_image(self.picture_flights, item, shared, self.assets.get_config().pipeline.understanding)
        if seconds is not None and seconds <= 0:
            item.audit.skip("image_deadline")
            return False
        try:
            item.audit.vision_started = True
            with item.audit.metrics.duration("vision"):
                async with asyncio.timeout(seconds):
                    caps, statuses = await self._caption_images(parsed, char_id, recent=recent, group=group)
        except TimeoutError:
            item.audit.skip("image_deadline")
            return False
        finally:
            if self.picture_flights.get(room) is item:
                self.picture_flights.pop(room)
        if shared and item.audit.supplement_text:
            parsed.text = (parsed.text + " " + item.audit.supplement_text).strip()
            item.original_text = parsed.text
        if abort.is_set() or not self.ticket_current(item):
            item.audit.skip("cancelled")
            return False
        item.attachments = attachment_evidence(parsed, caps, statuses)
        if shared:
            if not any(im.origin == "current" and im.parts.subject and not im.research_status.startswith("unreadable")
                       for im in item.attachments):
                item.audit.skip("image_unreadable")
                return False
        if group:
            self._remember_images(item.msg, parsed, caps, parsed.text)
        item.clean_text = format_model_user_input(parsed, caps, group_share=shared)
        item.pending_image = None
        return True

    async def _caption_images(
        self, parsed: ParsedQQMessage, char_id: str, *, recent: bool = False, group: bool = False,
    ) -> tuple[list[str], list[str]]:
        capper = self._get_vision_captioner() if self.config.vision_enabled else None
        if capper is None:
            return [], ["unreadable:disabled"] * len(parsed.images)
        items = [("引用图片" if im.origin == "quote" else "随消息图片", im.url) for im in parsed.images]
        try:
            name = self.assets.get_character_card(char_id).name or char_id
            hint = self._vision_context(name, parsed.image_text if group else parsed.text)
            if group:
                hint = "[群聊图片]\n" + hint
            elif recent and not parsed.text:
                hint = "[近期在辨认虚构角色]\n" + hint
            with_status = getattr(capper, "describe_many_with_status", None)
            limit = self.config.vision_max_images_per_turn
            timeout = current_budget(self.assets.get_config().pipeline.turn_budget).require(
                self.config.vision_total_timeout_seconds
            )
            try:
                options: dict[str, Any] = {"max_images": limit, "context_hint": hint}
                if group and with_status and "deadline" in inspect.signature(with_status).parameters:
                    options["deadline"] = asyncio.get_running_loop().time() + timeout
                task = (with_status or capper.describe_many)(items, **options)
            except TypeError:
                # Compatibility with old captioners that lack a context_hint keyword.
                task = capper.describe_many(items, max_images=limit)
                with_status = None
            raw = (await asyncio.wait_for(task, timeout=timeout))[:len(items)]
            if with_status:
                return [str(c or "") for c, _ in raw], [status for _, status in raw]
            return [str(c or "") for c in raw], []
        except Exception as exc:
            reason = "timeout" if isinstance(exc, TimeoutError) else "adapter"
            return [], [f"unreadable:{reason}"] * len(items)

    def _vision_context(self, card_name: str, text: str) -> str:
        rules = self.assets.get_config().gates
        if any(re.search(pattern, text) for pattern in (
            rules.web_search_exclude, rules.web_search_sensitive, rules.web_subjective, rules.web_personal_skip,
        )):
            return "[本轮禁止联网]"
        return f"当前聊天机器人角色：{card_name}。\n用户本轮说的话：{text}"

    async def _ensure_recent_image_captions(
        self,
        msg: QQIncomingMessage,
        card_name: str,
        clean_text: str,
        group_recent: list[GroupMessageItem],
        selected: list[_RecentImage],
    ) -> None:
        if not selected or not self.config.vision_enabled:
            return
        missing = [img for img in selected if not img.caption and img.url]
        if not missing:
            return
        capper = self._get_vision_captioner()
        if capper is None or not hasattr(capper, "describe_many"):
            return
        image_items = [("近期群图片", img.url) for img in missing]
        context_hint = "[群聊图片]\n[本轮禁止联网]\n" + self._vision_context(card_name, clean_text)
        budget = current_budget(self.assets.get_config().pipeline.turn_budget)
        try:
            timeout = budget.require(self.config.vision_total_timeout_seconds)
            try:
                raw_caps = await asyncio.wait_for(
                    capper.describe_many(
                        image_items,
                        max_images=min(len(missing), self.config.vision_max_images_per_turn),
                        context_hint=context_hint,
                    ),
                    timeout=timeout,
                )
            except TypeError:
                raw_caps = await asyncio.wait_for(
                    capper.describe_many(
                        image_items,
                        max_images=min(len(missing), self.config.vision_max_images_per_turn),
                    ),
                    timeout=budget.seconds(timeout),
                )
        except Exception:
            return
        for idx, image in enumerate(missing):
            caption = str(raw_caps[idx]) if idx < len(raw_caps) and raw_caps[idx] else ""
            if caption:
                image.caption = caption
                image.entities = self._extract_image_entities(f"{clean_text}\n{caption}")

    def _detect_group_modes(self, text: str) -> tuple[bool, bool]:
        fact = bool(_FACT_CHECK_PATTERNS.search(text))
        playful = bool(_PLAYFUL_PATTERNS.search(text))
        if fact:
            return False, True
        return playful, False

    def _resolve_mention_name(self, openid: str, fallback_name: str) -> str:
        return (self.aliases.get_member_alias(openid) if openid else "") or fallback_name.strip()

    def _resolve_reply_to_speaker(self, msg: QQIncomingMessage, self_name: str) -> str:
        """Prefer first non-self mention from structured mentions, then fall back to raw markup."""
        for m in msg.mentions:
            resolved = self._resolve_mention_name(m.openid, m.name)
            if resolved and not m.matches_self(self._self_bot_id, self._self_bot_name, self_name):
                return resolved
        if msg.mentions:
            return ""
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
                and not m.matches_self(self._self_bot_id, self._self_bot_name, self_name)
                and resolved not in seen
            ):
                seen.add(resolved)
                names.append(resolved)
        return names

    def _resolve_mentioned_map(self, msg: QQIncomingMessage, self_name: str, clean_text: str) -> dict[str, str]:
        """Map non-self QQ openids in mentions or raw text to display names for prompt rendering."""
        mapping: dict[str, str] = {}
        for m in msg.mentions:
            if m.openid and not m.matches_self(self._self_bot_id, self._self_bot_name, self_name):
                resolved = self._resolve_mention_name(m.openid, m.name)
                if resolved:
                    mapping[m.openid] = resolved
        for oid in re.findall(r"<@!?([A-Za-z0-9_-]{1,160})>", clean_text):
            if oid not in mapping and oid != msg.room_bot_id(self._self_bot_id):
                alias = self.aliases.get_member_alias(oid)
                if alias:
                    mapping[oid] = alias
        return mapping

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

    def _inline_interaction_target(self, msg: QQIncomingMessage, inline: str, self_name: str) -> tuple[str, str]:
        """Resolve both '@me talk to @peer' and '@peer talk to @me' from one event."""
        peers, selves = [], []
        for member in msg.mentions:
            if not member.openid:
                return "", ""
            if member.matches_self(self._self_bot_id, self._self_bot_name, self_name):
                selves.append(member.openid)
            else:
                peers.append(member)
        if len(peers) != 1 or len(selves) > 1:
            return "", ""
        peer = peers[0]
        oid = peer.openid
        if oid in (msg.actor_openid, self._self_bot_id, *selves):
            return "", ""
        tags = re.findall(_INTERACTION_TAG, msg.content)
        if len(tags) != msg.content.count("<@") or not tags or tags[-1] != inline:
            return "", ""
        if inline == oid:
            # Some events omit our own leading mention from the structured list.
            if tags != [oid] and tags != [*selves, oid] and tags != [self._self_bot_id, oid]:
                return "", ""
        else:
            # The parser removes the leading addressee. Recover it only if both
            # tags are present and the inline self ID is verified, not guessed.
            if (selves != [inline] or inline != msg.room_bot_id(self._self_bot_id)
                    or tags != [oid, inline] or not re.match(rf"^\s*<@!?{re.escape(oid)}>", msg.content)):
                return "", ""
        name = self._resolve_mention_name(oid, peer.name)
        return (" ".join(name.split()), oid) if name else ("", "")

    def _live_ping_target(self, msg: QQIncomingMessage, target: str) -> tuple[str, str]:
        """A name may translate a live bot's label, never supply an ID or establish room membership."""
        tags = re.findall(_INTERACTION_TAG, msg.content)
        if len(tags) != msg.content.count("<@") or (tags and tags != [msg.room_bot_id(self._self_bot_id)]):
            return "", ""
        if msg.mentioned_peers(self._self_bot_id) or target in {
            "她", "他", "它", "自己", "全体", "全体成员", "所有人", "所有成员", "大家", "别人",
        }:
            return "", ""
        # Never apply fictional names to human accounts. Resolve only a unique
        # canon translation, and only for a peer bot observed in this room.
        labels = []
        for ent in self.assets.get_world_canon().entities:
            if ent.entity_type != "person":
                continue
            names = {n.casefold() for n in (ent.name_zh, ent.name_ja, *ent.aliases, *ent.speaker_names) if n}
            if target.casefold() in names:
                labels.append(names)
        aliases = labels[0] if len(labels) == 1 else set()
        limit = self.assets.get_config().pipeline.understanding.topic_ttl
        matches: set[str] = set()
        seen: set[str] = set()
        for row in reversed(self._group_history.get(msg.group_openid, ())):
            oid = row.speaker_id
            if (row.source != "live" or row.is_self or not row.message_id or oid in seen
                    or not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", oid)):
                continue
            seen.add(oid)
            try:
                age = (msg.received_at - datetime.fromisoformat(row.timestamp)).total_seconds()
            except (ValueError, TypeError):
                continue
            if not 0 <= age <= limit:
                continue
            names_seen = (row.speaker_name, self.aliases.get_member_alias(oid))
            if target in names_seen or (row.is_bot and any(n.casefold() in aliases for n in names_seen)):
                matches.add(oid)
        if len(matches) != 1:
            return "", ""
        oid = matches.pop()
        if oid in (msg.actor_openid, self._self_bot_id, msg.room_bot_id(self._self_bot_id)):
            return "", ""
        return target, oid

    def _detect_group_interaction_target(self, msg: QQIncomingMessage, text: str, self_name: str) -> tuple[str, str]:
        """Detect '你和X聊两句' intent and resolve X to a unique openid."""
        if msg.channel_type != "group":
            return "", ""
        text = re.sub(r"^(?:宝宝|宝贝|饱饱)[，,\s]*(?=[你妳@＠]|和|跟|给|向|艾特)", "", (text or "").strip())
        # A bot name followed by a pause is an address, not reported speech.
        self_names = {n for n in (self_name, self._self_bot_name) if n}
        for name in self_names:
            if text.startswith(name) and text[len(name):].startswith(("，", ",", " ")):
                text = text[len(name):].lstrip("，, ")
                break
        ping = _GROUP_PING.fullmatch(text)
        match = ping or next((m for pattern in _GROUP_INTERACTION_PATTERNS if (m := pattern.match(text))), None)
        if not match:
            return "", ""
        suffix = text[match.end():].lstrip()
        if re.match(r"^(?:天|话)?(?:过|了|的|着|完|什么|得|吗|记录|时|怎么样)", suffix):
            return "", ""
        # Bind inline tokens only to this event's structured mentions.
        if oid := match.group("oid"):
            return self._inline_interaction_target(msg, oid, self_name)
        if "<@" in text:
            return "", ""
        target = match.group("target").strip()
        if not target or target in {"我", "你", "妳", "自己", "大家", "各位", "我们", "你们"}:
            return "", ""
        actor_names = {n for n in (msg.sender_name.strip(), self.aliases.get_member_name(msg.actor_openid)) if n}
        if target in self_names or target in actor_names:
            return "", ""
        if ping:
            return self._live_ping_target(msg, target)

        explicit = self._resolve_reply_to_speaker(msg, self_name)
        if explicit and explicit != target:
            return "", ""
        openids: set[str] = set()
        for mention in msg.mentions:
            resolved = self._resolve_mention_name(mention.openid, mention.name)
            if mention.openid and resolved == target and not mention.matches_self(
                self._self_bot_id, self._self_bot_name, self_name
            ):
                openids.add(mention.openid)
        if not openids:
            for item in self._group_history.get(msg.group_openid, ()):
                if not item.is_bot and item.speaker_id and target in (
                    item.speaker_name, self.aliases.get_member_alias(item.speaker_id)
                ):
                    openids.add(item.speaker_id)
            # The alias index spans DMs and other rooms. Only use a persisted
            # nickname when the original event establishes this exact group route.
            for oid in self.aliases.find_member_openids_by_name(target):
                sid = build_session_id(msg.model_copy(update={"member_openid": oid}), "per_user")
                meta = self.aliases.get_session_meta(sid)
                if (
                    meta and confirmed_member_route(sid, meta)
                    and meta["group_openid"] == msg.group_openid
                    and meta["actor_openid"] == oid
                    and target in (meta.get("sender_name"), self.aliases.get_member_alias(oid))
                ):
                    openids.add(oid)
        openids.discard(self._self_bot_id)
        openids.discard(msg.room_bot_id(self._self_bot_id))
        openids.discard(msg.actor_openid)
        if not openids:
            return "", ""
        openid = next(iter(openids)) if len(openids) == 1 else ""
        return target, openid

