"""QQBotBridge vision, recent-image index, and group-mention/mode helpers (B8a)."""

from __future__ import annotations

import asyncio
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.session_router import (
    QQAliasStore,
    QQIncomingMessage,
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
)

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

    if TYPE_CHECKING:
        config: QQBotConfig
        assets: AssetProviderProtocol
        store: SessionStoreProtocol
        memory_store: MemoryStoreProtocol | None
        embedding_provider: EmbeddingProviderProtocol | None
        aliases: QQAliasStore
        telemetry: QQTelemetryHub
        _vision_captioner: Any
        _vision_captioner_key: Any
        _recent_images: dict[str, Any]
        _recent_groups: dict[str, Any]
        _group_history: dict[str, Any]
        _known_entity_terms_cache: set[str] | None
        _self_bot_id: str
        _self_bot_name: str
        _bot_openids: set[str]
        _bot_names: set[str]
        _known_names: dict[str, str]
        _resolve_mention_name_fn: Any

        def _is_self_mention(
            self, openid: str, resolved_name: str, card_name: str
        ) -> bool: ...
        def _recent_image_index_active(self, group_openid: str) -> bool: ...
        def _group_rhythm_active(self, group_openid: str) -> bool: ...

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
        from backend.adapters.qq_bot.visual_index import VisualIndex

        visual_index = None
        visual_config = self.assets.get_config().pipeline.visual_match
        if visual_config.enabled:
            try:
                visual_index = VisualIndex(getattr(self.assets, "root", Path.cwd()), visual_config)
            except (FileNotFoundError, ValueError, KeyError, OSError):
                # An installation without the optional gallery retains baseline vision.
                visual_index = None
        cfg = self.assets.get_config()
        # Keep exclusion and sensitivity checks separate (patterns may carry inline flags).
        cap = VisionCaptioner(
            research_block_patterns=(cfg.gates.web_search_exclude, cfg.gates.web_search_sensitive,
                                     cfg.gates.web_subjective, cfg.gates.web_personal_skip),            visual_index=visual_index,
            api_key=api_key,
            base_url=base_url,
            model=self.config.vision_model,
            timeout_seconds=float(self.config.vision_timeout_seconds),
            web_research_enabled=self.config.vision_web_research_enabled and cfg.pipeline.web_search.enabled,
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
        while dq and dq[0].seen_at < cutoff:
            dq.popleft()
        return [img for img in dq if img.seen_at >= cutoff]

    def _extract_image_entities(self, text: str) -> list[str]:
        haystack = text.lower()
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
                    existing.seen_at = now
                    replaced = True
                    break
            if not replaced:
                dq.append(entry)

    def _merge_image_items(
        self, existing: list[GroupImageItem], newer: list[GroupImageItem]
    ) -> list[GroupImageItem]:
        merged: dict[str, GroupImageItem] = {img.image_id: img for img in existing}
        for img in newer:
            merged[img.image_id] = img
        return list(merged.values())[-6:]

    def _resolve_recent_images(
        self, group_openid: str, text: str, *, speaker: str = "", reference: str = "",
        quote: str = "",
    ) -> list[_RecentImage]:
        images = self._recent_images_for_group(group_openid)
        if not images:
            return []
        # The transport may quote a bot bubble rather than the original attachment.
        # Map the exact public reply back to its triggering message, not to the latest image.
        direct = [img for img in images if reference and (reference in (img.msg_id, img.msg_idx) or reference in img.reply_ids)]
        if direct:
            return direct if len({im.msg_id for im in direct}) == 1 else []
        if quote:
            target = "".join(quote.split())
            keys = {
                m.message_id for m in self._group_history.get(group_openid, ())
                if m.is_self and m.message_id and target and (
                    target == "".join(m.content.split())
                    or (len(target) >= 8 and target in "".join(m.content.split()))
                )
            }
            if len(keys) == 1:
                return [img for img in images if img.msg_id in keys or keys.intersection(img.reply_ids)]
            return []
        if reference:
            return []
        if not _IMAGE_REFERENCE_PATTERNS.search(text):
            if speaker and _IMAGE_HINT.search(text):
                own = [img for img in images if img.speaker_id == speaker]
                recent = self._group_history.get(group_openid, ())
                last_bot = next((m.message_id for m in reversed(recent) if m.is_self), "")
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
        context_hint = self._vision_context(card_name, clean_text)
        try:
            try:
                raw_caps = await asyncio.wait_for(
                    capper.describe_many(
                        image_items,
                        max_images=min(len(missing), self.config.vision_max_images_per_turn),
                        context_hint=context_hint,
                    ),
                    timeout=float(self.config.vision_total_timeout_seconds),
                )
            except TypeError:
                raw_caps = await asyncio.wait_for(
                    capper.describe_many(
                        image_items,
                        max_images=min(len(missing), self.config.vision_max_images_per_turn),
                    ),
                    timeout=float(self.config.vision_total_timeout_seconds),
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

    def _detect_group_interaction_target(
        self, msg: QQIncomingMessage, text: str, self_name: str
    ) -> tuple[str, str]:
        """Detect "你和X聊两句" style group interaction intent and resolve X to an openid.

        Returns (display_name, openid). The openid is empty when X is ambiguous or unknown,
        so the bridge only emits a real QQ @ when the target is uniquely identified.
        """
        if msg.channel_type != "group":
            return "", ""
        match = None
        for pattern in _GROUP_INTERACTION_PATTERNS:
            match = pattern.search(text or "")
            if match:
                break
        if match is None:
            return "", ""
        target = match.group("target").strip()
        if not target or target in {"我", "你", "妳", "自己", "大家", "各位", "我们", "你们"}:
            return "", ""
        self_names = {n for n in (self_name, self._self_bot_name) if n}
        actor_names = {
            n
            for n in (msg.sender_name.strip(), self.aliases.get_member_name(msg.actor_openid))
            if n
        }
        if target in self_names or target in actor_names:
            return "", ""

        openids: set[str] = set()
        for mention in msg.mentions:
            resolved = self._resolve_mention_name(mention.openid, mention.name)
            if resolved == target and not self._is_self_mention(
                mention.openid, resolved, self_name
            ):
                openids.add(mention.openid)
        for item in self._group_history.get(msg.group_openid, ()):
            if item.speaker_name == target and not item.is_bot and item.speaker_id:
                openids.add(item.speaker_id)
        openids.update(self.aliases.find_member_openids_by_name(target))
        openids.discard(self._self_bot_id)
        openids.discard(msg.actor_openid)
        openid = next(iter(openids)) if len(openids) == 1 else ""
        return target, openid

