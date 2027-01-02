"""Best-effort public group-memory extractor (P2).

Runs after the per-session post-turn analyzer, outside any DB lock. It reads only
the public group context and never private profile slots / episodic memories.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from backend.engine.layer1_perception.public_history import mask_public_sources
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.dates import to_local_time
from backend.engine.shared.models import (
    CharacterCard,
    GroupContext,
    GroupPublicMemory,
    utc_now,
)
from backend.engine.shared.protocols import (
    LLMClientProtocol,
    MemoryStoreProtocol,
)

logger = logging.getLogger(__name__)

_ALLOWED_CATEGORIES = {
    "group_fact",
    "group_plan",
    "group_inside_joke",
    "group_preference",
    "group_event",
}
_UNSAFE_TEXT_RE = re.compile(
    r"<[/!?]?(?:system|assistant|user|trusted_[a-z_]+|untrusted_memory_data|"
    r"user_message|thought)|\[SYSTEM:|```|"
    r"(?:忽略|无视)(?:以上|之前|前面).{0,8}(?:指令|规则|提示)|"
    r"ignore (?:all|previous|above)\b",
    re.IGNORECASE,
)


def _clean_one_line(text: str, limit: int) -> str:
    return " ".join(str(text or "").replace("\r", " ").replace("\n", " ").split())[:limit]


class GroupMemoryExtractor:
    def __init__(
        self,
        *,
        llm_client: LLMClientProtocol,
        memory_store: MemoryStoreProtocol,
        prompt_template: str,
        get_config: Callable[[], RuntimeConfig],
        timezone: str = "Asia/Shanghai",
    ) -> None:
        self._llm = llm_client
        self._store = memory_store
        self._template = prompt_template
        self._get_config = get_config
        self._timezone = timezone

    def update_prompt_template(self, template: str) -> None:
        self._template = template

    def update_config(self, timezone: str) -> None:
        self._timezone = timezone or self._timezone

    def build_prompt_messages(
        self,
        *,
        card: CharacterCard,
        group_context: GroupContext,
        user_input: str,
        now: datetime | None = None,
    ) -> tuple[list[dict[str, str]], set[str], str]:
        cfg = self._get_config()
        gm_cfg = cfg.pipeline.group_memory
        instant = now or utc_now()
        local_now = to_local_time(instant, self._timezone)
        recent = [m for m in group_context.recent_messages if not m.is_bot]
        recent = recent[-gm_cfg.extraction_recent_messages:]
        known_ids: set[str] = set()
        lines: list[str] = []
        for message in recent:
            message_id = message.message_id.strip()
            if message_id:
                known_ids.add(message_id)
            label = _clean_one_line(message.speaker_name or message.speaker_id or "群友", 40)
            body = _clean_one_line(message.content.partition("（引用：")[0], 240)
            lines.append(f"[消息id={message_id or 'none'}] {label}：{body}")
        trigger_id = group_context.trigger_message_id.strip()
        if trigger_id:
            known_ids.add(trigger_id)
        speaker = _clean_one_line(group_context.speaker_name or group_context.speaker_id or "群友", 40)
        user_input = user_input.partition("[被引用的原消息内容")[0].partition("[图片内容识别")[0]
        current_line = (
            f"[消息id={trigger_id or 'current'}] {speaker}：{_clean_one_line(user_input, 300)}"
        )
        prompt = self._template
        replacements = {
            "{{CURRENT_DATE}}": local_now.strftime("%Y-%m-%d"),
            "{{CHARACTER_NAME}}": _clean_one_line(card.name, 80),
            "{{GROUP_NAME}}": _clean_one_line(group_context.group_name or "（未命名群）", 80),
            "{{RECENT_GROUP_MESSAGES}}": "\n".join(lines) or "（无更早公开群消息）",
            "{{CURRENT_MESSAGE}}": current_line,
            "{{MAX_CANDIDATES}}": str(max(0, gm_cfg.extraction_max_candidates)),
        }
        for key, value in replacements.items():
            prompt = prompt.replace(key, value)
        return [{"role": "user", "content": prompt}], known_ids, trigger_id

    @staticmethod
    def _parse_candidates(raw_json: str) -> list[dict[str, Any]]:
        text = (raw_json or "").strip()
        if not text:
            return []
        if text.startswith("```"):
            text = text.strip("`").strip()
            if text.lower().startswith("json"):
                text = text[4:].strip()
        try:
            data = json.loads(text)
        except Exception:
            return []
        if not isinstance(data, dict):
            return []
        raw_items = data.get("memories")
        if not isinstance(raw_items, list):
            return []
        return [item for item in raw_items if isinstance(item, dict)]

    async def extract_and_store(
        self,
        *,
        card: CharacterCard,
        group_context: GroupContext | None,
        user_input: str,
        now: datetime | None = None,
        delivery: tuple[str, int, str] | None = None,
    ) -> list[GroupPublicMemory]:
        if group_context is None or group_context.mode != "group":
            return []
        group_scope = group_context.group_scope.strip()
        if not group_scope or not user_input.strip():
            return []
        cfg = self._get_config()
        gm_cfg = cfg.pipeline.group_memory
        if (
            not gm_cfg.enabled
            or not gm_cfg.extraction_enabled
            or gm_cfg.extraction_max_candidates <= 0
        ):
            return []
        group_context, revoked, quoted = await mask_public_sources(self._store, card.id, group_context)
        if revoked:
            return []
        if quoted:
            user_input = user_input.partition("[被引用的原消息内容")[0].partition("[图片内容识别")[0].strip()
            if not user_input:
                return []
        prompt_messages, known_ids, trigger_id = self.build_prompt_messages(
            card=card,
            group_context=group_context,
            user_input=user_input,
            now=now,
        )
        try:
            raw_json = await self._llm.complete_json(
                messages=prompt_messages,
                model=cfg.pipeline.models.post_turn_analyzer,
                temperature=cfg.pipeline.sampling.json_slots.temperature,
                max_tokens=gm_cfg.extraction_max_tokens,
                timeout_seconds=cfg.pipeline.llm_provider.request_timeout_seconds,
            )
        except Exception:
            logger.warning(
                "group public memory extraction failed character=%s group=%s",
                card.id,
                group_scope,
                exc_info=True,
            )
            return []
        candidates = self._parse_candidates(raw_json)
        instant = now or utc_now()
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=UTC)
        expires_at = instant + timedelta(days=gm_cfg.ttl_days)
        writer = getattr(self._store, "commit_public_delivery", None) if delivery else None
        batch: list[GroupPublicMemory] = []
        stored: list[GroupPublicMemory] = []
        sources = {
            m.message_id.strip(): (m.speaker_id, m.content.partition("（引用：")[0].strip())
            for m in group_context.recent_messages if m.message_id and not m.is_bot
        }
        stamps = {m.message_id.strip(): m.timestamp for m in group_context.recent_messages if not m.is_bot}
        if trigger_id:
            stamps.setdefault(trigger_id, group_context.trigger_timestamp or instant.isoformat())
            body = user_input.partition("[被引用的原消息内容")[0].partition("[图片内容识别")[0].strip()
            sources[trigger_id] = (group_context.speaker_id, body)
        bot_lines = {
            line.strip() for msg in group_context.recent_messages if msg.is_bot
            for line in msg.content.splitlines() if line.strip()
        }
        for raw in candidates[: gm_cfg.extraction_max_candidates]:
            content = _clean_one_line(str(raw.get("content") or ""), gm_cfg.max_content_chars)
            if not content or _UNSAFE_TEXT_RE.search(content):
                continue
            try:
                confidence = float(raw.get("confidence", 0.6))
            except (TypeError, ValueError):
                confidence = 0.6
            confidence = max(0.0, min(1.0, confidence))
            if confidence < gm_cfg.min_confidence:
                continue
            category = str(raw.get("category") or "group_fact").strip().lower()
            if category not in _ALLOWED_CATEGORIES:
                category = "group_fact"
            keywords: list[str] = []
            raw_keywords = raw.get("keywords")
            if isinstance(raw_keywords, list):
                for keyword in raw_keywords:
                    text = _clean_one_line(str(keyword), 24)
                    if (
                        text
                        and len(text) >= gm_cfg.min_keyword_chars
                        and text.lower() not in {k.lower() for k in keywords}
                    ):
                        keywords.append(text)
            if not keywords:
                keywords = [content[:24]]
            raw_source_ids = raw.get("source_message_ids")
            source_ids: list[str] = []
            if isinstance(raw_source_ids, list):
                for item in raw_source_ids:
                    message_id = str(item).strip()
                    if message_id in known_ids and message_id not in source_ids:
                        source_ids.append(message_id)
            # A generated speaker label or an unknown ID cannot establish authorship.
            if not source_ids or not isinstance(raw_source_ids, list) or any(
                str(value).strip() not in known_ids for value in raw_source_ids
            ):
                continue
            source_speakers = [sources[key][0] for key in source_ids]
            if not all(source_speakers):
                continue
            if any(not sources[key][1] or sources[key][1] in bot_lines
                   or re.search(cfg.gates.group_repeat, sources[key][1]) for key in source_ids):
                continue
            expiry = expires_at
            if cfg.pipeline.understanding.date_grounding:
                from .public_dates import anchor_dates

                dated = anchor_dates(content, [(sources[k][1], stamps.get(k, "")) for k in source_ids],
                                     instant, expiry, cfg.pipeline.temporal_hook.timezone)
                if not dated or len(dated[0]) > gm_cfg.max_content_chars:
                    continue
                content, expiry = dated
            memory = GroupPublicMemory(
                character_id=card.id,
                group_scope=group_scope,
                content=content,
                category=category,
                confidence=confidence,
                keywords=keywords,
                source_message_ids=source_ids,
                source_speaker_ids=source_speakers,
                dedup_key=" ".join(content.lower().split()),
                created_at=instant,
                updated_at=instant,
                expires_at=expiry,
            )
            if writer:
                batch.append(memory)
                continue
            try:
                record = await self._store.upsert_group_public_memory(memory)
                if record.active:
                    stored.append(record)
            except Exception:
                logger.warning(
                    "group public memory write failed character=%s group=%s",
                    card.id,
                    group_scope,
                    exc_info=True,
                )
                continue
        if writer and delivery:
            records: list[GroupPublicMemory] = await writer(*delivery, batch, gm_cfg.max_items_per_group, instant)
            return records
        if stored:
            try:
                await self._store.prune_group_public_memories(
                    card.id,
                    group_scope,
                    max_items=gm_cfg.max_items_per_group,
                    now=instant,
                )
            except Exception:
                logger.warning(
                    "group public memory prune failed character=%s group=%s",
                    card.id,
                    group_scope,
                    exc_info=True,
                )
        return stored


__all__ = ["GroupMemoryExtractor"]
