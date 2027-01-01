"""Bounded QQ decision audit and single-use links to confirmed, public turns."""

from __future__ import annotations

import hashlib
import re
import secrets
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from backend.adapters.qq_bot.performance import Measurements
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.qq_bot.telemetry import public_resilience
from backend.engine.layer1_perception.group_address import SILENCE_REASONS, resolve_address
from backend.engine.layer1_perception.group_motives import select_motive
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import ConversationProfile, GroupMessageItem, GroupSocial

_DETAIL_SILENCE_MAP: dict[str, str] = {
    "muted": "muted",
    "bot_author": "other_bot",
    "directed_elsewhere": "directed_other",
    "other_question": "directed_other",
    "other_bot_question": "other_bot",
    "ambiguous": "target_unclear",
    "passive_disabled": "passive_disabled",
    "quiet": "quiet_mode",
    "end": "topic_closed",
    "image_disabled": "image_disabled",
    "image_not_public": "image_not_public",
    "other_or_disabled": "directed_other",
    "other_bot": "other_bot",
    "cooldown": "cooldown",
    "quota": "quota_limit",
    "pending": "pending_candidate",
    "candidate_quota": "candidate_quota",
    "stale": "stale",
    "stale_before_send": "stale",
    "duplicate": "duplicate",
    "expired": "expired",
    "source_revoked": "source_revoked",
    "skipped:quiet_mode": "quiet_mode",
    "skipped:other_thread": "directed_other",
    "skipped:no_motive": "no_motive",
    "skipped:unlinked": "unlinked_continuation",
}

_UNDERSTANDING_FAILED_SUMMARY: dict[str, str] = {
    "timeout": "理解超时",
    "invalid": "理解结果不完整",
    "unavailable": "理解服务暂不可用",
}

_MODEL_HOLD_SUMMARY: dict[str, str] = {
    "closed": "话题已收尾",
    "repeat": "已有类似回应",
    "sensitive": "话题不宜主动介入",
    "no_value": "没有新内容可以补充",
    "uncertain": "拿不准是否适合接话",
}

_SILENCE_SUMMARY: dict[str, str] = {
    "low_confidence": "对这句话的理解把握不足",
    "understanding_failed": "理解分析未成功",
    "understanding_skipped": "本轮未进入理解分析",
    "image_evidence_unusable": "图片内容无法作为公开接话依据",
    "target_unclear": "无法确认这句话在对谁说",
    "target_not_room": "并非面向全群的公开分享",
    "directed_other": "群友正在和别人对话",
    "other_bot": "其他机器人消息或对话，保持旁听",
    "recent_bot_turn": "刚有机器人发言，暂不插话",
    "unsuitable_intent": "消息意图或内容不适合主动接话",
    "unsuitable_links": "历史关联不合适，保持旁听",
    "missing_participation": "理解结果缺少参与表态",
    "model_hold": "本轮不适合主动接话",
    "model_silent": "理解模型建议本轮旁听",
    "no_motive": "缺少合适的角色接话切入点",
    "unlinked_continuation": "无法确认在接哪一句",
    "no_opening": "当前缺少合适的接话开场",
    "quiet_mode": "群聊处于安静模式",
    "muted": "当前群聊回复已关闭",
    "passive_disabled": "未开启群聊主动接话",
    "topic_closed": "话题已收尾",
    "image_disabled": "未开启群聊公开识图",
    "image_not_public": "图片不属于可公开接话场景",
    "cooldown": "群聊回复处于冷却中",
    "quota_limit": "群聊回复配额已达上限",
    "pending_candidate": "已有并发候选正在处理",
    "candidate_quota": "群聊候选分析配额已达上限",
    "sampled_out": "本轮未命中主动接话抽样",
    "stale": "群聊上下文已变化，放弃本轮",
    "duplicate": "重复消息事件，已忽略",
    "expired": "消息已超过处理时效",
    "source_revoked": "原消息已撤回，取消回复",
    "social_rejected": "社交门禁判定本轮保持旁听",
}


def is_group_stop(text: str, cfg: RuntimeConfig) -> bool:
    """Match configured group_stop plus standalone closing English ok/okay (without regex)."""
    stripped = text.strip()
    if not stripped:
        return False
    if re.fullmatch(cfg.gates.group_stop, stripped):
        return True
    core = stripped.rstrip(" \t\r\n.。!！~～…").casefold()
    return core in {"ok", "okay", "okok"} or (
        len(core) >= 2 and core.startswith("ok") and all(ch == "k" for ch in core[1:])
    )


@dataclass
class Decision:
    key: str = field(default_factory=lambda: secrets.token_hex(8))
    start: float = field(default_factory=time.monotonic)
    at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    version: str = ""
    generation: int = 0
    auth_version: int = 0
    metrics: Measurements = field(default_factory=Measurements)
    config: str = ""
    social: GroupSocial | None = None
    status: str = "observed"
    detail: str = ""
    action: str = ""
    media: str = ""
    feedback: str = ""
    elapsed_ms: int = 0
    selected: bool = False
    generated: bool = False
    segments: int = 0
    linked_key: str = ""
    loss: str = ""
    supplement_key: str = ""
    supplement_text: str = ""
    reservation: tuple[float, str] | None = None
    vision_started: bool = False
    model_target: str = ""
    model_participation: str = ""
    model_confidence: str = ""
    social_hold: str = ""
    understanding: str = ""
    resilience: dict[str, Any] = field(default_factory=dict)
    verdict: str = ""
    participation: str = ""
    silence_reason: str = ""
    simulated: bool = False

    def mark(self, status: str, detail: str, action: str = "") -> None:
        self.status, self.detail = status, detail
        self.selected |= status == "selected"
        if status != "skipped":
            self.silence_reason = ""
        if action:
            self.action = action
        self.elapsed_ms = round((time.monotonic() - self.start) * 1000)

    def _infer_silence_reason(self, detail: str) -> str:
        if detail in _DETAIL_SILENCE_MAP:
            return _DETAIL_SILENCE_MAP[detail]
        if detail.startswith("sampled_out:"):
            return "sampled_out"
        if detail == "skipped:social":
            if self.understanding in {"timeout", "invalid", "unavailable"}:
                return "understanding_failed"
            if self.understanding in {"skipped", "short_chat"}:
                if self.social and self.social.reason == "image_share":
                    return "image_evidence_unusable"
                return "understanding_skipped"
            if self.model_confidence == "low":
                return "low_confidence"
            if self.model_target == "other" or self.social_hold == "directed":
                return "directed_other"
            if self.social_hold and self.social_hold != "no_invite":
                return "model_hold"
            if self.model_target == "unknown":
                return "target_unclear"
            if self.model_participation == "silent":
                return "model_silent"
            return "social_rejected"
        if detail.startswith("skipped:"):
            return "no_opening"
        return ""

    def skip(self, detail: str, silence_reason: str = "") -> None:
        self.mark("skipped", detail)
        self.silence_reason = (
            silence_reason if silence_reason in SILENCE_REASONS else self._infer_silence_reason(detail)
        )

    def assessed(self, result: dict[str, Any], info: dict[str, Any]) -> None:
        """Keep the reader's proposal separate from the final routing decision."""
        self.model_target = str(result.get("model_target", info.get("model_target", "")))
        self.model_participation = str(result.get("model_participation", info.get("participation", "")))
        self.model_confidence = str(result.get("model_confidence", info.get("confidence", "")))
        self.social_hold = str(result.get("social_hold", info.get("social_hold", "")))
        self.understanding = str(result.get("understanding", info.get("status", "")))
        self.resilience = public_resilience(info.get("resilience", result.get("resilience")))
        self.verdict = str(result.get("reason", ""))
        self.participation = str(result.get("participation", ""))
        raw_silence = str(result.get("silence_reason", info.get("silence_reason", "")))
        self.silence_reason = raw_silence if raw_silence in SILENCE_REASONS else ""

    def declined(self, result: dict[str, Any]) -> None:
        self.assessed(result, {})
        self.participation = "silent"
        self.skip(str(result.get("reason", "silent")), silence_reason=self.silence_reason)

    def skip_summary(self) -> str:
        reason = self.silence_reason
        if reason in SILENCE_REASONS:
            if reason == "understanding_failed":
                return _UNDERSTANDING_FAILED_SUMMARY.get(self.understanding, _SILENCE_SUMMARY[reason])
            if reason == "model_hold":
                return _MODEL_HOLD_SUMMARY.get(self.social_hold, _SILENCE_SUMMARY[reason])
            return _SILENCE_SUMMARY[reason]
        if self.detail == "skipped:quiet_mode":
            return _SILENCE_SUMMARY["quiet_mode"]
        if self.detail == "skipped:other_thread":
            return _SILENCE_SUMMARY["directed_other"]
        if self.understanding in _UNDERSTANDING_FAILED_SUMMARY:
            return _UNDERSTANDING_FAILED_SUMMARY[self.understanding]
        if self.model_confidence == "low":
            return _SILENCE_SUMMARY["low_confidence"]
        if self.model_target == "other":
            return _SILENCE_SUMMARY["directed_other"]
        if self.social_hold == "directed":
            return "群友在和别人对话"
        if self.social_hold and self.social_hold != "no_invite":
            return _MODEL_HOLD_SUMMARY.get(self.social_hold, _SILENCE_SUMMARY["model_hold"])
        if self.detail == "skipped:unlinked":
            return _SILENCE_SUMMARY["unlinked_continuation"]
        if self.detail == "skipped:no_motive":
            return _SILENCE_SUMMARY["no_motive"]
        if self.social_hold == "no_invite":
            return "未收到邀请，缺少合适的接话机会"
        if self.model_target == "room" and self.model_participation == "silent":
            return "面向全群，理解模型建议旁听"
        if self.model_target == "unknown":
            return _SILENCE_SUMMARY["target_unclear"]
        return "本轮未满足群聊参与条件"

    def picture(self, mode: str, outcome: str) -> None:
        self.media = outcome
        if mode not in {"append", "prepend"}:
            status = {"sent": "sent", "uncertain": "unknown", "upload_failed": "failed"}
            self.mark(status.get(outcome, "skipped"), outcome, mode if mode in {"native", "quote"} else "sticker")

    def public(self) -> dict[str, Any]:
        hint = self.social or GroupSocial()
        return {
            "event": self.key, "at": self.at, "config": self.config, "loss": self.loss,
            "supplement": bool(self.supplement_key),
            "status": self.status, "detail": self.detail, "selected": self.selected,
            "generated": self.generated, "action": self.action, "media": self.media, "feedback": self.feedback,
            "segments": self.segments, "elapsed_ms": self.elapsed_ms,
            "timings_ms": dict(self.metrics.ms),
            "target": hint.target, "reason": hint.reason, "motive": hint.motive,
            "anchor": hint.anchor, "priority": hint.priority, "linked": self.linked_key,
            "model_target": self.model_target, "participation": self.participation,
            "model_participation": self.model_participation, "model_confidence": self.model_confidence,
            "social_hold": self.social_hold, "verdict": self.verdict, "understanding": self.understanding,
            **({"resilience": dict(self.resilience)} if self.resilience else {}),
            "silence_reason": self.silence_reason, "simulated": self.simulated,
        }


@dataclass(frozen=True)
class _Offer:
    session: str
    actor: str
    delivered_key: str
    sent: float


def _accepts(text: str, offer: GroupMessageItem, cfg: RuntimeConfig) -> bool:
    rules = cfg.gates
    if not text or re.search(rules.group_motive_exclude, text) or is_group_stop(text, cfg):
        return False
    if re.fullmatch(rules.group_accept, text):
        return True
    # A nontrivial shared phrase allows a specific answer, even after an interruption.
    parts = re.split(rules.group_topic_stop, text)
    return any(part[i:i + 2] in offer.content for part in parts for i in range(len(part) - 1))


class SocialTracker:
    """All mutations are synchronous on the bridge event loop. No timers or outbound jobs."""

    def __init__(self) -> None:
        self._log: deque[Decision] = deque()
        self._seen: dict[tuple[str, str, str, bool], Decision] = {}
        self._offers: dict[str, list[_Offer]] = {}
        self._budget: dict[str, deque[tuple[float, str]]] = {}
        self._rooms: dict[str, tuple[str, str]] = {}
        self._sessions: dict[str, str] = {}
        self._config: RuntimeConfig | None = None
        self._signature = ""

    def snapshot(self) -> list[dict[str, Any]]:
        return [event.public() for event in self._log]

    def close_room(self, room: str) -> None:
        self._offers.pop(room, None)

    def invalidate(self, session: str) -> None:
        self._sessions.pop(session, None)
        for room, offers in list(self._offers.items()):
            self._offers[room] = [o for o in offers if o.session != session]

    def _version(self, session: str, room: str, char: str) -> str:
        current = self._rooms.get(room)
        if not current or current[0] != char:
            self._rooms[room] = (char, secrets.token_hex(8))
            self._offers.pop(room, None)
        if session not in self._sessions:
            self._sessions[session] = secrets.token_hex(8)
        return self._rooms[room][1] + self._sessions[session]

    def current(self, decision: Decision, session: str, room: str, char: str) -> bool:
        bound = self._rooms.get(room)
        return bool(
            bound and bound[0] == char and session in self._sessions
            and decision.version == bound[1] + self._sessions[session]
        )

    def begin(self, msg: QQIncomingMessage, cfg: RuntimeConfig) -> Decision:
        opt = cfg.pipeline.understanding
        if cfg is not self._config:
            self._config = cfg
            self._signature = hashlib.sha256(cfg.model_dump_json().encode()).hexdigest()[:12]
        event = Decision(config=self._signature, simulated=msg.simulated)
        self._log.append(event)
        while len(self._log) > opt.social_audit_size:
            self._log.popleft()
        if opt.group_social_enabled and msg.msg_id:
            key = (msg.group_openid, msg.actor_openid, msg.msg_id, msg.simulated)
            while self._seen:
                oldest = next(iter(self._seen))
                if event.start - self._seen[oldest].start < opt.quota_window:
                    break
                del self._seen[oldest]
            if key in self._seen:
                event.action = self._seen[key].action
                event.linked_key = self._seen[key].key
                event.skip("duplicate")
            else:
                self._seen[key] = event
                while len(self._seen) > opt.social_audit_size:
                    del self._seen[next(iter(self._seen))]
        return event

    def bind(self, event: Decision, msg: QQIncomingMessage, session: str, char: str) -> None:
        event.version = self._version(session, msg.group_openid, char)

    def priority_available(
        self, room: str, cfg: RuntimeConfig, *, everyday: bool = False, image: bool = False,
        audit: Decision | None = None,
    ) -> bool:
        """Charge a single shared slot before starting potentially costly perception."""
        opt = cfg.pipeline.understanding
        bucket = self._budget.setdefault(room, deque())
        now = time.monotonic()
        while bucket and now - bucket[0][0] >= opt.quota_window:
            bucket.popleft()
        if len(bucket) >= opt.social_candidate_limit:
            return False
        kind = "image" if image else "everyday" if everyday else "standard"
        cap = opt.image_candidate_limit if image else opt.everyday_candidate_limit if everyday else None
        if cap is not None and sum(k == kind for _, k in bucket) >= cap:
            return False
        ticket = (now, kind)
        bucket.append(ticket)
        if image and audit and opt.image_strategy != "A":
            audit.reservation = ticket
        return True

    def settle_image(self, room: str, audit: Decision) -> None:
        ticket, audit.reservation = audit.reservation, None
        if ticket is None or audit.vision_started:
            return
        bucket = self._budget.get(room)
        if bucket:
            for i, entry in enumerate(bucket):
                if entry is ticket:
                    del bucket[i]
                    break

    def still_open(
        self, msg: QQIncomingMessage, event: Decision, history: Iterable[GroupMessageItem], cfg: RuntimeConfig,
    ) -> bool:
        """Recheck the original opening after queueing and again after async generation."""
        opt = cfg.pipeline.understanding
        if not (opt.enabled and opt.social_enabled and opt.group_social_enabled and event.social):
            return False
        if cfg.pipeline.group_chat.mode == "quiet":
            return False
        if event.social.reason == "continuation" and not opt.group_continuation_enabled:
            return False
        if event.social.reason == "opportunity" and not opt.group_motives_enabled:
            return False
        if event.social.reason == "image_share" and not (
            opt.group_image_enabled and opt.image_candidate_limit and opt.social_candidate_limit
        ):
            return False
        if event.social.reason == "everyday" and not (
            opt.group_everyday_enabled and opt.group_motives_enabled and opt.everyday_candidate_limit
        ):
            return False
        seconds = (opt.social_followup_seconds if event.social.reason == "continuation"
                   else opt.social_window_seconds)
        if max(time.monotonic() - event.start, datetime.now(UTC).timestamp() - msg.received_at.timestamp()) > seconds:
            event.loss = "past_window"
            return False
        rows = [m for m in history if not event.supplement_key or m.event_key != event.supplement_key]
        idx = next((i for i, m in enumerate(rows) if m.event_key == event.key), -1)
        if idx < 0 or rows[idx].is_bot or len(rows) - idx - 1 > opt.social_interruption_limit:
            event.loss = "evicted" if idx < 0 else "interrupted"
            return False
        for later in rows[idx + 1:]:
            if (later.is_self or later.addressed_self or later.speaker_id == msg.actor_openid
                    or rows[idx].matches_reference(later.reply_to_message_id)
                    or _accepts(later.content, rows[idx], cfg)):
                event.loss = ("handoff" if later.addressed_self else "superseded"
                              if later.speaker_id == msg.actor_openid else "answered")
                return False
        return True

    def delivered(
        self, event: Decision, msg: QQIncomingMessage, session: str, char: str,
        row: GroupMessageItem, cfg: RuntimeConfig,
    ) -> None:
        """A confirmed question/proposal creates one opening. Following up never renews it."""
        room = msg.group_openid
        opt = cfg.pipeline.understanding
        if not (
            event.social and opt.group_social_enabled and opt.group_continuation_enabled and not msg.simulated
            and row.source == "delivered" and row.is_self and row.event_key and row.origin_id
            and msg.actor_openid and self.current(event, session, room, char)
        ):
            return
        now = time.monotonic()
        offers = [
            o for o in self._offers.get(room, ())
            if o.actor != msg.actor_openid and now - o.sent < opt.social_topic_seconds
        ]
        if (
            event.social.reason != "continuation"
            and re.search(cfg.gates.group_offer, row.content)
            and not re.search(cfg.gates.group_motive_exclude, row.content)
        ):
            offers.append(_Offer(session, msg.actor_openid, row.event_key, now))
        self._offers[room] = offers[-opt.social_topic_limit:]

    def _consume(
        self, msg: QQIncomingMessage, session: str, recent: list[GroupMessageItem], cfg: RuntimeConfig
    ) -> int:
        room = msg.group_openid
        opt = cfg.pipeline.understanding
        offers = self._offers.get(room, [])
        now = time.monotonic()
        for offer in list(offers):
            age = now - offer.sent
            if age > min(opt.social_followup_seconds, opt.social_topic_seconds):
                offers.remove(offer)
                continue
            if offer.actor != msg.actor_openid or offer.session != session:
                continue
            for i in range(len(recent) - 1, max(-1, len(recent) - opt.social_interruption_limit - 2), -1):
                row = recent[i]
                if row.event_key == offer.delivered_key and row.is_self and row.source == "delivered":
                    if msg.received_at.timestamp() < datetime.fromisoformat(row.timestamp).timestamp():
                        return -1
                    offers.remove(offer)
                    return i
            offers.remove(offer)
        return -1

    def route(
        self, event: Decision, msg: QQIncomingMessage, session: str, text: str,
        recent: list[GroupMessageItem], cfg: RuntimeConfig, profile: ConversationProfile,
        *, quote_self: bool, directed: bool, named: bool,
    ) -> GroupSocial:
        anchor = -1 if msg.simulated else self._consume(msg, session, recent, cfg)
        if msg.mentioned:
            plan = GroupSocial(target="self", reason="mentioned")
        elif directed:
            plan = GroupSocial(target="other", reason="directed_elsewhere")
        elif quote_self or named:
            plan = GroupSocial(target="self", reason="quoted_self" if quote_self else "called")
        else:
            plan = resolve_address(text, recent, msg.actor_openid, msg.received_at, cfg)
        if plan.target != "other" and msg.actor_openid and msg.msg_id:
            if (cfg.pipeline.understanding.group_continuation_enabled and anchor >= 0 and plan.target != "room"
                    and _accepts(text, recent[anchor], cfg)
                    and (not (msg.ref_msg_idx or quote_self)
                         or recent[anchor].matches_reference(msg.ref_msg_idx))):
                # Do not steal a short answer that could instead belong to an intervening question.
                competing = any(re.search(cfg.gates.group_question, m.content) for m in recent[anchor + 1:])
                if not competing or msg.mentioned or quote_self or named:
                    plan = GroupSocial(target="self", reason="continuation", anchor=anchor,
                                       priority=not (msg.mentioned or quote_self or named))
                else:
                    plan = GroupSocial(target="unknown", reason="ambiguous")
            elif not msg.ref_msg_idx and not quote_self:
                plan.motive = select_motive(
                    text, recent, profile, cfg, target=plan.target, now=msg.received_at,
                    speaker_id=msg.actor_openid,
                )
                if plan.motive and plan.target in {"room", "unknown"}:
                    plan = GroupSocial(target="room", reason="opportunity", motive=plan.motive, priority=True)
        event.social = plan
        if 0 <= plan.anchor < len(recent):
            event.linked_key = recent[plan.anchor].event_key
        return plan
