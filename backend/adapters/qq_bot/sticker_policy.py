"""Local, deterministic presentation decisions. No LLM, tools or turn state writes."""

from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import GroupMessageItem
from backend.engine.shared.sticker_config import StickerConfig

Mode = Literal["prepend", "append", "solo", "native", "quote", "request", "repeat"]
AUTO_TAG = "auto"
UNKNOWN_TAG = "unknown"
EMOJI = {
    "问候": "👋",
    "晚安": "🌙",
    "感谢": "🙏",
    "庆祝": "🎉",
    "加油": "💪",
    "大笑": "😆",
    "夸赞": "👍",
    "喜欢": "🥰",
    "比心": "🫶",
    "得意": "😎",
    "惊喜": "🤩",
    "收到": "👌",
    "期待": "✨",
    "嫌弃": "😒",
    "悲伤": "😢",
    "委屈": "🥺",
    "无语": "😑",
    "生气": "😤",
    "尴尬": "😅",
    "震惊": "😱",
    "困倦": "🥱",
}


def scope_key(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:24] if value else ""


@dataclass(frozen=True)
class Cue:
    tag: str
    strong: bool = False


def _tag(cfg: RuntimeConfig, text: str) -> str:
    return next(
        (
            tag
            for tag, pat in cfg.gates.sticker_cues.items()
            if tag in EMOJI and re.search(pat, text)
        ),
        "",
    )


# Replies to strangers should never carry a hostile reaction on their own.
PLAYFUL = {"嫌弃", "悲伤", "委屈", "无语", "生气", "尴尬"}
_NEGATIVE = {"angry", "annoyed", "sad"}


def canonical_tag(tag: str) -> str:
    aliases = {
        "早安": "问候",
        "早上好": "问候",
        "欢迎": "问候",
        "欢迎她": "问候",
        "欢迎他": "问候",
        "打招呼": "问候",
        "比个心": "比心",
        "爱心": "比心",
        "谢谢": "感谢",
        "搞笑": "大笑",
        "可爱": "喜欢",
        "晚安啦": "晚安",
        "睡觉": "困倦",
        "犯困": "困倦",
        "难过": "悲伤",
        "伤心": "悲伤",
        "哭哭": "悲伤",
        "流泪": "悲伤",
        "大哭": "悲伤",
        "愤怒": "生气",
        "不爽": "生气",
        "开心": "庆祝",
        "笑": "大笑",
        "笑脸": "大笑",
        "微笑": "大笑",
        "笑笑": "大笑",
        "哈哈": "大笑",
        "笑哭": "大笑",
        "惊讶": "震惊",
        "白眼": "嫌弃",
        "汗颜": "尴尬",
        "可怜": "委屈",
        "开心脸": "庆祝",
    }
    value = aliases.get(tag, tag)
    return value if value in EMOJI else ""


def unsafe_context(cfg: RuntimeConfig, text: str) -> bool:
    """Inspect a copy of prior public context, ignoring only known presentation markers."""
    gates = cfg.gates
    text = re.sub(gates.sticker_history_markup, " ", text)
    return bool(
        re.search(gates.sticker_exclude, text)
        or (re.search(gates.sticker_distress, text) and not re.search(gates.sticker_play, text))
    )


def requested_tag(cfg: RuntimeConfig, text: str) -> str:
    """Only exact, addressed sticker requests may explicitly name any available emotion."""
    clean = text.strip()
    if re.fullmatch(cfg.gates.sticker_any, clean):
        return AUTO_TAG
    if not clean.startswith("/发表情 ") and not any(k in clean for k in ("表情", "贴纸", "梗图")):
        return ""
    match = re.fullmatch(cfg.gates.sticker_request, clean)
    if not match:
        return ""
    tag = match.groupdict().get("tag", "")
    if known := canonical_tag(tag):
        return known
    if clean.startswith("/发表情 ") or "个" in clean or "张" in clean:
        return UNKNOWN_TAG
    return ""


def recent_sticker_context(
    cfg: RuntimeConfig, history: list[GroupMessageItem]
) -> list[GroupMessageItem]:
    """Inspect only a short, fresh window of this room's public history."""
    now = datetime.now(UTC)
    ttl = min(cfg.pipeline.stickers.reference_seconds, cfg.pipeline.understanding.topic_ttl)
    recent = []
    for line in history[-cfg.pipeline.conversation.history_turns :]:
        try:
            age = (now - datetime.fromisoformat(line.timestamp)).total_seconds()
        except (ValueError, TypeError):
            continue
        if 0 <= age <= ttl:
            recent.append(line)
    return recent


def followup_tag(cfg: RuntimeConfig, text: str, history: list[GroupMessageItem], actor: str) -> str:
    """An elliptical request needs a sticker topic. Never parse commands out of history."""
    match = re.fullmatch(cfg.gates.sticker_followup, text.strip())
    if not match or not history:
        return ""
    tag = match["tag"] or match["choice"] or ""
    line = history[-1]
    context = line.content.split("（引用：")[0]
    if not re.search(cfg.gates.sticker_topic, context) or unsafe_context(cfg, context):
        return ""
    if not line.is_self and line.speaker_id != actor and "也" not in text:
        return ""
    if line.is_self and len(history) > 1 and "也" not in text:
        origin = history[-2]
        if not origin.is_self and origin.speaker_id != actor:
            return ""
    if not tag:
        return AUTO_TAG
    return canonical_tag(tag) or (UNKNOWN_TAG if match["ending"] else "")


def light_cue(cfg: RuntimeConfig, text: str) -> Cue | None:
    """Only self-contained phatic messages qualify for a reaction or a solo sticker."""
    text = text.strip()
    if not text or len(text) > cfg.pipeline.stickers.max_light_chars:
        return None
    gates = cfg.gates
    if re.search(gates.sticker_exclude, text) or not re.fullmatch(gates.sticker_light, text):
        return None
    tag = _tag(cfg, text)
    return Cue(tag) if tag and tag not in PLAYFUL else None


def contextual_cue(
    cfg: RuntimeConfig,
    text: str,
    reply: str,
    expression: str,
    history: list[GroupMessageItem],
    actor: str,
) -> Cue | None:
    """Borrow a topic only for a direct continuation of the same public exchange."""
    cue = classify(cfg, text, reply, expression)
    if cue or not re.fullmatch(cfg.gates.sticker_continue, text):
        return cue
    recent = recent_sticker_context(cfg, history[-1:])
    if not recent or expression not in {"happy", "shy", "surprised"}:
        return None
    prior = recent[0]
    if not prior.is_self and prior.speaker_id != actor:
        return None
    if "（引用：" in prior.content or unsafe_context(cfg, prior.content):
        return None
    inherited = classify(cfg, prior.content, reply, expression)
    return inherited if inherited and inherited.tag not in PLAYFUL else None


def safe_reply_context(
    cfg: RuntimeConfig,
    text: str,
    reply: str,
) -> bool:
    """Apply opt-outs and safety constraints independently of any keyword match."""
    gates = cfg.gates
    # A casual invitation or a request for a gesture can also end in a question mark.
    task_or_sensitive = (
        gates.v6_fact,
        gates.web_search_trigger,
        gates.web_current_intent,
        gates.web_schedule,
        gates.group_summary,
        gates.group_motive_exclude,
        gates.social_comfort,
        gates.social_repair,
    )
    if any(re.search(rule, text) for rule in task_or_sensitive):
        return False
    unsuitable_reply = (gates.social_dismiss, gates.web_official_assert, gates.web_uncertainty)
    if any(re.search(rule, reply) for rule in unsuitable_reply):
        return False
    playful = bool(re.search(gates.sticker_play, text))
    for value in (text, reply):
        if (
            re.search(gates.sticker_exclude, value)
            or re.search(gates.sticker_decline, value)
            or re.search(gates.social_decline, value)
            or re.search(gates.web_search_sensitive, " ".join(value.splitlines()))
            or (not playful and re.search(gates.sticker_distress, value))
        ):
            return False
    return True


def auto_tags(
    cfg: RuntimeConfig,
    text: str,
    reply: str,
    available: set[str],
    *,
    multi: bool,
    expression: str = "",
) -> list[str]:
    """Never turn a specific heart gesture into a random image or tease another target."""
    if "比心" in (_tag(cfg, text), _tag(cfg, reply)):
        return ["比心"] if "比心" in available else []
    playful = not multi and (
        bool(re.search(cfg.gates.sticker_play, text)) or expression in _NEGATIVE
    )
    return [tag for tag in EMOJI if tag in available and (tag not in PLAYFUL or playful)]


def reply_sticker_cue(
    cfg: RuntimeConfig,
    text: str,
    reply: str,
    expression: str,
    history: list[GroupMessageItem],
    actor: str,
    available: set[str],
) -> Cue | None:
    """Find a local fallback for a clear signal. A missing match does not veto the LLM."""
    opt, gates = cfg.pipeline.stickers, cfg.gates
    if (
        not available
        or not text.strip()
        or not reply.strip()
        or len(text) > opt.max_input_chars
        or len(reply) > opt.max_reply_chars
    ):
        return None
    text, reply = text.strip(), reply.strip()
    # General question words can occur in casual banter. Only the conservative
    # local fallback needs the broad task detector; the model sees the actual reply.
    if re.search(gates.sticker_task, text) or not safe_reply_context(cfg, text, reply):
        return None
    playful = bool(re.search(gates.sticker_play, text))

    cue = contextual_cue(cfg, text, reply, expression, history, actor)
    incoming, outgoing = _tag(cfg, text), _tag(cfg, reply)
    # A vague continuation cannot recover a stale, ambiguous or other speaker's topic.
    if history and re.fullmatch(gates.sticker_continue, text):
        return cue if cue and cue.tag in available else None
    # Only the stricter two-sided classifier can approve a teasing or negative image.
    if incoming in PLAYFUL or outgoing in PLAYFUL or expression in _NEGATIVE:
        return cue if cue and cue.tag in available else None

    strong = bool(re.search(gates.sticker_strong, text + "\n" + reply))

    def match(*tags: str) -> Cue | None:
        return next((Cue(tag, strong) for tag in tags if tag in available and tag in EMOJI), None)

    # A gesture has a specific visual meaning, even when the reply is just an assent.
    if "比心" in (incoming, outgoing):
        return match("比心")
    if outgoing in {"", "收到"}:
        if re.search(gates.social_congrats, text):
            return match("庆祝", "夸赞")
        if re.search(gates.social_wish, text) or re.search(gates.followup_cheer, text):
            return match("加油")
    if cue and cue.tag in available:
        return cue
    if outgoing == "感谢" and incoming == "喜欢" and expression in {"happy", "shy"}:
        return match("感谢", "喜欢")
    if outgoing:
        return match(outgoing)
    if re.search(gates.social_positive, reply):
        return match("庆祝", "夸赞")
    if expression in {"happy", "shy"} and re.search(gates.conversation_invite, text):
        return match("期待")
    if expression == "surprised" and playful:
        return match("震惊", "惊喜")
    if expression in {"happy", "shy", "surprised"}:
        return match(incoming)
    return None


def classify(cfg: RuntimeConfig, text: str, reply: str, expression: str) -> Cue | None:
    opt = cfg.pipeline.stickers
    if (
        not text.strip()
        or not reply.strip()
        or len(text) > opt.max_input_chars
        or len(reply) > opt.max_reply_chars
    ):
        return None
    gates = cfg.gates
    if re.search(gates.sticker_question, text) or any(
        re.search(gates.sticker_exclude, value) for value in (text, reply)
    ):
        return None
    playful = bool(re.search(gates.sticker_play, text))
    if not playful and re.search(gates.sticker_distress, text):
        return None
    incoming, outgoing = _tag(cfg, text), _tag(cfg, reply)
    strong = bool(re.search(gates.sticker_strong, text + "\n" + reply))
    # A negative response must follow the character's own final stance. A user's
    # emotional disclosure is insufficient, even when the generated expression is sad.
    if incoming in {"问候", "晚安"} and outgoing == "尴尬" and expression in {"happy", "shy"}:
        return Cue(incoming, strong)
    if outgoing in PLAYFUL or incoming in PLAYFUL or expression in _NEGATIVE:
        if not playful:
            return None
        if outgoing in PLAYFUL:
            if expression == "sad" and outgoing not in {"悲伤", "委屈"}:
                return None
            if expression in {"annoyed", "angry"} and outgoing == "悲伤":
                return None
            return Cue(outgoing, strong or expression in _NEGATIVE)
        if expression == "sad":
            return Cue("委屈" if incoming == "委屈" else "悲伤", True)
        if expression in {"angry", "annoyed"}:
            return Cue(incoming if incoming in {"生气", "嫌弃", "无语"} else "无语", True)
        if expression == "shy" and incoming == "尴尬":
            return Cue("尴尬", strong)
        return None
    if not incoming or not (outgoing or expression in {"happy", "shy", "surprised"}):
        return None
    tag = outgoing or incoming
    if incoming in {"问候", "晚安", "加油", "庆祝", "困倦"}:
        tag = incoming
    if expression == "shy" and incoming in {"喜欢", "夸赞"}:
        tag = "感谢" if outgoing == "感谢" else "喜欢"
    elif expression == "surprised" and incoming == "惊喜" and outgoing != "震惊":
        tag = incoming
    return Cue(tag, strong)


@dataclass(frozen=True)
class Delivery:
    at: float
    speaker: str
    reaction: bool
    sticker_id: str


class Quotas:
    """Reserve a group before I/O. Only completed sends spend cooldown or frequency budget."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.recent: OrderedDict[str, deque[Delivery]] = OrderedDict()
        self.attempted: OrderedDict[tuple[str, str], float] = OrderedDict()
        self.pending: set[str] = set()

    def check(
        self,
        opt: StickerConfig,
        group: str,
        actor: str,
        msg_id: str,
        reaction: bool,
    ) -> str:
        now = self.clock()
        while self.attempted and now - next(iter(self.attempted.values())) >= 3600:
            self.attempted.popitem(last=False)
        if (group, msg_id) in self.attempted:
            return "duplicate"
        if group in self.pending:
            return "pending"
        records = self.recent.get(group)
        if not records:
            return ""
        while records and now - records[0].at >= max(
            3600, opt.speaker_cooldown, opt.group_cooldown, opt.repeat_seconds
        ):
            records.popleft()
        if records and now - records[-1].at < opt.group_cooldown:
            return "group_cooldown"
        if any(r.speaker == actor and now - r.at < opt.speaker_cooldown for r in records):
            return "speaker_cooldown"
        limit = opt.reaction_hourly if reaction else opt.sticker_hourly
        if sum(r.reaction == reaction and now - r.at < 3600 for r in records) >= limit:
            return "hourly"
        return ""

    def excluded(self, group: str, opt: StickerConfig) -> set[str]:
        now = self.clock()
        return {
            r.sticker_id
            for r in self.recent.get(group, ())
            if r.sticker_id and now - r.at < opt.repeat_seconds
        }

    def reserve(self, group: str, msg_id: str, opt: StickerConfig) -> None:
        self.pending.add(group)
        self.remember(group, msg_id, opt)

    def remember(self, group: str, msg_id: str, opt: StickerConfig) -> None:
        """Deduplicate replies to rejected requests without touching an active reservation."""
        self.attempted[group, msg_id] = self.clock()
        while len(self.attempted) > opt.max_cache * 4:
            self.attempted.popitem(last=False)

    def delivered(self, group: str, actor: str, sticker_id: str, opt: StickerConfig) -> None:
        self.recent.setdefault(group, deque()).append(
            Delivery(self.clock(), actor, not sticker_id, sticker_id)
        )
        self.recent.move_to_end(group)
        while len(self.recent) > opt.max_cache:
            self.recent.popitem(last=False)
