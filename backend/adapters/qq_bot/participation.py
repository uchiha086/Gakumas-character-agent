"""Per-room admission, anti-feedback and delivered-turn quotas for ambient messages."""

from __future__ import annotations

import re
import time
from collections import Counter, deque

from backend.engine.layer1_perception.understanding import domain_of
from backend.engine.shared.config import RuntimeConfig, UnderstandingConfig
from backend.engine.shared.models import GroupMessageItem


class Participation:
    def __init__(self) -> None:
        self.sent: dict[str, deque[float]] = {}
        self.pending: set[str] = set()
        self.unanswered: Counter[str] = Counter()
        self.stats: Counter[str] = Counter()
        self.last_decision = ""

    def blocked(self, room: str, opt: UnderstandingConfig) -> bool:
        times = self.sent.setdefault(room, deque())
        now = time.monotonic()
        # A short quota window must not erase a still-active minimum interval.
        retention = max(opt.quota_window, opt.cooldown_seconds)
        while times and now - times[0] >= retention:
            times.popleft()
        at_limit = len(times) >= opt.quota_limit and now - times[-opt.quota_limit] < opt.quota_window
        if room in self.pending or at_limit:
            self.last_decision = "pending" if room in self.pending else "quota"
            self.stats["quota"] += 1
            return True
        if times and now - times[-1] < opt.cooldown_seconds:
            self.last_decision = "cooldown"
            self.stats["cooldown"] += 1
            return True
        return False

    def delivered(self, room: str) -> None:
        self.sent.setdefault(room, deque()).append(time.monotonic())
        self.stats["sent"] += 1
        self.unanswered[room] += 1

    def choose(
        self,
        room: str,
        text: str,
        recent: list[GroupMessageItem],
        cfg: RuntimeConfig,
        name: str,
        *,
        quoted_self: bool,
        directed_elsewhere: bool,
        familiar: bool,
        roll: float,
        priority: bool = False,
        adjacent: bool = True,
        linked: bool = False,
    ) -> bool:
        opt = cfg.pipeline.understanding
        # The master switch is checked in choose_path. A zero casual rate only
        # silences the corresponding scenes, never an explicit call by name.
        if directed_elsewhere:
            self.last_decision = "other_or_disabled"
            self.stats["other_or_disabled"] += 1
            return False
        if self.blocked(room, opt):
            return False
        direct = quoted_self or any(token and token in text for token in (name, name[-2:]))
        last = recent[-1] if recent else None
        if direct or linked:
            kind = "direct"
            self.unanswered[room] = 0
        elif priority:
            kind = "open"
        elif last and last.is_bot and not last.is_self:
            self.last_decision = "other_bot"
            self.stats["other_bot"] += 1
            return False
        elif adjacent and last and last.is_self and not re.fullmatch(cfg.gates.v6_noise, text):
            kind = "continuation"
        elif domain_of(text, opt) in opt.local_domains:
            kind = "personal"
        elif familiar:
            kind = "familiar"
        elif domain_of(text, opt) or any(
            word in text for words in opt.related_terms.values() for word in words
        ):
            kind = "meme"
        elif re.search(cfg.gates.v6_opening, text):
            kind = "open"
        else:
            kind = "ambient"
        ambient = opt.probabilities.get("ambient", opt.passive_baseline)
        chance = opt.probabilities.get(kind, ambient)
        if kind != "direct":
            chance /= 1 + self.unanswered[room]
        self.stats["seen_" + kind] += 1
        if not priority and roll >= chance:
            self.last_decision = "sampled_out:" + kind
            self.stats["sampled_out"] += 1
            return False
        self.last_decision = "priority" if priority else kind
        self.stats["candidates"] += 1
        return True
