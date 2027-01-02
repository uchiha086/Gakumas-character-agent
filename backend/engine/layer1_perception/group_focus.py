"""Transient group evidence selection. Indices refer only to the supplied public ring."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from backend.engine.layer1_perception.speaker_scope import SpeakerScope
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.dates import resolved_dates, to_local_time
from backend.engine.shared.models import GroupContext


@dataclass
class GroupFocus:
    scope: SpeakerScope = field(default_factory=SpeakerScope)
    indices: list[int] = field(default_factory=list)
    clocks: dict[int, str] = field(default_factory=dict)
    summary: bool = False
    correction: bool = False
    ambiguous_time: bool = False
    numeric: bool = False
    daily: str = ""
    round_seconds: dict[int, str] = field(default_factory=dict)
    subject: bool = False
    emotion: bool = False
    time_topic: bool = False
    target: str = ""
    memory_query: str = ""
    identity: bool = False
    limits: dict[int, list[tuple[str, str]]] = field(default_factory=dict)
    qualified: dict[int, str] = field(default_factory=dict)

    @property
    def focused(self) -> bool:
        return any((self.summary, self.correction, self.numeric, self.subject, self.emotion,
                    self.time_topic, self.target))

    def trace(self, kept: list[int]) -> dict[str, object]:
        return {
            "preferred": self.indices,
            "speaker_scope": self.scope.match,
            "source_indices": self.scope.original,
            "delivered": [i for i in self.indices if i in kept],
            "mention": bool(self.target), "summary": self.summary, "numeric": self.numeric,
            "identity": self.identity, "time_topic": self.time_topic,
            "ambiguous_time": self.ambiguous_time, "correction": self.correction, "emotion": self.emotion,
        }

    def for_prompt(self, group: GroupContext, timezone: str) -> GroupContext:
        if not self.indices or not (self.time_topic or self.summary):
            return group
        items = list(group.recent_messages)
        for idx, stamp in self.annotations(group, timezone).items():
            items[idx] = items[idx].model_copy(update={"content": f"[{stamp}] {items[idx].content}"})
        return group.model_copy(update={"recent_messages": items})

    def annotations(self, group: GroupContext, timezone: str) -> dict[int, str]:
        notes = {}
        for i in self.indices:
            msg = group.recent_messages[i]
            try:
                when = to_local_time(datetime.fromisoformat(msg.timestamp), timezone)
            except ValueError:
                continue
            dates = resolved_dates(msg.content.partition("（引用：")[0], when.date())
            note = f"发言于{when:%Y-%m-%d %H:%M}"
            for phrase, day in dates.items():
                note += f"，{phrase}指{day}"
            if i in self.clocks:
                value = self.clocks[i]
                for phrase, day in dates.items():
                    value = value.replace(phrase, day + " ")
                self.qualified[i] = value
            notes[i] = note
        return notes


def group_focus(question: str, group: GroupContext | None, cfg: RuntimeConfig,
                scope: SpeakerScope | None = None) -> GroupFocus:
    f = GroupFocus(scope=scope or SpeakerScope())
    if not group or group.mode != "group":
        return f
    r = cfg.gates
    f.summary = bool(re.search(r.group_summary, question))
    f.correction = bool(re.search(r.group_correct, question))
    _rule_hint = re.search(r"分|阈值|门槛|时长|总量|上限|下限|加时|胜|负|排名|倍率|秒|限制|规则|计算|几倍|单轮|每日|每天|\d+\s*[sm]\b", question)
    f.numeric = bool(re.search(r.group_numeric, question) and _rule_hint)
    if f.numeric and re.search(r.group_daily, question) and (seconds := re.search(r.group_seconds, question)):
        f.daily = seconds.group(1)
    f.identity = bool(re.search(r.group_identity, question))
    f.subject = bool(re.search(r.group_subject, question))
    f.emotion = bool(re.search(r.group_emotion, question))
    if len(group.mentioned_names) == 1 and (f.subject or f.correction or f.scope.match):
        f.target = group.mentioned_names[0]
    clocks = list(re.finditer(r.group_clock, question))
    remainder = re.sub(r.group_clock, "", question).strip(" ，、。！？,!?和是")
    time_reply = bool(clocks and not remainder)
    f.ambiguous_time = time_reply and any(
        not re.search(r.group_scope_time, m.group())
        and not re.search(r.group_24hour, m.group()) for m in clocks
    )
    rows = group.recent_messages
    plain = [m.content.partition("（引用：")[0].partition("[被引用的原消息内容")[0].strip() for m in rows]
    depth = cfg.pipeline.understanding.topic_messages
    reset = bool(re.search(r.group_reset, question))
    if time_reply:
        reset = any(re.search(r.group_reset, plain[i]) for i in range(max(0, len(rows)-depth), len(rows))
                    if not rows[i].is_bot)
    f.time_topic = reset or time_reply
    topic = re.sub(r.group_topic_stop, "", question).casefold() if f.summary else ""
    f.memory_query = f.target or (topic if f.summary else question)
    if f.emotion or f.correction or time_reply or f.scope.match:
        f.memory_query = ""
    if not (f.time_topic or f.summary or f.numeric or f.target or f.correction):
        return f
    ranked: list[tuple[int, int]] = []
    seen: set[str] = set()
    for i in reversed(range(len(rows))):
        m, text = rows[i], plain[i]
        if m.is_bot or m.is_self or not text or text in seen:
            continue
        direct = bool((reset and re.search(r.group_reset, text)) or (topic and topic in text.casefold()))
        clock = re.search(r.group_clock, text)
        # Questions and quoted denials are not corroboration.
        if direct and not re.search(r.group_unconfirmed, text):
            priority = 3 if clock else 2
        elif (clock and i and (reset or topic) and not rows[i-1].is_bot
              and rows[i-1].speaker_id == m.speaker_id and m.speaker_id
              and ((reset and re.search(r.group_reset, plain[i-1])) or (topic and topic in plain[i-1].casefold()))
              and not re.sub(r.group_clock, "", text).strip(" ，、。！？,!?和是")):
            priority = 1
        elif f.numeric and i >= len(rows)-depth and re.search(r.group_numeric, text):
            priority = 1
        elif f.correction and i >= len(rows)-depth and m.speaker_id == group.speaker_id:
            priority = 1
        elif f.target and m.speaker_name == f.target:
            priority = 1
        else:
            continue
        if f.numeric:
            bounds = re.findall(r.group_low, text.casefold()) + re.findall(r.group_high, text.casefold())
            if bounds:
                f.limits[i] = bounds
        if f.daily and re.search(r.group_first, text) and (seconds := re.search(r.group_seconds, text)):
            f.round_seconds[i] = seconds.group(1)
        seen.add(text)
        if clock and (f.summary or f.time_topic) and not re.search(r.group_unconfirmed, text):
            f.clocks[i] = clock.group()
        ranked.append((priority, i))
    f.indices = [i for _, i in sorted(ranked, reverse=True)[:depth]]
    f.clocks = {i: value for i, value in f.clocks.items() if i in f.indices}
    if f.indices and (f.summary or f.time_topic):
        f.memory_query = ""
    return f
