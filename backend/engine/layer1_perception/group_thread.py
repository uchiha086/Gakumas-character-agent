"""Select one turn's evidence from a privacy-filtered public room. No durable user facts."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import GroupContext, GroupMessageItem


@dataclass
class ThreadSelection:
    eligible: set[int] = field(default_factory=set)
    anchors: list[int] = field(default_factory=list)
    indices: list[int] = field(default_factory=list)
    priority: list[int] = field(default_factory=list)
    corrections: list[int] = field(default_factory=list)
    ambiguous: bool = False
    complex_turn: bool = False


def _body(text: str) -> str:
    if text.startswith("（引用："):
        text = text.partition("）")[2]
    for sep in ("（引用：", "(引用:", "[被引用的原消息内容", "[图片内容识别", "\n> "):
        text = text.partition(sep)[0]
    return text.strip()


def _terms(text: str, stop: str) -> set[str]:
    plain = re.sub(stop, " ", text.casefold())
    return {a + b for a, b in zip(plain, plain[1:], strict=False) if a.isalnum() and b.isalnum()}


def _current(msg: GroupMessageItem, now: datetime, ttl: float) -> bool:
    if not msg.timestamp:
        return True  # Legacy snapshots without a clock.
    try:
        stamp = datetime.fromisoformat(msg.timestamp)
    except ValueError:
        return False
    elapsed = now.replace(tzinfo=now.tzinfo or stamp.tzinfo) - stamp.replace(tzinfo=stamp.tzinfo or now.tzinfo)
    return elapsed.total_seconds() <= ttl


def reference_index(rows: list[GroupMessageItem]) -> dict[str, int]:
    """A room scene index and a transport id can collide. Discard non-unique keys."""
    refs: dict[str, int] = {}
    for i, m in enumerate(rows):
        if m.source == "backfill":
            continue
        for key in {m.msg_idx, m.message_id} - {""}:
            refs[key] = -1 if key in refs else i
    return {k: i for k, i in refs.items() if i >= 0}


_INLINE_QUOTE_RE = re.compile(r"[（(]引用[：:]\s*(.*?)[）)]", re.DOTALL)
_LEADING_AT_MENTION_RE = re.compile(r"^\[@[^\]]+\]\s*")


def _extract_inline_quote(text: str) -> str:
    m = _INLINE_QUOTE_RE.search(text or "")
    return m.group(1).strip() if m else ""


def _match_quote_parent(excerpt: str, rows: list[GroupMessageItem], limit: int) -> int:
    cleaned = _LEADING_AT_MENTION_RE.sub("", (excerpt or "").strip()).strip("….\u3000 \t\r\n")
    if len(cleaned) < 4:
        return -1
    for i in range(min(limit, len(rows)) - 1, -1, -1):
        if rows[i].source == "backfill":
            continue
        body = _body(rows[i].content).strip("….\u3000 \t\r\n")
        if len(body) >= 4 and (cleaned in body or body in cleaned):
            return i
    return -1


def _parallel_exchange(
    group: GroupContext, now: datetime, cfg: RuntimeConfig, active: set[int],
    refs: dict[str, int], bodies: list[str], words: list[set[str]], topic: set[str],
) -> set[int]:
    """Hide a separate pair's directed exchange from both reader and generation.

    A lack of matching words alone cannot establish a separate conversation. Require
    a live caller thread, an actual reply between two bystanders, and disjoint topics.
    """
    opt = cfg.pipeline.understanding
    if (not opt.group_social_enabled or not group.sampled or not group.speaker_id or not topic
            or group.mentioned_bot or group.mentioned_ids or group.mentioned_names or group.interaction_target
            or group.reply_to_message_id or group.reply_to_excerpt or group.reply_to_speaker
            or group.reply_to_is_bot or group.recent_images or (group.social and group.social.priority)):
        return set()
    rows = group.recent_messages
    live = [i for i in sorted(active) if i >= len(rows) - opt.history_size and rows[i].source == "live"]
    recent = [i for i in live if _current(rows[i], now, opt.social_window_seconds)]
    own = [i for i in recent if rows[i].speaker_id == group.speaker_id and words[i]]
    if not own:
        return set()
    relevant = topic.union(*(words[i] for i in own))
    foreign = set()
    for i in live:
        row = rows[i]
        target = refs.get(row.reply_to_message_id)
        if (not row.speaker_id or row.speaker_id == group.speaker_id or row.is_self
                or row.addressed_self or group.speaker_id in row.addressed_ids
                or (group.speaker_name and group.speaker_name == row.reply_to_speaker)
                or (target is not None and (rows[target].is_self or rows[target].speaker_id == group.speaker_id))
                or relevant & words[i]):
            continue
        foreign.add(i)
    excluded: set[int] = set()
    for i in recent:
        if i not in foreign or i < own[0]:
            continue
        row = rows[i]
        if row.reply_to_message_id:
            parent = refs.get(row.reply_to_message_id, -1)
        elif excerpt := _extract_inline_quote(row.content):
            # QQ sometimes gives only rendered quote text. Never choose between duplicates.
            quoted = _LEADING_AT_MENTION_RE.sub("", excerpt).strip()
            matches = [j for j in recent if j < i and bodies[j] == quoted]
            parent = matches[0] if len(matches) == 1 else -1
        elif len(row.addressed_ids) == 1:
            parent = next((j for j in reversed(recent) if j < i and rows[j].speaker_id == row.addressed_ids[0]), -1)
        else:
            continue
        if parent not in recent or parent not in foreign or parent >= i or rows[parent].speaker_id == row.speaker_id:
            continue
        pair = {rows[parent].speaker_id, row.speaker_id}
        evidence = words[i] | words[parent]
        excluded.update((i, parent))
        # The reader's window can reach farther back than participation. Do not restore
        # older lines from these two speakers on precisely the same side topic.
        excluded.update(j for j in foreign if rows[j].speaker_id in pair and words[j] & evidence)
    return excluded


def select_group_thread(
    question: str, group: GroupContext, now: datetime, cfg: RuntimeConfig,
    *, preferred: list[int], summary: bool = False,
) -> ThreadSelection:
    rows, gates, opt = group.recent_messages, cfg.gates, cfg.pipeline
    if group.mode != "group" or not rows:
        return ThreadSelection()
    cap = opt.group_chat.native_history_max_messages
    tail = opt.context_budget.protected_recent_messages
    question = _body(question)
    shift = re.search(gates.group_thread_topic_shift, question) or re.search(gates.conversation_reset, question)
    target_dispute = bool(re.search(gates.group_thread_who_target, question)
                          or re.search(gates.group_thread_wrong_target, question))
    refs = reference_index(rows)
    direct = refs.get(group.reply_to_message_id, -1)
    if direct < 0 and group.reply_to_excerpt:
        direct = _match_quote_parent(group.reply_to_excerpt, rows, len(rows))
    fresh = {i for i, m in enumerate(rows) if _current(m, now, opt.understanding.topic_ttl)}
    boundary = 0
    if not summary and direct < 0:
        # A deliberate topic boundary also fences questions asked just after the switch.
        for i in reversed(range(len(rows))):
            if i not in fresh or rows[i].is_bot:
                continue
            body = _body(rows[i].content)
            if re.search(gates.group_thread_topic_shift, body) or re.search(gates.conversation_reset, body):
                boundary = i
                fresh = {j for j in fresh if j >= boundary}
                break
    if shift and direct < 0 and not summary:
        return ThreadSelection()

    def chain(index: int) -> list[int]:
        path: list[int] = []
        while index >= 0 and len(path) < cap:
            path.append(index)
            parent = refs.get(rows[index].reply_to_message_id, -1)
            if not 0 <= parent < index:
                inline_q = _extract_inline_quote(rows[index].content)
                if inline_q:
                    parent = _match_quote_parent(inline_q, rows, index)
            if not 0 <= parent < index:
                break
            index = parent
        return path

    explicit = chain(direct)
    bodies = [_body(m.content) for m in rows]
    if not target_dispute and re.search(gates.group_thread_clarify, question):
        prev = next((i for i in sorted(fresh, reverse=True) if rows[i].speaker_id == group.speaker_id), -1)
        target_dispute = prev >= 0 and bool(re.search(gates.group_thread_who_target, bodies[prev]))
    # Identifiers in face tags and signed URLs are not shared conversation topics.
    words = [_terms(re.sub(gates.v6_marker, " ", s), gates.group_topic_stop) for s in bodies]
    topic = _terms(re.sub(gates.v6_marker, " ", question), gates.group_topic_stop)
    for i in explicit:
        topic.update(words[i])
    overlap = [len(s & topic) for s in words]
    # A fresh reply can carry an unambiguous link to an older event. Require
    # a matching subject in its own text before following a non-current quote.
    if not explicit and rows[-1].reply_to_message_id and len(rows) - 1 in fresh and overlap[-1]:
        explicit = chain(len(rows) - 1)
    active = set(range(len(rows))) if summary else fresh
    if not summary and not explicit and not target_dispute:
        active -= _parallel_exchange(group, now, cfg, active, refs, bodies, words, topic)
    linked = list(dict.fromkeys(i for i in preferred if i in active))
    names: dict[str, set[str]] = defaultdict(set)
    if group.speaker_name and group.speaker_id:
        names[group.speaker_name].add(group.speaker_id)
    for i in active.union(explicit):
        m = rows[i]
        if m.speaker_id and m.speaker_name:
            names[m.speaker_name].add(m.speaker_id)
    mentioned = set(group.mentioned_ids) - {""}
    named = {group.reply_to_speaker, *group.mentioned_names} - {""}
    named.update(name for name, ids in names.items() if len(ids) > 1 and name in question)
    ambiguous = direct < 0 and not mentioned and any(len(names[name]) > 1 for name in named)
    if group.reply_to_message_id and direct < 0 and not group.reply_to_is_bot and not (group.reply_to_speaker or group.reply_to_excerpt):
        ambiguous = True
    if not mentioned:
        mentioned = {sid for name in named if len(names[name]) == 1 for sid in names[name]}
    targeted = [i for i in sorted(active, reverse=True) if rows[i].speaker_id in mentioned]
    if target_dispute and not mentioned and direct < 0:
        ambiguous = True

    # Only the same public speaker can revise their earlier claim. A reply to
    # another person may dispute it, but must not overwrite the other person's words.
    earlier: dict[str, list[int]] = defaultdict(list)
    corrections: list[int] = []
    originals: list[int] = []
    correction_scope = set(explicit)
    off_topic: set[int] = set()
    for i in range(max(boundary, len(rows) - opt.understanding.history_size), len(rows)):
        row, text = rows[i], bodies[i]
        sid = row.speaker_id
        if (not sid or row.is_self or row.is_bot or row.source != "live" or not text
                or re.search(gates.group_thread_reported, text)
                or any(re.search(pat, text) for pat in gates.pre_gate.prompt_injection_patterns)):
            continue
        past = earlier[sid]
        misdirected = bool(re.search(gates.group_thread_wrong_target, text))
        revision = misdirected or re.search(gates.group_thread_revision, text)
        if revision and not text.endswith(("?", "？")) and not re.search(gates.group_thread_who_target, text):
            candidates = past[-cap:]
            parent = refs.get(row.reply_to_message_id, -1)
            matching = [j for j in candidates if words[i] & words[j]]
            previous = parent if parent in candidates else matching[-1] if matching else past[-1] if past else -1
            # An older correction is allowed only when explicitly recovered by
            # the same reply chain. Recency alone never revives a closed topic.
            attached = i in correction_scope or any(
                rows[j].speaker_id == sid and misdirected and re.search(gates.group_thread_wrong_target, bodies[j])
                for j in explicit
            )
            connected = previous >= 0 and (previous in explicit or overlap[previous] or overlap[i]
                                           or (not misdirected and i in linked and previous in linked))
            dispute = misdirected and target_dispute and (sid == group.speaker_id or sid in mentioned)
            if misdirected and not (summary or attached or dispute or connected or target_dispute):
                off_topic.add(i)
            if (i in active or attached) and (attached or connected or dispute):
                corrections.append(i)
                if previous >= 0 and (previous in active or attached or previous in matching or previous == parent):
                    originals.append(previous)
        past.append(i)

    # Priority is lexicographic, not a weighted sum. Keep actual order for the LLM.
    active -= off_topic
    related = sorted((i for i in active if overlap[i]), key=lambda i: (overlap[i], i), reverse=True)
    linked_chain = [j for i in linked for j in chain(i) if j in active]
    recent = sorted(active, reverse=True)
    anchors = list(dict.fromkeys([*explicit, *reversed(corrections), *reversed(originals)]))
    # A concrete reply chain outweighs a shared generic term (such as the weekday)
    # in an interleaved conversation. Don't infer a hard split from keywords alone.
    if len(explicit) >= 2 and not summary:
        participants = {rows[i].speaker_id for i in explicit} | {group.speaker_id, *mentioned}
        recent = [i for i in recent if rows[i].speaker_id in participants or rows[i].is_self]
        related = [i for i in related if i in recent or overlap[i] >= 2]
    priority = list(dict.fromkeys([
        *anchors, *(i for i in targeted if i in active), *linked_chain, *related,
        *(recent if summary else recent[:tail]),
    ]))[:cap]
    selected = sorted(priority)
    return ThreadSelection(
        eligible=active.union(anchors), anchors=anchors,
        indices=selected, priority=priority, corrections=[i for i in corrections if i in selected],
        ambiguous=ambiguous, complex_turn=bool(ambiguous or target_dispute or corrections or explicit or mentioned),
    )
