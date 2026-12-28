"""Counts from public QQ snapshots. Adjacency does not establish who triggered a reply."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from backend.engine.shared.models import GroupMessageItem

from evals.replay_qq_social import DAY, LOCAL, visible


def _time(item: GroupMessageItem) -> datetime:
    return datetime.fromisoformat(item.timestamp).astimezone(LOCAL)


def _clock(item: GroupMessageItem) -> str:
    return _time(item).strftime("%H:%M:%S")


def peer_observation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Match a unique account, nickname and quoted line before counting any bubbles."""
    missing = {"available": False}
    public = [
        r for r in rows
        if isinstance(r.get("at"), datetime) and r["at"].tzinfo
        and not r.get("simulated") and not r.get("dry_run")
        and r["at"].astimezone(LOCAL).date().isoformat() == DAY
        and isinstance(r.get("group"), dict) and r["group"].get("mode") == "group"
        and r["group"].get("group_scope") and not r["group"].get("simulated")
        and str(r["group"].get("trigger_message_id", "")).startswith("ROBOT1.")
    ]
    anchors = [r for r in public if r["at"].astimezone(LOCAL).strftime("%H:%M:%S") == "04:16:03"]
    if len(anchors) != 1:
        return missing
    anchor, = anchors
    group = anchor["group"]
    ids, names = group.get("mentioned_ids") or [], group.get("mentioned_names") or []
    excerpt = group.get("reply_to_excerpt")
    if (
        len(ids) != 1 or len(names) != 1 or not ids[0] or not names[0] or not excerpt
        or group.get("reply_to_is_bot") or names[0] != group.get("reply_to_speaker")
    ):
        return missing

    def peer(m: GroupMessageItem) -> bool:
        return m.speaker_id == ids[0] and m.speaker_name == names[0] and not m.is_self

    def history(r: dict[str, Any]) -> list[GroupMessageItem]:
        # visible also removes same-trigger echoes, backfill and later timestamps.
        if not r["group"].get("recent_messages"):
            return []
        return visible({**r, "at": r["at"].astimezone(LOCAL)})

    matches = [m for m in history(anchor) if m.content == excerpt]
    if len(matches) != 1 or not peer(matches[0]) or not matches[0].is_bot:
        return missing
    timeline: dict[tuple[str, str], GroupMessageItem] = {}
    for row in sorted(public, key=lambda r: r["at"]):
        if row["group"]["group_scope"] != group["group_scope"]:
            continue
        for m in history(row):
            timeline.setdefault((m.speaker_id, m.message_id), m)
    if any(m.speaker_id == ids[0] and not peer(m) for m in timeline.values()):
        return missing

    times: list[str] = []
    quotes: list[dict[str, str]] = []
    previous: GroupMessageItem | None = None
    seen: dict[str, list[GroupMessageItem]] = {}
    count = flagged = 0
    for item in sorted(timeline.values(), key=_time):
        if peer(item):
            count += 1
            flagged += int(item.is_bot)
            if not previous or not peer(previous) or (_time(item) - _time(previous)).total_seconds() > 4:
                times.append(_clock(item))
                if previous and not previous.is_self and not previous.is_bot:
                    # Legacy QQ saved the quoted excerpt inside the public text.
                    quote = re.search(r"（引用：(?:\[@[^\]]+\]\s*)?(.+)）$", previous.content)
                    cited = seen.get(quote[1], []) if quote else []
                    if len(cited) == 1 and peer(cited[0]) and _time(cited[0]) < _time(previous) < _time(item):
                        quotes.append({
                            "quoted_at": _clock(cited[0]), "input_at": _clock(previous),
                            "next_group_at": _clock(item),
                        })
        seen.setdefault(item.content, []).append(item)
        previous = item
    return {
        "available": True, "messages": count, "bot_flagged": flagged,
        "groups": len(times), "group_times": times, "quoted_contexts": quotes,
    }
