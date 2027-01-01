"""Anonymous latency distributions and conservative image turn scheduling."""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING

from backend.engine.shared.config import RuntimeConfig, UnderstandingConfig
from backend.engine.shared.models import GroupMessageItem

if TYPE_CHECKING:
    from backend.adapters.qq_bot.bridge import QQBotBridge, _QueuedMessage
    from backend.adapters.qq_bot.group_social import Decision
    from backend.adapters.qq_bot.message_content import ParsedQQMessage
    from backend.adapters.qq_bot.session_router import QQIncomingMessage


def image_seconds(opt: UnderstandingConfig, elapsed: float) -> float | None:
    if opt.image_strategy == "A":
        return None
    return max(
        0.0,
        min(opt.image_open_seconds, opt.social_window_seconds - opt.image_reserve_seconds)
        - elapsed,
    )


def supplement(
    rows: Iterable[GroupMessageItem],
    origin: str,
    actor: str,
    cfg: RuntimeConfig,
    elapsed: float,
) -> GroupMessageItem | None:
    """Only a single adjacent, closed-vocabulary detail. Never route a new request as an addendum."""
    opt = cfg.pipeline.understanding
    if opt.image_strategy != "C" or not 0 <= elapsed <= opt.image_merge_seconds:
        return None
    recent = list(rows)
    if len(recent) < 2 or not origin or recent[-2].event_key != origin:
        return None
    last = recent[-1]
    if (
        not actor
        or actor != last.speaker_id
        or last.is_bot
        or last.source != "live"
        or not last.event_key
        or last.addressed_self
        or last.addressed_ids
        or last.reply_to_message_id
        or not re.fullmatch(cfg.gates.image_supplement, last.content.strip())
    ):
        return None
    return last


def init_hours(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS field_versions (
      stamp INTEGER, release TEXT, config TEXT, strategy TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS field_hours (
      hour INTEGER, config TEXT, state TEXT, stage TEXT, bucket INTEGER, n INTEGER NOT NULL,
      PRIMARY KEY(hour,config,state,stage,bucket))""")


def aggregate(
    db: sqlite3.Connection, audit: Decision, hours: int, *, now: float | None = None
) -> None:
    # No raw status strings, entity IDs, hashes of message content, timestamps finer than UTC hours.
    if audit.simulated or not hours:
        return
    hour = int((time.time() if now is None else now) // 3600)
    state = audit.loss or audit.detail
    if state not in {
        "delivered",
        "stale",
        "stale_before_send",
        "image_unreadable",
        "candidate_quota",
        "merged",
        "timeout",
        "image_deadline",
        "past_window",
        "evicted",
        "superseded",
        "answered",
        "interrupted",
        "handoff",
        "policy",
        "cancelled",
        "partial",
        "repeat",
        "duplicate",
    }:
        state = (
            "failed" if audit.status == "failed" else "sent" if audit.status == "sent" else "other"
        )
    if audit.silence_reason == "understanding_failed":
        state = "reader_failed"
    config = audit.config if re.fullmatch("[a-f0-9]{12}", audit.config) else "default"
    kind = (
        "command"
        if audit.action == "command"
        else "repeat"
        if audit.action == "repeat"
        else "image"
        if audit.vision_started or audit.social and audit.social.reason == "image_share"
        else "text"
    )
    data = [(hour, config, state, "events", 0), (hour, config, state, kind, 0)]
    for key in (
        "first_ack",
        "last_ack",
        "vision",
        "generation",
        "understanding",
        "queue",
        "text_send",
        "media_ack",
        "end",
    ):
        if key in audit.metrics.ms:
            data.append((hour, config, state, key, min(120, int(audit.metrics.ms[key] // 1000))))
    with db:
        db.execute("DELETE FROM field_hours WHERE hour<=?", (hour - hours,))
        db.executemany(
            """INSERT INTO field_hours VALUES (?,?,?,?,?,1)
            ON CONFLICT(hour,config,state,stage,bucket) DO UPDATE SET n=n+1""",
            data,
        )


def hourly(db: sqlite3.Connection, hours: int) -> list[dict[str, object]]:
    return [
        dict(row)
        for row in db.execute(
            """SELECT hour,config,state,stage,bucket,n FROM field_hours
        WHERE hour>? ORDER BY hour DESC,config,state,stage,bucket LIMIT 240""",
            (int(time.time() // 3600) - hours,),
        )
    ]


def merge_inflight(
    bridge: QQBotBridge,
    msg: QQIncomingMessage,
    audit: Decision,
    parsed: ParsedQQMessage,
    session_id: str,
    repeat: object,
    clean_text: str,
) -> bool:
    flight = bridge.picture_flights.get(msg.group_openid)
    if (
        flight
        and not msg.simulated
        and not msg.mentioned
        and not msg.author_is_bot
        and not msg.mentions
        and not msg.raw_mentions
        and not msg.ref_msg_idx
        and not msg.ark_data
        and not parsed.images
        and not parsed.quote_lines
        and not parsed.extra_notes
        and not repeat
        and not msg.message_type
        and not flight.audit.supplement_key
        and bridge.ticket_current(flight)
        and flight.session_id == session_id
        and not bridge.safety_filter.check(clean_text)[0]
    ):
        extra = supplement(
            bridge._group_history.get(msg.group_openid, ()),
            flight.audit.key,
            flight.msg.actor_openid,
            bridge.assets.get_config(),
            time.monotonic() - flight.audit.start,
        )
        if extra and extra.event_key == audit.key:
            flight.audit.supplement_key = audit.key
            flight.audit.supplement_text = extra.content.strip()
            audit.linked_key = flight.audit.key
            audit.skip("merged")
            return True
    return False


def record_event(bridge: QQBotBridge, msg: QQIncomingMessage, audit: Decision) -> None:
    from .performance import outcome
    from .session_router import build_session_id

    try:
        bridge.delivery.finish_inbound(msg, audit.key, outcome(audit))
    except Exception as exc:
        bridge.delivery.paused.add(build_session_id(msg, bridge.config.group_session_scope))
        audit.mark("failed", "journal_conflict")
        logging.getLogger(__name__).error("QQ receipt journal unavailable (%s)", type(exc).__name__)
    opt = bridge.assets.get_config().pipeline.understanding
    audit.supplement_text = ""  # Never retain the transcription in the decision log.
    bridge.social.settle_image(msg.group_openid, audit)
    fresh = not audit.metrics.recorded
    bridge.telemetry.performance.finish(audit, msg.channel_type, opt)
    if fresh and opt.telemetry and msg.channel_type == "group":
        try:
            with bridge.delivery.lock:
                aggregate(bridge.delivery.db, audit, opt.field_observation_hours)
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "Hourly counters unavailable (%s)", type(exc).__name__
            )


def begin_image(
    flights: dict[str, _QueuedMessage],
    item: _QueuedMessage,
    shared: bool,
    opt: UnderstandingConfig,
) -> float | None:
    if not shared:
        return None
    seconds = image_seconds(opt, time.monotonic() - item.audit.start)
    if opt.image_strategy == "C" and seconds and seconds > 0:
        flights[item.msg.group_openid] = item
    return seconds
