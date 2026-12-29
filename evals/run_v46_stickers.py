"""Offline paired replay of completed QQ group replies. No generation, upload or network.

Supply a trusted --baseline-root checkout to run its service in an isolated Python
process. The same historical text is held fixed. Only --review prints local text.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sqlite3
import statistics
import subprocess
import sys
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, timezone
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CODE = Path.cwd() if __name__ == "__main__" and "--worker" in sys.argv else ROOT
if __name__ == "__main__":
    sys.path.insert(0, str(CODE))

# ruff: noqa: E402 -- the baseline worker must import adapters from the selected checkout.
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot import (
    group_social,
    participation,
    social_entry,
    sticker_policy,
    sticker_service,
)
from backend.adapters.qq_bot.bridge import _QueuedMessage
from backend.adapters.qq_bot.bridge_delivery import is_fallback_text
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.delivery_ledger import digest
from backend.adapters.qq_bot.message_content import ParsedQQMessage
from backend.adapters.qq_bot.safety_filter import QQPlatformSafetyFilter
from backend.adapters.qq_bot.session_router import QQAliasStore, QQIncomingMessage, build_session_id
from backend.adapters.qq_bot.sticker_library import StickerLibrary
from backend.adapters.qq_bot.sticker_service import StickerService
from backend.engine.shared.models import GroupMessageItem, ImageEvidence, TurnTrace

LOCAL = timezone(timedelta(hours=8))


@dataclass(frozen=True)
class Row:
    trace: TurnTrace
    at: datetime
    segments: int


def distinct(history: list[GroupMessageItem], start: datetime, end: datetime) -> list[GroupMessageItem]:
    """Overlapping frozen windows must never count a message twice."""
    unique = {}
    for m in history:
        if m.source == "backfill" or not m.timestamp:
            continue
        stamp = datetime.fromisoformat(m.timestamp)
        if start <= stamp < end:
            unique[m.speaker_id, m.message_id or m.event_key or (m.timestamp, m.content)] = m
    return sorted(unique.values(), key=lambda x: datetime.fromisoformat(x.timestamp))


def messages(history: list[GroupMessageItem], peer: str, start: datetime, end: datetime) -> dict[str, Any]:
    """An image placeholder does not prove its contents."""
    unique = distinct(history, start, end)
    totals: Counter[str] = Counter()
    pending, delays = [], []
    for m in unique:
        stamp = datetime.fromisoformat(m.timestamp)
        if m.is_self and m.source == "delivered":
            totals["self_image" if m.content.startswith("[表情包·") else "self_text"] += 1
        elif m.is_bot and m.speaker_id == peer and m.source == "live":
            if re.fullmatch(r"\[附带\d+张图片\]", m.content.strip()):
                totals["peer_image"] += 1
                pending.append(stamp)
            elif "[附带" in m.content:
                totals["peer_mixed"] += 1
                pending.clear()
            else:
                totals["peer_text"] += 1
                if pending:
                    delays.append((stamp - pending[-1]).total_seconds())
                    pending.clear()
    return {
        "unique_messages": len(unique), **totals,
        "peer_text_within_5s": sum(x <= 5 for x in delays),
        "peer_text_delay_median_s": round(statistics.median(delays), 2) if delays else None,
    }


def solo_coverage(rows: list[Row], service: StickerService, start: datetime, end: datetime) -> dict[str, int]:
    """Input-only lexical coverage. Never add these hits to the replayed sends.

    A snapshot cannot recreate the platform's raw mentions, ambient admission,
    participation throttle, prior silent decisions or every intervening message.
    """
    history = [
        m for row in rows if (ctx := row.trace.group_context)
        for m in ctx.recent_messages
    ]
    cfg = service.bridge.assets.get_config()
    match = sticker_policy.light_cue
    if hasattr(service, "before_text") and getattr(cfg.pipeline.stickers, "group_expression_enabled", False):
        match = import_module("backend.adapters.qq_bot.sticker_emotion").solo_cue
    plain = hits = 0
    for m in distinct(history, start, end):
        if (m.is_bot or m.is_self or m.source != "live" or m.reply_to_speaker
                or m.reply_to_message_id or m.addressed_ids or m.addressed_self
                or not m.content.strip() or "@" in m.content or "（引用：" in m.content
                or re.search(cfg.gates.sticker_history_markup, m.content)):
            continue
        plain += 1
        hits += match(cfg, m.content) is not None
    return {"observed_human_plain_text": plain, "lexical_candidates_before_participation": hits}


def sample(data: Path, start: datetime, end: datetime, trace_only: bool) -> tuple[list[Row], dict[str, Any]]:
    aliases = json.loads((data / "qq_aliases.json").read_text("utf8"))
    peers = {k for field in ("members", "member_names") for k, name in aliases[field].items()
             if re.search("莉莉|lly|リーリ|丽丽|lil(y|ja|ia)", name, re.I)}
    sessions = aliases["session_meta"]
    rooms = {(v["group_openid"], v["actor_openid"]) for v in sessions.values()
             if v.get("group_openid") and v.get("actor_openid") in peers}
    if len(rooms) != 1:
        raise ValueError("Peer does not identify one unique group")
    room, peer = rooms.pop()
    sids = {sid for sid, meta in sessions.items() if meta.get("group_openid") == room}
    scopes = {digest(sid) for sid in sids}
    confirmed: Counter[tuple[str, str]] = Counter()
    historical: Counter[str] = Counter()
    if not trace_only:
        path = (data / "agent.db.delivery.sqlite3").resolve().as_uri()
        with closing(sqlite3.connect(path + "?mode=ro", uri=True)) as db:
            sql = ("SELECT scope,k,kind FROM parts JOIN events USING(k) "
                   "WHERE parts.status='confirmed' AND stamp>=? AND stamp<?")
            for scope, key, kind in db.execute(sql, (start.timestamp(), end.timestamp())):
                if scope in scopes:
                    historical[kind] += 1
                    if kind == "text":
                        confirmed[scope, key] += 1
    rows, history, seen = [], [], set()
    path = (data / "agent.db").resolve().as_uri()
    with closing(sqlite3.connect(path + "?mode=ro", uri=True)) as db:
        sql = ("SELECT session_id,created_at,trace_json FROM turn_traces "
               "WHERE session_id LIKE 'qq_grp_%' ORDER BY julianday(created_at),rowid")
        for sid, stamp, raw in db.execute(sql):
            at = datetime.fromisoformat(stamp)
            if sid not in sids or not start <= at < end:
                continue
            try:
                t = TurnTrace.model_validate_json(raw)
            except ValueError:
                raise ValueError("An archived group trace failed schema validation") from None
            g = t.group_context
            if not g or g.mode != "group" or g.group_scope != room or sid != t.session_id or t.dry_run:
                continue
            history.extend(g.recent_messages)
            if t.aborted or not t.delivery_complete or not t.delivery_key or not t.final_output.strip():
                continue
            n = 1 if trace_only else confirmed[digest(sid), t.delivery_key]
            if n and t.delivery_key not in seen:
                seen.add(t.delivery_key)
                rows.append(Row(t, at, n))
    if not rows:
        raise ValueError("No eligible replies. For expired receipts explicitly select --trace-only")
    return rows, {
        "evidence": "trace_only" if trace_only else "trace_and_confirmed_receipt",
        "window": [start.isoformat(), end.isoformat()],
        "history": messages(history, peer, start, end),
        "receipts": dict(historical) if not trace_only else None,
        "replayed_replies": len(rows),
        "sampled_replies": sum(bool(r.trace.group_context and r.trace.group_context.sampled) for r in rows),
    }


def queued(row: Row) -> _QueuedMessage:
    t = row.trace
    g = t.group_context
    assert g is not None
    msg = QQIncomingMessage(
        channel_type="group", group_openid=g.group_scope, member_openid=g.speaker_id,
        sender_name=g.speaker_name, msg_id=g.trigger_message_id, ref_msg_idx=g.reply_to_message_id,
        mentioned=g.mentioned_bot, content=t.user_input, received_at=t.timestamp,
        attachments=[{}] if t.has_image else [],
    )
    item = _QueuedMessage(
        msg=msg, session_id=t.session_id, clean_text=t.user_input, enqueued_at=0,
        group_recent=g.recent_messages, recent_images=g.recent_images,
        random_trigger=g.sampled, reply_to_excerpt=g.reply_to_excerpt,
        interaction_target=g.interaction_target, image_reference_missing=g.image_reference_missing,
        fact_check_mode=g.fact_check_mode, playful_mode=g.playful_mode,
    )
    item.audit.social = g.social
    # No image downloads. Recover only a single current visual description with
    # the QQ formatter's complete structural boundary and no research/quote.
    if (t.has_image and len(t.image_ids) == 1 and not t.has_quote and not t.has_web_research
            and g.social and g.social.reason == "image_share" and not g.reply_to_message_id
            and t.user_input.startswith("[图片内容识别（") and t.user_input.count("（视觉说明）：") == 1):
        visual = t.user_input.partition("- 对方随消息附带的图片1（视觉说明）：")[2]
        subject, marker, summary = visual.partition("\n[本轮证据摘要（系统事实）]")
        if (marker and subject.strip() and "可识别视觉说明=是" in summary and "图片检索线索=无" in summary
                and "[联网检索参考]" not in subject and "[其他附件" not in summary):
            item.attachments = [ImageEvidence(origin="current", visual=subject.strip())]
            item.msg.content = ""
    return item


class Sink:
    """No QQ SDK, sockets or credentials. Only local approved GIF and PNG bytes reach this method."""

    native_available = False

    async def picture(self, msg: Any, data: bytes, seq: int, opt: Any, allowed: Any, progress: Any) -> str:
        if not allowed() or not 1 <= seq <= 5 or not data.startswith((b"\x89PNG", b"GIF8")):
            raise ValueError("Invalid mock upload")
        progress("uploaded")
        progress("sending")
        return "sent"


class Clock(datetime):
    """Keep TTL checks aligned with historical timestamps without patching wall-clock time."""
    at: datetime

    @classmethod
    def now(cls, tz: Any = None) -> Self:
        return cls.fromtimestamp(cls.at.timestamp(), tz or UTC)


def offline(assets: FileSystemAssetProvider, data: Path) -> StickerService:
    config = QQBotConfig(
        random_reply_enabled=True, sticker_dir="", aliases_file="", bindings_file="",
        runtime_settings_file="",
    )
    bridge: Any = SimpleNamespace(
        config=config, assets=assets, sender=SimpleNamespace(stickers=Sink()),
        aliases=QQAliasStore(data / "qq_aliases.json"), safety_filter=QQPlatformSafetyFilter(),
        social=SimpleNamespace(current=lambda *_: True), _participation=SimpleNamespace(delivered=lambda *_: None),
        delivery=SimpleNamespace(media=lambda *_: None), _observe_group=lambda *a, **kw: None,
        _self_bot_id="", _self_bot_name="", _known_bot_openids=set(), _closing=False,
        ticket_current=lambda *_: True, _is_expired=lambda *_: False,
    )
    service = StickerService(bridge, llm=None)
    service._library = StickerLibrary(data / "qq_stickers", assets.get_config().pipeline.stickers)
    if service.library.problem:
        raise ValueError("Invalid sticker catalog")
    return service


async def decide(service: StickerService, row: Row) -> tuple[str, str]:
    t, item = row.trace, queued(row)
    Clock.at = row.at
    service.events.clear()
    bridge: Any = service.bridge
    bridge.resolve_character_id = lambda _: t.character_id
    bridge.config.group_session_scope = "shared_group" if t.session_id == f"qq_grp_{item.msg.group_openid}" else "per_user"
    bridge._self_bot_name = bridge.assets.get_character_card(t.character_id).name
    cancelled = asyncio.Event()
    priority = bool(item.audit.social and item.audit.social.priority)
    solo = item.random_trigger and not priority and await service.light(item, t.character_id, cancelled)
    if not solo and not is_fallback_text(t.final_output, bridge.assets.get_character_card(t.character_id)):
        args = (item, t.character_id, t.final_output, t.streaming_buffer_gate.expr_parsed or "", t, row.segments, cancelled)
        before = getattr(service, "before_text", None)
        if before:
            await before(*args)
        await service.after_text(*args)
    sent = [e for e in service.events if e["reason"] == "sent"]
    if len(sent) > 1 or any(e["reason"] in {"upload_failed", "uncertain", "error"} for e in service.events):
        raise RuntimeError("Invalid replay delivery")
    if sent:
        return sent[0]["mode"], sent[0]["tag"]
    return "", service.events[0]["reason"] if service.events else "unavailable"


async def standalone_probe(
    rows: list[Row], service: StickerService, start: datetime, end: datetime, seeds: int,
) -> dict[str, Any]:
    """Separate conditional probe: text draw missed, queue idle, only visible public history.

    Never infer a hidden platform permission, or add these estimates to paired reply totals.
    The fake bridge and clocks are isolated from the reply run and from any QQ client.
    """
    ctx = rows[0].trace.group_context
    assert ctx is not None
    char, room = rows[0].trace.character_id, ctx.group_scope
    if {row.trace.character_id for row in rows} != {char}:
        raise ValueError("Cannot assign a single character to standalone opportunities")
    answered = {g.trigger_message_id for row in rows if (g := row.trace.group_context)}
    history = distinct([m for row in rows if (g := row.trace.group_context)
                        for m in g.recent_messages], start, end)
    b: Any = service.bridge
    cfg = b.assets.get_config()
    b.config.group_session_scope = "shared_group" if rows[0].trace.session_id == f"qq_grp_{room}" else "per_user"
    b.resolve_character_id = lambda _: char
    b.stickers, b._queues, b._in_flight = service, {}, set()
    b._pending_group_turns, b._group_in_flight = {}, {}
    b._rng = lambda: 0.999999
    eligible: list[tuple[int, QQIncomingMessage, list[GroupMessageItem]]] = []
    match = sticker_policy.light_cue
    if hasattr(service, "before_text") and getattr(cfg.pipeline.stickers, "group_expression_enabled", False):
        match = import_module("backend.adapters.qq_bot.sticker_emotion").solo_cue
    for i, m in enumerate(history):
        if (not m.message_id or not m.speaker_id or m.is_self or m.is_bot or m.source != "live"
                or m.message_id in answered or m.reply_to_speaker or m.reply_to_message_id or m.addressed_ids
                or m.addressed_self or "@" in m.content or not match(cfg, m.content)):
            continue
        msg = QQIncomingMessage(
            channel_type="group", msg_id=m.message_id, content=m.content, group_openid=room,
            member_openid=m.speaker_id, sender_name=m.speaker_name, mentioned=False,
            received_at=datetime.fromisoformat(m.timestamp),
        )
        eligible.append((i, msg, history[max(0, i - cfg.pipeline.understanding.history_size):i]))
    count = accepted = 0
    clock = SimpleNamespace(time=lambda: Clock.at.timestamp(), monotonic=lambda: Clock.at.timestamp())
    with (patch.object(sticker_policy, "datetime", Clock), patch.object(sticker_service, "time", clock),
          patch.object(group_social, "datetime", Clock), patch.object(participation, "time", clock)):
        for seed in range(seeds):
            b.social, b._participation = group_social.SocialTracker(), participation.Participation()
            service.quotas = sticker_policy.Quotas(clock.time)
            for i, msg, prior in eligible:
                Clock.at = msg.received_at
                service.roll = random.Random(f"standalone/{seed}/{i}").random
                sid = build_session_id(msg, b.config.group_session_scope)
                audit = b.social.begin(msg, cfg)
                b.social.bind(audit, msg, sid, char)
                b._group_history = {room: [*prior, history[i].model_copy(update={"event_key": audit.key})]}
                path, _ = social_entry.choose_path(
                    b, msg, ParsedQQMessage(text=msg.content), prior, audit, sid, char, False,
                )
                if path != "solo":
                    continue
                item = _QueuedMessage(msg, sid, msg.content, 0, audit=audit, group_recent=prior,
                                      random_trigger=True, solo_only=True)
                if social_entry.social_current(b, item, char):
                    accepted += 1
                    await service.light(item, char, asyncio.Event())
                    if audit.media in {"uncertain", "upload_failed"}:
                        raise RuntimeError("Invalid standalone delivery")
                    count += int(audit.media == "sent")
    return {"unanswered_plain_matches": len(eligible), "routed_mean": round(accepted / seeds, 3),
            "solo_mean_if_text_lost_and_idle": round(count / seeds, 3)}


def review_text(t: TurnTrace) -> str:
    """Opt-in local inspection of selected exchanges only, without saved actor IDs."""
    g = t.group_context
    assert g is not None
    names = {g.group_scope, g.group_name, g.speaker_id, g.speaker_name, *g.mentioned_ids, *g.mentioned_names}
    names.update(x for m in g.recent_messages for x in (m.speaker_name, m.speaker_id))
    text = f"{t.user_input!r} → {t.final_output!r}"
    text = re.sub(r"<@!?[^>]+>|https?://\S+|[a-zA-Z0-9_-]{20,}|\d{6,}", "…", text)
    for name in sorted(filter(None, names), key=len, reverse=True):
        text = text.replace(name, "…")
    return text


async def evaluate(rows: list[Row], service: StickerService, seeds: int, review: bool = False) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    slots: list[Counter[str]] = [Counter() for _ in rows]
    images, ratios = [], []
    clock = SimpleNamespace(time=lambda: Clock.at.timestamp())
    with patch.object(sticker_policy, "datetime", Clock), patch.object(sticker_service, "time", clock):
        for seed in range(seeds):
            service.quotas = sticker_policy.Quotas(lambda: Clock.at.timestamp())
            service._receipts.clear()
            size, texts = 0, sum(row.segments for row in rows)
            for i, row in enumerate(rows):
                # Common random numbers by event prevent an early picture changing every later draw.
                service.roll = random.Random(f"{seed}/{i}").random
                mode, value = await decide(service, row)
                if mode:
                    counts[mode] += 1
                    slots[i][mode + "/" + value] += 1
                    size += 1
                    if mode == "solo":
                        texts -= row.segments
                else:
                    reasons[value] += 1
            images.append(size)
            ratios.append(100 * size / (texts + size))
    if review:
        for i, slot in enumerate(slots):
            if slot:
                print(f"#{i+1} {dict(slot)} {review_text(rows[i].trace)}", file=sys.stderr)
    return {
        "seeds": seeds, "model": "disabled_local_fallback", "turns_with_any_image": sum(map(bool, slots)),
        "images_per_run": round(statistics.mean(images), 3), "min_max": [min(images), max(images)],
        "image_message_pct": round(statistics.mean(ratios), 2),
        "mode_per_run": {k: round(v / seeds, 3) for k, v in counts.items()},
        "skip_per_run": {k: round(v / seeds, 3) for k, v in reasons.items()},
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--date", type=date.fromisoformat, default=date(2026, 12, 29))
    cli.add_argument("--since", type=time.fromisoformat, default=time())
    cli.add_argument("--until", type=time.fromisoformat, default=time(19, 46))
    cli.add_argument("--seeds", type=int, default=64)
    cli.add_argument("--baseline-root", type=Path)
    cli.add_argument("--compare-switch", action="store_true", help="Use the current checkout's v4.5 rollback switch")
    cli.add_argument("--trace-only", action="store_true", help="Weaker evidence after receipt expiry")
    cli.add_argument("--solo-coverage", action="store_true", help="Separately count human text matching the solo rule")
    cli.add_argument("--review", action="store_true", help="Show selected local turns on stderr. Do not export.")
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.seeds < 1:
        cli.error("Use a positive seed count")
    if Path(sticker_service.__file__).resolve() != (CODE / "backend/adapters/qq_bot/sticker_service.py").resolve():
        cli.error("The selected code snapshot did not supply the sticker service")
    data = args.data.resolve()
    start = datetime.combine(args.date, args.since, LOCAL)
    end = datetime.combine(args.date, args.until, LOCAL)
    if start >= end:
        cli.error("Use an increasing time range on one local day")
    rows, summary = sample(data, start, end, args.trace_only)
    report: dict[str, Any] = {"sample": summary}
    if args.compare_switch and args.baseline_root:
        cli.error("Choose a checkout or a switch for the baseline")
    if args.compare_switch:
        prior = offline(FileSystemAssetProvider(
            CODE, pipeline_overrides={"stickers": {"group_expression_enabled": False}},
        ), data)
        report["baseline"] = asyncio.run(evaluate(rows, prior, args.seeds))
        if args.solo_coverage:
            report["baseline"]["solo_coverage"] = solo_coverage(rows, prior, start, end)
            report["baseline"]["standalone_probe"] = asyncio.run(standalone_probe(rows, prior, start, end, args.seeds))
    if args.baseline_root:
        if not (args.baseline_root / "backend/adapters/qq_bot/sticker_service.py").is_file():
            cli.error("Supply a trusted local snapshot containing the baseline service")
        cmd = [sys.executable, "-P", "-B", str(Path(__file__).resolve()), "--worker",
               "--data", str(data), "--date", args.date.isoformat(), "--since", args.since.isoformat(),
               "--until", args.until.isoformat(),
               "--seeds", str(args.seeds)]
        if args.trace_only:
            cmd.append("--trace-only")
        if args.solo_coverage:
            cmd.append("--solo-coverage")
        proc = subprocess.run(cmd, cwd=args.baseline_root, capture_output=True, check=True)
        baseline = json.loads(proc.stdout)
        if baseline["sample"] != summary:
            raise RuntimeError("Sample changed during replay")
        report["baseline"] = baseline["current"]
    service = offline(FileSystemAssetProvider(CODE), data)
    report["current"] = asyncio.run(evaluate(rows, service, args.seeds, args.review))
    if args.solo_coverage:
        report["current"]["solo_coverage"] = solo_coverage(rows, service, start, end)
        report["current"]["standalone_probe"] = asyncio.run(standalone_probe(rows, service, start, end, args.seeds))
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
