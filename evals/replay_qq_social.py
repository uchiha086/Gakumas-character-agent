"""Replay anonymized QQ social decisions offline. No real sender, LLM, web or vision clients."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sqlite3
import tempfile
from collections import Counter, defaultdict, deque
from collections.abc import AsyncIterator, Callable
from contextlib import closing
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from unittest.mock import Mock

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.qq_bot.sticker_policy import Quotas
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer1_perception.group_address import decide_participation, group_notes
from backend.engine.layer1_perception.group_motives import motive_cue
from backend.engine.layer1_perception.pre_gate import PreGate
from backend.engine.layer4_post_gate.group_clarify import clarification_issue, clarify_required
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    ConversationProfile,
    ConversationUnderstanding,
    GroupMessageItem,
    RetrievalPlan,
    StreamEvent,
    TopicContext,
)
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "evals/datasets/qq_social_today.jsonl"
LOCAL = timezone(timedelta(hours=8))
DAY = "2026-12-27"
ROOM = "fixture"


class Case(BaseModel, extra="forbid"):
    id: str
    at: str = ""
    text: str
    at_me: bool = True
    history: list[tuple[int, str, str]] = Field(default_factory=list)
    quote: int | None = None
    plan: Literal["clarify", "chat"] = "chat"
    draft: str = ""
    supported: bool = False
    fail_upload: bool = False
    prior_picture: bool = False
    warmup: bool = False
    other_speaker: bool = False
    expect: Literal["text", "skip", "picture", "feedback"] | None
    target: str = ""
    motive: bool = False
    clarify: bool | None = None
    block: bool | None = None


def cases() -> list[Case]:
    rows = [Case.model_validate_json(s) for s in FIXTURES.read_text(encoding="utf-8").splitlines()]
    if [c.id for c in rows] != [f"{i:02}{v}" for i in range(1, 9) for v in "abcd"]:
        raise ValueError("Expected one base and three controls per scenario")
    if len({c.at for c in rows if c.at}) != 8 or any(c.expect is None for c in rows):
        raise ValueError("Missing base scenarios")
    return rows


def originals(db: Path, base: list[Case]) -> list[dict[str, Any]]:
    """Read input fields only. Require a unique room and one event for every timestamp."""
    by_room: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    times = {c.at for c in base}
    query = """
        SELECT json_extract(trace_json, '$.timestamp'),
               json_extract(trace_json, '$.group_context'),
               json_extract(trace_json, '$.user_input'),
               json_extract(trace_json, '$.rag_retrieval.retrieval_status.understanding.intent'),
               json_extract(trace_json, '$.rag_retrieval.retrieval_status.understanding.confidence')
        FROM turn_traces WHERE session_id GLOB 'qq_grp_*' AND aborted=0
        AND coalesce(json_extract(trace_json,'$.dry_run'),0)=0
        AND date(json_extract(trace_json,'$.timestamp'),'+8 hours')=?
    """
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for raw, context, text, intent, confidence in conn.execute(query, (DAY,)):
            at = datetime.fromisoformat(raw).astimezone(LOCAL)
            slot = at.strftime("%H:%M:%S")
            if slot not in times or not context:
                continue
            group = json.loads(context)
            if group.get("group_scope") and group.get("trigger_message_id"):
                by_room[group["group_scope"]][slot].append(
                    dict(at=at, group=group, text=text.splitlines()[0], intent=intent, confidence=confidence)
                )
    rooms = [room for room in by_room.values() if room.keys() == times]
    if len(rooms) != 1 or any(len(events) != 1 for events in rooms[0].values()):
        raise ValueError("Incomplete or ambiguous local sample, refusing to mix groups or dates")
    rows = [rooms[0][s][0] for s in sorted(times)]
    if len({r["group"]["trigger_message_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate triggers in local sample")
    return rows


def later_inputs(db: Path, baseline: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Observe subsequent official QQ events without using them in the frozen baseline."""
    last = baseline[-1]
    seen = {r["group"]["trigger_message_id"] for r in baseline}
    query = """
        SELECT json_extract(trace_json, '$.timestamp'),
               json_extract(trace_json, '$.group_context'),
               json_extract(trace_json, '$.user_input')
        FROM turn_traces WHERE session_id GLOB 'qq_grp_*' AND aborted=0
        AND coalesce(json_extract(trace_json,'$.dry_run'),0)=0
        AND coalesce(json_extract(trace_json,'$.simulated'),0)=0
        AND json_extract(trace_json,'$.group_context.mode')='group'
        AND json_extract(trace_json,'$.group_context.group_scope')=?
        AND json_extract(trace_json,'$.group_context.trigger_message_id') GLOB 'ROBOT1.*'
        AND date(json_extract(trace_json,'$.timestamp'),'+8 hours')=?
        ORDER BY julianday(json_extract(trace_json,'$.timestamp')), rowid
    """
    rows = []
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for raw, context, text in conn.execute(query, (last["group"]["group_scope"], DAY)):
            at = datetime.fromisoformat(raw).astimezone(LOCAL)
            if at <= last["at"] or at.date() != last["at"].date():
                continue
            group = json.loads(context)
            trigger = group["trigger_message_id"]
            if trigger in seen or group.get("simulated"):
                continue
            seen.add(trigger)
            rows.append(dict(at=at, group=group, text=text.partition("\n")[0]))
    return rows


def visible(row: dict[str, Any]) -> list[GroupMessageItem]:
    """Never repair a sparse snapshot with information from a later call."""
    items: dict[tuple[str, str], GroupMessageItem] = {}
    group = row["group"]
    for raw in group["recent_messages"]:
        msg = GroupMessageItem.model_validate(raw)
        if not msg.timestamp or not msg.message_id or msg.source == "backfill":
            continue
        when = datetime.fromisoformat(msg.timestamp).astimezone(LOCAL)
        if when.date() != row["at"].date() or when >= row["at"]:
            continue
        if msg.message_id == group["trigger_message_id"]:
            continue
        # The legacy adapter used the same id for the trigger and the bot's answer.
        items.setdefault((msg.speaker_id, msg.message_id), msg)
    return sorted(items.values(), key=lambda m: datetime.fromisoformat(m.timestamp))


def redact(text: str) -> str:
    return re.sub(r"https?://\S+|<@[^>]*>|[a-zA-Z0-9_-]{20,}", "…", text)


def inputs(
    case: Case, now: datetime, row: dict[str, Any] | None
) -> tuple[QQIncomingMessage, list[GroupMessageItem]]:
    """Shift intervals into the local TTL window. Use only synthetic transport identifiers."""
    quote, author = "", ""
    recent: list[GroupMessageItem] = []
    if row:
        group = row["group"]
        question, mention = redact(row["text"]), group["mentioned_bot"]
        aliases = {group["speaker_id"]: "a"}
        for m in visible(row):
            person = "self" if m.is_self else aliases.setdefault(m.speaker_id, f"p{len(aliases)}")
            age = row["at"] - datetime.fromisoformat(m.timestamp)
            recent.append(GroupMessageItem(
                speaker_id=person, speaker_name=person, timestamp=(now - age).isoformat(),
                content=redact(m.content), message_id=f"m{len(recent)}", is_bot=m.is_bot,
                authored_by_self=m.is_self, source="delivered" if m.is_self else "live",
            ))
        quote = redact(group.get("reply_to_excerpt", ""))
        author = "self" if group.get("reply_to_is_bot") else "peer"
    else:
        question, mention = case.text, case.at_me
        for seconds, actor, body in case.history:
            recent.append(GroupMessageItem(
                speaker_id=actor, speaker_name=actor, timestamp=(now - timedelta(seconds=seconds)).isoformat(),
                content=body, message_id=f"m{len(recent)}", is_bot=actor in ("self", "peer"),
                authored_by_self=actor == "self", source="delivered" if actor == "self" else "live",
            ))
        if case.quote is not None:
            source = recent[case.quote]
            quote, author = source.content, source.speaker_id
    msg = QQIncomingMessage(
        channel_type="group", group_openid=ROOM, member_openid="c" if case.other_speaker else "a",
        content=question, received_at=now, msg_id=case.id, mentioned=mention,
    )
    if quote:
        msg.message_type = 103
        msg.ref_msg_idx = "ref"
        msg.msg_elements = [{"author": {"id": author}, "content": quote}]
    return msg, recent


class Sink:
    """Terminal substitutes for every transport operation, including native reactions."""

    def __init__(self, fail: bool) -> None:
        self.stickers = self
        self.actions: list[str] = []
        self.fail = fail

    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> str:
        self.actions.append("text")
        return f"sim-{msg.msg_id}-{msg_seq}"

    async def picture(
        self, msg: QQIncomingMessage, data: bytes, seq: int, opt: Any, allowed: Callable[[], bool],
        progress: Callable[[str], None] | None = None,
    ) -> str:
        if not data or not allowed():
            raise AssertionError("invalid sticker")
        if progress and not self.fail:
            progress("uploaded")
            progress("sending")
        self.actions.append("failed" if self.fail else "picture")
        return "upload_failed" if self.fail else "sent"

    async def react(self, *args: Any, **kwargs: Any) -> str:
        self.actions.append("reaction")
        return "sent"


class Stub:
    def __init__(self, cfg: RuntimeConfig, profile: ConversationProfile) -> None:
        self.async_queue = Mock()
        self.cfg = cfg
        self.profile = profile
        self.calls = 0
        self.note_key = ""
        self.preferred: list[int] = []
        self.priority_passed = False

    async def run_turn_stream(self, **kwargs: Any) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        group = kwargs["group_context"]
        now = datetime.now(UTC)
        motive = motive_cue(self.profile, group.social.motive) if group.social else ""
        if group.social and group.social.priority:
            continuation = group.social.reason == "continuation"
            plan = RetrievalPlan(
                target="self" if continuation else "room",
                intent="followup" if continuation else "chat",
                confidence="high", participation="react",
            )
            payload = {"reason": "organic", "should_reply": False}
            if not decide_participation(
                group, payload, ConversationUnderstanding(status="ok", plan=plan),
                True, self.cfg, now, motive=motive,
            ):
                yield StreamEvent(event="reply_skipped", data=payload)
                return
            self.priority_passed = True
        if group.trigger_message_id != "warm" and self.cfg.pipeline.conversation.enabled:
            text = kwargs["user_input"]
            topic = TopicContext()
            notes = group_notes(
                group, text, self.profile, self.cfg, now, topic, motive=motive,
                phatic=PreGate(self.cfg).is_low_info_turn(text, group=True),
            )
            self.preferred = list(topic.preferred)
            # Emit only a public pack key. Neither the prompt nor original text leaves replay.
            self.note_key = next((
                key for key, rule in self.profile.motives.items()
                if any(note.endswith(rule.cue) for note in notes)
            ), "")
        delta = "先试试第一种，怎么样？" if group.trigger_message_id == "warm" else "收到。"
        yield StreamEvent(event="token", data={"delta": delta})


async def run_one(
    case: Case, row: dict[str, Any] | None, assets: FileSystemAssetProvider, directory: str,
    *, first_request: tuple[str, float] = ("来张表情包", 15.0),
) -> dict[str, Any]:
    cfg = assets.get_config()
    profile = assets.get_conversation_profile(QQBotConfig().default_character_id)
    sender, stub = Sink(case.fail_upload), Stub(cfg, profile)
    rolls: list[float] = []

    def sample() -> float:
        rolls.append(0.9999 if case.warmup or case.motive else 0.0)
        return rolls[-1]

    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    bridge = QQBotBridge(
        config=QQBotConfig(
            bindings_file="", aliases_file="", runtime_settings_file="", vision_enabled=False,
            random_reply_enabled=True, sticker_dir=directory, send_bubbles_separately=False,
        ),
        store=store, assets=assets, sender=sender, orchestrator=stub,  # type: ignore[arg-type]
        rng=sample,
    )
    try:
        now = datetime.now(UTC)
        msg, history = inputs(case, now, row)
        bridge.set_bot_identity("self")
        bridge._room_character[ROOM] = bridge.config.default_character_id
        bridge._group_history[ROOM] = deque(history, maxlen=cfg.pipeline.understanding.history_size)
        bridge.stickers.roll = lambda: 0.9999
        if case.warmup:
            await bridge.handle_incoming(QQIncomingMessage(
                channel_type="group", group_openid=ROOM, member_openid="a", msg_id="warm",
                content="这两种动作选哪种？", mentioned=True,
            ))
            await bridge.drain_all()
            if sender.actions != ["text"] or stub.calls != 1:
                raise AssertionError("Warm-up response was not delivered to the test sink")
            bridge.config.random_reply_enabled = False
            await bridge.handle_incoming(QQIncomingMessage(
                channel_type="group", group_openid=ROOM, member_openid="b", msg_id="aside",
                content="今天风挺大", mentioned=False,
            ))
            bridge.config.random_reply_enabled = True
            sender.actions.clear()
            stub.calls = 0
            msg.received_at = datetime.now(UTC)
        if case.prior_picture:
            text, gap = first_request
            clock = [0.0]
            bridge.stickers.quotas = Quotas(lambda: clock[0])
            await bridge.handle_incoming(QQIncomingMessage(
                channel_type="group", group_openid=ROOM, member_openid="a", msg_id="request",
                content=text, mentioned=True, received_at=now - timedelta(seconds=gap),
            ))
            await bridge.drain_all()
            if sender.actions != ["picture"] or stub.calls:
                raise AssertionError("The first request did not send exactly one simulated picture")
            sender.actions.clear()
            clock[0] = gap
        previous_count = len(bridge.social.snapshot())
        history_count = len(bridge._group_history[ROOM])
        rolls.clear()
        await bridge.handle_incoming(msg)
        await bridge.drain_all()
        events = bridge.social.snapshot()[previous_count:]
        decision = events[-1] if events else {}
        action = {
            ((), 0): "skip", (("picture",), 0): "picture", (("text",), 1): "text",
            (("text",), 0): "feedback", (("failed", "text"), 0): "feedback",
        }.get((tuple(sender.actions), stub.calls), "unexpected")
        if case.expect is None:
            # No answer key, success flag or draft score for observations.
            return {
                "at": row["at"].strftime("%H:%M:%S") if row else "",
                "at_me": msg.mentioned, "history": history_count, "action": action,
                "target": decision.get("target"), "reason": decision.get("reason"),
                "status": decision.get("status"), "priority": decision.get("priority"),
                "note_key": stub.note_key, "simulated": True,
            }
        checks = {"action": action == case.expect, "event": len(events) == 1}
        if case.expect in {"text", "picture", "skip"}:
            checks["status"] = decision.get("status") == ("skipped" if case.expect == "skip" else "sent")
        if case.target:
            checks["target"] = decision.get("target") == case.target
        if case.motive:
            checks["motive"] = bool(stub.note_key and stub.note_key == decision.get("motive"))
            checks["opportunity"] = decision.get("reason") == "opportunity" and stub.priority_passed
        if case.warmup and not case.other_speaker:
            checks["linked"] = decision.get("reason") == "continuation" and stub.priority_passed
            checks["preferred"] = stub.preferred[:2] == [1, 0]
        if case.other_speaker:
            checks["no_link"] = not decision.get("priority") and not decision.get("linked")
        if row:
            checks["trigger"] = msg.mentioned == case.at_me
        if case.id == "01a":
            checks["greeting"] = stub.note_key == "welcome"
        if case.prior_picture or case.fail_upload:
            reason = "upload_failed"
            if case.prior_picture:
                # The same speaker can remain on cooldown after the room reopens.
                reason = (
                    "group_cooldown" if first_request[1] < cfg.pipeline.stickers.group_cooldown
                    else "speaker_cooldown"
                )
            checks["feedback"] = any(e["reason"] == reason for e in bridge.stickers.events)
        required = None
        if case.clarify is not None:
            plan = RetrievalPlan(intent=row["intent"] if row else case.plan,
                                 confidence=row["confidence"] if row else "medium")
            required = clarify_required(
                msg.content, msg.msg_elements[0]["content"], plan, cfg.gates,
                supported=case.supported,
            )
            checks["clarify"] = required == case.clarify
            if case.block is not None:
                checks["draft"] = (required and clarification_issue(case.draft, cfg.gates)) == case.block
        return {
            "case": case.id, "action": action, "target": decision.get("target"),
            "status": decision.get("status"), "detail": decision.get("detail"),
            "at_me": msg.mentioned, "motive": bool(decision.get("motive")),
            "reason": decision.get("reason"), "priority": decision.get("priority"),
            "note_key": stub.note_key, "preferred": stub.preferred,
            "priority_passed": stub.priority_passed, "rolls": rolls,
            "clarify": required, "history": history_count,
            "failed": [name for name, ok in checks.items() if not ok],
        }
    finally:
        await bridge.shutdown()
        await store.close()


async def replay(db: Path | None = None) -> dict[str, Any]:
    suite = cases()
    base = [c for c in suite if c.at]
    local = originals(db, base) if db is not None else []
    assets = FileSystemAssetProvider(ROOT)
    sequence: list[dict[str, Any]] = []
    supplemental: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="qq-social-") as temp:
        controls = [await run_one(c, None, assets, temp) for c in suite]
        observed = [await run_one(c, r, assets, temp) for c, r in zip(base, local, strict=True)] if local else []
        if local:
            # Counterfactual: an actual first image replaces the historical textual offer.
            # The second request thus cannot quote that offer; only its text is retained.
            first, followup = local[1:3]
            if first["group"]["speaker_id"] != followup["group"]["speaker_id"]:
                raise ValueError("Cannot merge different speakers in the sticker control")
            gap = (followup["at"] - first["at"]).total_seconds()
            control = next(c for c in suite if c.prior_picture)
            scenario = control.model_copy(update={"text": redact(followup["text"])})
            result = await run_one(
                scenario, None, assets, temp, first_request=(redact(first["text"]), gap)
            )
            sequence.append({**result, "first": "picture", "gap_seconds": round(gap, 3)})
        if db is not None:
            for index, row in enumerate(later_inputs(db, local), 1):
                probe = Case(id=f"supplement-{index}", text="", expect=None)
                supplemental.append(await run_one(probe, row, assets, temp))
    unique = {(m.speaker_id, m.message_id) for row in local for m in visible(row)}
    return {
        "offline": True, "transport": "simulated", "model": "stub",
        "fixtures": controls, "historical": observed, "unique_snapshot_events": len(unique),
        "historical_mentions": sum(r["at_me"] for r in observed),
        "fixture_actions": dict(Counter(r["action"] for r in controls)),
        "historical_actions": dict(Counter(r["action"] for r in observed)),
        "sticker_counterfactual": sequence,
        "supplemental": supplemental,
        "failed": sum(bool(r["failed"]) for r in controls + observed + sequence),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="Optional read-only SQLite archive for 2026-12-27")
    args = parser.parse_args()
    result = asyncio.run(replay(args.db))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(result["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
