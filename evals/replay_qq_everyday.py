"""Controlled QQ everyday admission A/B. Both arms use synthetic model output and a local sink.

Run with python -m evals.replay_qq_everyday, optionally --db data/agent.db --snapshot.
Only --snapshot reads the local QQ console. No original text or platform IDs are reported.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from collections import Counter, deque
from collections.abc import AsyncIterator
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer1_perception.group_motives import select_everyday
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import LlmChunk

from evals.replay_qq_social import (
    DAY,
    LOCAL,
    ROOM,
    ROOT,
    Case,
    Sink,
    cases,
    inputs,
    later_inputs,
    originals,
    redact,
    visible,
)

SNACK = "来个刚出炉的菠萝包"
SILENT = dict(intent="chat", confidence="medium", target="room", participation="silent")
FOLLOW = dict(intent="followup", confidence="high", target="self", participation="react", links=[1])


@dataclass(frozen=True)
class Probe:
    label: str
    text: str = SNACK
    roll: float = 0.0
    proposal: dict[str, Any] = field(default_factory=lambda: dict(SILENT))
    recent: tuple[tuple[int, str, str], ...] = ()
    quote: int | None = None
    mention: bool = False
    timeout: bool = False
    resume: bool = False
    other: bool = False
    bot: bool = False


def controls() -> list[Probe]:
    """Fixed proposals for both arms. Labels never drive the bridge or model."""
    offer = Probe("legacy")
    no_choice = {k: v for k, v in SILENT.items() if k != "participation"}
    return [
        offer, replace(offer, label="late_sampling", roll=0.9999),
        Probe("no_invite", proposal={**SILENT, "social_hold": "no_invite"}),
        Probe("preference", "抹茶还是草莓，好难选", proposal={**SILENT, "speech_act": "opinion"}),
        Probe("expense", "奶茶又涨价了", proposal={**SILENT, "confidence": "high"}),
        Probe("surprise", "说好再来一局，结果玩到了天亮"),
        Probe("empty_hold", proposal={**SILENT, "social_hold": ""}),
        *[Probe(hold, proposal={**SILENT, "social_hold": hold}) for hold in
          ("directed", "sensitive", "closed", "repeat", "no_value", "uncertain")],
        Probe("other", proposal={**SILENT, "target": "other"}),
        Probe("low", proposal={**SILENT, "confidence": "low"}),
        Probe("needs_facts", proposal={**SILENT, "knowledge_gap": True}),
        Probe("unclear_target", proposal={**SILENT, "target": "unknown"}),
        Probe("no_vote", proposal=no_choice),
        Probe("clarifying", proposal={**SILENT, "speech_act": "clarify"}),
        Probe("linked", proposal={**SILENT, "links": [0]}, recent=((6, "b", "刚起床"),)),
        Probe("invalid_link", proposal={**SILENT, "links": [3]}),
        Probe("timeout", timeout=True),
        Probe("busy_floor", recent=((8, "b", "早饭要吃什么呀？"),)),
        Probe("quote_other", recent=((10, "b", "一起带点点心？"),), quote=0),
        Probe("bot_author", bot=True),
        Probe("mentioned", mention=True, roll=0.9999),
        Probe("other_question", "你来准备个欢迎新人的贴纸吧", recent=(
            (24, "peer", "新人来了要不要准备个欢迎仪式？"), (2, "b", "今天真冷"),
        )),
        Probe("public_invite", "各位怎么欢迎新同学呀？", 0.9999, {**SILENT, "participation": "react"}),
        Probe("resume", "试过了", 0.9999, FOLLOW, resume=True),
        Probe("another_member", "试过了", 0.9999, FOLLOW, resume=True, other=True),
        # Paraphrases of two unaddressed fragments visible only through subsequent history.
        Probe("background_statement", "她本来就是本地人呀"),
        Probe("punctuation", "……"),
    ]


class Model:
    """Only deterministic in-process calls. No network, search backend or embeddings."""

    def __init__(self, probe: Probe) -> None:
        self.probe = probe
        self.warming = False
        self.reads = 0
        self.generated = 0
        self.everyday = False

    async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        if self.warming:
            return json.dumps({**SILENT, "target": "self", "participation": "react"}), {}
        self.reads += 1
        self.everyday = bool(json.loads(kwargs["messages"][-1]["content"]).get("everyday"))
        if self.probe.timeout:
            raise TimeoutError
        return json.dumps(self.probe.proposal), {}

    async def stream_chat(self, **kwargs: Any) -> AsyncIterator[LlmChunk]:
        if not self.warming:
            self.generated += 1
        response = "先试试第一种，怎么样？" if self.warming else "我也想来凑个热闹。"
        yield LlmChunk(delta="[expr:happy]" + response)

    async def complete_text(self, **kwargs: Any) -> str:
        return ""

    async def complete_json(self, **kwargs: Any) -> str:
        return "{}"


async def run_arm(
    probe: Probe, assets: FileSystemAssetProvider, row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model, sink = Model(probe), Sink(False)
    template = Case(
        id="probe", text=probe.text, at_me=probe.mention, quote=probe.quote, expect=None,
        history=list(probe.recent), other_speaker=probe.other,
    )
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    engine = TurnOrchestrator(assets=assets, store=store, llm_client=model)
    with tempfile.TemporaryDirectory(prefix="qq-everyday-") as folder:
        bridge = QQBotBridge(
            config=QQBotConfig(
                bindings_file="", aliases_file="", runtime_settings_file="", sticker_dir=folder,
                random_reply_enabled=True, vision_enabled=False, send_bubbles_separately=False,
            ),
            assets=assets, store=store, sender=sink, orchestrator=engine, rng=lambda: probe.roll,
        )
        try:
            bridge.set_bot_identity("self")
            bridge.stickers.roll = lambda: 0.9999
            msg, recent = inputs(template, datetime.now(UTC), row)
            msg.author_is_bot = probe.bot
            bridge._group_history[ROOM] = deque(recent, maxlen=assets.get_config().pipeline.understanding.history_size)
            if probe.resume:
                model.warming = True
                for actor, text, direct in (("a", "两种动作怎么挑？", True), ("b", "风停了", False)):
                    await bridge.handle_incoming(QQIncomingMessage(
                        channel_type="group", member_openid=actor, group_openid=ROOM,
                        msg_id="prior-" + actor, content=text, mentioned=direct,
                    ))
                    await bridge.drain_all()
                if sink.actions != ["text"]:
                    raise AssertionError("Missing simulated delivery before continuation")
                model.warming = False
                sink.actions.clear()
                msg.received_at = datetime.now(UTC)
            before = len(bridge.social.snapshot())
            await bridge.handle_incoming(msg)
            await bridge.drain_all()
            events = bridge.social.snapshot()[before:]
            if len(events) != 1 or any(
                r["kind"] == "error" for r in bridge.telemetry.get_snapshot()["records"]
            ):
                raise AssertionError(f"{probe.label}: missing decision or worker failure")
            event = events[0]
            return {
                "route": event["reason"], "reason": event["detail"], "target": event["target"],
                "priority": event["priority"], "motive": event["motive"],
                "reader_calls": model.reads, "everyday_hint": model.everyday,
                "generation_calls": model.generated, "mode": event["participation"],
                "verdict": event["verdict"], "understanding": event["understanding"],
                "simulated_sends": sink.actions.copy(),
            }
        finally:
            await bridge.shutdown()
            await engine.shutdown()
            await store.close()


def screen_untraced(rows: list[dict[str, Any]], assets: FileSystemAssetProvider) -> dict[str, Any]:
    """Screen earlier human remarks once, using only the prefix in the first surviving snapshot.

    This measures local motive eligibility only. Missing mention and attachment metadata
    prevents reconstructing the full inbound event or inferring a real room response rate.
    """
    cfg = assets.get_config()
    profile = assets.get_conversation_profile(QQBotConfig().default_character_id)
    seen = {row["group"]["trigger_message_id"] for row in rows}
    motives: Counter[str] = Counter()
    count = short = 0
    for row in sorted(rows, key=lambda r: r["at"]):
        history = visible(row)
        for item in history:
            if (item.message_id in seen or not item.message_id.startswith("ROBOT1.")
                    or item.is_self or item.is_bot or item.source != "live"
                    or not item.speaker_id or not item.content.strip()):
                continue
            seen.add(item.message_id)
            count += 1
            short += int(len(item.content.strip()) <= cfg.pipeline.understanding.everyday_max_chars)
            if item.reply_to_message_id or item.reply_to_speaker:
                continue
            now = datetime.fromisoformat(item.timestamp)
            earlier = [m for m in history if datetime.fromisoformat(m.timestamp) < now]
            key = select_everyday(item.content, earlier, profile, cfg, target="unknown",
                                  now=now, speaker_id=item.speaker_id)
            if key:
                motives[key] += 1
    return {"screened": count, "within_length": short, "nominated": motives.total(), "motives": dict(motives)}


def prior_window(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Reconstruct a second, retrospective scenario from the first surviving public prefix.

    Probe selection uses one local second. No response, later tail, or later model decision
    enters this input. The original bridge window and @ metadata are not recoverable here.
    """
    candidates: dict[str, dict[str, Any]] = {}
    for row in sorted(rows, key=lambda r: r["at"]):
        history = visible(row)
        for item in history:
            when = datetime.fromisoformat(item.timestamp).astimezone(LOCAL)
            if (
                when.strftime("%Y-%m-%d %H:%M:%S") != f"{DAY} 13:26:51"
                or item.is_self or item.is_bot or item.source != "live"
                or not item.message_id.startswith("ROBOT1.") or not item.speaker_id
                or item.reply_to_message_id or item.reply_to_speaker or not item.content
            ):
                continue
            candidates.setdefault(item.message_id, {
                "at": when, "text": item.content, "group": {
                    "trigger_message_id": item.message_id, "speaker_id": item.speaker_id,
                    "mentioned_bot": False,
                    "recent_messages": [
                        m.model_dump() for m in history if datetime.fromisoformat(m.timestamp) < when
                    ],
                },
            })
    return next(iter(candidates.values())) if len(candidates) == 1 else None


def align(snapshot: dict[str, Any], scope: str, expected: str = "") -> tuple[dict[str, Any], str]:
    """Only accept one skipped event in the exact local slot. Audits have no room identifier."""
    hits = [
        r for r in snapshot["records"] if r["channel_type"] == "group" and r["group_openid"] == scope
        and datetime.fromisoformat(r["timestamp"]).astimezone(LOCAL).strftime("%Y-%m-%d %H:%M:%S")
        == f"{DAY} 13:26:52"
        and not r.get("simulated") and not r["reply_sent"] and not r["trace_id"] and r["kind"] == "reply"
        and r["msg_id"].startswith("ROBOT1.") and not r["reply_segments_count"]
        and (not expected or r["msg_id"] == expected)
    ]
    if len(hits) != 1:
        return {"source": "not_retained"}, ""
    record, = hits
    stamp = datetime.fromisoformat(record["timestamp"])
    nearby = [
        e for e in snapshot["extra"]["v60"]["recent_decisions"]
        if not e["simulated"] and 0 <= (stamp - datetime.fromisoformat(e["at"])).total_seconds() < 3
    ]
    summary: dict[str, Any] = {
        "source": "console", "at": "13:26:52",
        "segments": record["reply_segments_count"], "trace": bool(record["trace_id"]),
        "matched_archived_event": bool(expected),
    }
    allowed: dict[str, set[Any]] = {
        "status": {"skipped", "sent", "failed", "unknown", "selected"},
        "detail": {"skipped:social", "skipped:other_thread", "skipped:no_motive", "delivered"},
        "target": {"self", "other", "room", "unknown"}, "model_target": {"self", "other", "room", "unknown"},
        "participation": {"react", "silent", "engage"}, "selected": {True, False}, "generated": {True, False},
    }
    if len(nearby) == 1:
        summary["time_match_only"] = {
            k: nearby[0][k] for k, values in allowed.items() if nearby[0].get(k) in values
        }
    return summary, redact(record["user_input"].splitlines()[0])


def read_local(scope: str, expected: str = "") -> tuple[dict[str, Any], str]:
    try:
        with closing(HTTPConnection("127.0.0.1", 8088, timeout=3)) as conn:
            conn.request("GET", "/api/qq/snapshot")
            response = conn.getresponse()
            if response.status == 200:
                return align(json.load(response), scope, expected)
    except (OSError, ValueError, HTTPException, KeyError, IndexError, TypeError):
        pass
    return {"source": "unavailable"}, ""


async def replay(db: Path | None = None, snapshot: bool = False) -> dict[str, Any]:
    if snapshot and db is None:
        raise ValueError("--snapshot requires --db to identify the same group")
    assets = {
        arm: FileSystemAssetProvider(
            ROOT, pipeline_overrides={"understanding": {"group_everyday_enabled": enabled}},
        )
        for arm, enabled in (("off", False), ("on", True))
    }

    async def compare(probe: Probe, row: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"case": probe.label, "fixed_roll": probe.roll,
                "fixed_reader": "timeout" if probe.timeout else probe.proposal,
                **{arm: await run_arm(probe, pack, row) for arm, pack in assets.items()}}

    report: dict[str, Any] = {
        "simulated": True, "arms": "same code, only group_everyday_enabled changes",
        "limits": (
            "Independent fixtures, mock generation and delivery. Fixed reader proposals and draws. "
            "Console alignment uses an empty prior window. Historical rows use earlier visible text "
            "and a self/react proposal without attachments. No original confidence, prior room "
            "window for the skipped input, live quotas or reply quality inferred."
        ),
        "observed": {"source": "not_requested"}, "aligned_assumptions": [],
        "historical": [], "controls": [], "retrospective": None, "untraced_motive_screen": None,
    }
    if db:
        base = originals(db, [c for c in cases() if c.at])
        if any(
            row["group"].get("mode") != "group" or row["group"].get("simulated")
            or not row["group"]["trigger_message_id"].startswith("ROBOT1.") for row in base
        ):
            raise ValueError("Expected live QQ group inputs")
        local = base + later_inputs(db, base)
        report["untraced_motive_screen"] = screen_untraced(local, assets["on"])
        prefix = prior_window(local)
        proposals = (
            ("no_stated_reason", SILENT),
            ("specific_hold", {**SILENT, "social_hold": "uncertain"}),
        )
        if prefix:
            previous = visible(prefix)
            report["retrospective"] = {
                "source": "later public snapshot, strictly earlier rows only, assumed unmentioned",
                "received": prefix["at"].strftime("%H:%M:%S"), "history": len(previous),
                "prior_gap_seconds": round(
                    (prefix["at"] - datetime.fromisoformat(previous[-1].timestamp)).total_seconds(), 2
                ) if previous else None,
                "assumptions": [
                    await compare(Probe(label, proposal=plan), prefix) for label, plan in proposals
                ],
            }
        if snapshot:
            observed, text = read_local(
                base[0]["group"]["group_scope"], prefix["group"]["trigger_message_id"] if prefix else "",
            )
            report["observed"] = observed
            if text:
                # No recorded trigger snapshot. Hold the history empty and model proposal fixed.
                for label, plan in proposals:
                    report["aligned_assumptions"].append(await compare(Probe(label, text, proposal=plan)))
        for index, row in enumerate(local):
            when = row["at"].strftime("%H:%M:%S")
            probe = Probe(f"t{index + 1}", proposal={**SILENT, "target": "self", "participation": "react"})
            pair = await compare(probe, row)
            report["historical"].append({
                "at": when, "addressed": row["group"]["mentioned_bot"], "history": len(visible(row)),
                "off": pair["off"]["simulated_sends"], "on": pair["on"]["simulated_sends"],
                "route": pair["on"]["route"], "simulated": True,
            })
    pairs = [await compare(p) for p in controls()]
    report["controls"] = pairs
    report["control_counts"] = {
        "total": len(pairs),
        "nominated": sum(pair["on"]["route"] == "everyday" for pair in pairs),
        "new_simulated_sends": sum(
            bool(pair["on"]["simulated_sends"]) and not pair["off"]["simulated_sends"] for pair in pairs
        ),
        "lost_simulated_sends": sum(
            bool(pair["off"]["simulated_sends"]) and not pair["on"]["simulated_sends"] for pair in pairs
        ),
    }
    report["historical_counts"] = dict(Counter(
        "addressed" if item["addressed"] else "ambient" for item in report["historical"]
    ))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--snapshot", action="store_true", help="Read only the local QQ snapshot")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(replay(args.db, args.snapshot)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
