"""Offline QQ banter A/B. Run python -m evals.replay_qq_banter --db data/agent.db.

Only the first surviving public prefix is used per untraced human-labelled message.
The SQLite archive is opened read-only. Output is restricted to times, counts,
pack motive keys and flags. No external service or QQ credentials are used.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from collections import Counter, deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer1_perception.group_motives import select_everyday
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.config import UnderstandingConfig
from backend.engine.shared.models import GroupMessageItem

from evals.qq_peer_observation import peer_observation
from evals.replay_qq_everyday import SILENT, Model, Probe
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
    visible,
)

CUTOFF = datetime.fromisoformat(f"{DAY}T13:35:00+08:00")
ROLL = 0.9999
PROPOSALS = {
    "react": {**SILENT, "participation": "react", "social_hold": ""},
    "uncertain": {**SILENT, "social_hold": "uncertain"},
}
ARMS = ("off", "on")


@dataclass(repr=False)
class Sample:
    at: datetime
    item: GroupMessageItem
    prior: list[GroupMessageItem]

    @property
    def quoted(self) -> bool:
        return bool(self.item.reply_to_message_id or self.item.reply_to_speaker or "（引用：" in self.item.content)


def samples(rows: list[dict[str, Any]]) -> dict[str, Sample]:
    """Match screen_untraced's population. Never merge later history into a prefix."""
    seen = {r["group"]["trigger_message_id"] for r in rows}
    result = {}
    for row in sorted(rows, key=lambda r: r["at"]):
        history = visible(row)
        for item in history:
            key = item.message_id
            if (
                key in seen or not key.startswith("ROBOT1.") or item.source != "live"
                or item.is_self or item.is_bot or not item.speaker_id or not item.content.strip()
            ):
                continue
            seen.add(key)
            at = datetime.fromisoformat(item.timestamp).astimezone(LOCAL)
            result[key] = Sample(at, item, [m for m in history if datetime.fromisoformat(m.timestamp) < at])
    return result


def local_motive(sample: Sample, assets: FileSystemAssetProvider) -> str:
    if sample.quoted:
        return ""
    return select_everyday(
        sample.item.content, sample.prior, assets.get_conversation_profile(QQBotConfig().default_character_id),
        assets.get_config(), target="unknown", now=sample.at, speaker_id=sample.item.speaker_id,
    )


async def trial(
    sample: Sample, assets: FileSystemAssetProvider, vote: str, folder: str,
) -> tuple[str, bool, bool]:
    """Read actual bridge selection separately from the later model and the terminal sink."""
    model, sink = Model(Probe(vote, proposal=PROPOSALS[vote], roll=ROLL)), Sink(False)
    row = {
        "at": sample.at, "text": sample.item.content,
        "group": {
            "trigger_message_id": sample.item.message_id, "speaker_id": sample.item.speaker_id,
            "recent_messages": sample.prior, "mentioned_bot": False,
        },
    }
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    engine = TurnOrchestrator(assets=assets, store=store, llm_client=model)
    bridge = QQBotBridge(
        config=QQBotConfig(
            bindings_file="", aliases_file="", runtime_settings_file="", sticker_dir=folder,
            random_reply_enabled=True, vision_enabled=False, send_bubbles_separately=False,
        ),
        assets=assets, store=store, sender=sink, orchestrator=engine, rng=lambda: ROLL,
    )
    try:
        bridge.set_bot_identity("self")
        bridge.stickers.roll = lambda: ROLL
        msg, recent = inputs(Case(id="probe", text="", expect=None), datetime.now(UTC), row)
        # Retain evidence of a quote without inventing an author or leaking an original ID.
        if sample.quoted:
            msg.ref_msg_idx = "reference"
        for prior, copy in zip(sample.prior, recent, strict=True):
            if prior.reply_to_speaker or prior.reply_to_message_id:
                copy.reply_to_message_id = "reference"
        bridge._group_history[ROOM] = deque(recent, maxlen=assets.get_config().pipeline.understanding.history_size)
        await bridge.handle_incoming(msg)
        await bridge.drain_all()
        events = bridge.social.snapshot()
        if len(events) != 1 or any(r["kind"] == "error" for r in bridge.telemetry.get_snapshot()["records"]):
            raise RuntimeError("Offline bridge did not complete one decision")
        event = events[0]
        selected = event["priority"] and event["selected"] and event["reason"] == "everyday"
        key = event["motive"] if selected else ""
        read = model.reads == 1 and event["understanding"] == "ok"
        if vote == "uncertain":
            held = read and event["participation"] == "silent" and event["social_hold"] == "uncertain"
            return key, read, bool(held and not model.generated and not sink.actions)
        sent = read and event["participation"] == "react" and model.generated == 1 and sink.actions == ["text"]
        return key, read, bool(sent)
    finally:
        await bridge.shutdown()
        await engine.shutdown()
        await store.close()


async def compare(sample: Sample, assets: FileSystemAssetProvider, folder: str) -> tuple[str, list[str]]:
    key = local_motive(sample, assets)
    flags = ["local"] if key else []
    react, read, sent = await trial(sample, assets, "react", folder)
    uncertain, reread, held = await trial(sample, assets, "uncertain", folder)
    if react != uncertain or (key and react and key != react):
        raise RuntimeError("Inconsistent local or bridge priority across proposals")
    if react:
        flags.append("priority")
        if read and reread:
            flags.append("read_both")
        if sent:
            flags.append("react_sent")
        if held:
            flags.append("uncertain_silent")
    return key or react, flags


def estimate_quota(times: list[datetime], opt: UnderstandingConfig) -> dict[str, Any]:
    """Assume each isolated priority opportunity is approved and delivered immediately."""
    sent: deque[datetime] = deque()
    blocked = []
    for when in sorted(times):
        while sent and (when - sent[0]).total_seconds() >= opt.quota_window:
            sent.popleft()
        if len(sent) >= opt.quota_limit:
            reason = "quota"
        elif sent and (when - sent[-1]).total_seconds() < opt.cooldown_seconds:
            reason = "cooldown"
        elif len(sent) >= opt.social_candidate_limit:
            reason = "priority_cap"
        elif len(sent) >= opt.everyday_candidate_limit:
            reason = "everyday_cap"
        else:
            sent.append(when)
            continue
        blocked.append({"at": when.astimezone(LOCAL).strftime("%H:%M:%S"), "reason": reason})
    return {"allowed": len(times) - len(blocked), "blocked": blocked}


def summarize(
    rows: list[dict[str, Any]], group: dict[str, Sample], results: dict[str, dict[str, tuple[str, list[str]]]],
    options: dict[str, UnderstandingConfig],
) -> dict[str, Any]:
    # Identity inferred from other rows is only an after-the-fact sensitivity check.
    peers = {m.speaker_id for r in rows for m in visible(r) if m.is_bot and not m.is_self}
    excluded = {key for key, s in group.items() if s.item.speaker_id in peers}

    def totals(keys: set[str]) -> dict[str, Any]:
        counts: dict[str, Any] = {"n": len(keys)}
        for arm in ARMS:
            flags = Counter(f for key in keys for f in results[key][arm][1])
            counts[arm] = {name: flags[name] for name in (
                "local", "priority", "read_both", "react_sent", "uncertain_silent",
            )}
            times = [group[key].at for key in keys if "priority" in results[key][arm][1]]
            counts[arm]["quota_estimate"] = estimate_quota(times, options[arm])
        return counts

    return {
        "snapshots": len(rows), "last_trigger": rows[-1]["at"].astimezone(LOCAL).strftime("%H:%M:%S"),
        "as_labelled": totals(set(group)), "also_labelled_bot": len(excluded),
        "excluding_possible_bots": totals(set(group) - excluded),
    }


async def replay_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = sorted(rows, key=lambda r: r["at"])
    scopes = {r["group"].get("group_scope") for r in rows}
    if len(scopes) != 1 or not all(scopes) or any(
        r["at"].astimezone(LOCAL).date() != CUTOFF.date()
        or r["group"].get("mode") != "group" or r["group"].get("simulated")
        or not r["group"]["trigger_message_id"].startswith("ROBOT1.") for r in rows
    ):
        raise ValueError("Expected one live QQ group on the replay day")
    frozen = [r for r in rows if r["at"] < CUTOFF]
    if not frozen:
        raise ValueError("Missing original snapshot window")
    original, today = samples(frozen), samples(rows)
    assets = {
        arm: FileSystemAssetProvider(ROOT, pipeline_overrides={"understanding": {"group_banter_enabled": arm == "on"}})
        for arm in ARMS
    }
    options = {arm: a.get_config().pipeline.understanding for arm, a in assets.items()}
    flags = {arm: {"group_banter_enabled": opt.group_banter_enabled, "group_everyday_enabled": opt.group_everyday_enabled}
             for arm, opt in options.items()}
    if not all(opts["group_banter_enabled"] == (arm == "on") for arm, opts in flags.items()):
        raise RuntimeError("Banter overrides were not applied")
    results: dict[str, dict[str, tuple[str, list[str]]]] = {}
    hits = []
    with tempfile.TemporaryDirectory(prefix="qq-banter-") as folder:
        for key, sample in sorted((today | original).items(), key=lambda kv: kv[1].at):
            pair = {arm: await compare(sample, assets[arm], folder) for arm in ARMS}
            results[key] = pair
            if any(motive for motive, _ in pair.values()):
                hits.append({
                    "at": sample.at.strftime("%H:%M:%S"), "original": key in original,
                    "today": key in today,
                    **{arm: {"motive": motive, "flags": steps} for arm, (motive, steps) in pair.items()},
                })
    opt = options["on"]
    return {
        "day": DAY, "utc_offset": "+08:00", "original_before": "13:35:00", "flags": flags,
        "simulated": True, "roll": ROLL, "reader": PROPOSALS,
        "quota_assumptions": {
            "policy": "Estimate only. Every eligible priority is approved and sent immediately. No other traffic.",
            "cooldown_seconds": opt.cooldown_seconds, "window_seconds": opt.quota_window,
            "total": opt.quota_limit, "priority": opt.social_candidate_limit, "everyday": opt.everyday_candidate_limit,
        },
        "limits": (
            "Independent first-visible prefixes only. Missing @, quote and attachment metadata cannot be "
            "reconstructed. Assume no direct mention and treat surviving quotes as directed elsewhere. "
            "No live quotas, model preferences, send rates or reply quality inferred. Counts concern only "
            "everyday priority. Same-day bot labels are applied only to the separate exclusion totals."
        ),
        "original": summarize(frozen, original, results, options), "today": summarize(rows, today, results, options),
        "peer": peer_observation(rows),
        "hits": hits,
    }


async def replay(db: Path) -> dict[str, Any]:
    base = originals(db, [case for case in cases() if case.at])
    rows = base + later_inputs(db, base)
    frozen = [r for r in rows if r["at"] < CUTOFF]
    if len(frozen) != 17 or frozen[-1]["at"].strftime("%H:%M:%S") != "13:34:53" or len(samples(frozen)) != 92:
        raise ValueError("Archive does not reproduce the original 17 snapshots / 92 untraced messages")
    return await replay_rows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path, help="Read-only SQLite trace archive")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(replay(args.db)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
