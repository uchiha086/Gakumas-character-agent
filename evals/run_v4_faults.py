"""Deterministic offline G4 injection at QQ boundaries. Never starts an SDK client."""
from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.botpy_client import BotpyReplySender
from backend.adapters.qq_bot.bridge import QQBotBridge, _QueuedMessage
from backend.adapters.qq_bot.bridge_delivery import TextDelivery
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.delivery_ledger import event_key
from backend.adapters.qq_bot.group_social import Decision
from backend.adapters.qq_bot.message_content import parse_qq_message
from backend.adapters.qq_bot.session_router import QQIncomingMessage, build_session_id
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.delivery import PendingTurn
from backend.engine.shared.models import GroupContext, OutputBubble, TurnTrace

ROOT = Path(__file__).resolve().parents[1]
FIXED = datetime(2026, 12, 27, 8, tzinfo=UTC)
FIRST = "先听听这一段。"
LAST = "后半段明天再说。"


@dataclass(frozen=True)
class Case:
    n: int
    category: str
    fault: str
    expected: str
    group: bool
    actor: str
    room: str
    original: int = 0


def cases() -> list[Case]:
    plan: list[Case] = []

    def add(category: str, count: int, *modes: tuple[str, str]) -> None:
        for i in range(count):
            mode, expected = modes[i % len(modes)]
            n = len(plan) + 1
            base = plan[i] if mode == "duplicate" else None
            group = bool((i // len(modes)) % 2) if len(modes) > 1 else bool(i % 2)
            if category in ("unknown", "reject"):
                group = i % 2 == 1
                mode = ("first_" if i < 50 else "last_") + modes[(i // 2) % len(modes)][0]
                expected = "partial" if i >= 50 else category
            if category == "rhythm":
                group = True
            actor = ("a", "b", "owner")[i % 3]
            room = ("blue", "green")[(i // 3) % 2]
            if mode == "revoke":
                actor = "owner"
            if mode == "mention":
                actor, room = "a", "burst" + str(i // 5)
            if base:
                group, actor, room = base.group, base.actor, base.room
            plan.append(Case(n, category, mode, expected, group, actor, room, base.n if base else 0))

    add("text", 300, ("single", "complete"), ("double", "complete"))
    add("media", 60, ("image", "complete"), ("quote", "complete"), ("slow", "complete"), ("decode", "complete"))
    for kind in ("picture", "append"):
        add("media", 40, *((kind + "_" + f, "complete" if kind == "append" else result)
                           for f, result in (("ok", "complete"), ("expired", "expired"),
                                             ("upload", "upload_failed"), ("missing", "unknown"))))
    add("queue", 50, ("capacity", "full"))
    add("queue", 50, ("duplicate", "duplicate"))
    add("change", 80, ("reset", "cancelled"), ("switch", "cancelled"),
        ("cancel", "cancelled"), ("revoke", "cancelled"))
    add("reject", 100, ("reject", "reject"))
    add("unknown", 100, ("empty", "unknown"), ("timeout", "unknown"), ("malformed", "unknown"))
    for mode, count, result in (("vision", 10, "interrupted"), ("generation", 10, "interrupted"),
                                ("prepared", 15, "interrupted"), ("dispatched", 15, "unknown"),
                                ("accepted", 15, "partial"), ("committed", 15, "partial")):
        add("restart", count, (mode, result))
    add("filter", 60, ("replace", "complete"), ("moderate", "complete"), ("split", "complete"))
    add("rhythm", 20, ("mention", "complete"))
    add("rhythm", 20, ("echo", "silent"))
    return plan


class Platform:
    def __init__(self) -> None:
        self.fault = ""
        self.sent: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []

    async def post_group_message(self, **kw: Any) -> object:
        self.calls.append(kw)
        if kw.get("media"):
            if self.fault.endswith("_missing"):
                return {}
        else:
            part, _, fault = self.fault.partition("_")
            if kw["msg_seq"] == {"first": 1, "last": 2}.get(part):
                if fault == "timeout":
                    raise TimeoutError
                if fault == "empty":
                    return None
                if fault == "reject":
                    return {"code": 403}
                return {"id": ["bad"]}
        self.sent.append(kw)
        return {"id": f"{kw['msg_id']}-{kw['msg_seq']}"}

    post_c2c_message = post_group_message

    async def describe_many_with_status(self, items: list[Any], **kwargs: Any) -> list[tuple[str, str]]:
        if self.fault == "slow":
            await asyncio.sleep(0.001)
        return [("", "failed") if self.fault == "decode" else ("一只绿色杯子", "skipped") for _ in items]


class Rig:
    def __init__(self, root: Path) -> None:
        self.path = root / "main.sqlite"
        self.assets = FileSystemAssetProvider(ROOT)
        self.cfg = QQBotConfig(
            bindings_file=str(root / "bindings.json"), aliases_file=str(root / "aliases.json"),
            sticker_dir=str(root / "shelf"), safety_words_file=str(root / "rules.txt"),
            owner_openids=["owner"], max_segment_chars=40, vision_enabled=True,
        )
        (root / "rules.txt").write_text("过滤样本", encoding="utf8")
        self.api = Platform()
        self.sender = BotpyReplySender(self.api, self.cfg)
        self.char = self.cfg.default_character_id

    async def open(self) -> None:
        self.store = SQLiteSessionStore(self.path)
        await self.store.initialize()
        llm = AsyncMock()
        llm.complete_text.return_value = "只保留已确认的对话。"
        self.engine = TurnOrchestrator(assets=self.assets, store=self.store, llm_client=llm)
        self.b = QQBotBridge(assets=self.assets, store=self.store, orchestrator=self.engine, config=self.cfg,
                             sender=self.sender, vision_captioner=self.api)
        self.b.sessions.clock = lambda: 10.0
        await self.b.delivery.recover_all(self.b)
        if self.b.delivery.paused:
            raise ValueError("scope paused")

    async def close(self) -> None:
        await self.b.shutdown()
        await self.engine.shutdown()
        self.b.delivery.close()
        await self.store.close()

    def item(self, c: Case) -> _QueuedMessage:
        msg = QQIncomingMessage(
            channel_type="group" if c.group else "c2c", msg_id=f"e{c.original or c.n}",
            content="再说详细一点", group_openid=c.room if c.group else "",
            member_openid=c.actor if c.group else "", user_openid="" if c.group else c.actor,
            author_is_bot=c.fault == "echo", mentioned=c.group and c.fault != "echo",
        )
        sid = build_session_id(msg, self.cfg.group_session_scope)
        audit = self.b.social.begin(msg, self.assets.get_config()) if c.group else Decision()
        self.b.social.bind(audit, msg, sid, self.char)
        audit.generation = self.b.session_generation(sid)
        audit.auth_version = self.b.auth_version(c.actor)
        return _QueuedMessage(msg, sid, msg.content, time.perf_counter(), audit=audit)

    async def media(self, item: _QueuedMessage, fault: str, seq: int) -> str:
        transport = self.sender.stickers
        transport._file = AsyncMock(  # type: ignore[method-assign]
            side_effect=TimeoutError() if fault.endswith("upload") else None, return_value="fixture")
        ok = not fault.endswith("expired")
        status = await transport.picture(
            item.msg, b"offline", seq, self.assets.get_config().pipeline.stickers, lambda: ok,
            lambda stage: self.b.delivery.media(item, "image", stage, seq))
        self.b.delivery.media(item, "image", status, seq)
        return {"sent": "complete", "skipped": "expired", "uncertain": "unknown"}.get(status, status)

    async def check(self, c: Case) -> tuple[str, str]:
        mode, b = c.fault, self.b
        self.api.fault = mode
        self.api.sent.clear()
        self.api.calls.clear()
        item = self.item(c)
        self.last_key = event_key(item)
        msg, sid, audit = item.msg, item.session_id, item.audit
        if not await b.delivery.admit(b, item):
            return audit.detail, ""
        if mode == "capacity":
            b.sessions._slots[sid] = self.cfg.max_queue_depth
            try:
                await b.sessions.admit(msg, audit)
                return ("full" if audit.detail == "queue_full" else "admitted"), ""
            finally:
                del b.sessions._slots[sid]
        if mode == "echo":
            if await b._safe_send(msg, FIRST, 1) or self.api.calls:
                raise ValueError("bot echo")
            return "silent", ""
        if mode == "mention" and await b.sessions.burst_limited(msg, audit):
            return "limited", ""
        if mode.startswith("picture_"):
            media = await self.media(item, mode, 1)
            return media, media
        state = await b._ensure_session_exists(sid, self.char)
        before = state.turn_count
        abort = asyncio.Event()
        if mode in {"image", "slow", "quote", "decode", "vision"}:
            msg.attachments = [{"content_type": "image/png", "url": f"https://gchat.qpic.cn/{msg.msg_id}.png"}]
            if mode == "quote":
                msg.ref_msg_idx = "original"
            item.pending_image = parse_qq_message(msg)
            if mode != "vision":
                if not await b._prepare_pending_image(item, self.char, before, abort) or not item.attachments:
                    raise ValueError("image missing")
        key = event_key(item)
        delivery = TextDelivery(b, item, self.char, abort)
        if c.category == "change":
            if mode == "revoke":
                b.aliases.set_owner(c.actor, False, env_owners={c.actor})
            elif mode == "cancel":
                abort.set()
            else:
                b.bindings.advance(sid, "alternate" if mode == "switch" else "")
                b.bindings.reconcile(sid, self.char)
        body = FIRST + LAST
        parts = [FIRST, LAST]
        if mode == "single":
            body, parts = FIRST, [FIRST]
        if mode == "moderate":
            body, parts = "过滤样本", []
        if mode == "replace":
            delivery.replaced = True
            body, parts = FIRST, ["失效的草稿"]
        if mode == "split":
            body, parts = FIRST * 8, []
        ctx = GroupContext(mode="group", speaker_id=c.actor, mentioned_bot=True,
                           group_scope=c.room) if c.group else None
        trace = TurnTrace(
            session_id=sid, trace_id="tr_" + key[:12], turn_index=before + 1, timestamp=FIXED,
            character_id=self.char, user_input=item.clean_text, final_output=body, group_context=ctx,
            output_bubbles=[OutputBubble(text=text) for text in parts], memory_journal=True,
            state_snapshot=state.model_dump(mode="json"))
        sync = dict(turn_count=before + 1, expression="happy", last_interaction_at=FIXED.isoformat())
        turn = PendingTurn(trace, sync, item.clean_text, True, False)
        if c.category == "restart":
            if mode not in {"vision", "generation"}:
                b.delivery.prepare(item, turn, parts)
            if mode in {"dispatched", "accepted", "committed"}:
                b.delivery.part(key, 1, "sending")
                receipt = await self.sender.send_reply(msg, FIRST, 1)
                if mode != "dispatched":
                    b.delivery.part(key, 1, "confirmed", receipt or "")
                    b.delivery.part(key, 2, "sending")
                    self.api.fault = "last_timeout"
                    if await b._safe_send(msg, LAST, 2):
                        raise ValueError("timeout accepted")
                    b.delivery.part(key, 2, "unknown")
                    if mode == "committed":
                        turn.accept(key, FIRST, False)
                        await self.store.commit_turn(trace, "[expr:happy]" + FIRST, sync)
            calls = len(self.api.calls)
            await self.close()
            await self.open()
            await self.b.delivery.recover_all(self.b)
            if len(self.api.calls) != calls or await self.b.delivery.admit(self.b, item):
                raise ValueError("redelivery")
        elif await delivery.deliver(turn):
            await self.store.commit_turn(trace, "[expr:happy]" + trace.final_output, sync)
            delivery.committed()
            self.engine.resume_post_turn(turn, delivery)
            await self.engine.drain_session_jobs(sid)
        accepted = [p["content"] for p in self.api.sent if "content" in p]
        if mode == "dispatched":
            accepted.clear()
        for seq, packet in enumerate(self.api.calls, start=1):
            if (packet["msg_id"] != msg.msg_id or packet["msg_seq"] != seq
                    or (packet.get("group_openid") or packet.get("openid")) != (c.room if c.group else c.actor)):
                raise ValueError("route or sequence")
        if mode == "moderate" and (not delivery.blocked or "过滤样本" in str(accepted)):
            raise ValueError("moderation")
        if mode == "replace" and accepted != [FIRST]:
            raise ValueError("stale replacement")
        if mode == "split" and len(accepted) < 2:
            raise ValueError("not split")
        state = await self.store.get_state(sid)
        if state.turn_count != before + int(bool(accepted)):
            raise ValueError("turn count")
        if accepted:
            stored = await self.store.get_trace_by_turn(sid, before + 1)
            recent = await self.store.get_recent_messages(sid, limit=1)
            if (not stored or stored.delivery_key != key or stored.final_output != "\n".join(accepted)
                    or recent[-1].content != "[expr:happy]" + stored.final_output
                    or not stored.state_gate or stored.delivery_phases != ["finished"]):
                raise ValueError("commit mismatch")
        statuses = [p[0] for p in self.b.delivery.db.execute(
            "SELECT status FROM parts WHERE k=? AND kind='text' ORDER BY seq", (key,))]
        if statuses.count("confirmed") != len(accepted):
            raise ValueError("count mismatch")
        if c.category in {"reject", "unknown"} and statuses[len(accepted)] != ("rejected" if c.category == "reject" else "unknown"):
            raise ValueError(f"classification {statuses}")
        if accepted:
            if mode.startswith("append_"):
                return "complete", await self.media(item, mode, len(accepted) + 1)
            return ("complete" if len(accepted) == len(statuses) else "partial"), ""
        if "unknown" in statuses:
            return "unknown", ""
        if "rejected" in statuses:
            return "reject", ""
        return ("cancelled" if c.category == "change" else "interrupted"), ""


async def run(plan: list[Case]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="v4-offline-") as tmp:
        rig = Rig(Path(tmp))
        await rig.open()
        try:
            for case in plan:
                try:
                    result, media = await rig.check(case)
                except Exception as exc:
                    raise RuntimeError(f"injection {case.n}: {case.fault}") from exc
                suffix = case.fault.split("_")[-1]
                expected_media = {"ok": "complete", "expired": "expired", "upload": "upload_failed",
                                  "missing": "unknown"}.get(suffix, "")
                parts = [] if case.original else [dict(p) for p in rig.b.delivery.db.execute(
                    "SELECT seq,kind,status FROM parts WHERE k=? ORDER BY seq,kind", (rig.last_key,))]
                expected_text = case.expected not in {"duplicate", "cancelled", "silent", "full", "interrupted"}
                expected_text = expected_text and not case.fault.startswith("picture_")
                confirmed = sum(p["status"] == "confirmed" and p["kind"] == "text" for p in parts)
                unknown = sum(p["status"] == "unknown" and p["kind"] == "text" for p in parts)
                rows.append(dict(**asdict(case), actual=result, media=media, parts=parts,
                                 expected_text=expected_text, confirmed_text=confirmed, unknown_text=unknown,
                                 passed=result == case.expected and media == expected_media))
        finally:
            await rig.close()
    text_rows = [r for r in rows if r["expected_text"]]
    media_rows = [r for r in rows if r["media"]]
    def ratio(count: int, total: int) -> dict[str, int | float | None]:
        return {"n": total, "hits": count, "rate": round(count / total, 5) if total else None}

    unique = [r for r in rows if not r["original"]]
    metrics = {
        "capacity_accepted": ratio(sum(r["actual"] != "full" for r in unique), len(unique)),
        "first_text_ack": ratio(sum(bool(r["confirmed_text"]) for r in text_rows), len(text_rows)),
        "text_complete": ratio(sum(r["actual"] == "complete" for r in text_rows), len(text_rows)),
        "text_partial": ratio(sum(r["actual"] == "partial" for r in text_rows), len(text_rows)),
        "text_any_unknown": ratio(sum(bool(r["unknown_text"]) for r in text_rows), len(text_rows)),
        "media_confirmed": ratio(sum(r["media"] == "complete" for r in media_rows), len(media_rows)),
        "normal_complete": ratio(sum(r["actual"] == "complete" and r["category"] == "text" for r in rows),
                                 sum(r["category"] == "text" for r in rows)),
    }
    return {"scope": "synthetic_component_replay", "attempts": len(rows), "metrics": metrics,
            "outcomes": dict(Counter(r["actual"] for r in rows)),
            "passed": bool(rows) and all(r["passed"] for r in rows), "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    plan = cases()
    (args.out / "plan.json").write_text(json.dumps([asdict(c) for c in plan], indent=2), encoding="utf8")
    report = asyncio.run(run(plan))
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print({k: v for k, v in report.items() if k != "rows"})
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
