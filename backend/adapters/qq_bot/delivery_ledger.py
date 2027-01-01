"""Single-worker receipt journal. No locks or transactions across network calls."""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from backend.engine.shared.delivery import PendingTurn
from backend.engine.shared.errors import SessionConflictError
from backend.engine.shared.models import TurnTrace

if TYPE_CHECKING:
    from backend.adapters.qq_bot.bridge import QQBotBridge, _QueuedMessage
    from backend.adapters.qq_bot.session_router import QQIncomingMessage
    from backend.engine.shared.config import RuntimeConfig

log = logging.getLogger(__name__)


def digest(*values: object) -> str:
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def event_key(item: _QueuedMessage) -> str:
    return message_key(item.msg)


def message_key(msg: QQIncomingMessage) -> str:
    return digest(msg.channel_type, msg.simulated, msg.group_openid, msg.actor_openid, msg.msg_id)


@dataclass
class Settlement:
    logbook: DeliveryLedger
    bridge: QQBotBridge
    key: str
    session: str
    generation: int
    actor: str
    version: int

    def current(self) -> bool:
        return self.bridge.sessions.valid(self.session, self.actor, self.generation, self.version)

    def committed(self) -> None:
        self.logbook.mark(self.key, "committed")
        self.logbook.active.add(self.key)

    def interrupted(self) -> None:
        self.logbook.active.discard(self.key)
        log.error("QQ background settlement pending scope=%s", digest(self.session)[:12])

    def settled(self) -> None:
        self.logbook.mark(self.key, "settled", wipe=True)
        self.logbook.active.discard(self.key)


class DeliveryLedger:
    """Use the main DB only for dialogue. Unknown platform outcomes are never replayed."""

    def __init__(self, database: Path | None, window_hours: int) -> None:
        self._window = 3600 * window_hours
        path = database.with_name(database.name + ".delivery.sqlite3") if database else ":memory:"
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, timeout=2, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.active: set[str] = set()
        self.paused: set[str] = set()
        self._damaged: set[str] = set()
        self._last_gc = 0.0
        if self.db.execute("PRAGMA user_version").fetchone()[0] not in (0, 1):
            self.db.close()
            raise ValueError("Unsupported QQ delivery ledger version")
        self.db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        PRAGMA secure_delete=ON;
        CREATE TABLE IF NOT EXISTS events(
          k TEXT PRIMARY KEY, scope TEXT NOT NULL, generation INTEGER NOT NULL, issued REAL NOT NULL,
          status TEXT NOT NULL, payload TEXT, checksum TEXT, target INTEGER
        );
        CREATE INDEX IF NOT EXISTS pending ON events(scope,status);
        CREATE INDEX IF NOT EXISTS reconciliation ON events(scope) WHERE payload IS NOT NULL;
        CREATE TABLE IF NOT EXISTS parts(
          k TEXT NOT NULL, seq INTEGER NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL,
          receipt TEXT NOT NULL DEFAULT '', stamp REAL NOT NULL,
          PRIMARY KEY(k,seq,kind)
        );
        PRAGMA user_version=1;
        UPDATE parts SET status='unknown' WHERE status IN ('sending','uploading');
        UPDATE events SET status='interrupted' WHERE status='admitted';
        """)

        from .field_review import init_hours

        init_hours(self.db)
        self._last_config: object | None = None

    def note_config(self, cfg: RuntimeConfig) -> None:
        if cfg is not self._last_config:
            opt = cfg.pipeline.understanding
            stamp = int(time.time())
            signature = hashlib.sha256(cfg.model_dump_json().encode()).hexdigest()[:12]
            try:
                with self.lock, self.db:
                    self.db.execute("DELETE FROM field_versions WHERE stamp<=?", (stamp-opt.field_observation_hours*3600,))
                    self.db.execute("DELETE FROM field_hours WHERE hour<=?", (stamp//3600-opt.field_observation_hours,))
                    if opt.telemetry and opt.field_observation_hours:
                        self.db.execute("INSERT INTO field_versions VALUES (?,?,?,?)",
                                        (stamp, "4.9", signature, opt.image_strategy))
                self._last_config = cfg
            except sqlite3.Error:
                log.warning("Anonymous config summary unavailable")

    def versions(self, keep: int) -> list[dict[str, object]]:
        with self.lock:
            return [dict(r) for r in self.db.execute(
                "SELECT * FROM field_versions WHERE stamp>? ORDER BY rowid DESC LIMIT 20", (time.time()-keep*3600,),
            )]

    def hours(self, keep: int) -> list[dict[str, object]]:
        from .field_review import hourly

        with self.lock:
            return hourly(self.db, keep)

    def summary(self) -> dict[str, int]:
        """Counters only. No IDs, request bodies, receipts or group/member names."""
        with self.lock:
            count = self.db.execute("SELECT count(*) FROM events WHERE payload IS NOT NULL").fetchone()[0]
            paused = self._damaged | {digest(session) for session in self.paused}
            return {"pending": int(count), "processing": len(self.active), "paused": len(paused)}

    def close(self) -> None:
        self.db.close()

    def mark(self, key: str, status: str, *, wipe: bool = False) -> None:
        with self.lock, self.db:
            self.db.execute("UPDATE events SET status=?,payload=CASE WHEN ? THEN NULL ELSE payload END WHERE k=?",
                            (status, wipe, key))

    def reserve(self, item: _QueuedMessage) -> bool:
        key = event_key(item)
        now = time.time()
        with self.lock, self.db:
            if now - self._last_gc >= 3600:
                self.db.execute("DELETE FROM events WHERE issued < ? AND payload IS NULL", (now - self._window,))
                self.db.execute("DELETE FROM parts WHERE k NOT IN (SELECT k FROM events)")
                self._last_gc = now
            result = self.db.execute(
                "INSERT OR IGNORE INTO events(k,scope,generation,issued,status,checksum) "
                "VALUES (?,?,?,?,'admitted',?)",
                (key, digest(item.session_id), item.generation, now, digest("admit", item.audit.key)))
        return bool(result.rowcount)

    async def admit(self, bridge: QQBotBridge, item: _QueuedMessage) -> bool:
        if not item.msg.msg_id.strip() or item.session_id in self.paused or digest(item.session_id) in self._damaged:
            item.audit.skip("missing_id_or_paused")
            return False
        if not self.reserve(item):
            item.audit.skip("duplicate")
            return False
        return True

    def finish_inbound(self, msg: QQIncomingMessage, audit_key: str, status: str) -> None:
        """Finalize only the winning admission. A durable text plan settles separately."""
        with self.lock, self.db:
            self.db.execute(
                "UPDATE events SET status=?,checksum=NULL WHERE k=? AND status='admitted' "
                "AND payload IS NULL AND checksum=?",
                (status, message_key(msg), digest("admit", audit_key)),
            )

    def notice(self, msg: QQIncomingMessage, kind: str, seq: int, status: str, receipt: str = "") -> None:
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO parts VALUES (?,?,?,?,?,?)",
                (message_key(msg), seq, "notice." + kind, status, digest(receipt) if receipt else "", time.time()),
            )

    def media(self, item: _QueuedMessage, kind: str, status: str, seq: int = 1) -> None:
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO parts VALUES (?,?,?,?,?,?)",
                            (event_key(item), seq, "media." + kind, status, "", time.time()))

    def prepare(self, item: _QueuedMessage, turn: PendingTurn, parts: list[str]) -> None:
        key = event_key(item)
        if not parts or turn.trace.session_id != item.session_id:
            raise ValueError("invalid QQ delivery plan")
        payload = json.dumps(dict(
            trace=turn.trace.model_dump(mode="json"), sync=turn.sync, text=turn.input_text,
            actor=item.msg.actor_openid, version=item.auth_version, parts=parts,
            low=turn.low_info, untrusted=turn.untrusted,
        ), ensure_ascii=False, allow_nan=False)
        with self.lock, self.db:
            row = self.db.execute(
                "UPDATE events SET status='prepared',payload=?,checksum=?,target=? "
                "WHERE k=? AND status='admitted' AND generation=?",
                (payload, digest(key, payload), turn.trace.turn_index, key, item.generation))
            if row.rowcount != 1:
                raise SessionConflictError("QQ delivery not reserved")
            self.db.executemany("INSERT INTO parts VALUES (?,?,'text','planned','',?)",
                                ((key, i + 1, time.time()) for i in range(len(parts))))

    def part(self, key: str, seq: int, status: str, receipt: str = "") -> None:
        before = "planned" if status == "sending" else "sending"
        if (status == "confirmed") != bool(receipt.strip()):
            raise ValueError("invalid QQ acknowledgement")
        with self.lock, self.db:
            result = self.db.execute(
                "UPDATE parts SET status=?,receipt=?,stamp=? WHERE k=? AND seq=? AND kind='text' AND status=?",
                (status, digest(receipt) if receipt else "", time.time(), key, seq, before))
            if result.rowcount != 1:
                raise SessionConflictError("out-of-order QQ receipt")

    async def recover_all(self, bridge: QQBotBridge) -> None:
        """Recover before accepting traffic. Quarantine an inconsistent scope independently."""
        for row in self.db.execute("SELECT DISTINCT scope FROM events WHERE payload IS NOT NULL").fetchall():
            scope = row[0]
            try:
                entry = self.db.execute("SELECT payload FROM events WHERE scope=? AND payload IS NOT NULL",
                                        (scope,)).fetchone()
                session = json.loads(entry[0])["trace"]["session_id"]
                if digest(session) != scope:
                    raise ValueError("scope mismatch")
                await bridge.sessions.reconcile(session)
                await self.recover(bridge, session)
            except Exception:
                self._damaged.add(scope)
                log.error("delivery recovery failed for %s", scope[:12])

    async def recover(self, bridge: QQBotBridge, session: str) -> None:
        if digest(session) in self._damaged or session in self.paused:
            raise SessionConflictError("投递记录冲突，当前会话暂停")
        rows = self.db.execute(
            "SELECT * FROM events WHERE scope=? AND payload IS NOT NULL ORDER BY target,issued",
            (digest(session),)).fetchall()
        for row in rows:
            if row["k"] in self.active:
                continue
            try:
                await self._restore(bridge, session, row)
            except Exception as exc:
                self.paused.add(session)
                log.error("delivery conflict scope=%s type=%s", digest(session)[:12], type(exc).__name__)
                raise SessionConflictError("投递记录冲突，当前会话暂停") from exc

    async def _restore(self, bridge: QQBotBridge, session: str, row: sqlite3.Row) -> None:
        key, raw = row["k"], row["payload"]
        if row["status"] not in ("prepared", "committed") or row["checksum"] != digest(key, raw):
            raise ValueError("damaged delivery record")
        data = json.loads(raw)
        trace = TurnTrace.model_validate(data["trace"])
        if trace.session_id != session or trace.turn_index != row["target"]:
            raise ValueError("identity mismatch")
        if bridge.session_generation(session) != row["generation"]:
            self.mark(key, "retired", wipe=True)
            return
        parts = self.db.execute("SELECT * FROM parts WHERE k=? AND kind='text' ORDER BY seq", (key,)).fetchall()
        if len(parts) != len(data["parts"]) or not parts:
            raise ValueError("incomplete plan")
        count = 0
        unique: set[str] = set()
        for i, part in enumerate(parts):
            ok = part["status"] == "confirmed"
            if (part["seq"] != i + 1 or ok != bool(part["receipt"]) or (ok and count != i)
                    or part["status"] not in {"confirmed", "unknown", "planned", "rejected", "cancelled"}):
                raise ValueError("non-contiguous confirmation")
            if ok and part["receipt"] in unique:
                raise ValueError("duplicate receipt")
            if ok:
                unique.add(part["receipt"])
            count += int(ok)
        if not count:
            self.mark(key, "interrupted", wipe=True)
            return
        ticket = Settlement(self, bridge, key, session, row["generation"], data["actor"], data["version"])
        turn = PendingTurn(trace, data["sync"], data["text"], data["low"], data["untrusted"])
        turn.accept(key, "\n".join(data["parts"][:count]), count == len(parts))
        state = await bridge.store.get_state(session)
        if state.character_id != trace.character_id:
            raise ValueError("character mismatch")
        existing = await bridge.store.get_trace_by_turn(session, trace.turn_index)
        if existing is None and row["status"] == "prepared" and state.turn_count == trace.turn_index - 1:
            await bridge.store.commit_turn(
                trace, f"[expr:{turn.sync['expression']}]{trace.final_output}", turn.sync,
                base_snapshot=trace.state_snapshot)
        elif (not existing or existing.delivery_key != key or existing.final_output != trace.final_output
              or state.turn_count < trace.turn_index):
            raise ValueError("conflicting QQ turn")
        else:
            turn.trace = existing
        ticket.committed()
        if not ticket.current() or "finished" in turn.trace.delivery_phases:
            ticket.settled()
        else:
            bridge.orchestrator.resume_post_turn(turn, ticket)
            await bridge.orchestrator.drain_session_jobs(session)
            result = self.db.execute("SELECT status FROM events WHERE k=?", (key,)).fetchone()
            if not result or result[0] != "settled":
                raise SessionConflictError("后台结算未完成")
