"""Console debug & operations services (adapter layer, composition-root side).

All destructive / external-side-effect helpers live outside `backend/engine/**`.
Sandbox turns run on a dedicated in-memory store + TurnOrchestrator and never touch
the live DB or the real QQ sender. RAG dry-runs use `TurnDebugOverrides(dry_run_only=True)`
which short-circuits before generation, `commit_turn` and post-turn enqueue.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, cast

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.audience import speaker_policy_for_actor
from backend.adapters.qq_bot.console_ops_group import _ConsoleOpsGroupMixin
from backend.adapters.qq_bot.console_ops_sandbox import _ConsoleOpsSandboxMixin
from backend.adapters.qq_bot.telemetry import public_reader_trace
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer2_context_rag.canon_retriever import is_producer_episode
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.config import GroupChatConfig, UnderstandingConfig
from backend.engine.shared.errors import (
    ContentModerationError,
    SessionConflictError,
    SessionNotFoundError,
)
from backend.engine.shared.models import (
    STAGE_ORDER,
    CharacterState,
    EpisodicMemory,
    GroupContext,
    Milestone,
    SpeakerPolicy,
    TurnDebugOverrides,
    TurnTrace,
    UserProfileSlot,
    utc_now,
)
from backend.engine.shared.protocols import EmbeddingProviderProtocol, LLMClientProtocol

_READ_SWITCH_KEYS = (
    "read_episodic",
    "read_profile",
    "read_milestones",
    "read_lorebook",
    "read_canon",
    "read_world",
)
_WRITE_SWITCH_KEYS = (
    "write_long_term_memory",
    "write_milestones",
    "write_flags",
    "lock_relationship",
)
_INJECTION_OVERRIDE_KEYS = (
    "force_canon_ids",
    "exclude_canon_ids",
    "force_lore_ids",
    "exclude_lore_ids",
    "exclude_memory_ids",
    "temperature_override",
    "max_total_tokens_override",
)
_SELECTIVE_SCOPES = {
    "history",
    "relationship",
    "profile",
    "episodic",
    "milestones",
    "flags",
}
_SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_-]{6,}|Bearer\s+[A-Za-z0-9._-]+)")
_STAGE_PRESETS: dict[str, dict[str, Any]] = {
    "stranger": {
        "label": "陌生人初遇",
        "affection": 0.0,
        "relationship_stage": "stranger",
        "clear_flags": True,
        "mood": "neutral",
    },
    "acquaintance": {
        "label": "普通朋友",
        "affection": 10.0,
        "relationship_stage": "acquaintance",
        "clear_flags": False,
    },
    "friend": {
        "label": "朋友 friend",
        "affection": 15.0,
        "relationship_stage": "friend",
        "clear_flags": False,
    },
    "close": {
        "label": "挚友 close",
        "affection": 20.0,
        "relationship_stage": "close",
        "clear_flags": False,
    },
    "intimate": {
        "label": "唯一制作人·亲密",
        "affection": 30.0,
        "relationship_stage": "intimate",
        "clear_flags": False,
    },
}
_FAULT_MODES = ("", "llm_timeout", "llm_500", "llm_400_risk", "embed_fail")


def _redact(value: Any) -> Any:
    if isinstance(value, str):
        return _SECRET_RE.sub("[REDACTED]", value)
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if str(k).lower() in {"secret", "token", "password", "api_key", "app_secret"}:
                out[str(k)] = "***"
            else:
                out[str(k)] = _redact(v)
        return out
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


class FaultInjectingLLM:
    """Wraps a real LLM client and raises synthetic failures on demand (sandbox only)."""

    def __init__(self, inner: LLMClientProtocol, fault_ref: Callable[[], str]) -> None:
        self._inner = inner
        self._fault_ref = fault_ref

    def _maybe_raise(self) -> None:
        mode = self._fault_ref()
        if mode == "llm_timeout":
            raise TimeoutError("injected llm_timeout: simulated upstream timeout")
        if mode == "llm_500":
            raise RuntimeError("injected llm_500: simulated upstream 500 Internal Server Error")
        if mode == "llm_400_risk":
            raise ContentModerationError("injected llm_400_risk: simulated 400 risk control")

    def active_provider_ids(self) -> list[str]:
        return list(getattr(self._inner, "active_provider_ids", lambda: [])())

    async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        self._maybe_raise()
        if hasattr(self._inner, "understand_json"):
            return cast(tuple[str, dict[str, int]], await self._inner.understand_json(**kwargs))
        return await self._inner.complete_json(**kwargs), {}

    def stream_chat(
        self, *, messages: list[dict[str, str]], model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[Any]:
        self._maybe_raise()
        return self._inner.stream_chat(
            messages=messages,
            model=model,
            sampling=sampling,
            timeout_seconds=timeout_seconds,
        )

    async def complete_text(
        self, *, messages: list[dict[str, str]], model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str:
        self._maybe_raise()
        return await self._inner.complete_text(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )

    async def complete_json(
        self, *, messages: list[dict[str, str]], model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str:
        self._maybe_raise()
        return await self._inner.complete_json(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )


class FaultEmbedProvider:
    """Wraps embedding provider and raises synthetic embedding failures when enabled."""

    def __init__(self, inner: EmbeddingProviderProtocol | None, fault_ref: Callable[[], str]) -> None:
        self._inner = inner
        self._fault_ref = fault_ref

    def _check(self) -> None:
        if self._fault_ref() == "embed_fail":
            raise RuntimeError("injected embed_fail: simulated embedding service failure")

    async def warmup(self) -> None:
        self._check()
        if self._inner is not None:
            await self._inner.warmup()

    async def embed_query(self, query: str) -> list[float]:
        self._check()
        if self._inner is None:
            raise RuntimeError("no embedding provider configured in sandbox")
        return await self._inner.embed_query(query)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self._check()
        if self._inner is None:
            raise RuntimeError("no embedding provider configured in sandbox")
        return await self._inner.embed_documents(texts)


class ConsoleOps(_ConsoleOpsGroupMixin, _ConsoleOpsSandboxMixin):
    """Per-bridge state & service hub for the debug console toolkit."""

    def __init__(
        self,
        bridge: Any,
        *,
        restarter: Callable[[list[str], int, Path], None] | None = None,
        exit_delay_seconds: float = 2.0,
    ) -> None:
        self.bridge = bridge
        self._restarter = restarter
        self._restart_helper: subprocess.Popen[bytes] | None = None
        self.exit_delay_seconds = float(exit_delay_seconds)
        self._read_switches: dict[str, dict[str, bool]] = {}
        self._injection_overrides: dict[str, dict[str, Any]] = {}
        self._cancelled_msg_ids: set[str] = set()
        self._flight_events: dict[str, tuple[str, asyncio.Event]] = {}
        self._async_audit: deque[dict[str, Any]] = deque(maxlen=400)
        self._audit_log: deque[dict[str, Any]] = deque(maxlen=600)
        self._sandbox_store: SQLiteSessionStore | None = None
        self._sandbox_orch: TurnOrchestrator | None = None
        self._sim_store: SQLiteSessionStore | None = None
        self._sim_orch: TurnOrchestrator | None = None
        self._sim_bridge: Any = None
        self.fault_mode = ""
        self._sandbox_assets: FileSystemAssetProvider | None = None
        self._group_overrides: dict[str, Any] = {}
        self._understanding_overrides: dict[str, Any] = {}
        self._legacy_probability_snapshot = False
        self._test_cases: list[dict[str, Any]] = []

        self.bridge.orchestrator.async_queue.add_event_listener(self._on_async_event)
        self._state_file = self._resolve_state_file()
        self._load_persisted_state()
        if self._group_overrides:
            try:
                self._apply_group_overrides_live(self._group_overrides, persist=False)
            except Exception:
                pass
        if self._understanding_overrides:
            try:
                self._apply_understanding_overrides_live(
                    self._proactive_patch(self._understanding_overrides), persist=False
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Paths / persistence / audit
    # ------------------------------------------------------------------
    def _db_dir(self) -> Path | None:
        store_any: Any = self.bridge.store
        db_path = getattr(store_any, "db_file_path", None)
        if isinstance(db_path, Path):
            return db_path.parent
        return None

    def _resolve_state_file(self) -> Path | None:
        db_dir = self._db_dir()
        return db_dir / "console_ops_state.json" if db_dir is not None else None

    def _load_persisted_state(self) -> None:
        path = self._state_file
        if path is None or not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                gc = raw.get("group_chat_overrides")
                if isinstance(gc, dict):
                    self._group_overrides = dict(gc)
                uc = raw.get("understanding_overrides")
                if isinstance(uc, dict):
                    self._understanding_overrides = dict(uc)
                    # Old consoles replaced the entire table. Absent categories in those
                    # snapshots intentionally fall back to ambient, even after another edit.
                    self._legacy_probability_snapshot = (
                        "probabilities" in uc and not raw.get("merge_probabilities")
                    )
                tc = raw.get("test_cases")
                if isinstance(tc, list):
                    self._test_cases = [dict(x) for x in tc if isinstance(x, dict)]
        except Exception:
            pass

    def _save_persisted_state(self) -> None:
        path = self._state_file
        if path is None:
            return
        payload: dict[str, Any] = {
            "group_chat_overrides": self._group_overrides,
            "understanding_overrides": self._understanding_overrides,
            "merge_probabilities": not self._legacy_probability_snapshot,
            "test_cases": getattr(self, "_test_cases", []),
            "updated_at": utc_now().isoformat(),
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def audit(
        self,
        action: str,
        *,
        target: str = "",
        before: Any = None,
        after: Any = None,
        note: str = "",
    ) -> dict[str, Any]:
        item: dict[str, Any] = {
            "ts": utc_now().isoformat(),
            "action": action,
            "target": target,
            "before": _redact(before),
            "after": _redact(after),
            "note": note,
        }
        self._audit_log.append(item)
        db_dir = self._db_dir()
        if db_dir is not None:
            try:
                with (db_dir / "console_audit.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            except OSError:
                pass
        return item

    def list_audit(self, limit: int = 150) -> list[dict[str, Any]]:
        items = list(self._audit_log)
        return list(reversed(items[-max(1, min(limit, 600)) :]))

    # ------------------------------------------------------------------
    # Async post-turn audit + flight tracking + cancellation
    # ------------------------------------------------------------------
    def _on_async_event(self, evt: Any) -> None:
        name = getattr(evt, "event", "")
        if name not in {"async_post_done", "async_failed", "eviction_done"}:
            return
        data = getattr(evt, "data", {}) or {}
        summary: dict[str, Any] = {}
        if name == "async_post_done":
            sg = data.get("state_gate") or {}
            summary = {
                "turn_index": data.get("turn_index"),
                "skipped_low_info": bool(data.get("skipped_low_info")),
                "skipped_untrusted": bool(data.get("skipped_untrusted")),
                "profile_updates": len(data.get("profile_updates") or []),
                "new_memories": len(data.get("new_memories") or []),
                "deduped_memories": len(data.get("deduped_memories") or []),
                "new_memory_previews": [
                    str(m.get("content", ""))[:80]
                    for m in (data.get("new_memories") or [])[:5]
                    if isinstance(m, dict)
                ],
                "affection_delta": sg.get("applied_affection_delta"),
                "affection_after": sg.get("affection_after"),
                "clamped_reason": sg.get("clamped_reason"),
            }
        else:
            summary = dict(data)
        self._async_audit.append(
            {
                "ts": utc_now().isoformat(),
                "session_id": str(getattr(evt, "session_id", "")),
                "event": str(name),
                "event_id": int(getattr(evt, "event_id", 0)),
                "summary": summary,
                "data": data,
            }
        )

    def list_async_audit(
        self, session_id: str | None = None, limit: int = 100
    ) -> dict[str, Any]:
        items = [
            x
            for x in reversed(self._async_audit)
            if not session_id or x["session_id"] == session_id
        ][: max(1, min(limit, 400))]
        return {
            "items": items,
            "total_buffered": len(self._async_audit),
            "note": "群聊共享房间跳过后台滚动摘要事件，仅记录已发布的 async_post_done / async_failed。",
        }

    def begin_flight(self, session_id: str, msg_id: str) -> asyncio.Event:
        evt = asyncio.Event()
        self._flight_events[session_id] = (msg_id, evt)
        return evt

    def end_flight(self, session_id: str, msg_id: str) -> None:
        cur = self._flight_events.get(session_id)
        if cur is not None and cur[0] == msg_id:
            self._flight_events.pop(session_id, None)

    def consume_cancelled(self, msg_id: str) -> bool:
        if msg_id in self._cancelled_msg_ids:
            self._cancelled_msg_ids.discard(msg_id)
            return True
        return False

    def queue_status(self) -> dict[str, Any]:
        queues = getattr(self.bridge, "_queues", {})
        out_queues: list[dict[str, Any]] = []
        for sid, q in queues.items():
            items: list[dict[str, Any]] = []
            raw_items = list(getattr(q, "_queue", []))
            for it in raw_items:
                if it is None:
                    continue
                msg = getattr(it, "msg", None)
                if msg is None:
                    continue
                items.append(
                    {
                        "msg_id": str(getattr(msg, "msg_id", "")),
                        "actor_openid": str(getattr(msg, "actor_openid", "")),
                        "text_preview": str(getattr(msg, "content", ""))[:100],
                        "cancel_pending": getattr(msg, "msg_id", "") in self._cancelled_msg_ids,
                    }
                )
            worker = getattr(self.bridge, "_workers", {}).get(sid)
            out_queues.append(
                {
                    "session_id": sid,
                    "qsize": int(q.qsize()),
                    "in_flight": sid in getattr(self.bridge, "_in_flight", set()),
                    "worker_running": bool(worker is not None and not worker.done()),
                    "items": items,
                }
            )
        flights = [
            {"session_id": sid, "msg_id": mid}
            for sid, (mid, _ev) in self._flight_events.items()
        ]
        return {"queues": out_queues, "flights": flights}

    def cancel_queued(self, msg_ids: list[str] | str) -> dict[str, Any]:
        raw_list = [msg_ids] if isinstance(msg_ids, str) else msg_ids
        clean = [str(x).strip() for x in raw_list if str(x).strip()]
        for mid in clean:
            self._cancelled_msg_ids.add(mid)
        self.audit("queue.cancel_queued", after={"msg_ids": clean})
        return {"marked_cancel": clean}

    def abort_in_flight(self, session_id: str) -> dict[str, Any]:
        found = session_id in self._flight_events or session_id in getattr(
            self.bridge, "_in_flight", set()
        )
        cur = self._flight_events.get(session_id)
        if cur is not None:
            cur[1].set()
        self.audit("queue.abort_in_flight", target=session_id, after={"found": found})
        return {"session_id": session_id, "abort_signaled": found}

    def abort_msg(self, msg_id: str) -> bool:
        """Signal cancellation for the in-flight turn identified by msg_id.

        If the message is still queued (not yet in flight), mark it cancelled so
        the worker skips it when it reaches the head of the queue.
        """
        found = False
        for _sid, (mid, evt) in self._flight_events.items():
            if mid == msg_id:
                evt.set()
                found = True
                break
        if not found:
            self._cancelled_msg_ids.add(msg_id)
        self.audit("queue.abort_msg", target=msg_id, after={"found": found})
        return found

    # ------------------------------------------------------------------
    # Read/write switches + force/block overrides (#2, #7)
    # ------------------------------------------------------------------
    def get_session_switches(self, session_id: str) -> dict[str, Any]:
        base = {k: True for k in _READ_SWITCH_KEYS}
        base.update(
            {
                "write_long_term_memory": True,
                "write_milestones": True,
                "write_flags": True,
                "lock_relationship": False,
            }
        )
        base.update(self._read_switches.get(session_id, {}))
        return {
            "session_id": session_id,
            "switches": base,
            "injection_overrides": self._injection_overrides.get(session_id, {}),
        }

    def set_session_switches(
        self, session_id: str, updates: dict[str, Any]
    ) -> dict[str, Any]:
        before = self.get_session_switches(session_id)
        cur = dict(self._read_switches.get(session_id, {}))
        for k in _READ_SWITCH_KEYS + _WRITE_SWITCH_KEYS:
            if k in updates:
                cur[k] = bool(updates[k])
        self._read_switches[session_id] = cur
        self.audit(
            "session.set_switches", target=session_id, before=before["switches"], after=cur
        )
        return self.get_session_switches(session_id)

    def set_injection_overrides(
        self, session_id: str, updates: dict[str, Any]
    ) -> dict[str, Any]:
        before = dict(self._injection_overrides.get(session_id, {}))
        cur = dict(before)
        for k in _INJECTION_OVERRIDE_KEYS:
            if k not in updates:
                continue
            val = updates[k]
            if val is None or val == "" or val == []:
                cur.pop(k, None)
            elif k in {"force_canon_ids", "exclude_canon_ids", "force_lore_ids", "exclude_lore_ids", "exclude_memory_ids"}:
                vals = val if isinstance(val, list) else str(val).replace("，", ",").split(",")
                cur[k] = [str(x).strip() for x in vals if str(x).strip()]
            else:
                cur[k] = float(val)
        if "temperature_override" in cur:
            cur["temperature_override"] = max(0.0, min(2.0, float(cur["temperature_override"])))
        self._injection_overrides[session_id] = cur
        self.audit(
            "session.set_injection_overrides", target=session_id, before=before, after=cur
        )
        return self.get_session_switches(session_id)

    def turn_overrides_for_session(self, session_id: str) -> TurnDebugOverrides | None:
        sw = self._read_switches.get(session_id, {})
        inj = self._injection_overrides.get(session_id, {})
        read_off = {k: False for k in _READ_SWITCH_KEYS if sw.get(k) is False}
        if not read_off and not inj:
            return None
        return TurnDebugOverrides.model_validate({**read_off, **inj})

    def effective_speaker_policy(
        self, session_id: str, policy: SpeakerPolicy | None
    ) -> SpeakerPolicy | None:
        if self.bridge.is_shared_session(session_id):
            # Access ceilings stay per-speaker, never write them onto the room.
            if policy is None:
                policy = speaker_policy_for_actor(
                    is_owner=False, role_title=self.bridge.config.owner_role_title,
                    allow_long_term_memory=self.bridge.config.non_owner_allow_long_term_memory,
                )
            policy = policy.model_copy(update={
                "shared_relationship_read_only": True, "allow_new_milestones": False,
                "allow_flag_updates": False,
            })
        sw = self._read_switches.get(session_id, {})
        if policy is None or not sw:
            return policy
        update: dict[str, Any] = {}
        # Only ever tighten (False / True-lock), never loosen guest or lock gates.
        if sw.get("write_long_term_memory") is False:
            update["allow_long_term_memory"] = False
        if sw.get("write_milestones") is False:
            update["allow_new_milestones"] = False
        if sw.get("write_flags") is False:
            update["allow_flag_updates"] = False
        if sw.get("lock_relationship") is True:
            update["lock_relationship"] = True
        if not update:
            return policy
        return policy.model_copy(update=update)

    # ------------------------------------------------------------------
    # Selective reset (#1), state presets (#3), anchor & flag editor (#15)
    # ------------------------------------------------------------------
    async def selective_reset(
        self, session_id: str, scopes: list[str], *, backup_first: bool = False
    ) -> dict[str, Any]:
        self.bridge.require_individual_session(session_id)
        clean_scopes = {s for s in scopes if s in _SELECTIVE_SCOPES}
        invalid = set(scopes) - _SELECTIVE_SCOPES
        if invalid:
            raise ValueError(f"不支持的重置范围: {sorted(invalid)}")
        if not clean_scopes:
            raise ValueError("至少勾选一个重置范围")
        async with self.bridge.sessions.change(session_id):
            state_before = await self.bridge.store.get_state(session_id)
            backup_path: str | None = None
            if backup_first:
                backup = await self.create_backup(label="before_reset")
                backup_path = backup.get("path")

            store_any: Any = self.bridge.store
            async with store_any.batch_write(session_id):
                db_scopes = clean_scopes - {"relationship"}
                if db_scopes:
                    await store_any.selective_clear_session(session_id, db_scopes)
                if "relationship" in clean_scopes:
                    init_state = self.bridge.assets.get_initial_state(
                        state_before.character_id, session_id
                    )
                    await store_any.update_state_columns(
                        session_id,
                        {
                            "affection": float(init_state.affection),
                            "relationship_stage": init_state.relationship_stage,
                            "mood": init_state.mood,
                            "expression": init_state.expression,
                            "affection_gate_meta": {},
                        },
                    )
                state_after = await self.bridge.store.get_state(session_id)
            if "history" in clean_scopes:
                self.bridge.sessions.forget_public_history(session_id)
        self.audit(
            "session.selective_reset",
            target=session_id,
            before={"scopes": sorted(clean_scopes), "turn_count": state_before.turn_count},
            after={"turn_count": state_after.turn_count, "affection": state_after.affection},
            note=f"backup={backup_path}" if backup_path else "",
        )
        return {
            "reset": True,
            "session_id": session_id,
            "scopes": sorted(clean_scopes),
            "backup_path": backup_path,
            "state": state_after.model_dump(mode="json"),
        }

    def list_state_presets(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for key, spec in _STAGE_PRESETS.items():
            out.append({"id": key, **spec})
        return out

    async def apply_state_preset(
        self, session_id: str, preset: str, *, force: bool = False
    ) -> dict[str, Any]:
        self.bridge.require_individual_session(session_id)
        if preset not in _STAGE_PRESETS:
            raise ValueError(f"未知预设: {preset}")
        spec = _STAGE_PRESETS[preset]
        before = await self.bridge.store.get_state(session_id)
        updates: dict[str, Any] = {
            "affection": float(spec["affection"]),
            "relationship_stage": spec["relationship_stage"],
        }
        if spec.get("mood"):
            updates["mood"] = spec["mood"]
        if spec.get("clear_flags"):
            updates["custom_flags"] = {}
        after = await self.bridge.patch_member_state(session_id, updates, force=force)
        self.audit(
            "session.apply_preset",
            target=session_id,
            before={"affection": before.affection, "stage": before.relationship_stage},
            after={"affection": after.affection, "stage": after.relationship_stage},
            note=f"preset={preset} force={force}",
        )
        capped = after.affection < float(spec["affection"]) or (
            STAGE_ORDER.index(after.relationship_stage)
            < STAGE_ORDER.index(cast(Any, spec["relationship_stage"]))
        )
        return {
            "preset": preset,
            "force": force,
            "capped_by_guest_policy": capped,
            "state": after.model_dump(mode="json"),
        }

    async def update_anchor_and_flags(
        self,
        session_id: str,
        *,
        next_turn_anchor: str | None = None,
        next_turn_anchor_for_turn: int | None = None,
        flag_key: str = "",
        flag_value: Any = None,
        delete_flag: bool = False,
    ) -> dict[str, Any]:
        self.bridge.require_individual_session(session_id)
        state = await self.bridge.store.get_state(session_id)
        updates: dict[str, Any] = {}
        if next_turn_anchor is not None:
            updates["next_turn_anchor"] = str(next_turn_anchor)
        anchor_for: int | None = None
        set_anchor_for = False
        if next_turn_anchor_for_turn is not None:
            anchor_for = int(next_turn_anchor_for_turn) if next_turn_anchor_for_turn > 0 else None
            set_anchor_for = True
        elif next_turn_anchor is not None and str(next_turn_anchor).strip():
            # Exact anchor contract: for_turn must equal next_turn_idx (turn_count + 1).
            anchor_for = int(state.turn_count) + 1
            set_anchor_for = True
        if flag_key.strip():
            fk = flag_key.strip()
            if len(fk) > 64:
                raise ValueError("flag 名称过长（<=64 字符）")
            flags = dict(state.custom_flags)
            if delete_flag:
                flags.pop(fk, None)
            else:
                flags[fk] = flag_value
            updates["custom_flags"] = flags
        if not updates:
            raise ValueError("没有可更新的字段")
        after = await self.bridge.patch_member_state(session_id, updates, force=True)
        if set_anchor_for:
            store_any: Any = self.bridge.store
            after = await store_any.update_state_columns(
                session_id, {"next_turn_anchor_for_turn": anchor_for}
            )
        self.audit(
            "session.update_anchor_flags",
            target=session_id,
            before={"next_turn_anchor": state.next_turn_anchor, "flags": state.custom_flags},
            after={
                "next_turn_anchor": after.next_turn_anchor,
                "next_turn_anchor_for_turn": after.next_turn_anchor_for_turn,
                "flags": after.custom_flags,
            },
        )
        return cast(dict[str, Any], after.model_dump(mode="json"))

    # ------------------------------------------------------------------
    # Memory pin/disable (#4), advanced injection (#5), copy/export/import (#6)
    # ------------------------------------------------------------------
    async def set_memory_pin_or_status(
        self,
        session_id: str,
        *,
        kind: str,
        item_id: str,
        pinned: bool | None = None,
        enabled: bool | None = None,
        scope: str = "session",
    ) -> dict[str, Any]:
        self.bridge.require_individual_session(session_id)
        store_any: Any = self.bridge.store
        state = await self.bridge.store.get_state(session_id)
        cid = state.character_id
        if kind == "profile":
            slots = await store_any.list_profile_slots(cid, session_id)
            target = next((s for s in slots if s.key == item_id), None)
            if target is None:
                raise ValueError("未找到该画像槽位（或跨说话人隔离不可见）")
            upd = target.model_copy(update={"pinned": bool(pinned)})
            res = await store_any.upsert_profile_slot(upd)
            out: dict[str, Any] = res.model_dump(mode="json")
        elif kind == "milestone":
            ok = await store_any.set_milestone_pinned(session_id, item_id, bool(pinned))
            if not ok:
                raise ValueError("未找到该里程碑")
            out = {"id": item_id, "pinned": bool(pinned), "updated": True}
        elif kind == "episodic":
            if enabled is None:
                raise ValueError("情景记忆使用 enabled 开关控制召回启停")
            new_status = "active" if enabled else "forgotten"
            target_sid = "" if scope == "character_global" else session_id
            mem = await store_any.update_episodic_memory(
                target_sid, item_id, content=(await self._episodic_content(session_id, item_id)),
                status=new_status,
            )
            if mem is None:
                raise ValueError("未找到该情景记忆")
            out = mem.model_dump(mode="json")
        else:
            raise ValueError(f"不支持的记忆类型: {kind}")
        self.audit(
            "memory.pin_or_status",
            target=f"{session_id}:{kind}:{item_id}",
            after={"pinned": pinned, "enabled": enabled},
        )
        return out

    async def _episodic_content(self, session_id: str, memory_id: str) -> str:
        state = await self.bridge.store.get_state(session_id)
        store_any: Any = self.bridge.store
        eps: list[EpisodicMemory] = await store_any.list_episodic_memories(
            state.character_id, session_id, include_inactive=True
        )
        target = next((m for m in eps if m.id == memory_id), None)
        if target is None:
            raise ValueError("未找到该情景记忆")
        return target.content

    async def inject_test_memory(
        self, session_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        self.bridge.require_individual_session(session_id)
        kind = str(payload.get("kind") or "episodic")
        if kind == "profile":
            slot = await self.bridge.upsert_member_profile_slot(
                session_id,
                key=str(payload.get("key") or "").strip(),
                value=str(payload.get("value") or "").strip(),
                confidence=float(payload.get("confidence", 1.0)),
                pinned=bool(payload.get("pinned", False)),
            )
            out: dict[str, Any] = slot.model_dump(mode="json")
        elif kind == "milestone":
            state = await self.bridge.store.get_state(session_id)
            store_any: Any = self.bridge.store
            ms = Milestone(
                id=f"ms_{int(time.time() * 1000):x}",
                character_id=state.character_id,
                session_id=session_id,
                title=str(payload.get("title") or payload.get("content") or "测试里程碑")[:80],
                summary=str(payload.get("summary") or payload.get("content") or "")[:300],
                created_at=utc_now(),
                trigger_turn=state.turn_count,
                pinned=bool(payload.get("pinned", True)),
            )
            res = await store_any.add_milestone(ms)
            out = res.model_dump(mode="json")
        else:
            mem = await self.bridge.add_member_episodic_memory(
                session_id,
                content=str(payload.get("content") or ""),
                category=str(payload.get("category") or "shared_event"),
                event_date=payload.get("event_date") or None,
                importance=float(payload.get("importance", 0.7)),
                entities=payload.get("entities") or [],
                ttl_days=int(payload["ttl_days"]) if payload.get("ttl_days") else None,
                speaker_id=str(payload.get("speaker_id") or "default"),
                scope=str(payload.get("scope") or "session"),
            )
            out = mem.model_dump(mode="json")
        self.audit("memory.inject_test", target=session_id, after={"kind": kind})
        return out

    async def export_session_bundle(self, session_id: str) -> dict[str, Any]:
        state = await self.bridge.store.get_state(session_id)
        store_any: Any = self.bridge.store
        cid = state.character_id
        slots: list[UserProfileSlot] = await store_any.list_profile_slots(cid, session_id)
        milestones: list[Milestone] = await store_any.list_milestones(cid, session_id)
        episodic: list[EpisodicMemory] = await store_any.list_episodic_memories(
            cid, session_id, include_inactive=True
        )
        messages = await self.bridge.store.get_messages(session_id)
        traces = await self.bridge.store.get_traces(session_id, limit=200)
        return {
            "version": "1.0",
            "exported_at": utc_now().isoformat(),
            "source_session_id": session_id,
            "character_id": cid,
            "state": state.model_dump(mode="json"),
            "profile_slots": [s.model_dump(mode="json") for s in slots],
            "milestones": [m.model_dump(mode="json") for m in milestones],
            "episodic_memories": [e.model_dump(mode="json") for e in episodic],
            "messages": [m.model_dump(mode="json") for m in messages],
            "trace_count": len(traces),
        }

    async def import_session_bundle(
        self,
        target_session_id: str,
        bundle: dict[str, Any],
        *,
        mode: str = "merge",
        kinds: list[str] | None = None,
        target_speaker_id: str | None = None,
    ) -> dict[str, Any]:
        self.bridge.require_individual_session(target_session_id)
        try:
            await self.bridge.store.get_state(target_session_id)
        except Exception as exc:
            raise SessionNotFoundError("目标会话不存在，请先触发一次对话或切换角色") from exc
        await self.bridge.orchestrator.async_queue.drain_session(target_session_id)
        sel = set(kinds or ["profile", "milestones", "episodic"])
        if mode == "replace":
            clear_map = {
                "profile": "profile",
                "milestones": "milestones",
                "episodic": "episodic",
            }
            scopes = {clear_map[k] for k in sel if k in clear_map}
            if scopes:
                store_any0: Any = self.bridge.store
                await store_any0.selective_clear_session(target_session_id, scopes)
        state = await self.bridge.store.get_state(target_session_id)
        store_any: Any = self.bridge.store
        counts = {"profile": 0, "milestones": 0, "episodic": 0}
        if "profile" in sel:
            for raw in bundle.get("profile_slots", []):
                slot = UserProfileSlot.model_validate(raw)
                spk = target_speaker_id if target_speaker_id is not None else slot.speaker_id
                copy_slot = slot.model_copy(
                    update={
                        "character_id": state.character_id,
                        "session_id": target_session_id,
                        "speaker_id": spk,
                        "scope": "session",
                    }
                )
                await store_any.upsert_profile_slot(copy_slot)
                counts["profile"] += 1
        if "milestones" in sel:
            for raw in bundle.get("milestones", []):
                ms = Milestone.model_validate(raw)
                spk = target_speaker_id if target_speaker_id is not None else ms.speaker_id
                copy_ms = ms.model_copy(
                    update={
                        "id": f"ms_mig_{os.urandom(4).hex()}",
                        "character_id": state.character_id,
                        "session_id": target_session_id,
                        "speaker_id": spk,
                    }
                )
                await store_any.add_milestone(copy_ms)
                counts["milestones"] += 1
        if "episodic" in sel:
            for raw in bundle.get("episodic_memories", []):
                if raw.get("status") not in {"active", "consolidated"}:
                    continue
                mem = EpisodicMemory.model_validate(raw)
                spk = target_speaker_id if target_speaker_id is not None else mem.speaker_id
                src_scope = mem.scope
                new_mem = mem.model_copy(
                    update={
                        "id": f"mem_mig_{os.urandom(5).hex()}",
                        "character_id": state.character_id,
                        "session_id": target_session_id,
                        "speaker_id": spk,
                        "scope": src_scope if target_speaker_id is None else "session",
                    }
                )
                emb = await self.bridge.embedding_provider.embed_documents([new_mem.content]) if (
                    getattr(self.bridge, "embedding_provider", None) is not None
                ) else []
                vec = list(emb[0]) if emb else None
                if vec is None:
                    continue
                await store_any.add_episodic_memory(new_mem, vec)
                counts["episodic"] += 1
        self.audit(
            "memory.import_bundle",
            target=target_session_id,
            after={"mode": mode, "kinds": sorted(sel), "counts": counts},
        )
        return {"imported": counts, "session_id": target_session_id}

    # ------------------------------------------------------------------
    # Rollback / regenerate on live session (with group 1-turn rollback cap)
    # ------------------------------------------------------------------
    async def rollback_session(self, session_id: str, target_turn: int | None = None) -> dict[str, Any]:
        self.bridge.require_individual_session(session_id)
        async with self.bridge.sessions.change(session_id, reserve=False):
            state = await self.bridge.store.get_state(session_id)
            if state.turn_count <= 0:
                raise ValueError("当前会话还没有可回退的轮次")
            tgt = int(target_turn) if target_turn is not None else state.turn_count - 1
            if session_id.startswith("qq_grp_"):
                # Group invariant: rollback limited to the last 1 turn.
                tgt = max(tgt, state.turn_count - 1)
            if tgt >= state.turn_count:
                tgt = state.turn_count - 1
            before = state.turn_count
            new_state = await self.bridge.sessions.rollback(session_id, tgt, before)
        self.audit(
            "session.rollback",
            target=session_id,
            before={"turn_count": before},
            after={"turn_count": new_state.turn_count, "target_turn": tgt},
        )
        return {"rolled_back_from": before, "turn_count": new_state.turn_count, "state": new_state.model_dump(mode="json")}

    # ------------------------------------------------------------------
    # Flag & knowledge gates (#8), Canon episode browser (#9)
    # ------------------------------------------------------------------
    async def flag_gate_manager(self, session_id: str) -> dict[str, Any]:
        state = await self.bridge.store.get_state(session_id)
        cid = state.character_id
        lore = self.bridge.assets.get_lorebook(cid)
        gates: list[dict[str, Any]] = []
        for e in lore.entries:
            if e.required_flags:
                missing = [f for f in e.required_flags if not state.custom_flags.get(f)]
                gates.append(
                    {
                        "kind": "lorebook",
                        "id": e.id,
                        "title": e.title,
                        "min_relationship_stage": e.min_relationship_stage,
                        "required_flags": e.required_flags,
                        "missing_flags": missing,
                        "unlocked": not missing and self._stage_ok(state.relationship_stage, e.min_relationship_stage),
                    }
                )
        canon_pack = self.bridge.assets.get_canon_episodes(cid)
        for ep in canon_pack.episodes:
            if ep.required_flags:
                missing = [f for f in ep.required_flags if not state.custom_flags.get(f)]
                gates.append(
                    {
                        "kind": "canon",
                        "id": ep.id,
                        "title": ep.title,
                        "min_relationship_stage": ep.min_relationship_stage,
                        "required_flags": ep.required_flags,
                        "missing_flags": missing,
                        "unlocked": not missing and self._stage_ok(state.relationship_stage, ep.min_relationship_stage),
                    }
                )
        return {
            "session_id": session_id,
            "custom_flags": state.custom_flags,
            "next_turn_anchor": state.next_turn_anchor,
            "next_turn_anchor_for_turn": state.next_turn_anchor_for_turn,
            "gates": gates,
        }

    @staticmethod
    def _stage_ok(cur: str, req: str) -> bool:
        if req not in STAGE_ORDER or cur not in STAGE_ORDER:
            return True
        return STAGE_ORDER.index(cast(Any, cur)) >= STAGE_ORDER.index(cast(Any, req))

    def canon_browser(
        self,
        character_id: str,
        *,
        session_id: str | None = None,
        producer_only: bool = False,
        query: str = "",
        limit: int = 200,
        session_state: CharacterState | None = None,
    ) -> dict[str, Any]:
        pack = self.bridge.assets.get_canon_episodes(character_id)
        cfg = self.bridge.assets.get_config().pipeline.context_budget.canon_story_rag
        prod_terms = list(getattr(cfg, "producer_episode_terms", ["制作人"]))
        st = session_state
        q = query.strip().lower()
        items: list[dict[str, Any]] = []
        for ep in pack.episodes:
            prod = is_producer_episode(ep, prod_terms)
            if producer_only and not prod:
                continue
            if q and not (
                q in ep.title.lower()
                or q in ep.id.lower()
                or q in ep.summary.lower()
                or any(q in k.lower() for k in ep.keywords)
            ):
                continue
            missing = (
                [f for f in ep.required_flags if not st.custom_flags.get(f)]
                if st is not None
                else list(ep.required_flags)
            )
            stage_ok = (
                self._stage_ok(st.relationship_stage, ep.min_relationship_stage)
                if st is not None
                else None
            )
            items.append(
                {
                    "id": ep.id,
                    "story_id": ep.story_id,
                    "title": ep.title,
                    "summary": ep.summary[:220],
                    "participants": ep.participants,
                    "episode_kind": ep.episode_kind,
                    "is_producer_episode": prod,
                    "enabled": ep.enabled,
                    "split": ep.split,
                    "min_relationship_stage": ep.min_relationship_stage,
                    "required_flags": ep.required_flags,
                    "missing_flags": missing,
                    "stage_ok": stage_ok,
                    "gate_pass": bool(ep.enabled and not missing and (stage_ok is not False)),
                }
            )
            if len(items) >= max(1, min(limit, 1000)):
                break
        return {
            "character_id": character_id,
            "total_pack": len(pack.episodes),
            "returned": len(items),
            "items": items,
        }

    async def canon_browser_for_session(
        self,
        session_id: str,
        *,
        producer_only: bool = False,
        query: str = "",
    ) -> dict[str, Any]:
        state = await self.bridge.store.get_state(session_id)
        return self.canon_browser(
            state.character_id,
            session_id=session_id,
            producer_only=producer_only,
            query=query,
            session_state=state,
        )

    # ------------------------------------------------------------------
    # RAG dry-run (#9) & saved test cases (试金石批量预演)
    # ------------------------------------------------------------------
    async def rag_dry_run(
        self,
        *,
        session_id: str | None = None,
        query: str,
        character_id: str | None = None,
        extra_overrides: dict[str, Any] | None = None,
        speaker_policy: SpeakerPolicy | None = None,
        use_sandbox_state: bool = False,
    ) -> dict[str, Any]:
        if not query.strip():
            raise ValueError("试金石 query 不能为空")
        base = self.turn_overrides_for_session(session_id) if session_id else None
        payload: dict[str, Any] = base.model_dump() if base else {}
        payload.update(extra_overrides or {})
        payload["dry_run_only"] = True
        ov = TurnDebugOverrides.model_validate(payload)

        target_sid = session_id or ""
        target_orch: TurnOrchestrator = self.bridge.orchestrator
        use_sandbox = use_sandbox_state or not session_id
        if use_sandbox:
            cid = character_id or self._default_character_id()
            target_sid = f"dry_{os.urandom(4).hex()}"
            sb_store, sb_orch = await self._ensure_sandbox()
            st = self.bridge.assets.get_initial_state(cid, target_sid)
            await sb_store.create_session(st)
            target_orch = sb_orch
        elif not target_sid:
            raise ValueError("dry_run 需要 session_id 或 character_id")

        policy = speaker_policy
        if policy is None and session_id:
            policy = self._default_policy_for_session(session_id)

        t0 = time.perf_counter()
        trace_data: dict[str, Any] | None = None
        try:
            async for evt in target_orch.run_turn_stream(
                session_id=target_sid,
                user_input=query.strip(),
                speaker_policy=policy,
                group_context=self._group_context_for(session_id, None),
                overrides=ov,
            ):
                if evt.event == "trace_complete":
                    trace_data = dict(evt.data)
        except SessionConflictError as exc:
            raise ValueError("该会话正在处理真实消息，请稍后再做只检索预演") from exc
        dt_ms = round((time.perf_counter() - t0) * 1000, 1)
        if trace_data is None:
            return {
                "ok": False,
                "dry_run": True,
                "llm_tokens_used": 0,
                "elapsed_ms": dt_ms,
                "note": "未产生 trace_complete（可能命中 PreGate 短路或被断连）",
            }
        trace = TurnTrace.model_validate(trace_data)
        rag = trace.rag_retrieval
        return {
            "ok": True,
            "dry_run": True,
            "llm_tokens_used": 0,
            "elapsed_ms": dt_ms,
            "session_id": session_id,
            "query": query,
            "lorebook_hits": list(trace.lorebook_hits),
            "canon_hit_ids": [h.episode_id for h in rag.canon_story_hits],
            "episodic_hit_ids": [h.memory_id for h in rag.episodic_hits],
            "injected_canon_ids": list(trace.injected_canon_ids),
            "injected_context_counts": dict(trace.injected_context_counts),
            "retrieval_status": rag.retrieval_status,
            "canon_top_candidates": rag.canon_top_candidates,
            "trimmed_items": list(trace.trimmed_items),
            "ephemeral_tail_preview": trace.ephemeral_tail[:6000],
        }

    def _default_character_id(self) -> str:
        chars = self.bridge.assets.list_characters()
        if chars:
            return str(chars[0].id)
        return str(self.bridge.config.default_character_id)

    def _default_policy_for_session(self, session_id: str) -> SpeakerPolicy | None:
        _ch, _gid, actor = self._parse_identity(session_id)
        if actor and hasattr(self.bridge, "build_speaker_policy"):
            return cast(SpeakerPolicy | None, self.bridge.build_speaker_policy(actor))
        return None

    def _parse_identity(self, session_id: str) -> tuple[str, str, str]:
        from backend.adapters.qq_bot.session_router import parse_session_id

        ch, gid, aid = parse_session_id(session_id, self.bridge.config.group_session_scope)
        return str(ch), str(gid), str(aid)

    def _group_context_for(
        self, session_id: str | None, override: GroupContext | None
    ) -> GroupContext | None:
        if override is not None:
            return override
        if session_id and session_id.startswith("qq_grp_"):
            ch, gid, aid = self._parse_identity(session_id)
            if ch == "group":
                return GroupContext(
                    mode="group",
                    group_name="控制台测试群",
                    group_scope=gid or session_id,
                    speaker_id=aid or "console_tester",
                    speaker_name="测试群友",
                    mentioned_bot=True,
                    force_reply=True,
                )
        return None

    def list_test_cases(self) -> list[dict[str, Any]]:
        cases: list[dict[str, Any]] = getattr(self, "_test_cases", [])
        return list(cases)

    def upsert_test_case(self, body: dict[str, Any]) -> dict[str, Any]:
        cases: list[dict[str, Any]] = getattr(self, "_test_cases", [])
        cid = str(body.get("id") or f"tc_{os.urandom(3).hex()}")
        item: dict[str, Any] = {
            "id": cid,
            "name": str(body.get("name") or "未命名试金石"),
            "session_id": str(body.get("session_id") or ""),
            "character_id": str(body.get("character_id") or self._default_character_id()),
            "query": str(body.get("query") or ""),
            "expect_canon_ids": [str(x) for x in body.get("expect_canon_ids", [])],
            "forbid_canon_ids": [str(x) for x in body.get("forbid_canon_ids", [])],
            "expect_lore_ids": [str(x) for x in body.get("expect_lore_ids", [])],
            "expect_min_episodic": int(body.get("expect_min_episodic") or 0),
            "overrides": body.get("overrides") if isinstance(body.get("overrides"), dict) else {},
        }
        replaced = False
        for i, c in enumerate(cases):
            if c.get("id") == cid:
                cases[i] = item
                replaced = True
                break
        if not replaced:
            cases.append(item)
        self._test_cases = cases
        self._save_persisted_state()
        self.audit("testcase.upsert", target=cid, after=item)
        return item

    def delete_test_case(self, case_id: str) -> bool:
        cases: list[dict[str, Any]] = getattr(self, "_test_cases", [])
        new_cases = [c for c in cases if c.get("id") != case_id]
        changed = len(new_cases) != len(cases)
        self._test_cases = new_cases
        if changed:
            self._save_persisted_state()
        return changed

    async def run_test_cases(self, case_ids: list[str] | None = None) -> dict[str, Any]:
        wanted = set(case_ids or [])
        cases = [
            c
            for c in self.list_test_cases()
            if not wanted or str(c.get("id")) in wanted
        ]
        results: list[dict[str, Any]] = []
        for c in cases:
            try:
                sid = str(c.get("session_id") or "") or None
                res = await self.rag_dry_run(
                    session_id=sid,
                    query=str(c.get("query") or ""),
                    character_id=str(c.get("character_id") or "") or None,
                    extra_overrides=c.get("overrides") or {},
                    use_sandbox_state=sid is None,
                )
                failures: list[str] = []
                got_canon = set(res.get("injected_canon_ids") or res.get("canon_hit_ids") or [])
                got_lore = set(res.get("lorebook_hits") or [])
                if not res.get("ok"):
                    failures.append(str(res.get("note") or "dry_run 未返回结果"))
                for cid in c.get("expect_canon_ids", []):
                    if cid not in got_canon:
                        failures.append(f"未注入预期剧情 {cid}")
                for cid in c.get("forbid_canon_ids", []):
                    if cid in got_canon:
                        failures.append(f"注入了禁止剧情 {cid}")
                for lid in c.get("expect_lore_ids", []):
                    if lid not in got_lore:
                        failures.append(f"未命中预期世界书 {lid}")
                min_ep = int(c.get("expect_min_episodic") or 0)
                ep_count = int((res.get("injected_context_counts") or {}).get("episodic") or 0)
                if ep_count < min_ep:
                    failures.append(f"情景记忆注入 {ep_count} < 期望 {min_ep}")
                results.append(
                    {
                        "id": c["id"],
                        "name": c["name"],
                        "query": c["query"],
                        "passed": not failures,
                        "failures": failures,
                        "canon_hit_ids": res.get("canon_hit_ids", []),
                        "injected_canon_ids": res.get("injected_canon_ids", []),
                        "lorebook_hits": res.get("lorebook_hits", []),
                        "episodic_injected": ep_count,
                        "elapsed_ms": res.get("elapsed_ms"),
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "id": c.get("id"),
                        "name": c.get("name"),
                        "query": c.get("query"),
                        "passed": False,
                        "failures": [f"{type(exc).__name__}: {exc}"],
                    }
                )
        passed = sum(1 for r in results if r["passed"])
        return {
            "total": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "llm_tokens_used": 0,
            "results": results,
        }

    # ------------------------------------------------------------------
    # Trace detail & Prefix Cache / assembly inspector (#10)
    # ------------------------------------------------------------------
    async def trace_detail(
        self,
        *,
        trace_id: str = "",
        session_id: str = "",
        turn_index: int | None = None,
    ) -> dict[str, Any]:
        store_any, trace = await self._find_trace_in_stores(trace_id, session_id, turn_index)
        if trace is None:
            raise SessionNotFoundError("未找到对应 TurnTrace（可能尚未生成或被重置）")
        prev_trace = (
            await store_any.get_trace_by_turn(trace.session_id, trace.turn_index - 1)
            if trace.turn_index > 0
            else None
        )
        messages = await store_any.get_messages(trace.session_id)
        snap = trace.state_snapshot
        prev_snap: dict[str, Any] = prev_trace.state_snapshot if prev_trace else {}
        state_diff: dict[str, Any] = {}
        for k in set(snap) | set(prev_snap):
            if snap.get(k) != prev_snap.get(k):
                state_diff[k] = {"before": prev_snap.get(k), "after": snap.get(k)}
        same_prefix = bool(prev_trace and prev_trace.system_prompt_hash == trace.system_prompt_hash)
        rag = trace.rag_retrieval
        exposed = public_reader_trace(trace.model_dump(mode="json"))
        return {
            "trace": exposed,
            "cache_compare": {
                "has_previous_turn": prev_trace is not None,
                "previous_hash": prev_trace.system_prompt_hash if prev_trace else "",
                "current_hash": trace.system_prompt_hash,
                "system_prefix_identical": same_prefix,
            },
            "state_diff_from_prev_trace": state_diff,
            "recent_messages_count": len(messages),
            "summary": {
                "session_id": trace.session_id,
                "turn_index": trace.turn_index,
                "trace_id": trace.trace_id,
                "execution_path": trace.execution_path,
                "aborted": trace.aborted,
                "dry_run": trace.dry_run,
                "is_owner": trace.speaker_policy.is_owner if trace.speaker_policy else None,
                "speaker_role_label": trace.speaker_policy.role_label if trace.speaker_policy else "",
                "injected_context_counts": trace.injected_context_counts,
                "canon_candidates_count": len(rag.canon_top_candidates),
                "retrieval_status": exposed["rag_retrieval"]["retrieval_status"],
                "cache_metrics": trace.cache_metrics.model_dump(mode="json"),
                "state_gate": trace.state_gate,
                "post_gate": trace.post_gate.model_dump(mode="json"),
                "trimmed_items": trace.trimmed_items,
            },
        }

    # ------------------------------------------------------------------
    # Isolated sandbox chat + multi-speaker script simulator (#11, #12, #16)
    # ------------------------------------------------------------------







    # ------------------------------------------------------------------
    # State transition gate trial (#14)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Three-tier recovery (#18) & live group params (#19)
    # ------------------------------------------------------------------
    async def soft_recovery(self) -> dict[str, Any]:
        await self.bridge.drain_all(timeout_seconds=20.0)
        orch_any: Any = self.bridge.orchestrator
        for attr in ("_lore_vec_cache", "_world_fact_vec_cache"):
            cache = getattr(orch_any, attr, None)
            if isinstance(cache, dict):
                cache.clear()
        self.audit("recovery.soft", after={"drained": True})
        return {"ok": True, "tier": "soft", "actions": ["drain_all_queues", "clear_vector_caches"]}

    async def hot_reload(self) -> dict[str, Any]:
        assets_any: Any = self.bridge.assets
        root = getattr(assets_any, "root", None)
        if isinstance(root, Path):
            # Pre-validate all YAML/prompts/cards on a separate provider before mutating live.
            FileSystemAssetProvider(root)
        self.bridge.orchestrator.reload_config()
        for c in self.bridge.assets.list_characters():
            self.bridge._reload_jieba_for_character(c.id)
        orch_any: Any = self.bridge.orchestrator
        cache = getattr(orch_any, "_lore_vec_cache", None)
        if isinstance(cache, dict):
            cache.clear()
        if self._group_overrides:
            self._apply_group_overrides_live(self._group_overrides, persist=False)
        if self._understanding_overrides:
            self._apply_understanding_overrides_live(
                self._proactive_patch(self._understanding_overrides), persist=False
            )
        self.audit("recovery.hot_reload", after={"group_overrides_reapplied": list(self._group_overrides)})
        return {"ok": True, "tier": "hot_reload", "group_overrides_kept": sorted(self._group_overrides)}

    def _build_restart_command(self) -> list[str]:
        args = [
            a
            for a in sys.argv[1:]
            if a not in ("--open-browser", "--replace-console") and not a.startswith("--open-browser=")
        ]
        if "-m" not in args:
            args = ["-m", "backend.qq_bot", *args]
        return [sys.executable, *args]

    async def restart_process(self, confirm: bool = False) -> dict[str, Any]:
        cmd = self._build_restart_command()
        root = Path(getattr(self.bridge.assets, "root", Path.cwd()))
        pid = os.getpid()
        if not confirm:
            return {
                "requires_confirm": True,
                "pid": pid,
                "command": cmd,
                "cwd": str(root),
                "note": "传 confirm=true 才会生成守护重启脚本并在优雅停机后拉起新进程。",
            }

        if self._restarter is not None:
            self._restarter(cmd, pid, root)
        else:
            if self._restart_helper is not None and self._restart_helper.poll() is None:
                raise SessionConflictError("已请求重启，请等待当前实例退出。")
            self._restart_helper = self._spawn_restart_helper(cmd, root)
        self.audit("recovery.graceful_restart", after={"pid": pid, "command": cmd})
        asyncio.create_task(self._delayed_exit())
        return {"restarting": True, "old_pid": pid, "command": cmd}

    @staticmethod
    def _spawn_restart_helper(cmd: list[str], cwd: Path) -> subprocess.Popen[bytes]:
        # Keep the sole pipe writer on this instance until exit. The helper never
        # probes or signals a PID, including on Windows where kill(pid, 0) is unsafe.
        script = (
            "import sys, subprocess\n"
            "if sys.stdin.buffer.read(1) == b'':\n"
            "    subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL, "
            "creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))\n"
        )
        flags = 0
        if sys.platform.startswith("win"):
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        return subprocess.Popen(
            [sys.executable, "-c", script, *cmd],
            cwd=str(cwd),
            stdin=subprocess.PIPE,
            creationflags=flags,
            close_fds=True,
        )

    async def _delayed_exit(self) -> None:
        await asyncio.sleep(self.exit_delay_seconds)
        try:
            await self.bridge.shutdown(timeout_seconds=10.0)
        except Exception:
            pass
        os._exit(0)

    def get_group_params(self) -> dict[str, Any]:
        cfg = self.bridge.assets.get_config()
        return {
            "group_chat": cfg.pipeline.group_chat.model_dump(mode="json"),
            # Read-only policy from the running engine, separate from editable overrides.
            "participation": cfg.pipeline.understanding.model_dump(include={
                "enabled", "social_enabled", "group_social_enabled", "group_motives_enabled",
                "group_everyday_enabled", "group_banter_enabled", "banter_exchange_seconds",
                "group_image_enabled", "image_candidate_limit",
                "everyday_max_chars", "everyday_candidate_limit", "social_candidate_limit",
            }),
            "understanding": {
                f: getattr(cfg.pipeline.understanding, f) for f in self._PROACTIVE_FIELDS
            },
            "understanding_overrides": dict(self._understanding_overrides),
            "runtime_settings": self.bridge.get_runtime_settings(),
            "persisted_overrides": dict(self._group_overrides),
        }

    def _apply_group_overrides_live(
        self, updates: dict[str, Any], *, persist: bool
    ) -> dict[str, Any]:
        cfg = self.bridge.assets.get_config()
        gc = cfg.pipeline.group_chat
        merged = {**gc.model_dump(), **updates}
        validated = GroupChatConfig.model_validate(merged)
        before = gc.model_dump(mode="json")
        for field in GroupChatConfig.model_fields:
            if hasattr(gc, field):
                setattr(gc, field, getattr(validated, field))
        orch_any: Any = self.bridge.orchestrator
        if hasattr(orch_any, "_willingness"):
            orch_any._willingness.update_config(gc)
        if hasattr(orch_any, "_pre_gate"):
            orch_any._pre_gate.update_config(cfg)
        if persist:
            self._group_overrides = {**self._group_overrides, **updates}
            self._save_persisted_state()
        self.audit(
            "group.update_params",
            before=before,
            after=validated.model_dump(mode="json"),
            note=f"persist={persist}",
        )
        return self.get_group_params()

    _PROACTIVE_FIELDS = (
        "probabilities", "cooldown_seconds", "quota_window", "quota_limit", "passive_baseline",
    )

    @classmethod
    def _proactive_patch(cls, updates: dict[str, Any]) -> dict[str, Any]:
        clean = {k: v for k, v in updates.items() if k in cls._PROACTIVE_FIELDS}
        patch = UnderstandingConfig.model_validate(clean).model_dump(exclude_unset=True)
        if "probabilities" in patch:
            probs = patch["probabilities"]
            if any(not math.isfinite(value) for value in probs.values()):
                raise ValueError("接话概率必须是有限数值")
            patch["probabilities"] = {k: max(0.0, min(1.0, v)) for k, v in probs.items()}
        return patch

    def _apply_understanding_overrides_live(
        self, patch: dict[str, Any], *, persist: bool
    ) -> None:
        uc = self.bridge.assets.get_config().pipeline.understanding
        before = {f: getattr(uc, f) for f in self._PROACTIVE_FIELDS}
        for field, value in patch.items():
            if field == "probabilities" and (persist or not self._legacy_probability_snapshot):
                value = {**uc.probabilities, **value}
            setattr(uc, field, value)
        if persist:
            # Only edited keys should shadow future YAML changes.
            if "probabilities" in patch:
                saved = self._understanding_overrides.get("probabilities", {})
                patch["probabilities"] = {**saved, **patch["probabilities"]}
            self._understanding_overrides.update(patch)
            self._save_persisted_state()
        self.audit(
            "understanding.update_proactive",
            before=before,
            after={f: getattr(uc, f) for f in self._PROACTIVE_FIELDS},
            note=f"persist={persist}",
        )

    def update_group_params(self, body: dict[str, Any]) -> dict[str, Any]:
        for key in ("group_chat", "runtime_settings", "understanding"):
            if key in body and not isinstance(body[key], dict):
                raise ValueError(f"{key} 必须是对象")
        gc_updates = body.get("group_chat", body)
        clean = {k: v for k, v in gc_updates.items() if k in GroupChatConfig.model_fields}
        rt = body.get("runtime_settings")
        patch = self._proactive_patch(body["understanding"]) if body.get("understanding") else {}
        # For mixed requests, check every later section before the first live mutation.
        if clean and (rt or patch):
            GroupChatConfig.model_validate(clean)
        if rt:
            self.bridge.update_runtime_settings(rt)
        if patch:
            self._apply_understanding_overrides_live(patch, persist=True)
        if not clean:
            return self.get_group_params()
        return self._apply_group_overrides_live(clean, persist=True)

    def clear_group_overrides(self) -> dict[str, Any]:
        self._group_overrides = {}
        self._understanding_overrides = {}
        self._legacy_probability_snapshot = False
        self._save_persisted_state()
        if hasattr(self.bridge.assets, "reload"):
            self.bridge.orchestrator.reload_config()
        self.audit("group.clear_overrides")
        return self.get_group_params()

    # ------------------------------------------------------------------
    # Group-level memory management (whole-group overview & batch ops)
    # ------------------------------------------------------------------








    # ------------------------------------------------------------------
    # Online backup & backup list (#20)
    # ------------------------------------------------------------------


