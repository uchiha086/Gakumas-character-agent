"""Console debug & operations services (adapter layer, composition-root side).

All destructive / external-side-effect helpers live outside `backend/engine/**`.
Sandbox turns run on a dedicated in-memory store + TurnOrchestrator and never touch
the live DB or the real QQ sender. RAG dry-runs use `TurnDebugOverrides(dry_run_only=True)`
which short-circuits before generation, `commit_turn` and post-turn enqueue.
"""

from __future__ import annotations

import asyncio
import json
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
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer2_context_rag.canon_retriever import is_producer_episode
from backend.engine.layer4_post_gate.state_transition_gate import StateTransitionGate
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

    def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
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
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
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
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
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


class ConsoleOps:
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
        self.exit_delay_seconds = float(exit_delay_seconds)
        self._read_switches: dict[str, dict[str, bool]] = {}
        self._injection_overrides: dict[str, dict[str, Any]] = {}
        self._cancelled_msg_ids: set[str] = set()
        self._flight_events: dict[str, tuple[str, asyncio.Event]] = {}
        self._async_audit: deque[dict[str, Any]] = deque(maxlen=400)
        self._audit_log: deque[dict[str, Any]] = deque(maxlen=600)
        self._sandbox_store: SQLiteSessionStore | None = None
        self._sandbox_orch: TurnOrchestrator | None = None
        self.fault_mode = ""
        self._sandbox_assets: FileSystemAssetProvider | None = None
        self._group_overrides: dict[str, Any] = {}
        self._understanding_overrides: dict[str, Any] = {}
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
                    self._understanding_overrides, persist=False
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
        clean_scopes = {s for s in scopes if s in _SELECTIVE_SCOPES}
        invalid = set(scopes) - _SELECTIVE_SCOPES
        if invalid:
            raise ValueError(f"不支持的重置范围: {sorted(invalid)}")
        if not clean_scopes:
            raise ValueError("至少勾选一个重置范围")
        await self.bridge.orchestrator.async_queue.drain_session(session_id)
        state_before = await self.bridge.store.get_state(session_id)
        backup_path: str | None = None
        if backup_first:
            backup = await self.create_backup(label="before_reset")
            backup_path = backup.get("path")

        store_any: Any = self.bridge.store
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
        # Ensure target session exists by creating from initial state if absent.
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
        new_state = await self.bridge.orchestrator.rollback_session(session_id, tgt)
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
        store_any: Any = self.bridge.store
        trace: TurnTrace | None = None
        if trace_id:
            trace = await store_any.get_trace_by_id(trace_id)
        if trace is None and session_id:
            if turn_index is not None:
                trace = await store_any.get_trace_by_turn(session_id, turn_index)
            else:
                traces = await self.bridge.store.get_traces(session_id, limit=1)
                trace = traces[0] if traces else None
        if trace is None:
            raise SessionNotFoundError("未找到对应 TurnTrace（可能尚未生成或被重置）")
        prev_trace = (
            await store_any.get_trace_by_turn(trace.session_id, trace.turn_index - 1)
            if trace.turn_index > 0
            else None
        )
        messages = await self.bridge.store.get_messages(trace.session_id)
        snap = trace.state_snapshot
        prev_snap: dict[str, Any] = prev_trace.state_snapshot if prev_trace else {}
        state_diff: dict[str, Any] = {}
        for k in set(snap) | set(prev_snap):
            if snap.get(k) != prev_snap.get(k):
                state_diff[k] = {"before": prev_snap.get(k), "after": snap.get(k)}
        same_prefix = bool(prev_trace and prev_trace.system_prompt_hash == trace.system_prompt_hash)
        rag = trace.rag_retrieval
        return {
            "trace": trace.model_dump(mode="json"),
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
                "retrieval_status": rag.retrieval_status,
                "cache_metrics": trace.cache_metrics.model_dump(mode="json"),
                "state_gate": trace.state_gate,
                "post_gate": trace.post_gate.model_dump(mode="json"),
                "trimmed_items": trace.trimmed_items,
            },
        }

    # ------------------------------------------------------------------
    # Isolated sandbox chat + multi-speaker script simulator (#11, #12, #16)
    # ------------------------------------------------------------------
    async def _ensure_sandbox(
        self, *, force_new: bool = False
    ) -> tuple[SQLiteSessionStore, TurnOrchestrator]:
        if force_new and self._sandbox_orch is not None:
            try:
                await self._sandbox_orch.async_queue.drain_all(timeout=5.0)
            except Exception:
                pass
            if self._sandbox_store is not None:
                await self._sandbox_store.close()
            self._sandbox_orch = None
            self._sandbox_store = None
        if self._sandbox_store is not None and self._sandbox_orch is not None:
            return self._sandbox_store, self._sandbox_orch

        sb_store = SQLiteSessionStore(":memory:")
        await sb_store.initialize()
        root_attr = getattr(self.bridge.assets, "root", None)
        if isinstance(root_attr, Path):
            sb_assets: Any = FileSystemAssetProvider(root_attr)
            self._sandbox_assets = sb_assets
        else:
            sb_assets = self.bridge.assets
        inner_llm: LLMClientProtocol = self.bridge.orchestrator._llm
        fault_llm = FaultInjectingLLM(inner_llm, lambda: self.fault_mode)
        embed_wrap = FaultEmbedProvider(
            getattr(self.bridge, "embedding_provider", None), lambda: self.fault_mode
        )
        sb_orch = TurnOrchestrator(
            assets=sb_assets,
            store=sb_store,
            llm_client=fault_llm,
            memory_store=sb_store,
            embedding_provider=embed_wrap,
            web_search=None,
            external_research=None,
        )
        self._sandbox_store = sb_store
        self._sandbox_orch = sb_orch
        return sb_store, sb_orch

    def set_fault_mode(self, mode: str) -> dict[str, Any]:
        if mode not in _FAULT_MODES:
            raise ValueError(f"未知故障模式: {mode}（可选 {list(_FAULT_MODES)}）")
        before = self.fault_mode
        self.fault_mode = mode
        self.audit("sandbox.fault_mode", before=before, after=mode, note="仅影响隔离沙盒")
        return {"fault_mode": mode, "scope": "sandbox_only"}

    async def reset_sandbox(self) -> dict[str, Any]:
        await self._ensure_sandbox(force_new=True)
        self.audit("sandbox.reset", target="sandbox")
        return {"reset": True}

    async def _ensure_sandbox_session(
        self,
        sandbox_orch_session_id: str,
        *,
        source_session_id: str | None,
        character_id: str | None,
        sync_from_real: bool,
    ) -> CharacterState:
        sb_store, _sb_orch = await self._ensure_sandbox()
        if not sync_from_real:
            try:
                st_cached: CharacterState = await sb_store.get_state(sandbox_orch_session_id)
                return st_cached
            except Exception:
                pass
        if source_session_id:
            try:
                real_state: CharacterState = await self.bridge.store.get_state(source_session_id)
                sb_state = real_state.model_copy(
                    update={"session_id": sandbox_orch_session_id}
                )
                try:
                    await sb_store.create_session(sb_state)
                except Exception:
                    await sb_store.update_state_columns(
                        sandbox_orch_session_id,
                        {
                            "affection": real_state.affection,
                            "relationship_stage": real_state.relationship_stage,
                            "mood": real_state.mood,
                            "custom_flags": dict(real_state.custom_flags),
                        },
                    )
                return sb_state
            except SessionNotFoundError:
                pass
        cid = character_id or self._default_character_id()
        st: CharacterState = self.bridge.assets.get_initial_state(cid, sandbox_orch_session_id)
        try:
            await sb_store.create_session(st)
        except Exception:
            pass
        return st

    async def sandbox_chat(
        self,
        *,
        session_id: str,
        text: str,
        character_id: str | None = None,
        speaker_openid: str | None = None,
        speaker_name: str = "",
        is_owner: bool | None = None,
        temperature: float | None = None,
        sync_from_real: bool = False,
        overrides: dict[str, Any] | None = None,
        dry_run: bool = False,
        group_mode: bool | None = None,
    ) -> dict[str, Any]:
        if not text.strip():
            raise ValueError("沙盒消息内容不能为空")
        sb_store, sb_orch = await self._ensure_sandbox()
        sb_sid = session_id if session_id.startswith("sb_") else f"sb_{session_id}"
        await self._ensure_sandbox_session(
            sb_sid,
            source_session_id=session_id,
            character_id=character_id,
            sync_from_real=sync_from_real,
        )
        st = await sb_store.get_state(sb_sid)
        ch, gid, parsed_aid = self._parse_identity(session_id)
        actor = (speaker_openid or "").strip() or (
            parsed_aid if ch == "group" or parsed_aid else f"sandbox_{st.character_id}"
        )
        policy = self.bridge.build_speaker_policy(actor) if actor else None
        if is_owner is True and (policy is None or not policy.is_owner):
            title = str(self.bridge.config.owner_role_title or "制作人")
            policy = SpeakerPolicy(is_owner=True, role_label=title, role_title=title)
        elif is_owner is False and policy is not None and policy.is_owner:
            policy = SpeakerPolicy(
                is_owner=False,
                role_label="群友",
                role_title=str(self.bridge.config.owner_role_title or "制作人"),
                max_affection=20.0,
                max_stage="close",
            )
        is_group = (ch == "group") if group_mode is None else group_mode
        gctx = GroupContext(
            mode="group" if is_group else "dm",
            group_name="沙盒群聊",
            group_scope=(gid or session_id or "") if is_group else "",
            speaker_id=actor,
            speaker_name=speaker_name or ("制作人" if (policy and policy.is_owner) else "沙盒群友"),
            mentioned_bot=True,
            force_reply=True,
        )
        ov_dict = dict(overrides or {})
        if temperature is not None:
            ov_dict["temperature_override"] = float(temperature)
        if dry_run:
            ov_dict["dry_run_only"] = True
        ov = TurnDebugOverrides.model_validate(ov_dict) if ov_dict else None

        trace_data: dict[str, Any] | None = None
        err_text = ""
        err_code = ""
        aborted = False
        tokens: list[str] = []
        try:
            async for evt in sb_orch.run_turn_stream(
                session_id=sb_sid,
                user_input=text.strip(),
                speaker_policy=policy,
                group_context=gctx,
                overrides=ov,
            ):
                if evt.event == "token":
                    if isinstance(evt.data, dict):
                        tokens.append(str(evt.data.get("delta") or evt.data.get("text") or ""))
                    elif isinstance(evt.data, str):
                        tokens.append(evt.data)
                elif evt.event == "trace_complete":
                    trace_data = dict(evt.data)
                elif evt.event == "error":
                    err_code = str(evt.data.get("code") or "error")
                    err_text = str(evt.data.get("message") or evt.data)
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
        trace: TurnTrace | None = TurnTrace.model_validate(trace_data) if trace_data else None
        if trace is not None:
            aborted = trace.aborted
        reply = trace.final_output if trace is not None else "".join(tokens)
        return {
            "sandbox_session_id": sb_sid,
            "session_id": session_id,
            "reply": reply,
            "error": err_text or None,
            "error_code": err_code or None,
            "aborted": aborted,
            "is_owner": bool(policy.is_owner) if policy else None,
            "speaker_role_label": policy.role_label if policy else "",
            "actor_openid": actor,
            "character_id": st.character_id,
            "fault_mode": self.fault_mode,
            "temperature": temperature,
            "trace_id": trace.trace_id if trace else "",
            "turn_index": trace.turn_index if trace else None,
            "injected_context_counts": trace.injected_context_counts if trace else {},
            "state_gate": trace.state_gate if trace else None,
            "post_gate": trace.post_gate.model_dump(mode="json") if trace else None,
            "trimmed_items": trace.trimmed_items if trace else [],
        }

    async def sandbox_rollback_last(self, sandbox_session_id: str) -> dict[str, Any]:
        _sb_store, sb_orch = await self._ensure_sandbox()
        st = await _sb_store.get_state(sandbox_session_id)
        if st.turn_count <= 0:
            raise ValueError("沙盒会话还没有可回退轮次")
        ns = await sb_orch.rollback_session(sandbox_session_id, st.turn_count - 1)
        return {"turn_count": ns.turn_count}

    async def run_group_script(
        self,
        *,
        script_id: str,
        steps: list[dict[str, Any]],
        character_id: str | None = None,
        temperature: float | None = None,
        reset_first: bool = True,
        group_openid: str = "sandbox_group",
    ) -> dict[str, Any]:
        if not steps:
            raise ValueError("剧本步骤不能为空")
        sb_base = f"sb_script_{script_id}"
        if reset_first:
            sb_store, _orch = await self._ensure_sandbox()
            try:
                await _orch.rollback_session(sb_base, 0)
            except Exception:
                pass
        out_steps: list[dict[str, Any]] = []
        for i, step in enumerate(steps[:30]):
            actor = str(step.get("actor_openid") or f"member_{i + 1}")
            name = str(step.get("sender_name") or step.get("name") or f"群友{i + 1}")
            content = str(step.get("content") or "")
            step_owner = step.get("is_owner")
            res = await self.sandbox_chat(
                session_id=sb_base,
                text=content,
                character_id=character_id,
                speaker_openid=actor,
                speaker_name=name,
                is_owner=bool(step_owner) if step_owner is not None else None,
                temperature=temperature,
                sync_from_real=False,
                group_mode=True,
            )
            res["step_index"] = i + 1
            res["sender_name"] = name
            out_steps.append(res)
            # Let sandbox post-turn memory jobs finish so next speaker sees realistic state.
            if self._sandbox_orch is not None:
                try:
                    await self._sandbox_orch.async_queue.drain_session(sb_base, timeout=25.0)
                except Exception:
                    pass
        return {
            "sandbox_session_id": sb_base,
            "group_openid": group_openid,
            "step_count": len(out_steps),
            "steps": out_steps,
            "note": "剧本仅写入隔离沙盒（内存 SQLite + Noop 发送），不触达真实 QQ 与正式 DB。",
        }

    # ------------------------------------------------------------------
    # State transition gate trial (#14)
    # ------------------------------------------------------------------
    async def state_gate_trial(
        self, session_id: str, proposed_delta: float
    ) -> dict[str, Any]:
        state = await self.bridge.store.get_state(session_id)
        cfg = self.bridge.assets.get_config()
        gate = StateTransitionGate(cfg)
        outcome = gate.settle_affection(
            state=state, proposed_delta=float(proposed_delta), now=utc_now()
        )
        policy = self._default_policy_for_session(session_id)
        return {
            "session_id": session_id,
            "current_affection": state.affection,
            "current_stage": state.relationship_stage,
            "speaker_max_affection": policy.max_affection if policy else None,
            "outcome": outcome.model_dump(mode="json"),
            "note": "纯函数试算，不写库、不改小时配额；真实 SpeakerPolicy 封顶仍由 PostTurnAnalyzer 执行。",
        }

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
            self._apply_understanding_overrides_live(self._understanding_overrides, persist=False)
        self.audit("recovery.hot_reload", after={"group_overrides_reapplied": list(self._group_overrides)})
        return {"ok": True, "tier": "hot_reload", "group_overrides_kept": sorted(self._group_overrides)}

    def _build_restart_command(self) -> list[str]:
        args = [
            a
            for a in sys.argv[1:]
            if a != "--open-browser" and not a.startswith("--open-browser=")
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
            self._spawn_restart_helper(cmd, pid, root)
        self.audit("recovery.graceful_restart", after={"pid": pid, "command": cmd})
        asyncio.create_task(self._delayed_exit())
        return {"restarting": True, "old_pid": pid, "command": cmd}

    @staticmethod
    def _spawn_restart_helper(cmd: list[str], old_pid: int, cwd: Path) -> None:
        script = (
            "import os, sys, time, subprocess\n"
            "cwd = sys.argv[1]\n"
            "pid = int(sys.argv[2])\n"
            "deadline = time.time() + 60\n"
            "while time.time() < deadline:\n"
            "    try:\n"
            "        os.kill(pid, 0)\n"
            "    except OSError:\n"
            "        break\n"
            "    time.sleep(0.5)\n"
            "subprocess.Popen(sys.argv[3:], cwd=cwd)\n"
        )
        flags = 0
        if sys.platform.startswith("win"):
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        subprocess.Popen(
            [sys.executable, "-c", script, str(cwd), str(old_pid), *cmd],
            cwd=str(cwd),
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

    def _apply_understanding_overrides_live(
        self, updates: dict[str, Any], *, persist: bool
    ) -> dict[str, Any]:
        cfg = self.bridge.assets.get_config()
        uc = cfg.pipeline.understanding
        merged = {**uc.model_dump(), **updates}
        probs = merged.get("probabilities")
        if isinstance(probs, dict):
            merged["probabilities"] = {
                str(k): max(0.0, min(1.0, float(v))) for k, v in probs.items()
            }
        validated = UnderstandingConfig.model_validate(merged)
        before = {f: getattr(uc, f) for f in self._PROACTIVE_FIELDS}
        for field in self._PROACTIVE_FIELDS:
            setattr(uc, field, getattr(validated, field))
        if persist:
            self._understanding_overrides = {**self._understanding_overrides, **updates}
            self._save_persisted_state()
        self.audit(
            "understanding.update_proactive",
            before=before,
            after={f: getattr(uc, f) for f in self._PROACTIVE_FIELDS},
            note=f"persist={persist}",
        )
        return self.get_group_params()

    def update_group_params(self, body: dict[str, Any]) -> dict[str, Any]:
        gc_updates = body.get("group_chat") if isinstance(body.get("group_chat"), dict) else body
        allowed = set(GroupChatConfig.model_fields)
        clean = {k: v for k, v in dict(gc_updates or {}).items() if k in allowed}
        rt = body.get("runtime_settings")
        if isinstance(rt, dict) and rt:
            self.bridge.update_runtime_settings(rt)
        ud = body.get("understanding")
        if isinstance(ud, dict) and ud:
            clean_u = {k: v for k, v in ud.items() if k in self._PROACTIVE_FIELDS}
            if clean_u:
                self._apply_understanding_overrides_live(clean_u, persist=True)
        if not clean:
            return self.get_group_params()
        return self._apply_group_overrides_live(clean, persist=True)

    def clear_group_overrides(self) -> dict[str, Any]:
        self._group_overrides = {}
        self._understanding_overrides = {}
        self._save_persisted_state()
        if hasattr(self.bridge.assets, "reload"):
            self.bridge.orchestrator.reload_config()
        self.audit("group.clear_overrides")
        return self.get_group_params()

    # ------------------------------------------------------------------
    # Group-level memory management (whole-group overview & batch ops)
    # ------------------------------------------------------------------
    async def _group_member_rows(self, group_openid: str) -> list[dict[str, Any]]:
        gid = group_openid.strip()
        if not gid:
            raise ValueError("group_openid 不能为空")
        grouped = await self.bridge.list_grouped_sessions()
        members: list[dict[str, Any]] = []
        seen: set[str] = set()
        for g in grouped.get("groups", []):
            if g.get("group_openid") != gid:
                continue
            for m in g.get("members", []):
                sid = str(m.get("session_id") or "")
                if sid and sid not in seen:
                    seen.add(sid)
                    members.append(m)
        return members

    async def group_memory_overview(
        self,
        group_openid: str,
        *,
        query: str = "",
        speaker_openid: str = "",
        kind: str = "all",
    ) -> dict[str, Any]:
        members_raw = await self._group_member_rows(group_openid)
        store_any: Any = self.bridge.store
        q = query.strip().lower()
        spk_filter = speaker_openid.strip()
        members: list[dict[str, Any]] = []
        items: list[dict[str, Any]] = []
        cids: set[str] = set()

        for m in members_raw:
            sid = str(m["session_id"])
            actor = str(m.get("actor_openid") or "")
            cid = str(m.get("character_id") or "")
            cids.add(cid)
            label = (
                str(m.get("member_alias") or "")
                or str(m.get("sender_name") or "")
                or f"群友{actor[-4:] if actor else sid[-4:]}"
            )
            slots: list[UserProfileSlot] = await store_any.list_profile_slots(cid, sid)
            ms_list: list[Milestone] = await store_any.list_milestones(cid, sid)
            eps: list[EpisodicMemory] = await store_any.list_episodic_memories(
                cid, sid, include_inactive=True
            )
            priv_slots = [s for s in slots if s.scope != "character_global"]
            priv_ms = [x for x in ms_list if x.scope != "character_global"]
            priv_eps = [e for e in eps if e.scope != "character_global"]
            counts = {
                "profile": len(priv_slots),
                "milestones": len(priv_ms),
                "episodic": len(priv_eps),
            }
            members.append(
                {
                    "session_id": sid,
                    "actor_openid": actor,
                    "member_alias": m.get("member_alias") or "",
                    "sender_name": m.get("sender_name") or "",
                    "label": label,
                    "is_owner": bool(m.get("is_owner")),
                    "character_id": cid,
                    "character_name": m.get("character_name") or cid,
                    "turn_count": m.get("turn_count") or 0,
                    "affection": m.get("affection") or 0,
                    "relationship_stage": m.get("relationship_stage") or "",
                    "counts": counts,
                }
            )
            if spk_filter and actor != spk_filter:
                continue

            def _want(kind_name: str) -> bool:
                return kind in ("all", kind_name)

            for s in priv_slots:
                text = f"{s.key} {s.value}"
                if _want("profile") and (not q or q in text.lower()):
                    items.append(
                        {
                            "kind": "profile",
                            "item_id": s.key,
                            "session_id": sid,
                            "actor_openid": actor,
                            "member_label": label,
                            "character_id": cid,
                            "title": s.key,
                            "content": s.value,
                            "speaker_id": s.speaker_id,
                            "scope": s.scope,
                            "pinned": s.pinned,
                            "status": "active",
                        }
                    )
            for x in priv_ms:
                text = f"{x.title} {x.summary}"
                if _want("milestone") and (not q or q in text.lower()):
                    items.append(
                        {
                            "kind": "milestone",
                            "item_id": x.id,
                            "session_id": sid,
                            "actor_openid": actor,
                            "member_label": label,
                            "character_id": cid,
                            "title": x.title,
                            "content": x.summary,
                            "speaker_id": x.speaker_id,
                            "scope": x.scope,
                            "pinned": x.pinned,
                            "status": "active",
                        }
                    )
            for e in priv_eps:
                text = f"{e.content} {' '.join(e.entities)} {e.event_date or ''}"
                if _want("episodic") and (not q or q in text.lower()):
                    items.append(
                        {
                            "kind": "episodic",
                            "item_id": e.id,
                            "session_id": sid,
                            "actor_openid": actor,
                            "member_label": label,
                            "character_id": cid,
                            "title": f"{e.category} · {e.event_date or '无日期'}",
                            "content": e.content,
                            "speaker_id": e.speaker_id,
                            "scope": e.scope,
                            "pinned": False,
                            "status": e.status,
                        }
                    )

        # Character-global shared memories (visible to ALL sessions of that character)
        global_items: list[dict[str, Any]] = []
        seen_global: set[str] = set()
        for cid in sorted(cids):
            geps: list[EpisodicMemory] = await store_any.list_episodic_memories(
                cid, "", include_inactive=True
            )
            for e in geps:
                if e.scope != "character_global" or e.id in seen_global:
                    continue
                seen_global.add(e.id)
                if q and q not in e.content.lower():
                    continue
                global_items.append(
                    {
                        "kind": "episodic",
                        "item_id": e.id,
                        "session_id": str(members_raw[0]["session_id"]) if members_raw else "",
                        "actor_openid": e.speaker_id,
                        "member_label": "角色全局共享",
                        "character_id": cid,
                        "title": f"{e.category} · scope=character_global",
                        "content": e.content,
                        "speaker_id": e.speaker_id,
                        "scope": e.scope,
                        "pinned": False,
                        "status": e.status,
                    }
                )

        return {
            "group_openid": group_openid,
            "group_alias": self.bridge.aliases.get_group_alias(group_openid),
            "group_session_scope": self.bridge.config.group_session_scope,
            "member_count": len(members),
            "members": members,
            "items": items[:1000],
            "total_matched": len(items),
            "global_shared": global_items,
            "note": "成员私有记忆按会话隔离；scope=character_global 为角色全局共享（该角色所有会话可见）。",
        }

    async def _group_character_pairs(
        self, group_openid: str, character_id: str = ""
    ) -> dict[str, str]:
        target = character_id.strip()
        if target:
            return {target: target}
        members_raw = await self._group_member_rows(group_openid)
        pairs: dict[str, str] = {}
        for m in members_raw:
            cid = str(m.get("character_id") or "").strip()
            if cid:
                pairs.setdefault(cid, str(m.get("character_name") or cid))
        return pairs

    async def group_public_memory_overview(
        self,
        group_openid: str,
        *,
        character_id: str = "",
        query: str = "",
        include_expired: bool = False,
    ) -> dict[str, Any]:
        gid = group_openid.strip()
        if not gid:
            raise ValueError("group_openid 不能为空")
        pairs = await self._group_character_pairs(gid, character_id)
        store_any: Any = self.bridge.store
        q = query.strip().lower()
        items: list[dict[str, Any]] = []
        scopes: list[dict[str, str]] = []
        for cid, cname in pairs.items():
            rows = await store_any.list_group_public_memories(
                cid,
                gid,
                include_inactive=True,
                include_expired=True,
            )
            scopes.append({"character_id": cid, "character_name": cname})
            for item in rows:
                if not include_expired and item.is_expired():
                    continue
                text = f"{item.content} {' '.join(item.keywords)}"
                if q and q not in text.lower():
                    continue
                items.append(
                    {
                        "memory_id": item.id,
                        "character_id": item.character_id,
                        "character_name": cname,
                        "group_scope": item.group_scope,
                        "content": item.content,
                        "category": item.category,
                        "confidence": item.confidence,
                        "effective_confidence": round(item.effective_confidence(), 3),
                        "keywords": item.keywords,
                        "source_message_ids": item.source_message_ids,
                        "source_speaker_ids": item.source_speaker_ids,
                        "mention_count": item.mention_count,
                        "active": item.active,
                        "expired": item.is_expired(),
                        "created_at": item.created_at.isoformat(),
                        "updated_at": item.updated_at.isoformat(),
                        "expires_at": item.expires_at.isoformat() if item.expires_at else None,
                    }
                )
        items.sort(key=lambda row: (row["effective_confidence"], row["updated_at"]), reverse=True)
        return {
            "group_openid": gid,
            "group_alias": self.bridge.aliases.get_group_alias(gid),
            "characters": scopes,
            "items": items,
            "total_matched": len(items),
            "note": "群公共记忆按角色×群隔离，来自公开群聊；不含私聊、画像槽位或关系推断。",
        }

    async def delete_group_public_memory(
        self,
        group_openid: str,
        memory_id: str,
        *,
        character_id: str = "",
    ) -> dict[str, Any]:
        gid = group_openid.strip()
        mid = memory_id.strip()
        if not gid or not mid:
            raise ValueError("group_openid 与 memory_id 不能为空")
        pairs = await self._group_character_pairs(gid, character_id)
        store_any: Any = self.bridge.store
        for cid in pairs:
            if await store_any.delete_group_public_memory(cid, gid, mid):
                self.audit(
                    "group.delete_public_memory",
                    target=mid,
                    after={"deleted": True, "character_id": cid, "group_openid": gid},
                )
                return {"deleted": True, "memory_id": mid, "character_id": cid}
        return {"deleted": False, "memory_id": mid, "character_id": character_id.strip()}

    async def clear_group_public_memory(
        self,
        group_openid: str,
        *,
        character_id: str = "",
    ) -> dict[str, Any]:
        gid = group_openid.strip()
        if not gid:
            raise ValueError("group_openid 不能为空")
        pairs = await self._group_character_pairs(gid, character_id)
        store_any: Any = self.bridge.store
        removed = 0
        per_character: list[dict[str, Any]] = []
        for cid in pairs:
            count = await store_any.clear_group_public_memories(cid, gid)
            removed += int(count or 0)
            per_character.append({"character_id": cid, "deleted": int(count or 0)})
        self.audit(
            "group.clear_public_memory",
            target=gid,
            after={"deleted": removed, "characters": per_character},
        )
        return {"group_openid": gid, "deleted": removed, "characters": per_character}

    async def group_batch_reset(
        self,
        group_openid: str,
        scopes: list[str],
        *,
        session_ids: list[str] | None = None,
        include_owner: bool = False,
        backup_first: bool = True,
    ) -> dict[str, Any]:
        members = await self._group_member_rows(group_openid)
        valid_sids = {str(m["session_id"]): m for m in members}
        if session_ids:
            unknown = [s for s in session_ids if s not in valid_sids]
            if unknown:
                raise ValueError(f"所选会话不属于该群或已不存在: {unknown[:3]}")
            targets = [valid_sids[s] for s in session_ids]
        else:
            targets = members
        # Destructive default: never touch Owner's session unless explicitly opted in.
        selected: list[dict[str, Any]] = []
        skipped_owner: list[str] = []
        for m in targets:
            if m.get("is_owner") and not include_owner:
                skipped_owner.append(str(m["session_id"]))
                continue
            selected.append(m)
        if not selected:
            raise ValueError("没有可重置的目标会话（若仅选制作人需勾选 include_owner）")

        backup_info: dict[str, Any] | None = None
        if backup_first:
            backup_info = await self.create_backup(label="before_group_reset")
        results: list[dict[str, Any]] = []
        for m in selected:
            sid = str(m["session_id"])
            try:
                r = await self.selective_reset(sid, scopes, backup_first=False)
                results.append({"session_id": sid, "ok": True, "turn_count": r["state"]["turn_count"]})
            except Exception as exc:
                results.append({"session_id": sid, "ok": False, "error": str(exc)})
        ok_n = sum(1 for r in results if r["ok"])
        self.audit(
            "group.batch_reset",
            target=group_openid,
            after={"scopes": scopes, "ok": ok_n, "total": len(results), "skipped_owner": skipped_owner},
        )
        return {
            "group_openid": group_openid,
            "scopes": scopes,
            "ok_count": ok_n,
            "total": len(results),
            "skipped_owner_sessions": skipped_owner,
            "backup": backup_info,
            "results": results,
        }

    async def group_broadcast_memory(
        self,
        group_openid: str,
        *,
        content: str,
        category: str = "shared_event",
        importance: float = 0.8,
        event_date: str | None = None,
        session_ids: list[str] | None = None,
        scope_mode: str = "member_copy",
        include_owner: bool = True,
    ) -> dict[str, Any]:
        clean = content.strip()
        if not clean:
            raise ValueError("共享记忆内容不能为空")
        members = await self._group_member_rows(group_openid)
        valid_sids = {str(m["session_id"]): m for m in members}
        if session_ids:
            unknown = [s for s in session_ids if s not in valid_sids]
            if unknown:
                raise ValueError(f"所选会话不属于该群或已不存在: {unknown[:3]}")
            targets = [valid_sids[s] for s in session_ids]
        else:
            targets = members
        targets = [m for m in targets if include_owner or not m.get("is_owner")]
        if not targets:
            raise ValueError("没有目标成员会话")

        written: list[dict[str, Any]] = []
        if scope_mode == "character_global":
            first_sid = str(targets[0]["session_id"])
            mem = await self.bridge.add_member_episodic_memory(
                first_sid,
                content=clean,
                category=category,
                importance=importance,
                event_date=event_date,
                speaker_id="*",
                scope="character_global",
            )
            written.append({"session_id": first_sid, "memory_id": mem.id, "speaker_id": "*"})
        elif scope_mode == "member_copy":
            shared_sid = f"qq_grp_{group_openid}"
            for m in targets:
                sid = str(m["session_id"])
                actor = str(m.get("actor_openid") or "")
                # Shared-group session uses "*" so every speaker in the room can recall;
                # per-user session binds to that member's speaker_id for isolation.
                spk = "*" if (sid == shared_sid or not actor) else actor
                mem = await self.bridge.add_member_episodic_memory(
                    sid,
                    content=clean,
                    category=category,
                    importance=importance,
                    event_date=event_date,
                    speaker_id=spk,
                    scope="session",
                )
                written.append({"session_id": sid, "memory_id": mem.id, "speaker_id": spk})
        else:
            raise ValueError("scope_mode 仅支持 member_copy 或 character_global")

        self.audit(
            "group.broadcast_memory",
            target=group_openid,
            after={"mode": scope_mode, "written": len(written), "content": clean[:60]},
        )
        return {
            "group_openid": group_openid,
            "scope_mode": scope_mode,
            "written_count": len(written),
            "rows": written,
            "note": (
                "已写入 1 条角色全局共享记忆（该角色所有会话可见）。"
                if scope_mode == "character_global"
                else "已按说话人边界写入各成员会话（各自归属其 speaker_id，不串他人记忆）。"
            ),
        }

    # ------------------------------------------------------------------
    # Online backup & backup list (#20)
    # ------------------------------------------------------------------
    async def create_backup(self, label: str = "manual") -> dict[str, Any]:
        store_any: Any = self.bridge.store
        p = await store_any.create_online_backup(label=label)
        assert isinstance(p, Path)
        info = {
            "path": str(p),
            "name": p.name,
            "size_bytes": p.stat().st_size,
            "created_at": utc_now().isoformat(),
        }
        self.audit("backup.create", after=info)
        return info

    def list_backups(self) -> list[dict[str, Any]]:
        db_dir = self._db_dir()
        if db_dir is None:
            return []
        bdir = db_dir / "backups"
        if not bdir.exists():
            return []
        files = sorted(
            bdir.glob("*.db"), key=lambda p: p.stat().st_mtime, reverse=True
        )[:30]
        out: list[dict[str, Any]] = []
        for p in files:
            st = p.stat()
            out.append(
                {
                    "name": p.name,
                    "path": str(p),
                    "size_bytes": st.st_size,
                    "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                }
            )
        return out

    async def close_sandbox(self) -> None:
        if self._sandbox_store is not None:
            try:
                await self._sandbox_store.close()
            except Exception:
                pass
        self._sandbox_store = None
        self._sandbox_orch = None
