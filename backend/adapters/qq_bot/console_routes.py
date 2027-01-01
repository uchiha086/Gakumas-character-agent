"""FastAPI routes for the console debug & ops toolkit (`/api/qq/ops/*`)."""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.console_operator import require_operator
from backend.adapters.qq_bot.console_ops import ConsoleOps
from backend.engine.shared.errors import (
    SessionConflictError,
    SessionNotFoundError,
)


class DictBody(BaseModel):
    data: dict[str, Any] = Field(default_factory=dict)


class SelectiveResetBody(BaseModel):
    scopes: list[str] = Field(default_factory=list)
    backup_first: bool = False


class PresetBody(BaseModel):
    force: bool = False


class SwitchesBody(BaseModel):
    switches: dict[str, Any] = Field(default_factory=dict)
    injection_overrides: dict[str, Any] | None = None


class MemoryControlBody(BaseModel):
    kind: str
    item_id: str
    pinned: bool | None = None
    enabled: bool | None = None
    scope: str = "session"


class CopyMemoryBody(BaseModel):
    target_session_id: str
    mode: str = "merge"
    kinds: list[str] = Field(default_factory=lambda: ["profile", "milestones", "episodic"])
    target_speaker_id: str | None = None


class ImportBundleBody(BaseModel):
    bundle: dict[str, Any]
    mode: str = "merge"
    kinds: list[str] | None = None
    target_speaker_id: str | None = None


class RollbackBody(BaseModel):
    target_turn: int | None = None


class AnchorFlagsBody(BaseModel):
    next_turn_anchor: str | None = None
    next_turn_anchor_for_turn: int | None = None
    flag_key: str = ""
    flag_value: Any = None
    delete_flag: bool = False


class DryRunBody(BaseModel):
    session_id: str | None = None
    query: str
    character_id: str | None = None
    overrides: dict[str, Any] = Field(default_factory=dict)
    use_sandbox_state: bool = False


class RunTestCasesBody(BaseModel):
    case_ids: list[str] = Field(default_factory=list)


class SandboxChatBody(BaseModel):
    session_id: str = "console_sandbox"
    text: str
    character_id: str | None = None
    speaker_openid: str | None = None
    speaker_name: str = ""
    is_owner: bool | None = None
    temperature: float | None = None
    sync_from_real: bool = False
    overrides: dict[str, Any] = Field(default_factory=dict)
    dry_run: bool = False
    group_mode: bool | None = None


class SandboxRollbackBody(BaseModel):
    sandbox_session_id: str


class SandboxFaultBody(BaseModel):
    mode: str = ""


class GroupScriptBody(BaseModel):
    script_id: str = "default"
    steps: list[dict[str, Any]] = Field(default_factory=list)
    character_id: str | None = None
    temperature: float | None = None
    reset_first: bool = True
    group_openid: str = "sandbox_group"


class StateGateTrialBody(BaseModel):
    proposed_delta: float


class QueueCancelBody(BaseModel):
    msg_ids: list[str] = Field(default_factory=list)


class QueueAbortBody(BaseModel):
    session_id: str


class RestartBody(BaseModel):
    confirm: bool = False


class BackupBody(BaseModel):
    label: str = "manual"


class GroupBatchResetBody(BaseModel):
    group_openid: str = Field(min_length=1)
    scopes: list[str] = Field(default_factory=list)
    session_ids: list[str] = Field(default_factory=list)
    include_owner: bool = False
    backup_first: bool = True


class GroupBroadcastBody(BaseModel):
    group_openid: str = Field(min_length=1)
    content: str = Field(min_length=1)
    category: str = "shared_event"
    importance: float = Field(default=0.8, ge=0.0, le=1.0)
    event_date: str | None = None
    session_ids: list[str] = Field(default_factory=list)
    scope_mode: str = "member_copy"
    include_owner: bool = True


class GroupSourceRevokeBody(BaseModel, extra="forbid"):
    group_openid: str = Field(min_length=1)
    character_id: str = Field(min_length=1)
    message_id: str = Field(min_length=1)


class GroupPublicMemoryDeleteBody(BaseModel):
    group_openid: str = Field(min_length=1)
    memory_id: str = Field(min_length=1)
    character_id: str = ""


class GroupPublicMemoryClearBody(BaseModel):
    group_openid: str = Field(min_length=1)
    character_id: str = ""


def _err(exc: Exception) -> HTTPException:
    if isinstance(exc, SessionNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, SessionConflictError):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=422, detail=str(exc))


def register_debug_routes(app: FastAPI, bridge: QQBotBridge, ops: ConsoleOps) -> None:
    """Register all `/api/qq/ops/*` endpoints on the console FastAPI app."""

    def _ops_operator(request: Request) -> None:
        require_operator(request, "ops")

    op = [Depends(_ops_operator)]

    @app.get("/api/qq/ops/switches/{session_id}")
    async def get_switches(session_id: str) -> dict[str, Any]:
        return ops.get_session_switches(session_id)

    @app.post("/api/qq/ops/switches/{session_id}", dependencies=op)
    async def set_switches(session_id: str, body: SwitchesBody) -> dict[str, Any]:
        if body.injection_overrides is not None:
            ops.set_injection_overrides(session_id, body.injection_overrides)
        if body.switches:
            return ops.set_session_switches(session_id, body.switches)
        return ops.get_session_switches(session_id)

    @app.post("/api/qq/ops/sessions/{session_id}/selective-reset", dependencies=op)
    async def selective_reset(session_id: str, body: SelectiveResetBody) -> dict[str, Any]:
        try:
            return await ops.selective_reset(
                session_id, body.scopes, backup_first=body.backup_first
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.get("/api/qq/ops/state-presets")
    async def state_presets() -> dict[str, Any]:
        return {"presets": ops.list_state_presets()}

    @app.post("/api/qq/ops/sessions/{session_id}/presets/{preset}", dependencies=op)
    async def apply_preset(
        session_id: str, preset: str, body: PresetBody
    ) -> dict[str, Any]:
        try:
            return await ops.apply_state_preset(session_id, preset, force=body.force)
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/sessions/{session_id}/memory-control", dependencies=op)
    async def memory_control(
        session_id: str, body: MemoryControlBody
    ) -> dict[str, Any]:
        try:
            return await ops.set_memory_pin_or_status(
                session_id,
                kind=body.kind,
                item_id=body.item_id,
                pinned=body.pinned,
                enabled=body.enabled,
                scope=body.scope,
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/sessions/{session_id}/inject-memory", dependencies=op)
    async def inject_memory(session_id: str, body: DictBody) -> dict[str, Any]:
        try:
            return await ops.inject_test_memory(session_id, body.data)
        except Exception as exc:
            raise _err(exc) from exc

    @app.get("/api/qq/ops/sessions/{session_id}/export")
    async def export_bundle(session_id: str) -> dict[str, Any]:
        try:
            return await ops.export_session_bundle(session_id)
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/sessions/{session_id}/import", dependencies=op)
    async def import_bundle(
        session_id: str, body: ImportBundleBody
    ) -> dict[str, Any]:
        try:
            return await ops.import_session_bundle(
                session_id,
                body.bundle,
                mode=body.mode,
                kinds=body.kinds,
                target_speaker_id=body.target_speaker_id,
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/sessions/{session_id}/copy-memories", dependencies=op)
    async def copy_memories(
        session_id: str, body: CopyMemoryBody
    ) -> dict[str, Any]:
        try:
            bundle = await ops.export_session_bundle(session_id)
            return await ops.import_session_bundle(
                body.target_session_id,
                bundle,
                mode=body.mode,
                kinds=body.kinds,
                target_speaker_id=body.target_speaker_id,
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/sessions/{session_id}/rollback", dependencies=op)
    async def rollback_session(session_id: str, body: RollbackBody) -> dict[str, Any]:
        try:
            return await ops.rollback_session(session_id, body.target_turn)
        except Exception as exc:
            raise _err(exc) from exc

    @app.get("/api/qq/ops/sessions/{session_id}/flags")
    async def get_flags(session_id: str) -> dict[str, Any]:
        try:
            return await ops.flag_gate_manager(session_id)
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/sessions/{session_id}/anchor-flags", dependencies=op)
    async def post_anchor_flags(
        session_id: str, body: AnchorFlagsBody
    ) -> dict[str, Any]:
        try:
            return await ops.update_anchor_and_flags(
                session_id,
                next_turn_anchor=body.next_turn_anchor,
                next_turn_anchor_for_turn=body.next_turn_anchor_for_turn,
                flag_key=body.flag_key,
                flag_value=body.flag_value,
                delete_flag=body.delete_flag,
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.get("/api/qq/ops/canon")
    async def canon_list(
        character_id: str = "",
        session_id: str = "",
        producer_only: bool = False,
        query: str = "",
    ) -> dict[str, Any]:
        try:
            if session_id:
                return await ops.canon_browser_for_session(
                    session_id, producer_only=producer_only, query=query
                )
            cid = character_id or ops._default_character_id()
            return ops.canon_browser(cid, producer_only=producer_only, query=query)
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/dry-run", dependencies=op)
    async def dry_run(body: DryRunBody) -> dict[str, Any]:
        try:
            return await ops.rag_dry_run(
                session_id=body.session_id or None,
                query=body.query,
                character_id=body.character_id,
                extra_overrides=body.overrides,
                use_sandbox_state=body.use_sandbox_state,
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.get("/api/qq/ops/test-cases")
    async def list_test_cases() -> dict[str, Any]:
        return {"items": ops.list_test_cases()}

    @app.post("/api/qq/ops/test-cases", dependencies=op)
    async def upsert_test_case(body: DictBody) -> dict[str, Any]:
        try:
            return ops.upsert_test_case(body.data)
        except Exception as exc:
            raise _err(exc) from exc

    @app.delete("/api/qq/ops/test-cases/{case_id}", dependencies=op)
    async def delete_test_case(case_id: str) -> dict[str, Any]:
        return {"deleted": ops.delete_test_case(case_id)}

    @app.post("/api/qq/ops/test-cases/run", dependencies=op)
    async def run_test_cases(body: RunTestCasesBody) -> dict[str, Any]:
        try:
            return await ops.run_test_cases(body.case_ids or None)
        except Exception as exc:
            raise _err(exc) from exc

    @app.get("/api/qq/ops/trace")
    async def trace_detail(
        trace_id: str = "",
        session_id: str = "",
        turn_index: int | None = None,
    ) -> dict[str, Any]:
        try:
            return await ops.trace_detail(
                trace_id=trace_id, session_id=session_id, turn_index=turn_index
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/sandbox/chat", dependencies=op)
    async def sandbox_chat(body: SandboxChatBody) -> dict[str, Any]:
        try:
            return await ops.sandbox_chat(
                session_id=body.session_id,
                text=body.text,
                character_id=body.character_id,
                speaker_openid=body.speaker_openid,
                speaker_name=body.speaker_name,
                is_owner=body.is_owner,
                temperature=body.temperature,
                sync_from_real=body.sync_from_real,
                overrides=body.overrides,
                dry_run=body.dry_run,
                group_mode=body.group_mode,
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/sandbox/rollback", dependencies=op)
    async def sandbox_rollback(body: SandboxRollbackBody) -> dict[str, Any]:
        try:
            return await ops.sandbox_rollback_last(body.sandbox_session_id)
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/sandbox/reset", dependencies=op)
    async def sandbox_reset() -> dict[str, Any]:
        return await ops.reset_sandbox()

    @app.post("/api/qq/ops/sandbox/fault", dependencies=op)
    async def sandbox_fault(body: SandboxFaultBody) -> dict[str, Any]:
        try:
            return ops.set_fault_mode(body.mode)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/qq/ops/sandbox/script", dependencies=op)
    async def sandbox_script(body: GroupScriptBody) -> dict[str, Any]:
        try:
            return await ops.run_group_script(
                script_id=body.script_id,
                steps=body.steps,
                character_id=body.character_id,
                temperature=body.temperature,
                reset_first=body.reset_first,
                group_openid=body.group_openid,
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/sessions/{session_id}/state-gate-trial", dependencies=op)
    async def state_gate_trial(
        session_id: str, body: StateGateTrialBody
    ) -> dict[str, Any]:
        try:
            return await ops.state_gate_trial(session_id, body.proposed_delta)
        except Exception as exc:
            raise _err(exc) from exc

    @app.get("/api/qq/ops/queue")
    async def queue_status() -> dict[str, Any]:
        return ops.queue_status()

    @app.post("/api/qq/ops/queue/cancel", dependencies=op)
    async def queue_cancel(body: QueueCancelBody) -> dict[str, Any]:
        return ops.cancel_queued(body.msg_ids)

    @app.post("/api/qq/ops/queue/abort", dependencies=op)
    async def queue_abort(body: QueueAbortBody) -> dict[str, Any]:
        return ops.abort_in_flight(body.session_id)

    @app.get("/api/qq/ops/async-audit")
    async def async_audit(
        session_id: str = "", limit: int = Query(default=100, ge=1, le=400)
    ) -> dict[str, Any]:
        return ops.list_async_audit(session_id or None, limit=limit)

    @app.get("/api/qq/ops/audit")
    async def audit_list(limit: int = Query(default=150, ge=1, le=600)) -> dict[str, Any]:
        return {"items": ops.list_audit(limit)}

    @app.post("/api/qq/ops/recovery/soft", dependencies=op)
    async def recovery_soft() -> dict[str, Any]:
        try:
            return await ops.soft_recovery()
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/recovery/hot", dependencies=op)
    async def recovery_hot() -> dict[str, Any]:
        try:
            return await ops.hot_reload()
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"热重载校验失败（未生效）: {exc}") from exc

    @app.post("/api/qq/ops/recovery/restart", dependencies=op)
    async def recovery_restart(body: RestartBody) -> dict[str, Any]:
        return await ops.restart_process(confirm=body.confirm)

    @app.get("/api/qq/ops/group-params")
    async def get_group_params() -> dict[str, Any]:
        return ops.get_group_params()

    @app.post("/api/qq/ops/group-params", dependencies=op)
    async def post_group_params(body: DictBody) -> dict[str, Any]:
        try:
            return ops.update_group_params(body.data)
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/group-params/clear", dependencies=op)
    async def clear_group_overrides() -> dict[str, Any]:
        try:
            return ops.clear_group_overrides()
        except Exception as exc:
            raise _err(exc) from exc

    @app.get("/api/qq/ops/group-memory")
    async def group_memory_overview(
        group_openid: str = "",
        query: str = "",
        speaker_openid: str = "",
        kind: str = "all",
    ) -> dict[str, Any]:
        try:
            return await ops.group_memory_overview(
                group_openid,
                query=query,
                speaker_openid=speaker_openid,
                kind=kind,
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/group-memory/delete-global", dependencies=op)
    async def group_delete_global_memory(body: DictBody) -> dict[str, Any]:
        ops._require_group_writes()
        mid = str(body.data.get("memory_id") or "").strip()
        if not mid:
            raise HTTPException(status_code=422, detail="memory_id 不能为空")
        store_any: Any = bridge.store
        ok = bool(await store_any.delete_episodic_memory("", mid))
        ops.audit("group.delete_global_memory", target=mid, after={"deleted": ok})
        return {"deleted": ok, "memory_id": mid}

    @app.get("/api/qq/ops/group-public-memory")
    async def group_public_memory_overview(
        group_openid: str = "",
        character_id: str = "",
        query: str = "",
        include_expired: bool = False,
    ) -> dict[str, Any]:
        try:
            return await ops.group_public_memory_overview(
                group_openid,
                character_id=character_id,
                query=query,
                include_expired=include_expired,
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/group-public-memory/revoke-source", dependencies=op)
    async def revoke_group_source(body: GroupSourceRevokeBody) -> dict[str, Any]:
        # Administrative scope is derived from the local console connection,
        # never from a speaker or admin flag in user-supplied JSON.
        try:
            return await ops.revoke_group_source(body.group_openid, body.character_id, body.message_id)
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/group-public-memory/delete", dependencies=op)
    async def group_public_memory_delete(body: GroupPublicMemoryDeleteBody) -> dict[str, Any]:
        try:
            return await ops.delete_group_public_memory(
                body.group_openid,
                body.memory_id,
                character_id=body.character_id,
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/group-public-memory/clear", dependencies=op)
    async def group_public_memory_clear(body: GroupPublicMemoryClearBody) -> dict[str, Any]:
        try:
            return await ops.clear_group_public_memory(
                body.group_openid,
                character_id=body.character_id,
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/group-memory/batch-reset", dependencies=op)
    async def group_batch_reset(body: GroupBatchResetBody) -> dict[str, Any]:
        try:
            return await ops.group_batch_reset(
                body.group_openid,
                body.scopes,
                session_ids=body.session_ids or None,
                include_owner=body.include_owner,
                backup_first=body.backup_first,
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.post("/api/qq/ops/group-memory/broadcast", dependencies=op)
    async def group_broadcast_memory(body: GroupBroadcastBody) -> dict[str, Any]:
        try:
            return await ops.group_broadcast_memory(
                body.group_openid,
                content=body.content,
                category=body.category,
                importance=body.importance,
                event_date=body.event_date,
                session_ids=body.session_ids or None,
                scope_mode=body.scope_mode,
                include_owner=body.include_owner,
            )
        except Exception as exc:
            raise _err(exc) from exc

    @app.get("/api/qq/ops/backups")
    async def list_backups() -> dict[str, Any]:
        return {"items": ops.list_backups()}

    @app.post("/api/qq/ops/backups", dependencies=op)
    async def create_backup(body: BackupBody) -> dict[str, Any]:
        try:
            return await ops.create_backup(body.label)
        except Exception as exc:
            raise _err(exc) from exc
