"""QQ Bot console routes for live telemetry, sessions, knowledge and review."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.console_llm_routes import register_llm_routes
from backend.adapters.qq_bot.console_operator import require_operator
from backend.adapters.qq_bot.console_page import console_page
from backend.adapters.qq_bot.console_routes import register_debug_routes
from backend.adapters.qq_bot.console_ui_html import CONSOLE_HTML as _CONSOLE_HTML
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.qq_bot.sticker_console import register_sticker_routes
from backend.adapters.qq_bot.telemetry import QQTelemetryHub
from backend.engine.shared.errors import SessionConflictError, SessionNotFoundError


class SimulateRequest(BaseModel):
    channel_type: Literal["c2c", "group"] = "group"
    content: str = Field(min_length=1)
    group_openid: str = "grp_demo_001"
    actor_openid: str = "usr_demo_001"
    sender_name: str = ""
    burst: int = Field(default=1, ge=1, le=6)


class SwitchCharacterRequest(BaseModel):
    character_id: str = Field(min_length=1)


class AliasRequest(BaseModel):
    kind: Literal["group", "member"]
    openid: str = Field(min_length=1)
    alias: str = ""


class PatchStateUpdates(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mood: str | None = None
    expression: str | None = None
    affection: float | None = None
    relationship_stage: str | None = None
    scene: dict[str, Any] | None = None
    next_turn_anchor: str | None = None
    next_turn_anchor_for_turn: int | None = None
    custom_flags: dict[str, Any] | None = None


class PatchStateBody(BaseModel):
    updates: PatchStateUpdates = Field(default_factory=PatchStateUpdates)
    force: bool = False


class OwnerToggleRequest(BaseModel):
    actor_openid: str = Field(min_length=1)
    is_owner: bool
    session_id: str | None = None


class ProfileSlotBody(BaseModel):
    key: str = Field(min_length=1)
    value: str = Field(min_length=1)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class MilestoneBody(BaseModel):
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    pinned: bool = True
    force: bool = False


class EpisodicMemoryBody(BaseModel):
    content: str = Field(min_length=1)
    category: str = "shared_event"
    event_date: str | None = None
    importance: float = Field(default=0.7, ge=0.0, le=1.0)
    entities: list[str] = Field(default_factory=list)
    status: str | None = None


class KBEntryBody(BaseModel):
    entry: dict[str, Any] = Field(default_factory=dict)


class RuntimeSettingsPatch(BaseModel):
    send_bubbles_separately: bool | None = None
    reply_enabled: bool | None = None
    random_reply_enabled: bool | None = None
    random_reply_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    group_repeat_enabled: bool | None = Field(default=None, strict=True)
    group_repeat_probability: float | None = Field(default=None, strict=True, ge=0.0, le=1.0)
    collect_repeated_stickers: bool | None = Field(default=None, strict=True)
    avoid_group_at_reply: bool | None = None


def _sse_pack(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_qq_console_app(
    *,
    bridge: QQBotBridge,
    telemetry: QQTelemetryHub,
    mode_label: str = "mock",
    stream_shutdown: asyncio.Future[None] | None = None,
) -> FastAPI:
    app = FastAPI(title="anime-character-agent QQ Bot Console", version="2.3.0")
    ops = bridge.ops
    register_debug_routes(app, bridge, ops)
    register_llm_routes(app, bridge)
    register_sticker_routes(app, bridge, mode_label=mode_label)
    app.router.on_shutdown.append(ops.close_sandbox)

    def _console_operator(request: Request) -> None:
        require_operator(request, "console")

    op = [Depends(_console_operator)]

    @app.exception_handler(SessionConflictError)
    async def conflict(request: Request, exc: SessionConflictError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return console_page(mode_label, _CONSOLE_HTML)

    @app.get("/api/qq/snapshot")
    async def snapshot(limit: int = 200) -> dict[str, Any]:
        snap = telemetry.get_snapshot(limit=max(1, min(200, limit)))
        snap["mode"] = mode_label
        snap["extra"] = bridge.get_extra_info()
        snap["extra"]["v60"]["delivery"] = bridge.delivery.summary()
        return snap

    @app.get("/api/qq/settings")
    async def get_settings() -> dict[str, Any]:
        return bridge.get_runtime_settings()

    @app.patch("/api/qq/settings", dependencies=op)
    async def patch_settings(body: RuntimeSettingsPatch) -> dict[str, Any]:
        payload = body.model_dump(exclude_none=True)
        try:
            return bridge.update_runtime_settings(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/qq/groups")
    async def list_groups() -> dict[str, Any]:
        return await bridge.list_grouped_sessions()

    @app.get("/api/qq/sessions/{session_id}/detail")
    async def session_detail(
        session_id: str,
        q: str = Query(default=""),
    ) -> dict[str, Any]:
        try:
            return await bridge.get_member_detail(session_id, knowledge_query=q)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/qq/sessions/{session_id}/state", dependencies=op)
    async def patch_session_state(session_id: str, body: PatchStateBody) -> dict[str, Any]:
        try:
            updated = await bridge.patch_member_state(
                session_id, body.updates.model_dump(exclude_unset=True), force=body.force
            )
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return updated.model_dump(mode="json")

    @app.post("/api/qq/owners", dependencies=op)
    async def set_owner(req: OwnerToggleRequest) -> dict[str, Any]:
        try:
            return await bridge.set_owner_openid(
                req.actor_openid, req.is_owner, session_id=req.session_id
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/qq/sessions/{session_id}/memories/profile", dependencies=op)
    async def upsert_profile(session_id: str, body: ProfileSlotBody) -> dict[str, Any]:
        try:
            slot = await bridge.upsert_member_profile_slot(
                session_id, key=body.key, value=body.value, confidence=body.confidence
            )
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return slot.model_dump(mode="json")

    @app.delete("/api/qq/sessions/{session_id}/memories/profile/{key}", dependencies=op)
    async def delete_profile(session_id: str, key: str) -> dict[str, Any]:
        try:
            deleted = await bridge.delete_member_profile_slot(session_id, key)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"deleted": deleted, "key": key}

    @app.post("/api/qq/sessions/{session_id}/memories/milestones", dependencies=op)
    async def add_milestone(session_id: str, body: MilestoneBody) -> dict[str, Any]:
        try:
            ms = await bridge.add_member_milestone(
                session_id,
                title=body.title,
                summary=body.summary,
                pinned=body.pinned,
                force=body.force,
            )
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return ms.model_dump(mode="json")

    @app.delete("/api/qq/sessions/{session_id}/memories/milestones/{milestone_id}", dependencies=op)
    async def delete_milestone(session_id: str, milestone_id: str) -> dict[str, Any]:
        deleted = await bridge.delete_member_milestone(session_id, milestone_id)
        return {"deleted": deleted, "milestone_id": milestone_id}

    @app.post("/api/qq/sessions/{session_id}/memories/episodic", dependencies=op)
    async def add_episodic(session_id: str, body: EpisodicMemoryBody) -> dict[str, Any]:
        try:
            mem = await bridge.add_member_episodic_memory(
                session_id,
                content=body.content,
                category=body.category,
                event_date=body.event_date,
                importance=body.importance,
                entities=body.entities,
            )
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return mem.model_dump(mode="json")

    @app.patch("/api/qq/sessions/{session_id}/memories/episodic/{memory_id}", dependencies=op)
    async def update_episodic(
        session_id: str, memory_id: str, body: EpisodicMemoryBody
    ) -> dict[str, Any]:
        try:
            mem = await bridge.update_member_episodic_memory(
                session_id,
                memory_id,
                content=body.content,
                category=body.category,
                event_date=body.event_date,
                importance=body.importance,
                entities=body.entities,
                status=body.status,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if mem is None:
            raise HTTPException(status_code=404, detail="Episodic memory not found.")
        return mem.model_dump(mode="json")

    @app.delete("/api/qq/sessions/{session_id}/memories/episodic/{memory_id}", dependencies=op)
    async def delete_episodic(session_id: str, memory_id: str) -> dict[str, Any]:
        deleted = await bridge.delete_member_episodic_memory(session_id, memory_id)
        return {"deleted": deleted, "memory_id": memory_id}

    @app.post("/api/qq/characters/{character_id}/lorebook", dependencies=op)
    async def upsert_lore(character_id: str, body: KBEntryBody) -> dict[str, Any]:
        try:
            entry = bridge.upsert_lorebook_entry(character_id, body.entry)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return entry.model_dump(mode="json")

    @app.delete("/api/qq/characters/{character_id}/lorebook/{entry_id}", dependencies=op)
    async def delete_lore(character_id: str, entry_id: str) -> dict[str, Any]:
        try:
            deleted = bridge.delete_lorebook_entry(character_id, entry_id)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"deleted": deleted, "entry_id": entry_id}

    @app.post("/api/qq/characters/{character_id}/relationships", dependencies=op)
    async def upsert_relationship(character_id: str, body: KBEntryBody) -> dict[str, Any]:
        try:
            entry = bridge.upsert_relationship_entry(character_id, body.entry)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return entry.model_dump(mode="json")

    @app.delete("/api/qq/characters/{character_id}/relationships/{entry_id}", dependencies=op)
    async def delete_relationship(character_id: str, entry_id: str) -> dict[str, Any]:
        try:
            deleted = bridge.delete_relationship_entry(character_id, entry_id)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"deleted": deleted, "entry_id": entry_id}

    @app.post("/api/qq/aliases", dependencies=op)
    async def set_alias(req: AliasRequest) -> dict[str, Any]:
        bridge.aliases.set_alias(req.kind, req.openid, req.alias)
        return {"saved": True, "aliases": bridge.aliases.dump_aliases()}

    @app.get("/api/qq/stream")
    async def stream_events() -> StreamingResponse:
        async def _gen() -> AsyncIterator[str]:
            sub = telemetry.subscribe()
            # Finish the SSE response before Uvicorn waits for open HTTP requests.
            closing = stream_shutdown or asyncio.get_running_loop().create_future()
            event = asyncio.create_task(sub.get())
            try:
                while not closing.done():
                    await asyncio.wait((event, closing), timeout=15.0, return_when=asyncio.FIRST_COMPLETED)
                    if closing.done():
                        break
                    if event.done():
                        yield _sse_pack(event.result())
                        event = asyncio.create_task(sub.get())
                    else:
                        yield ": keepalive\n\n"
            except asyncio.CancelledError:
                return
            finally:
                telemetry.unsubscribe(sub)
                event.cancel()
                await asyncio.gather(event, return_exceptions=True)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.post("/api/qq/simulate", dependencies=op)
    async def simulate(req: SimulateRequest) -> dict[str, Any]:
        use_isolated = mode_label != "mock" or getattr(bridge.store, "db_file_path", None) is not None
        msg_ids: list[str] = []
        for idx in range(req.burst):
            mid = f"sim_{uuid.uuid4().hex[:8]}_{idx + 1}"
            text = req.content if req.burst == 1 else f"{req.content} (#{idx + 1})"
            incoming = QQIncomingMessage(
                channel_type=req.channel_type,
                msg_id=mid,
                content=f"<@!bot> {text}" if req.channel_type == "group" else text,
                user_openid=req.actor_openid if req.channel_type == "c2c" else "",
                group_openid=req.group_openid if req.channel_type == "group" else "",
                member_openid=req.actor_openid if req.channel_type == "group" else "",
                sender_name=req.sender_name,
                simulated=True,
            )
            if use_isolated:
                await ops.simulate_incoming(incoming)
            else:
                await bridge.handle_incoming(incoming)
            msg_ids.append(mid)
        return {"accepted": len(msg_ids), "msg_ids": msg_ids, "isolated": use_isolated}

    @app.post("/api/qq/sessions/{session_id}/reset", dependencies=op)
    async def reset_session(session_id: str) -> dict[str, Any]:
        await bridge.reset_session(session_id)
        return {"reset": True, "session_id": session_id}

    @app.post("/api/qq/sessions/{session_id}/switch", dependencies=op)
    async def switch_character(session_id: str, req: SwitchCharacterRequest) -> dict[str, Any]:
        try:
            await bridge.switch_session_character(session_id, req.character_id)
        except SessionConflictError:
            raise
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"switched": True, "session_id": session_id, "character_id": req.character_id}

    @app.post("/api/qq/safety/reload", dependencies=op)
    async def reload_safety() -> dict[str, Any]:
        count = bridge.safety_filter.reload()
        return {"reloaded": True, "rule_count": count}

    return app
