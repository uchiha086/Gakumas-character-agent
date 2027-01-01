"""FastAPI HTTP/SSE route registration extracted from backend.app.main (B7a)."""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Header, HTTPException, Query
from starlette.responses import StreamingResponse

from backend.app.http_contracts import (
    ChatStreamRequest,
    CreateSessionRequest,
    PatchStateRequest,
    RollbackRequest,
    TurnResponse,
)
from backend.engine.replay import ReplayMismatch, ReplayRequest, ReplayUnavailable
from backend.engine.shared.errors import (
    CharacterNotFoundError,
    ConfigValidationError,
    SessionConflictError,
    SessionNotFoundError,
)
from backend.engine.shared.models import RelationshipStage

if TYPE_CHECKING:
    from backend.adapters.asset_loader import FileSystemAssetProvider
    from backend.adapters.canon_store import InMemoryCanonStore
    from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
    from backend.adapters.sqlite_store import SQLiteSessionStore
    from backend.adapters.style_store import InMemoryStyleStore
    from backend.adapters.voice_model_store import InMemoryVoiceModelStore
    from backend.engine.orchestrator import TurnOrchestrator


def register_api_routes(
    app: FastAPI,
    *,
    assets: "FileSystemAssetProvider",
    store: "SQLiteSessionStore",
    orchestrator: "TurnOrchestrator",
    tokenizer: "PerCharacterJiebaTokenizer",
    canon_store: "InMemoryCanonStore",
    style_store: "InMemoryStyleStore",
    voice_store: "InMemoryVoiceModelStore",
    load_jieba_terms_fn: Callable[["FileSystemAssetProvider", "PerCharacterJiebaTokenizer"], None],
    format_sse_fn: Callable[..., str],
    turn_response_cls: type[TurnResponse],
    stage_rank: dict[RelationshipStage, int],
) -> None:
    """Register all HTTP and SSE routes on the FastAPI app instance."""
    reload_lock = asyncio.Lock()
    replay_readers = 0

    def require_local_write(session_id: str) -> None:
        # Generic HTTP clients cannot attest QQ room ownership or speaker authority.
        if session_id.startswith(("qq_grp_", "qq_c2c_")):
            raise HTTPException(409, detail="此入口无法核验 QQ 身份、代次或群权限，请通过 QQ 控制台管理会话。")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "version": app.version, "single_worker_only": True}

    @app.get("/api/characters")
    async def list_characters() -> list[dict[str, Any]]:
        return [
            {
                "id": c.id,
                "name": c.name,
                "version": c.version,
                "output_language": c.output_language,
                "source_culture": c.source_culture,
                "expressions": c.expressions,
            }
            for c in assets.list_characters()
        ]

    @app.post("/api/sessions")
    async def create_session(req: CreateSessionRequest) -> dict[str, Any]:
        sid = req.session_id or f"sess_{uuid.uuid4().hex[:10]}"
        require_local_write(sid)
        try:
            init_state = assets.get_initial_state(req.character_id, sid)
            with orchestrator.reserve_session(sid):
                summary = await store.create_session(init_state)
        except SessionConflictError as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        except CharacterNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return summary.model_dump(mode="json")

    @app.get("/api/sessions")
    async def list_sessions(
        character_id: str | None = Query(default=None),
    ) -> list[dict[str, Any]]:
        rows = await store.list_sessions(character_id=character_id)
        return [r.model_dump(mode="json") for r in rows]

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, Any]:
        require_local_write(session_id)
        try:
            with orchestrator.reserve_session(session_id):
                await orchestrator.drain_session_jobs(session_id)
                deleted = await store.delete_session(session_id)
                await orchestrator.retire_session_jobs(session_id)
        except (TimeoutError, SessionConflictError) as exc:
            raise HTTPException(409, detail="会话正在处理其他操作") from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return {"deleted": True, "session_id": session_id}

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatStreamRequest) -> StreamingResponse:
        require_local_write(req.session_id)
        max_input_chars = assets.get_config().gates.pre_gate.max_user_input_chars
        if len(req.user_input.strip()) > max_input_chars:
            raise HTTPException(
                status_code=413,
                detail=f"输入超过 {max_input_chars} 字上限，请分段发送",
            )
        try:
            await store.get_state(req.session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        try:
            orchestrator.acquire_session(req.session_id)
        except SessionConflictError as exc:
            raise HTTPException(
                status_code=409,
                detail=f"Session '{req.session_id}' already has an active turn.",
            ) from exc

        disconnected = asyncio.Event()

        async def event_gen() -> AsyncIterator[str]:
            try:
                async for evt in orchestrator.run_turn_stream(
                    session_id=req.session_id,
                    user_input=req.user_input,
                    disconnected=disconnected,
                    group_context=req.group_context,
                    pre_reserved=True,
                ):
                    if req.incremental_bubbles and evt.event in ("token", "bubbles"):
                        continue
                    if not req.incremental_bubbles and evt.event in ("bubble_chunk", "bubble_end"):
                        continue
                    yield format_sse_fn(evt.event, evt.data)
            except SessionConflictError as exc:
                yield format_sse_fn("error", {"code": "conflict", "message": str(exc)})
            except Exception:
                logging.getLogger(__name__).exception("chat_stream_failed session=%s", req.session_id)
                yield format_sse_fn("error", {"code": "internal_error", "message": "内部服务异常，请查看服务端日志"})
            finally:
                orchestrator.release_session(req.session_id)

        return turn_response_cls(
            event_gen(),
            disconnected,
            on_close=lambda: orchestrator.release_session(req.session_id),
        )

    @app.get("/api/sessions/{session_id}/events")
    async def session_events(
        session_id: str,
        last_event_id_header: str | None = Header(default=None, alias="Last-Event-ID"),
        last_event_id_query: int | None = Query(default=None, alias="last_event_id", ge=0),
        once: bool = Query(default=False),
    ) -> StreamingResponse:
        try:
            await store.get_state(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        last_id = 0
        if last_event_id_query is not None:
            last_id = last_event_id_query
        elif last_event_id_header and last_event_id_header.isdigit():
            last_id = int(last_event_id_header)

        async def event_gen() -> AsyncIterator[str]:
            missed = orchestrator.get_session_events_since(session_id, last_id)
            sub = orchestrator.subscribe_session_events(session_id)
            try:
                for evt in missed:
                    yield format_sse_fn(evt.event, evt.data, event_id=evt.event_id)
                if once:
                    return
                while True:
                    try:
                        evt = await asyncio.wait_for(sub.get(), timeout=15.0)
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    yield format_sse_fn(evt.event, evt.data, event_id=evt.event_id)
                    if evt.event == "session_deleted":
                        return
            except (TimeoutError, asyncio.CancelledError):
                return
            finally:
                orchestrator.unsubscribe_session_events(session_id, sub)

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.post("/api/sessions/{session_id}/regenerate")
    async def regenerate(session_id: str, incremental_bubbles: bool = False) -> StreamingResponse:
        require_local_write(session_id)
        try:
            # Return a real conflict before opening SSE. Engine rechecks under its reservation.
            await orchestrator.regenerable_trace(session_id)
            orchestrator.acquire_session(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SessionConflictError as exc:
            raise HTTPException(409, detail=str(exc)) from exc

        disconnected = asyncio.Event()

        async def event_gen() -> AsyncIterator[str]:
            try:
                async for evt in orchestrator.regenerate_last_turn(
                    session_id=session_id, disconnected=disconnected, pre_reserved=True,
                ):
                    if incremental_bubbles and evt.event in ("token", "bubbles"):
                        continue
                    if not incremental_bubbles and evt.event in ("bubble_chunk", "bubble_end"):
                        continue
                    yield format_sse_fn(evt.event, evt.data)
            except (TimeoutError, SessionConflictError) as exc:
                yield format_sse_fn("error", {"code": "conflict", "message": str(exc)})
            except Exception:
                logging.getLogger(__name__).exception("regenerate_failed session=%s", session_id)
                yield format_sse_fn("error", {"code": "internal_error", "message": "内部服务异常，请查看服务端日志"})
            finally:
                orchestrator.release_session(session_id)

        return turn_response_cls(
            event_gen(),
            disconnected,
            on_close=lambda: orchestrator.release_session(session_id),
        )

    @app.post("/api/sessions/{session_id}/rollback")
    async def rollback(session_id: str, req: RollbackRequest) -> dict[str, Any]:
        require_local_write(session_id)
        # Group mode (experimental): shared timeline rollback may only undo the last turn.
        recent_traces = await store.get_traces(session_id, limit=5)
        group_active = any(t.group_context and t.group_context.mode == "group" for t in recent_traces)
        if group_active:
            st = await store.get_state(session_id)
            if req.target_turn < st.turn_count - 1:
                raise HTTPException(
                    409,
                    detail="群聊实验模式回滚会影响回滚点后所有群友与共享好感，仅允许回滚最后 1 轮。",
                )
        try:
            state = await orchestrator.rollback_session(session_id, req.target_turn)
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        except (TimeoutError, SessionConflictError) as exc:
            raise HTTPException(409, detail=str(exc) or "后台任务未排空") from exc
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return state.model_dump(mode="json")

    @app.get("/api/sessions/{session_id}/state")
    async def get_state(session_id: str) -> dict[str, Any]:
        try:
            state = await store.get_state(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return state.model_dump(mode="json")

    @app.patch("/api/sessions/{session_id}/state")
    async def patch_state(session_id: str, req: PatchStateRequest) -> dict[str, Any]:
        require_local_write(session_id)
        try:
            with orchestrator.reserve_session(session_id):
                await orchestrator.drain_session_jobs(session_id)
                updates = req.updates.model_dump(exclude_unset=True)
                if "scene" in updates or "expression" in updates:
                    current = await store.get_state(session_id)
                    if "scene" in updates:
                        updates["scene"] = {**current.scene.model_dump(), **updates["scene"]}
                    if ("expression" in updates and updates["expression"] not in
                            assets.get_character_card(current.character_id).expressions):
                        raise HTTPException(422, detail="表情不在角色允许列表中")
                state = await store.update_state_columns(session_id, updates)
        except (TimeoutError, SessionConflictError) as exc:
            raise HTTPException(409, detail="会话正在处理其他操作") from exc
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return state.model_dump(mode="json")

    @app.get("/api/sessions/{session_id}/traces")
    async def list_traces(
        session_id: str,
        execution_path: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> list[dict[str, Any]]:
        try:
            await store.get_state(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        traces = await store.get_traces(session_id, execution_path=execution_path, limit=limit)
        return [t.model_dump(mode="json") for t in traces]

    @app.get("/api/sessions/{session_id}/messages")
    async def list_messages(
        session_id: str,
        from_turn: int = Query(default=0, ge=0),
    ) -> list[dict[str, Any]]:
        try:
            await store.get_state(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        msgs = await store.get_messages(session_id, from_turn=from_turn)
        return [m.model_dump(mode="json") for m in msgs]

    @app.get("/api/sessions/{session_id}/memories")
    async def get_memories(session_id: str, speaker_id: str | None = None) -> dict[str, Any]:
        try:
            state = await store.get_state(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        char_id = state.character_id
        slots = await store.list_profile_slots(char_id, session_id, speaker_id=speaker_id)
        milestones = await store.list_milestones(char_id, session_id, speaker_id=speaker_id)
        episodic = await store.list_episodic_memories(
            char_id, session_id, include_inactive=True, speaker_id=speaker_id
        )
        lore = assets.get_lorebook(char_id)
        cur_rank = stage_rank.get(state.relationship_stage, 0)
        unlocked: list[dict[str, Any]] = []
        locked: list[dict[str, Any]] = []
        for entry in lore.entries:
            if not entry.enabled:
                continue
            req_rank = stage_rank.get(entry.min_relationship_stage, 0)
            flags_ok = all(bool(state.custom_flags.get(f)) for f in entry.required_flags)
            item = entry.model_dump(mode="json")
            if cur_rank >= req_rank and flags_ok:
                unlocked.append(item)
            else:
                locked.append(item)
        return {
            "profile_slots": [s.model_dump(mode="json") for s in slots],
            "milestones": [m.model_dump(mode="json") for m in milestones],
            "episodic_memories": [e.model_dump(mode="json") for e in episodic],
            "lorebook": {"unlocked": unlocked, "locked": locked},
        }

    @app.post("/api/chat/replay")
    async def replay(request: ReplayRequest) -> dict[str, Any]:
        nonlocal replay_readers
        replay_readers += 1
        try:
            return await orchestrator.replay(request)
        except LookupError as exc:
            raise HTTPException(404, detail=str(exc)) from exc
        except (ReplayMismatch, CharacterNotFoundError) as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        except ReplayUnavailable as exc:
            raise HTTPException(502, detail=str(exc)) from exc
        finally:
            replay_readers -= 1

    @app.post("/api/config/reload")
    async def reload_config() -> dict[str, Any]:
        async with reload_lock:
            timeout_s = assets.get_config().pipeline.async_post_processing.graceful_shutdown_timeout_seconds
            try:
                await orchestrator.drain_all_jobs(timeout_s)
            except TimeoutError as exc:
                raise HTTPException(409, detail="后台任务尚未排空") from exc
            # No await between checking readers and swapping assets on the single event loop.
            if orchestrator.busy or replay_readers:
                raise HTTPException(409, detail="对话、重放或后台任务正在进行，稍后再重载")
            try:
                orchestrator.reload_config()
                load_jieba_terms_fn(assets, tokenizer)
                canon_store.reload_all()
                style_store.reload_all()
                voice_store.reload_all()
            except ConfigValidationError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "reloaded": True,
            "characters": [c.id for c in assets.list_characters()],
        }
