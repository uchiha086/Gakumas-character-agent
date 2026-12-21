"""FastAPI entrypoint (uvicorn backend.app.main:app --workers 1).

Endpoints (Phase 1A):
  - GET    /api/health
  - GET    /api/characters
  - POST   /api/sessions
  - GET    /api/sessions
  - DELETE /api/sessions/{session_id}
  - POST   /api/chat/stream               (Channel A SSE, closes after trace_complete)
  - GET    /api/sessions/{session_id}/events (Channel B SSE, supports Last-Event-ID)
  - POST   /api/sessions/{session_id}/regenerate
  - POST   /api/sessions/{session_id}/rollback
  - GET    /api/sessions/{session_id}/state
  - PATCH  /api/sessions/{session_id}/state
  - GET    /api/sessions/{session_id}/traces
  - POST   /api/config/reload
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
from backend.adapters.deepseek_client import DeepSeekLLMClient
from backend.adapters.embedding_provider import FastEmbedProvider
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.errors import (
    CharacterNotFoundError,
    ConfigValidationError,
    SessionConflictError,
    SessionNotFoundError,
)
from backend.engine.shared.models import STAGE_ORDER
from backend.engine.shared.protocols import EmbeddingProviderProtocol, LLMClientProtocol

_STAGE_RANK = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _format_sse(event: str, data: dict[str, Any], *, event_id: int | None = None) -> str:
    prefix = f"id: {event_id}\n" if event_id is not None else ""
    payload = json.dumps(data, ensure_ascii=False)
    return f"{prefix}event: {event}\ndata: {payload}\n\n"


class CreateSessionRequest(BaseModel):
    character_id: str
    session_id: str | None = None


class ChatStreamRequest(BaseModel):
    session_id: str
    user_input: str = Field(min_length=1)


class RollbackRequest(BaseModel):
    target_turn: int = Field(ge=0)


class PatchStateRequest(BaseModel):
    updates: dict[str, Any] = Field(default_factory=dict)


def _load_all_jieba_terms(
    assets: FileSystemAssetProvider, tokenizer: PerCharacterJiebaTokenizer
) -> None:
    for card in assets.list_characters():
        lore = assets.get_lorebook(card.id)
        terms: list[str] = []
        for entry in lore.entries:
            terms.append(entry.title)
            terms.extend(entry.triggers)
        tokenizer.load_character_terms(card.id, terms)


def create_app(
    *,
    root: Path = REPO_ROOT,
    db_path: str | Path | None = None,
    llm_client: LLMClientProtocol | None = None,
    embedding_provider: EmbeddingProviderProtocol | None = None,
    warmup_embeddings: bool | None = None,
    pipeline_overrides: dict[str, Any] | None = None,
) -> FastAPI:
    load_dotenv_file(root)
    assets = FileSystemAssetProvider(root, pipeline_overrides=pipeline_overrides)
    cfg = assets.get_config()
    tokenizer = PerCharacterJiebaTokenizer()
    _load_all_jieba_terms(assets, tokenizer)

    resolved_db = db_path if db_path is not None else (root / cfg.pipeline.storage.sqlite_path)
    store = SQLiteSessionStore(
        resolved_db, wal_mode=cfg.pipeline.storage.wal_mode, tokenizer=tokenizer
    )

    resolved_llm: LLMClientProtocol
    if llm_client is not None:
        resolved_llm = llm_client
    else:
        api_key = os.environ.get(cfg.pipeline.llm_provider.api_key_env, "").strip()
        base_url = os.environ.get("DEEPSEEK_BASE_URL") or cfg.pipeline.llm_provider.base_url
        resolved_llm = DeepSeekLLMClient(api_key=api_key, base_url=base_url)

    resolved_embed: EmbeddingProviderProtocol
    should_warmup = warmup_embeddings if warmup_embeddings is not None else (embedding_provider is None)
    if embedding_provider is not None:
        resolved_embed = embedding_provider
    else:
        resolved_embed = FastEmbedProvider(cfg.pipeline.embeddings, base_dir=root)

    orchestrator = TurnOrchestrator(
        assets=assets,
        store=store,
        llm_client=resolved_llm,
        memory_store=store,
        embedding_provider=resolved_embed,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await store.initialize()
        if should_warmup:
            try:
                await resolved_embed.warmup()
            except Exception:
                # Allow server boot even if model download is unavailable offline
                pass
        try:
            yield
        finally:
            await orchestrator.shutdown()
            await store.close()

    app = FastAPI(title="anime-character-agent", version="2.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.assets = assets
    app.state.store = store
    app.state.orchestrator = orchestrator

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "version": "2.1.0", "single_worker_only": True}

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
        try:
            init_state = assets.get_initial_state(req.character_id, sid)
        except CharacterNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        summary = await store.create_session(init_state)
        return summary.model_dump(mode="json")

    @app.get("/api/sessions")
    async def list_sessions(
        character_id: str | None = Query(default=None),
    ) -> list[dict[str, Any]]:
        rows = await store.list_sessions(character_id=character_id)
        return [r.model_dump(mode="json") for r in rows]

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, Any]:
        await orchestrator.async_queue.drain_session(session_id)
        deleted = await store.delete_session(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return {"deleted": True, "session_id": session_id}

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatStreamRequest, request: Request) -> StreamingResponse:
        try:
            await store.get_state(req.session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if req.session_id in orchestrator._active_sessions:
            raise HTTPException(
                status_code=409,
                detail=f"Session '{req.session_id}' already has an active turn.",
            )

        async def event_gen() -> AsyncIterator[str]:
            try:
                async for evt in orchestrator.run_turn_stream(
                    session_id=req.session_id,
                    user_input=req.user_input,
                    is_disconnected=request.is_disconnected,
                ):
                    yield _format_sse(evt.event, evt.data)
            except SessionConflictError as exc:
                yield _format_sse("error", {"code": "conflict", "message": str(exc)})
            except Exception as exc:
                yield _format_sse("error", {"code": "internal_error", "message": str(exc)})

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.get("/api/sessions/{session_id}/events")
    async def session_events(
        session_id: str,
        last_event_id_header: str | None = Header(default=None, alias="Last-Event-ID"),
        last_event_id_query: int | None = Query(default=None, alias="last_event_id"),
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
            missed = orchestrator.async_queue.get_events_since(session_id, last_id)
            for evt in missed:
                yield _format_sse(evt.event, evt.data, event_id=evt.event_id)
            if once:
                return
            sub = orchestrator.async_queue.subscribe(session_id)
            try:
                while True:
                    evt = await asyncio.wait_for(sub.get(), timeout=15.0)
                    yield _format_sse(evt.event, evt.data, event_id=evt.event_id)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                return
            finally:
                orchestrator.async_queue.unsubscribe(session_id, sub)

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.post("/api/sessions/{session_id}/regenerate")
    async def regenerate(session_id: str, request: Request) -> StreamingResponse:
        try:
            await store.get_state(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        async def event_gen() -> AsyncIterator[str]:
            async for evt in orchestrator.regenerate_last_turn(
                session_id=session_id,
                is_disconnected=request.is_disconnected,
            ):
                yield _format_sse(evt.event, evt.data)

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.post("/api/sessions/{session_id}/rollback")
    async def rollback(session_id: str, req: RollbackRequest) -> dict[str, Any]:
        try:
            state = await orchestrator.rollback_session(session_id, req.target_turn)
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
        try:
            state = await store.update_state_columns(session_id, req.updates)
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
    async def get_memories(session_id: str) -> dict[str, Any]:
        try:
            state = await store.get_state(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        char_id = state.character_id
        slots = await store.list_profile_slots(char_id, session_id)
        milestones = await store.list_milestones(char_id, session_id)
        episodic = await store.list_episodic_memories(
            char_id, session_id, include_inactive=True
        )
        lore = assets.get_lorebook(char_id)
        cur_rank = _STAGE_RANK.get(state.relationship_stage, 0)
        unlocked: list[dict[str, Any]] = []
        locked: list[dict[str, Any]] = []
        for entry in lore.entries:
            if not entry.enabled:
                continue
            req_rank = _STAGE_RANK.get(entry.min_relationship_stage, 0)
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

    @app.post("/api/config/reload")
    async def reload_config() -> dict[str, Any]:
        try:
            orchestrator.reload_config()
            _load_all_jieba_terms(assets, tokenizer)
        except ConfigValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "reloaded": True,
            "characters": [c.id for c in assets.list_characters()],
        }

    dist_dir = root / "frontend" / "dist"
    if dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app


app = create_app()
