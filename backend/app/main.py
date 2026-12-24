"""FastAPI entrypoint (uvicorn backend.app.main:create_app --factory --workers 1).

Endpoints (Phase 1A):
  - GET    /api/health
  - GET    /api/characters
  - POST   /api/sessions
  - GET    /api/sessions
  - DELETE /api/sessions/{session_id}
  - POST   /api/chat/stream               (Channel A SSE, closes after trace_complete)
  - POST   /api/chat/replay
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
import logging
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, model_validator
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from backend.engine.replay import ReplayMismatch, ReplayRequest, ReplayUnavailable
from backend.engine.shared.errors import (
    CharacterNotFoundError,
    ConfigValidationError,
    SessionConflictError,
    SessionNotFoundError,
)
from backend.engine.shared.models import (
    STAGE_ORDER,
    GroupContext,
    RelationshipStage,
    SceneState,
)
from backend.engine.shared.protocols import (
    EmbeddingProviderProtocol,
    ExternalResearchProtocol,
    LLMClientProtocol,
    WebSearchProtocol,
)

if TYPE_CHECKING:
    from fastapi import FastAPI

    from backend.adapters.asset_loader import FileSystemAssetProvider
    from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer

_STAGE_RANK = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _format_sse(event: str, data: dict[str, Any], *, event_id: int | None = None) -> str:
    prefix = f"id: {event_id}\n" if event_id is not None else ""
    payload = json.dumps(data, ensure_ascii=False)
    return f"{prefix}event: {event}\ndata: {payload}\n\n"


class TurnResponse(StreamingResponse):
    """Cancel the upstream iterator on disconnect, not the pending SQLite commit."""

    def __init__(self, events: AsyncIterator[str], disconnected: asyncio.Event) -> None:
        super().__init__(events, media_type="text/event-stream")
        self.disconnected = disconnected

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def watch() -> None:
            await self.listen_for_disconnect(receive)
            self.disconnected.set()

        async def deliver(message: Any) -> None:
            if not self.disconnected.is_set():
                try:
                    await send(message)
                except OSError:
                    self.disconnected.set()

        watcher = asyncio.create_task(watch())
        try:
            await self.stream_response(deliver)
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)


class CreateSessionRequest(BaseModel):
    character_id: str
    session_id: str | None = None


class ChatStreamRequest(BaseModel):
    incremental_bubbles: bool = False
    session_id: str
    user_input: str = Field(min_length=1)
    group_context: GroupContext | None = None


class RollbackRequest(BaseModel, strict=True):
    target_turn: int = Field(ge=0)


class DebugScene(SceneState, extra="forbid", strict=True):
    pass


class DebugUpdates(BaseModel, extra="forbid", strict=True):
    mood: str | None = None
    expression: str | None = None
    affection: float | None = Field(default=None, ge=0, le=100)
    relationship_stage: RelationshipStage | None = None
    scene: DebugScene | None = None
    next_turn_anchor: str | None = None
    custom_flags: dict[str, bool] | None = None
    rolling_summary: str | None = None
    last_interaction_at: None = None

    @model_validator(mode="after")
    def valid_update(self) -> DebugUpdates:
        if not self.model_fields_set or any(
            getattr(self, k) is None for k in self.model_fields_set - {"last_interaction_at"}
        ):
            raise ValueError("状态更新不能为空")
        return self


class PatchStateRequest(BaseModel, extra="forbid"):
    updates: DebugUpdates


def _load_all_jieba_terms(
    assets: FileSystemAssetProvider, tokenizer: PerCharacterJiebaTokenizer
) -> None:
    for card in assets.list_characters():
        lore = assets.get_lorebook(card.id)
        terms: list[str] = []
        for entry in lore.entries:
            terms.append(entry.title)
            terms.extend(entry.triggers)
        rel_pack = assets.get_relationships(card.id)
        for rel in rel_pack.entries:
            terms.append(rel.target_name)
            terms.extend(a for a in rel.aliases if len(a.strip()) >= 2)
            terms.extend(p for p in rel.signature_phrases if len(p.strip()) >= 2)
        canon_pack = assets.get_canon_episodes(card.id)
        for ep in canon_pack.episodes:
            terms.append(ep.title)
            terms.extend(ep.entities)
            terms.extend(ep.keywords)
            terms.extend(ep.participants)
        style_pack = assets.get_style_exemplars(card.id)
        for ex in style_pack.exemplars:
            terms.extend(ex.trigger_keywords)
        voice_pack = assets.get_voice_model(card.id)
        for pol in voice_pack.policies:
            terms.extend(pol.trigger_keywords)
        tokenizer.load_character_terms(card.id, terms)


def normalize_no_proxy_env(environ: dict[str, str] | None = None) -> None:
    """Strip brackets from bracketed IPv6 NO_PROXY entries (e.g. [::1] -> ::1) for httpx clients."""
    env = os.environ if environ is None else environ
    for key in ("NO_PROXY", "no_proxy"):
        raw = env.get(key)
        if not raw:
            continue
        tokens: list[str] = []
        for part in raw.split(","):
            item = part.strip()
            if item.startswith("[") and item.endswith("]"):
                item = item[1:-1].strip()
            if item and item not in tokens:
                tokens.append(item)
        env[key] = ",".join(tokens)


def create_app(
    *,
    root: Path = REPO_ROOT,
    db_path: str | Path | None = None,
    llm_client: LLMClientProtocol | None = None,
    embedding_provider: EmbeddingProviderProtocol | None = None,
    warmup_embeddings: bool | None = None,
    enable_style_rewrite: bool | None = None,
    web_search: WebSearchProtocol | None = None,
    external_research: ExternalResearchProtocol | None = None,
    pipeline_overrides: dict[str, Any] | None = None,
) -> FastAPI:
    # Load the HTTP framework and runtime only when the factory is called.
    from fastapi import FastAPI, Header, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.staticfiles import StaticFiles

    from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
    from backend.adapters.canon_store import InMemoryCanonStore
    from backend.adapters.deepseek_client import DeepSeekLLMClient
    from backend.adapters.embedding_provider import FastEmbedProvider
    from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
    from backend.adapters.sqlite_store import SQLiteSessionStore
    from backend.adapters.style_store import InMemoryStyleStore
    from backend.adapters.voice_model_store import InMemoryVoiceModelStore
    from backend.engine.orchestrator import TurnOrchestrator

    load_dotenv_file(root)
    normalize_no_proxy_env()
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
        resolved_llm = DeepSeekLLMClient(
            api_key=api_key or "MISSING_DEEPSEEK_API_KEY",
            base_url=base_url,
            max_retries=cfg.pipeline.llm_provider.max_retries,
            trust_env=cfg.pipeline.llm_provider.trust_env,
        )

    resolved_embed: EmbeddingProviderProtocol
    should_warmup = warmup_embeddings if warmup_embeddings is not None else (embedding_provider is None)
    if embedding_provider is not None:
        resolved_embed = embedding_provider
    else:
        resolved_embed = FastEmbedProvider(cfg.pipeline.embeddings, base_dir=root)

    canon_store = InMemoryCanonStore(
        assets=assets,
        embedding_provider=resolved_embed,
        tokenizer=tokenizer,
        cache_dir=root / cfg.pipeline.embeddings.local_cache_dir,
    )
    style_store = InMemoryStyleStore(
        assets=assets,
        embedding_provider=resolved_embed,
        tokenizer=tokenizer,
        cache_dir=root / cfg.pipeline.embeddings.local_cache_dir,
    )
    voice_store = InMemoryVoiceModelStore(
        assets=assets,
        embedding_provider=resolved_embed,
        tokenizer=tokenizer,
        cache_dir=root / cfg.pipeline.embeddings.local_cache_dir,
    )
    # Keep legacy single-call mock-LLM tests 100% deterministic unless explicitly enabled
    rewrite_override = (
        enable_style_rewrite
        if enable_style_rewrite is not None
        else (False if llm_client is not None else None)
    )

    resolved_web_search = web_search
    if resolved_web_search is None and llm_client is None:
        from backend.adapters.web_search import ApiSearchProvider, PublicSearch

        if cfg.pipeline.web_search.provider == "api":
            fallback = (
                PublicSearch(cfg.pipeline.web_search.timeout_seconds)
                if cfg.pipeline.web_search.fallback_to_public
                else None
            )
            resolved_web_search = ApiSearchProvider(cfg.pipeline.web_search, fallback=fallback)
        else:
            resolved_web_search = PublicSearch(cfg.pipeline.web_search.timeout_seconds)

    resolved_external_research = external_research
    if (
        resolved_external_research is None
        and llm_client is None
        and cfg.pipeline.web_search.auto_knowledge_lookup
    ):
        api_key = os.environ.get(cfg.pipeline.llm_provider.api_key_env, "").strip()
        if api_key and not api_key.startswith("sk-replace"):
            from backend.adapters.deepseek_research import DeepSeekResearchClient

            ws = cfg.pipeline.web_search
            resolved_external_research = DeepSeekResearchClient(
                api_key=api_key,
                base_url=os.environ.get("DEEPSEEK_BASE_URL") or cfg.pipeline.llm_provider.base_url,
                model=ws.research_model,
                timeout_seconds=ws.research_timeout_seconds,
                max_tokens=ws.research_max_tokens,
                brief_max_chars=ws.research_brief_max_chars,
                cache_ttl_seconds=ws.research_cache_ttl_seconds,
            )

    orchestrator = TurnOrchestrator(
        assets=assets,
        store=store,
        llm_client=resolved_llm,
        memory_store=store,
        embedding_provider=resolved_embed,
        canon_store=canon_store,
        style_store=style_store,
        voice_store=voice_store,
        style_rewrite_override=rewrite_override,
        web_search=resolved_web_search,
        external_research=resolved_external_research,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await store.initialize()
        if should_warmup:
            try:
                await resolved_embed.warmup()
                for card in assets.list_characters():
                    await canon_store.ensure_indexed(card.id)
                    await style_store.ensure_indexed(card.id)
                    await voice_store.ensure_indexed(card.id)
            except Exception:
                # Allow server boot even if model download is unavailable offline, but log visibly
                logging.getLogger(__name__).warning("startup_warmup_failed", exc_info=True)
        try:
            yield
        finally:
            await orchestrator.shutdown()
            if web_search is None and resolved_web_search is not None and hasattr(resolved_web_search, "aclose"):
                await resolved_web_search.aclose()
            if (
                external_research is None
                and resolved_external_research is not None
                and hasattr(resolved_external_research, "aclose")
            ):
                await resolved_external_research.aclose()
            await store.close()
            if llm_client is None and isinstance(resolved_llm, DeepSeekLLMClient):
                await resolved_llm.close()

    app = FastAPI(title="Gakumas character chat", version="3.0.0", lifespan=lifespan)
    reload_lock = asyncio.Lock()
    replay_readers = 0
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
                    yield _format_sse(evt.event, evt.data)
            except SessionConflictError as exc:
                yield _format_sse("error", {"code": "conflict", "message": str(exc)})
            except Exception as exc:
                yield _format_sse("error", {"code": "internal_error", "message": str(exc)})
            finally:
                orchestrator.release_session(req.session_id)

        return TurnResponse(event_gen(), disconnected)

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
            missed = orchestrator.get_session_events_since(session_id, last_id)
            sub = orchestrator.subscribe_session_events(session_id)
            try:
                for evt in missed:
                    yield _format_sse(evt.event, evt.data, event_id=evt.event_id)
                if once:
                    return
                while True:
                    try:
                        evt = await asyncio.wait_for(sub.get(), timeout=15.0)
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    yield _format_sse(evt.event, evt.data, event_id=evt.event_id)
                    if evt.event == "session_deleted":
                        return
            except (TimeoutError, asyncio.CancelledError):
                return
            finally:
                orchestrator.unsubscribe_session_events(session_id, sub)

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.post("/api/sessions/{session_id}/regenerate")
    async def regenerate(session_id: str, incremental_bubbles: bool = False) -> StreamingResponse:
        try:
            await store.get_state(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        try:
            orchestrator.acquire_session(session_id)
        except SessionConflictError as exc:
            raise HTTPException(
                status_code=409,
                detail=f"Session '{session_id}' already has an active turn.",
            ) from exc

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
                    yield _format_sse(evt.event, evt.data)
            except (TimeoutError, SessionConflictError) as exc:
                yield _format_sse("error", {"code": "conflict", "message": str(exc)})
            finally:
                orchestrator.release_session(session_id)

        return TurnResponse(event_gen(), disconnected)

    @app.post("/api/sessions/{session_id}/rollback")
    async def rollback(session_id: str, req: RollbackRequest) -> dict[str, Any]:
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
                _load_all_jieba_terms(assets, tokenizer)
                canon_store.reload_all()
                style_store.reload_all()
                voice_store.reload_all()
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


def __getattr__(name: str) -> Any:
    """Lazily build the default ASGI app for uvicorn without side effects on module import."""
    if name == "app":
        instance = create_app()
        globals()["app"] = instance
        return instance
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
