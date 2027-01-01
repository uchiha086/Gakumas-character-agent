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

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi import FastAPI

    from backend.adapters.asset_loader import FileSystemAssetProvider
    from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
    from backend.engine.shared.protocols import (
        EmbeddingProviderProtocol,
        ExternalResearchProtocol,
        LLMClientProtocol,
        WebSearchProtocol,
    )

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _format_sse(event: str, data: dict[str, Any], *, event_id: int | None = None) -> str:
    prefix = f"id: {event_id}\n" if event_id is not None else ""
    payload = json.dumps(data, ensure_ascii=False)
    return f"{prefix}event: {event}\ndata: {payload}\n\n"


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
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.staticfiles import StaticFiles

    from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
    from backend.adapters.canon_store import InMemoryCanonStore
    from backend.adapters.deepseek_client import DeepSeekLLMClient
    from backend.adapters.embedding_provider import FastEmbedProvider
    from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
    from backend.adapters.llm_router_client import MultiProviderLLMClient
    from backend.adapters.runtime_bootstrap import (
        load_all_jieba_terms as _load_all_jieba_terms,
    )
    from backend.adapters.runtime_bootstrap import (
        normalize_no_proxy_env,
        standalone_go_client,
    )
    from backend.adapters.sqlite_store import SQLiteSessionStore
    from backend.adapters.style_store import InMemoryStyleStore
    from backend.adapters.voice_model_store import InMemoryVoiceModelStore
    from backend.app.http_contracts import TurnResponse
    from backend.app.routes import register_api_routes
    from backend.engine.orchestrator import TurnOrchestrator
    from backend.engine.shared.models import STAGE_ORDER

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
    elif (go := standalone_go_client(root, cfg.pipeline)) is not None:
        resolved_llm = go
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

    from backend.adapters.search_factory import build_external_research, build_web_search

    resolved_web_search = web_search
    resolved_external_research = external_research
    if llm_client is None:
        only = cfg.pipeline.llm_provider.opencode_only
        if only:
            resolved_external_research = None
        if resolved_web_search is None or only:
            resolved_web_search = build_web_search(cfg.pipeline.web_search, opencode_only=only)
        if resolved_external_research is None:
            resolved_external_research = build_external_research(cfg.pipeline)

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
            log = logging.getLogger(__name__)
            try:
                await orchestrator.shutdown()
            except Exception:
                log.warning("orchestrator_shutdown_failed", exc_info=True)
            if (resolved_web_search is not None and resolved_web_search is not web_search
                    and hasattr(resolved_web_search, "aclose")):
                try:
                    await resolved_web_search.aclose()
                except Exception:
                    log.warning("web_search_close_failed", exc_info=True)
            if (
                external_research is None
                and resolved_external_research is not None
                and hasattr(resolved_external_research, "aclose")
            ):
                try:
                    await resolved_external_research.aclose()
                except Exception:
                    log.warning("external_research_close_failed", exc_info=True)
            try:
                await store.close()
            except Exception:
                log.warning("store_close_failed", exc_info=True)
            if llm_client is None and isinstance(resolved_llm, (DeepSeekLLMClient, MultiProviderLLMClient)):
                try:
                    await resolved_llm.close()
                except Exception:
                    log.warning("llm_close_failed", exc_info=True)

    app = FastAPI(title="Gakumas character chat", version="3.0.0", lifespan=lifespan)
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

    register_api_routes(
        app,
        assets=assets,
        store=store,
        orchestrator=orchestrator,
        tokenizer=tokenizer,
        canon_store=canon_store,
        style_store=style_store,
        voice_store=voice_store,
        load_jieba_terms_fn=_load_all_jieba_terms,
        format_sse_fn=_format_sse,
        turn_response_cls=TurnResponse,
        stage_rank={stage: idx for idx, stage in enumerate(STAGE_ORDER)},
    )

    dist_dir = root / "frontend" / "dist"
    if dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app


def __getattr__(name: str) -> Any:
    """Lazily build the default ASGI app for uvicorn without side effects on module import."""
    # Keep the original request/response imports available without paying for
    # Starlette and the full Pydantic model graph on a plain module import.
    if name in {
        "TurnResponse", "CreateSessionRequest", "ChatStreamRequest", "RollbackRequest",
        "DebugScene", "DebugUpdates", "PatchStateRequest",
    }:
        from backend.app import http_contracts

        return getattr(http_contracts, name)
    if name == "app":
        instance = create_app()
        globals()["app"] = instance
        return instance
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
