"""Console HTTP routes for multi-provider LLM API/key/model configuration & OpenCode import."""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, StrictBool

from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.console_operator import require_operator
from backend.adapters.qq_bot.console_reliability import ReliabilitySetting, switch_reliability
from backend.adapters.qq_bot.llm_provider_service import LLMProviderService
from backend.adapters.qq_bot.llm_url_guard import (
    LLMConfigBody,
    LLMProbeBody,
    LLMRoutingBody,
    ProviderUpsertBody,
)
from backend.engine.shared.config import SearchStrategy


class OpenCodeParseBody(BaseModel):
    raw_text: str = Field(min_length=1)


class ModeBody(BaseModel, extra="forbid"):
    opencode_only: StrictBool


class SearchModeBody(BaseModel, extra="forbid"):
    strategy: SearchStrategy


def register_llm_routes(app: FastAPI, bridge: QQBotBridge) -> LLMProviderService:
    service = LLMProviderService(bridge)
    app.state.llm_service = service

    async def require_mixed_mode() -> None:
        # A different console tab may have switched mode since this form was loaded.
        if service.get_public_state().get("opencode_only"):
            raise HTTPException(status_code=409, detail="OpenCode Only 已锁定供应商和路由。请先切回混合模式。")

    def _llm_operator(request: Request) -> None:
        require_operator(request, "llm")

    op = [Depends(_llm_operator)]
    mixed = [Depends(_llm_operator), Depends(require_mixed_mode)]

    @app.get("/api/qq/ops/llm/config")
    async def get_llm_config() -> dict[str, Any]:
        return service.get_public_state()

    @app.post("/api/qq/ops/llm/mode", dependencies=op)
    async def update_llm_mode(body: ModeBody) -> dict[str, Any]:
        try:
            return service.set_opencode_only(body.opencode_only)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/search-mode", dependencies=op)
    async def update_search_mode(body: SearchModeBody) -> dict[str, Any]:
        # Search is independent of model routing, including when the model editor is locked.
        try:
            return service.set_search_strategy(body.strategy)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/reliability")
    async def update_reliability(body: ReliabilitySetting, request: Request) -> dict[str, Any]:
        require_operator(request, "reliability")
        try:
            return switch_reliability(service, body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/config", dependencies=mixed)
    async def update_llm_config(payload: LLMConfigBody) -> dict[str, Any]:
        try:
            return service.update_config(payload.model_dump(exclude_unset=True))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/providers", dependencies=mixed)
    async def upsert_llm_provider(payload: ProviderUpsertBody) -> dict[str, Any]:
        try:
            return service.upsert_provider(payload.model_dump(exclude_unset=True))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/qq/ops/llm/providers/{provider_id}", dependencies=mixed)
    async def delete_llm_provider(provider_id: str) -> dict[str, Any]:
        try:
            return service.delete_provider(provider_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/routing", dependencies=mixed)
    async def update_llm_routing(payload: LLMRoutingBody) -> dict[str, Any]:
        try:
            return service.update_routing(payload.model_dump(exclude_unset=True))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/test", dependencies=mixed)
    async def test_llm_connection(payload: LLMProbeBody) -> dict[str, Any]:
        try:
            return await service.test_connection(payload.model_dump(exclude_unset=True))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/models", dependencies=mixed)
    async def discover_llm_models(payload: LLMProbeBody) -> dict[str, Any]:
        try:
            return await service.discover_models(payload.model_dump(exclude_unset=True))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/parse-opencode", dependencies=op)
    async def parse_opencode(body: OpenCodeParseBody) -> dict[str, Any]:
        try:
            return service.parse_opencode(body.raw_text)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/reset", dependencies=mixed)
    async def reset_llm_config() -> dict[str, Any]:
        try:
            return service.reset_config()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return service
