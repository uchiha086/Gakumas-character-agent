"""Console HTTP routes for multi-provider LLM API/key/model configuration & OpenCode import."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.llm_provider_service import LLMProviderService


class OpenCodeParseBody(BaseModel):
    raw_text: str = Field(min_length=1)


def register_llm_routes(app: FastAPI, bridge: QQBotBridge) -> LLMProviderService:
    service = LLMProviderService(bridge)
    app.state.llm_service = service

    @app.get("/api/qq/ops/llm/config")
    async def get_llm_config() -> dict[str, Any]:
        return service.get_public_state()

    @app.post("/api/qq/ops/llm/config")
    async def update_llm_config(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return service.update_config(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/providers")
    async def upsert_llm_provider(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return service.upsert_provider(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/qq/ops/llm/providers/{provider_id}")
    async def delete_llm_provider(provider_id: str) -> dict[str, Any]:
        try:
            return service.delete_provider(provider_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/routing")
    async def update_llm_routing(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return service.update_routing(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/test")
    async def test_llm_connection(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return await service.test_connection(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/models")
    async def discover_llm_models(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return await service.discover_models(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/parse-opencode")
    async def parse_opencode(body: OpenCodeParseBody) -> dict[str, Any]:
        try:
            return service.parse_opencode(body.raw_text)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/qq/ops/llm/reset")
    async def reset_llm_config() -> dict[str, Any]:
        return service.reset_config()

    return service
