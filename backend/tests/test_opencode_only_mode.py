"""End-to-end offline checks of QQ console mode, startup and rollback, with no QQ sender."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.llm_router_client import MultiProviderLLMClient
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.console_llm_routes import register_llm_routes
from backend.adapters.qq_bot.llm_provider_service import (
    LLMProviderStoredConfig,
    ProviderProfile,
    apply_stored_models,
    build_runtime_endpoints,
    load_llm_provider_file,
    save_llm_provider_file,
)
from backend.adapters.qq_bot.opencode_mode import GO_ROUTES, slot_values, standalone_go_client
from backend.adapters.search_factory import build_external_research
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.adapters.web_search import PublicSearch
from backend.app.main import create_app
from backend.engine.layer1_perception.reader_resilience import independent_model
from backend.qq_bot import build_live_orchestrator
from backend.tests.conftest import REPO_ROOT
from fastapi import FastAPI

GO = "opencode-go"
URL = "https://opencode.ai/zen/go/v1"
API = "/api/qq/ops/llm"
SECRET = "mock-secret-go-key"


def settings() -> LLMProviderStoredConfig:
    return LLMProviderStoredConfig(
        enabled=True, slot_mode="per_slot",
        slots={"dialogue_generator": "kimi-k3.1-pro", "understanding": "deepseek-chat"},
        slot_providers={"dialogue_generator": GO, "understanding": "deepseek"},
        providers={GO: ProviderProfile(
            id=GO, base_url=URL, api_key=SECRET, api_format="opencode_zen",
            headers={"Authorization": "sensitive-header"},
        )},
    )


@pytest.mark.parametrize("url,key", [
    (URL, ""), (URL, "***"), (URL, "sk-replace-key"),
    (URL + "?token=foo", SECRET), ("https://opencode.ai/zen/v1", SECRET),
    ("https://opencode.ai.example/zen/go/v1", SECRET),
    ("https://opencode.ai@api.deepseek.com/zen/go/v1", SECRET),
])
def test_no_implicit_credentials_or_official_fallback(url: str, key: str) -> None:
    saved = settings()
    saved.opencode_only = True
    saved.providers[GO].base_url = url
    saved.providers[GO].api_key = key
    with pytest.raises(ValueError, match="OpenCode Go"):
        build_runtime_endpoints(saved, default_base_url="https://api.deepseek.com", env_key="mock-official")


def test_damage_cannot_silently_enable_official(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    for data in ('{"opencode_only":true,', '{"opencode_only":"false"}', '[]'):
        path.write_text(data, encoding="utf8")
        with pytest.raises(ValueError):
            load_llm_provider_file(path)


@pytest.mark.asyncio
async def test_http_only_on_cold_start_and_asset_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QQ_RUNTIME_SETTINGS_FILE", "custom/qq_runtime_settings.json")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    saved = settings()
    saved.opencode_only = True
    save_llm_provider_file(tmp_path / "custom" / "qq_llm_provider.json", saved)
    assets = FileSystemAssetProvider(REPO_ROOT)
    old = slot_values(assets.get_config().pipeline)
    with (
        patch("backend.adapters.asset_loader.FileSystemAssetProvider", return_value=assets),
        patch("backend.adapters.deepseek_client.DeepSeekLLMClient.__init__", side_effect=AssertionError),
    ):
        app = create_app(root=tmp_path, db_path=":memory:", warmup_embeddings=False)
    engine = app.state.orchestrator
    async with app.router.lifespan_context(app):
        assert engine._llm.active_provider_ids() == [GO]
        assert engine._external_research is None
        assert isinstance(engine._web_search, PublicSearch) and engine._web_search._opencode_only
        engine.reload_config()
        pipe = assets.get_config().pipeline
        assert pipe.llm_provider.opencode_only and slot_values(pipe) == GO_ROUTES
        apply_stored_models(pipe, LLMProviderStoredConfig())
        assert not pipe.llm_provider.opencode_only and slot_values(pipe) == old


@pytest.mark.asyncio
async def test_console_live_simulation_cold_start_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "mock-official-key")
    monkeypatch.delenv("QQ_RUNTIME_SETTINGS_FILE", raising=False)
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://official.invalid")
    saved = settings()
    path = tmp_path / "data" / "qq_llm_provider.json"
    save_llm_provider_file(path, saved)
    endpoints, default = build_runtime_endpoints(
        saved, default_base_url="https://official.invalid", env_key="mock-official-key",
    )
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    router = MultiProviderLLMClient(endpoints, default_provider=default, trust_env=False)
    research = AsyncMock()
    orch = build_live_orchestrator(assets, store, router, None, None, None, research)
    cfg = QQBotConfig(runtime_settings_file=str(path.parent / "runtime.json"),
                      bindings_file="", aliases_file="")
    bridge = QQBotBridge(config=cfg, assets=assets, store=store, orchestrator=orch, sender=NoopReplySender(cfg))
    app = FastAPI()
    service = register_llm_routes(app, bridge)
    before = slot_values(assets.get_config().pipeline)
    original_bytes = path.read_bytes()
    try:
        sim = await bridge.ops._ensure_sim_bridge()
        old_caps = [AsyncMock(), AsyncMock()]
        for b, cap in zip([bridge, sim], old_caps, strict=True):
            b._vision_captioner = cap
            b._owns_vision_captioner = True
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
            base_url="http://127.0.0.1:8088",
            headers={"X-QQ-Console": "llm"},
        ) as http:
            turn_on = {"opencode_only": True}
            mixed = await http.get(API + "/config")
            assert mixed.json()["opencode_available"] and "sensitive-header" not in mixed.text
            with pytest.raises(ValueError, match="API Key"):
                service._draft_client({"provider_id": GO, "base_url": "https://unrelated.invalid"})
            bridge.sessions._slots["admission"] = 1
            assert (await http.post(API + "/mode", json=turn_on)).status_code == 400
            bridge.sessions._slots.clear()
            with patch("backend.adapters.qq_bot.llm_provider_service.save_llm_provider_file", side_effect=OSError):
                assert (await http.post(API + "/mode", json=turn_on)).status_code == 400
            assert path.read_bytes() == original_bytes and router.default_provider == "deepseek"
            assert sim.orchestrator._external_research is research
            response = await http.post(API + "/mode", json=turn_on)
            assert response.status_code == 200
            state = response.json()
            assert state["active_providers"] == [GO] and state["opencode_only"]
            assert state["effective_models"] == GO_ROUTES
            assert state["fallback_model"] == "opencode-go/glm-5.3-flash"
            assert state["search_mode"] == "public" and state["vision_model"] == "deepseek-v4.1-flash"
            assert all(word not in response.text for word in (SECRET, "sensitive-header", "official.invalid"))
            assert (await http.post(API + "/reset")).status_code == 409
            assert (await http.post(API + "/mode", json=turn_on)).json() == state
            assert orch._external_research is sim.orchestrator._external_research is None
            assert isinstance(orch._web_search, PublicSearch)
            assert orch._web_search is sim.orchestrator._web_search
            assert bridge._vision_captioner is sim._vision_captioner is None
            await asyncio.sleep(0)
            for cap in old_caps:
                cap.aclose.assert_awaited_once()
            research.aclose.assert_awaited_once()
            assert router.active_provider_ids() == [GO]
            with pytest.raises(ValueError):
                router._resolve_route("deepseek/deepseek-chat")
            with pytest.raises(ValueError):
                service.reset_config()
            orch.reload_config()
            assert slot_values(assets.get_config().pipeline) == GO_ROUTES
            assert assets.get_config().pipeline.llm_provider.opencode_only
            _, sandbox = await bridge.ops._ensure_sandbox()
            assert independent_model(sandbox._llm, sandbox._assets.get_config()) == state["fallback_model"]

            monkeypatch.delenv("DEEPSEEK_API_KEY")
            persisted = load_llm_provider_file(path)
            assert persisted.slots == saved.slots and persisted.opencode_only
            pipe = FileSystemAssetProvider(REPO_ROOT).get_config().pipeline
            assert standalone_go_client(tmp_path / "other", pipe) is None
            cold = standalone_go_client(tmp_path, pipe)
            assert cold and cold.active_provider_ids() == [GO]
            assert build_external_research(pipe) is None
            apply_stored_models(pipe, persisted)
            assert slot_values(pipe) == GO_ROUTES
            await cold.close()
            monkeypatch.setenv("DEEPSEEK_API_KEY", "mock-official-key")
            off = await http.post(API + "/mode", json={"opencode_only": False})
            assert off.status_code == 200 and not off.json()["opencode_only"]
            assert router.default_provider == "deepseek"
            assert orch._external_research and orch._external_research is sim.orchestrator._external_research
            assert slot_values(assets.get_config().pipeline) == before
            assert not sandbox._assets.get_config().pipeline.llm_provider.opencode_only
            assert load_llm_provider_file(path) == saved
    finally:
        await bridge.ops.close_sandbox()
        await bridge.shutdown()
        bridge.delivery.close()
        await orch.shutdown()
        for client in (orch._web_search, orch._external_research):
            if client is not None and hasattr(client, "aclose"):
                await client.aclose()
        await router.close()
        await store.close()
