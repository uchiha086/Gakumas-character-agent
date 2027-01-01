"""Verify live strategy changes against the real console using only an in-process transport."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider, load_config_yaml
from backend.adapters.fusion_search import FusionSearch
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
from backend.adapters.qq_bot.opencode_mode import GO_ROUTES, slot_values
from backend.adapters.search_factory import build_external_research
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.adapters.web_search import PublicSearch
from backend.engine.shared.config import SearchStrategy
from backend.qq_bot import build_live_orchestrator
from backend.tests.conftest import REPO_ROOT
from fastapi import FastAPI

API = "/api/qq/ops/llm"
SEARCH = API + "/search-mode"
GO = "opencode-go"
GO_KEY = "mock-only-go-credential"
DS_KEY = "mock-only-official-credential"
DS_BASE = "https://official.invalid"


@pytest.fixture
def profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DEEPSEEK_API_KEY", DS_KEY)
    monkeypatch.setenv("DEEPSEEK_BASE_URL", DS_BASE)
    monkeypatch.setenv("QQ_RUNTIME_SETTINGS_FILE", str(tmp_path / "runtime.json"))

    async def reject_network(*args: Any, **kwargs: Any) -> None:
        pytest.fail("The console must never probe external providers on a configuration change")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", reject_network)
    path = tmp_path / "qq_llm_provider.json"
    save_llm_provider_file(path, LLMProviderStoredConfig(
        enabled=True, opencode_only=True, slot_mode="per_slot",
        providers={GO: ProviderProfile(
            id=GO, api_format="opencode_zen", api_key=GO_KEY,
            base_url="https://opencode.ai/zen/go/v1",
        )},
        slots={"dialogue_generator": "kimi-k3.1-pro", "understanding": "deepseek-chat"},
        slot_providers={"dialogue_generator": GO, "understanding": "deepseek"},
    ))
    return path


@asynccontextmanager
async def console(
    path: Path, *, web_enabled: bool = True,
) -> AsyncIterator[tuple[QQBotBridge, httpx.AsyncClient, MultiProviderLLMClient]]:
    assets = FileSystemAssetProvider(REPO_ROOT, pipeline_overrides={"web_search": {"enabled": web_enabled}})
    pipe = assets.get_config().pipeline
    saved = load_llm_provider_file(path)
    endpoints, default = build_runtime_endpoints(
        saved, default_base_url=DS_BASE, env_key=os.environ.get("DEEPSEEK_API_KEY", ""),
    )
    apply_stored_models(pipe, saved, active_provider_ids=set(endpoints), default_provider=default)
    router = MultiProviderLLMClient(endpoints, default_provider=default, trust_env=False)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    live = build_live_orchestrator(assets, store, router, None, None, None, build_external_research(pipe))
    config = QQBotConfig(
        runtime_settings_file=str(path.parent / "runtime.json"),
        sticker_dir=str(path.parent / "stickers"), aliases_file="", bindings_file="",
    )
    bridge = QQBotBridge(
        config=config, assets=assets, store=store, orchestrator=live, sender=NoopReplySender(config),
    )
    app = FastAPI()
    register_llm_routes(app, bridge)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
            base_url="http://127.0.0.1:8088",
            headers={"X-QQ-Console": "llm"},
        ) as http:
            yield bridge, http, router
    finally:
        await bridge.ops.close_sandbox()
        await bridge.shutdown()
        bridge.delivery.close()
        await live.shutdown()
        for client in (live._web_search, live._external_research):
            if client is not None and hasattr(client, "aclose"):
                await client.aclose()
        await router.close()
        await store.close()


async def choose(http: httpx.AsyncClient, strategy: SearchStrategy) -> dict[str, Any]:
    response = await http.post(SEARCH, json={"strategy": strategy})
    assert response.status_code == 200
    assert GO_KEY not in response.text and DS_KEY not in response.text
    state: dict[str, Any] = response.json()
    assert state["search_strategy"] == strategy
    assert state == (await http.get(API + "/config")).json()
    return state


@pytest.mark.asyncio
async def test_live_session_rag_preview_never_calls_deep_search_or_models(profile: Path) -> None:
    async with console(profile) as (bridge, http, router):
        assert (await choose(http, "deep"))["effective_search_strategy"] == "deep"
        web = bridge.orchestrator._web_search
        assert isinstance(web, FusionSearch) and web._official is not None
        sid = "qq_c2c_guest_preview"
        await bridge._ensure_session_exists(sid, bridge.config.default_character_id)
        with (
            patch.object(web, "lookup") as lookup,
            patch.object(web, "read") as read,
            patch.object(web, "search") as search,
            patch.object(router, "_resolve_route") as model,
        ):
            result = await bridge.ops.rag_dry_run(session_id=sid, query="帮我查一下卡皮巴拉是什么？")
        assert result["ok"] and result["dry_run"] and result["session_id"] == sid
        assert result["llm_tokens_used"] == 0
        for request in (lookup, read, search, model):
            request.assert_not_called()
        assert (await bridge.store.get_state(sid)).turn_count == 0


@pytest.mark.asyncio
async def test_strategy_hot_switch_simulation_toggle_reload_and_restart(profile: Path) -> None:
    original = load_llm_provider_file(profile)
    async with console(profile) as (bridge, http, router):
        initial = (await http.get(API + "/config")).json()
        assert initial["search_switchable"] and initial["search_strategy"] == "auto"
        assert initial["effective_search_strategy"] == "free" and initial["official_search_available"]
        live = bridge.orchestrator
        assert type(live._web_search) is PublicSearch and not live._external_research
        sim = await bridge.ops._ensure_sim_bridge()
        _, sandbox = await bridge.ops._ensure_sandbox()
        cap = AsyncMock()
        sim._owns_vision_captioner = True
        sim._vision_captioner = cap
        models = dict(router._routes)
        for strategy in ("free", "official", "deep", "fusion"):
            state = await choose(http, strategy)
            assert state["effective_search_strategy"] == strategy and state["opencode_only"]
            assert state["effective_models"] == GO_ROUTES == slot_values(bridge.assets.get_config().pipeline)
            assert router._routes == models and live._llm is sim.orchestrator._llm is router
            assert live._external_research is sim.orchestrator._external_research is None
            web = live._web_search
            assert isinstance(web, FusionSearch) and web is sim.orchestrator._web_search
            assert web._settings._strategy == strategy
            assert (web._official is None) == (strategy == "free")
            assert sandbox._web_search is None and sandbox._external_research is None
            assert sandbox._assets.get_config().pipeline.web_search._strategy == strategy
            assert load_llm_provider_file(profile) == original.model_copy(update={"search_strategy": strategy})
        await asyncio.sleep(0)
        cap.aclose.assert_awaited_once()
        assert sim._vision_captioner is None
        assert (await choose(http, "fusion"))["effective_search_strategy"] == "fusion"
        assert live._web_search is web
        for only in (False, True):
            changed = await http.post(API + "/mode", json={"opencode_only": only})
            assert changed.status_code == 200 and changed.json()["opencode_only"] is only
            assert changed.json()["effective_search_strategy"] == "fusion"
            assert sim.orchestrator._external_research is live._external_research is None
            assert isinstance(live._web_search, FusionSearch) and live._web_search is sim.orchestrator._web_search
            assert live._web_search._settings._strategy == "fusion"
            live.reload_config()
            assert bridge.assets.get_config().pipeline.web_search._strategy == "fusion"
    async with console(profile) as (bridge, http, router):
        live = bridge.orchestrator
        assert isinstance(live._web_search, FusionSearch) and live._web_search._settings._strategy == "fusion"
        assert router.active_provider_ids() == [GO] and live._external_research is None
        assert (await choose(http, "auto"))["effective_search_strategy"] == "free"
        assert type(live._web_search) is PublicSearch and live._external_research is None
        mixed = await http.post(API + "/mode", json={"opencode_only": False})
        assert mixed.json()["effective_search_strategy"] == "legacy" and live._external_research is not None
        models = dict(router._routes)
        assert (await choose(http, "free"))["opencode_only"] is False
        assert router._routes == models and live._external_research is None
        assert (await choose(http, "auto"))["effective_search_strategy"] == "legacy"
        assert router._routes == models and live._external_research is not None


@pytest.mark.asyncio
async def test_mixed_cold_start_keeps_custom_model_slots_across_reloads(profile: Path) -> None:
    saved = load_llm_provider_file(profile)
    saved.opencode_only = False
    saved.search_strategy = "fusion"
    save_llm_provider_file(profile, saved)
    async with console(profile) as (bridge, http, router):
        expected = slot_values(bridge.assets.get_config().pipeline)
        assert expected["dialogue_generator"] == "opencode-go/kimi-k3.1-pro"
        assert expected["understanding"] == "deepseek/deepseek-chat"
        clients = dict(router._routes)
        for _ in range(2):
            bridge.orchestrator.reload_config()
            pipe = bridge.assets.get_config().pipeline
            assert slot_values(pipe) == expected
            assert not pipe.llm_provider.opencode_only and pipe.web_search._strategy == "fusion"
        state = await choose(http, "deep")
        assert state["effective_models"] == expected and router._routes == clients
        reset = (await http.post(API + "/reset")).json()
        defaults = load_config_yaml(REPO_ROOT / "configs" / "pipeline.config.yaml")
        assert reset["search_strategy"] == "deep" and reset["active_providers"] == ["deepseek"]
        assert reset["effective_models"] == slot_values(bridge.assets.get_config().pipeline)
        assert reset["effective_models"]["dialogue_generator"] == defaults["models"]["dialogue_generator"]
        assert reset["effective_models"]["understanding"] == defaults["understanding"]["model"]
        assert load_llm_provider_file(profile).search_strategy == "deep"


@pytest.mark.asyncio
async def test_busy_and_persistence_failures_preserve_runtime_and_file(profile: Path) -> None:
    async with console(profile) as (bridge, http, router):
        initial = await choose(http, "fusion")
        original = profile.read_bytes()
        sim = await bridge.ops._ensure_sim_bridge()
        search = bridge.orchestrator._web_search
        models = dict(router._routes)
        sid = "synthetic-session"
        for active in (bridge, sim):
            active.sessions._slots[sid] = 1
            try:
                assert (await http.post(SEARCH, json={"strategy": "deep"})).status_code == 400
            finally:
                active.sessions._slots.clear()
        sim.orchestrator.acquire_session(sid)
        try:
            assert (await http.post(SEARCH, json={"strategy": "free"})).status_code == 400
        finally:
            sim.orchestrator.release_session(sid)
        with patch("backend.adapters.qq_bot.llm_provider_service.save_llm_provider_file", side_effect=OSError):
            assert (await http.post(SEARCH, json={"strategy": "official"})).status_code == 400
        assert (await http.get(API + "/config")).json() == initial
        assert profile.read_bytes() == original and router._routes == models
        assert search is bridge.orchestrator._web_search is sim.orchestrator._web_search
        assert bridge.assets.get_config().pipeline.web_search._strategy == "fusion"
        assert (await choose(http, "free"))["effective_search_strategy"] == "free"


@pytest.mark.asyncio
@pytest.mark.parametrize(("saved_mode", "effective"), [("official", "disabled"), ("fusion", "free"), ("deep", "free")])
async def test_missing_official_key_preserves_saved_strategy(
    profile: Path, monkeypatch: pytest.MonkeyPatch, saved_mode: SearchStrategy, effective: str,
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    saved = load_llm_provider_file(profile)
    saved.search_strategy = saved_mode
    save_llm_provider_file(profile, saved)
    async with console(profile) as (bridge, http, router):
        state = (await http.get(API + "/config")).json()
        assert not state["official_search_available"] and state["search_strategy"] == saved_mode
        assert state["effective_search_strategy"] == effective and router.active_provider_ids() == [GO]
        web = bridge.orchestrator._web_search
        assert isinstance(web, FusionSearch) and web._official is None
        if saved_mode == "official":
            assert (await web.lookup("bing", "example", limit=1)).status == "disabled"
        assert (await choose(http, "free"))["effective_search_strategy"] == "free"
        for mode in ("official", "fusion", "deep"):
            assert (await http.post(SEARCH, json={"strategy": mode})).status_code == 400
        assert load_llm_provider_file(profile).search_strategy == "free"


@pytest.mark.asyncio
async def test_global_off_only_allows_free_or_inherited_strategy(profile: Path) -> None:
    async with console(profile, web_enabled=False) as (bridge, http, _):
        for mode in ("official", "fusion", "deep"):
            assert (await http.post(SEARCH, json={"strategy": mode})).status_code == 400
        for allowed in ("free", "auto"):
            state = await choose(http, allowed)
            assert not state["search_enabled"] and state["effective_search_strategy"] == "disabled"
            assert bridge.orchestrator._web_search is None and bridge.orchestrator._external_research is None
