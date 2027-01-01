"""OpenCode Go route projection and single-worker QQ mode transitions."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from backend.adapters.llm_router_client import (
    GO_PROVIDER,
    GO_VISION_MODEL,
    MultiProviderLLMClient,
    ProviderEndpoint,
    is_go_url,
)
from backend.adapters.qq_bot.console_reliability import require_idle
from backend.adapters.runtime_bootstrap import (
    GO_MODELS,
    GO_ROUTES,
    project_slots,
    slot_values,
    standalone_go_client,
)
from backend.adapters.search_factory import (
    build_external_research,
    build_web_search,
    official_search_key,
)
from backend.engine.layer1_perception.reader_resilience import independent_model

if TYPE_CHECKING:
    from backend.adapters.qq_bot.llm_provider_service import (
        LLMProviderService,
        LLMProviderStoredConfig,
    )

__all__ = [
    "GO_MODELS", "GO_ROUTES", "go_endpoint", "mode_state", "project_slots",
    "require_go", "slot_values", "standalone_go_client", "switch_mode",
]


def go_endpoint(stored: LLMProviderStoredConfig) -> ProviderEndpoint | None:
    # An arbitrary profile name, a Zen pay-as-you-go URL or a DS key isn't proof of Go.
    profiles = sorted(stored.providers.items(), key=lambda item: item[0] != GO_PROVIDER)
    for pid, profile in profiles:
        key = profile.api_key.strip()
        if (pid == "deepseek" or not is_go_url(profile.base_url)
                or profile.api_format not in {"opencode_zen", "openai_chat"}
                or not key or "***" in key or key.startswith("sk-replace")):
            continue
        headers = {k: v for k, v in profile.headers.items() if k.lower() == "x-opencode-session"}
        return ProviderEndpoint(
            GO_PROVIDER, key, profile.base_url.strip().rstrip("/"), profile.api_format, headers,
        )
    return None


def require_go(stored: LLMProviderStoredConfig) -> ProviderEndpoint:
    ep = go_endpoint(stored)
    if ep is None:
        raise ValueError("请先保存有效的 OpenCode Go 地址与独立 API Key。已阻止回退到官方 DeepSeek。")
    return ep


def mode_state(service: LLMProviderService) -> dict[str, Any]:
    stored = service._stored
    cfg = service.bridge.assets.get_config()
    config = service.bridge.config
    only = stored.opencode_only
    strategy = stored.search_strategy
    effective: str = strategy if strategy != "auto" else ("free" if only else "legacy")
    if not official_search_key() and strategy in {"official", "fusion", "deep"}:
        effective = "disabled" if strategy == "official" else "free"
    extra = {
        "reliability_mode": cfg.pipeline.web_search.reliability_mode,
        "reliability_switchable": service._path is not None,
        "search_enabled": cfg.pipeline.web_search.enabled,
        "search_strategy": strategy,
        "effective_search_strategy": effective if cfg.pipeline.web_search.enabled else "disabled",
        "official_search_available": bool(official_search_key()),
        "search_switchable": service._path is not None and isinstance(
            service.bridge.orchestrator._llm, MultiProviderLLMClient,
        ),
        "opencode_available": go_endpoint(stored) is not None,
        "opencode_only": only,
        "search_mode": ("public" if only else "standard") if cfg.pipeline.web_search.enabled else "disabled",
        "vision_model": (GO_VISION_MODEL if only else getattr(config, "vision_model", ""))
        if getattr(config, "vision_enabled", True) else "已关闭",
        "fallback_model": independent_model(getattr(service.bridge.orchestrator, "_llm", None), cfg),
    }
    if only:
        ep = require_go(stored)
        extra.update(
            enabled=True, provider_name="OpenCode Go", api_format=ep.api_format, base_url=ep.base_url,
            headers={}, api_key_source="stored", slot_mode="per_slot", slots=dict(GO_MODELS),
            unified_model=GO_MODELS["dialogue_generator"], keep_deepseek_for_research_and_vision=False,
            saved_models=sorted(set(GO_MODELS.values())),
        )
    return extra


async def _release(resources: list[Any]) -> None:
    for resource in resources:
        if hasattr(resource, "aclose"):
            with suppress(Exception):
                await resource.aclose()
        elif hasattr(resource, "close"):
            with suppress(Exception):
                await resource.close()


def retire_clients(resources: list[Any]) -> None:
    _retire(resources)


def _retire(resources: list[Any]) -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(_release(resources))
    else:
        task = loop.create_task(_release(resources))
        _closing.add(task)
        task.add_done_callback(_closing.discard)


_closing: set[asyncio.Task[None]] = set()


def switch_mode(
    service: LLMProviderService, enabled: bool, *, search: str | None = None,
) -> dict[str, Any]:
    """Validate and stage resources, then commit without yielding on the QQ event loop."""
    from backend.adapters.qq_bot.llm_provider_service import save_llm_provider_file

    bridge = service.bridge
    live = bridge.orchestrator
    if search is not None and search not in {"auto", "free", "official", "fusion", "deep"}:
        raise ValueError("不支持的搜索模式。")
    strategy = service._stored.search_strategy if search is None else search
    if enabled == service._stored.opencode_only and strategy == service._stored.search_strategy:
        return service.get_public_state()
    if search in {"official", "fusion", "deep"} and not official_search_key():
        raise ValueError("未配置官方 DeepSeek 搜索密钥。")
    if not isinstance(live._llm, MultiProviderLLMClient) or service._path is None:
        raise ValueError("请在启用配置持久化的真实 QQ 服务中切换模式。")
    ops = getattr(bridge, "_ops", None)
    sim = getattr(ops, "_sim_orch", None)
    sandbox = getattr(ops, "_sandbox_orch", None)
    bridges = [b for b in (bridge, getattr(ops, "_sim_bridge", None)) if b is not None]
    require_idle(service)

    previous = service._stored
    service._stored = previous.model_copy(update={"opencode_only": enabled, "search_strategy": strategy})
    pipe = bridge.assets.get_config().pipeline
    if not pipe.web_search.enabled and search in {"official", "fusion", "deep"}:
        service._stored = previous
        raise ValueError("全局联网已关闭。")
    staged = pipe.model_copy(deep=True)
    resources: list[Any] = []
    try:
        endpoints, default = service._active_endpoints()
        if not endpoints:
            raise ValueError("没有可用的模型供应商。")
        models, _ = service._effective_models()
        staged.web_search._strategy = service._stored.search_strategy
        project_slots(staged, models, only=enabled)
        web = build_web_search(staged.web_search, opencode_only=enabled)
        resources.append(web)
        research = build_external_research(staged)
        resources.append(research)
        # Prebuild clients before the file commit. A failed write leaves existing routes intact.
        path = service._path
        try:
            if search is not None:
                save_llm_provider_file(path, service._stored)
            else:
                live._llm.set_providers(
                    endpoints, default_provider=default,
                    before_activate=lambda: save_llm_provider_file(path, service._stored),
                )
        except OSError as exc:
            raise ValueError("无法保存模型模式，已保持原有路由。") from exc
    except Exception:
        service._stored = previous
        _retire(resources + live._llm.take_idle_clients())
        raise

    pipe.web_search._strategy = staged.web_search._strategy
    if search is None:
        project_slots(pipe, models, only=enabled)
    handles = live.runtime_handles()
    old = [handles["web_search"], handles["external_research"]]
    for orch in (live, sim):
        if orch is not None:
            orch.swap_research_clients(web_search=web, external_research=research)
    if sandbox is not None:
        isolated = sandbox.runtime_handles()["assets"].get_config().pipeline
        isolated.web_search._strategy = staged.web_search._strategy
        if search is None:
            project_slots(isolated, models, only=enabled)
    for b in bridges:
        if getattr(b, "_owns_vision_captioner", False):
            old.append(b._vision_captioner)
        b._vision_captioner = None
        b._owns_vision_captioner = False
    _retire(old + live._llm.take_idle_clients())
    if search is None:
        service._audit("llm.mode", note="OpenCode Only" if enabled else "混合模式")
    else:
        service._audit("llm.search_mode", note=strategy)
    return service.get_public_state()
