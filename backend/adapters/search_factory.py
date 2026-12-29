"""Shared live search wiring. Injected transports remain owned by the caller."""

from __future__ import annotations

import os

from backend.adapters.web_search import ApiSearchProvider, PublicSearch
from backend.engine.shared.config import PipelineConfig, WebSearchConfig
from backend.engine.shared.protocols import ExternalResearchProtocol, WebSearchProtocol


def official_search_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    return "" if key.startswith("sk-replace") or "***" in key else key


def build_web_search(ws: WebSearchConfig, *, opencode_only: bool = False) -> WebSearchProtocol | None:
    if not ws.enabled:
        return None
    if ws._strategy != "auto":
        from backend.adapters.fusion_search import FusionSearch

        return FusionSearch(ws, api_key=official_search_key() if ws._strategy != "free" else "")
    if opencode_only:
        # Ignore any configured paid HTTP provider, including its fallback preferences.
        return PublicSearch(
            ws.timeout_seconds, cache_ttl_seconds=ws.research_cache_ttl_seconds, opencode_only=True,
        )
    if ws.provider == "api":
        fallback = PublicSearch(ws.timeout_seconds) if ws.fallback_to_public else None
        return ApiSearchProvider(ws, fallback=fallback)
    if ws.provider not in {"public", "bing_rss"}:
        raise ValueError("Unsupported web_search.provider")
    return PublicSearch(ws.timeout_seconds, cache_ttl_seconds=ws.research_cache_ttl_seconds)


def build_external_research(cfg: PipelineConfig) -> ExternalResearchProtocol | None:
    ws = cfg.web_search
    if ws._strategy != "auto" or cfg.llm_provider.opencode_only or not ws.enabled or not ws.auto_knowledge_lookup:
        return None
    key = os.environ.get(cfg.llm_provider.api_key_env, "").strip()
    if not key or key.startswith("sk-replace"):
        return None
    from backend.adapters.deepseek_research import DeepSeekResearchClient

    return DeepSeekResearchClient(
        api_key=key,
        base_url=os.environ.get("DEEPSEEK_BASE_URL") or cfg.llm_provider.base_url,
        model=ws.research_model,
        timeout_seconds=ws.research_timeout_seconds,
        max_tokens=ws.research_max_tokens,
        brief_max_chars=ws.research_brief_max_chars,
        cache_ttl_seconds=ws.research_cache_ttl_seconds,
    )
