"""Shared live search wiring. Injected transports remain owned by the caller."""

from __future__ import annotations

import os

from backend.adapters.web_search import ApiSearchProvider, PublicSearch
from backend.engine.shared.config import PipelineConfig, WebSearchConfig
from backend.engine.shared.protocols import ExternalResearchProtocol, WebSearchProtocol


def build_web_search(ws: WebSearchConfig) -> WebSearchProtocol | None:
    if not ws.enabled:
        return None
    if ws.provider == "api":
        fallback = PublicSearch(ws.timeout_seconds) if ws.fallback_to_public else None
        return ApiSearchProvider(ws, fallback=fallback)
    if ws.provider not in {"public", "bing_rss"}:
        raise ValueError("Unsupported web_search.provider")
    return PublicSearch(ws.timeout_seconds)


def build_external_research(cfg: PipelineConfig) -> ExternalResearchProtocol | None:
    ws = cfg.web_search
    if not ws.enabled or not ws.auto_knowledge_lookup:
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
