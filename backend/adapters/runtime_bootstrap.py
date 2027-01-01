"""Shared adapter bootstrap helpers (breaks adapters <-> adapters/qq_bot & entrypoint cycles)."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from backend.adapters.llm_router_client import (
    GO_PROVIDER,
    GO_VISION_MODEL,
    MultiProviderLLMClient,
    ProviderEndpoint,
    is_go_url,
)
from backend.engine.shared.config import PipelineConfig, ReliabilityMode, WebSearchConfig
from backend.engine.shared.models import CacheMetrics, LlmChunk

if TYPE_CHECKING:
    from backend.adapters.asset_loader import FileSystemAssetProvider
    from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer

GO_MODELS = {
    "dialogue_generator": "kimi-k3.1-pro",
    "understanding": "deepseek-v4.1-flash-fast",
    "post_turn_analyzer": GO_VISION_MODEL,
    "router": GO_VISION_MODEL,
    "planner_and_tools": GO_VISION_MODEL,
    "critic_gate": GO_VISION_MODEL,
    "canon_selector": GO_VISION_MODEL,
}
GO_ROUTES = {key: f"{GO_PROVIDER}/{model}" for key, model in GO_MODELS.items()}
_RELIABILITY_FILE = "qq_web_reliability.json"


class ReliabilitySetting(BaseModel, extra="forbid", strict=True):
    mode: ReliabilityMode


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a JSON dictionary to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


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


def load_all_jieba_terms(
    assets: FileSystemAssetProvider, tokenizer: PerCharacterJiebaTokenizer
) -> None:
    """Register domain terms from every character pack into its isolated jieba tokenizer."""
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


def apply_reliability(web: WebSearchConfig, mode: ReliabilityMode) -> None:
    web.reliability_mode = web._reliability_override = mode


def restore_reliability(web: WebSearchConfig, directory: Path) -> None:
    """Restore persisted local fact-check policy override without touching credentials."""
    try:
        with (directory / _RELIABILITY_FILE).open("rb") as stream:
            raw = stream.read(1025)
        if len(raw) > 1024:
            raise ValueError("oversized reliability setting")
        setting = ReliabilitySetting.model_validate_json(raw)
    except FileNotFoundError:
        return
    except (OSError, ValueError):
        logging.getLogger(__name__).warning(
            "Invalid QQ reliability setting. Keeping configured policy."
        )
        return
    apply_reliability(web, setting.mode)


def slot_values(pipe: PipelineConfig) -> dict[str, str]:
    return {
        slot: str(pipe.understanding.model if slot == "understanding" else getattr(pipe.models, slot))
        for slot in GO_MODELS
    }


def project_slots(pipe: PipelineConfig, models: dict[str, str], *, only: bool) -> None:
    route = pipe.llm_provider
    if not route._original_slots:
        route._original_slots = slot_values(pipe)
    route.opencode_only = only
    for key, name in models.items():
        if key == "understanding":
            pipe.understanding.model = name
        else:
            setattr(pipe.models, key, name)


def _go_endpoint_from_raw(raw: dict[str, Any]) -> ProviderEndpoint | None:
    providers = raw.get("providers")
    if not isinstance(providers, dict):
        return None
    items = sorted(providers.items(), key=lambda item: item[0] != GO_PROVIDER)
    for pid, profile in items:
        if not isinstance(profile, dict):
            continue
        key = str(profile.get("api_key") or "").strip()
        base_url = str(profile.get("base_url") or "")
        api_format = str(profile.get("api_format") or "openai_chat")
        if (
            pid == "deepseek"
            or not is_go_url(base_url)
            or api_format not in {"opencode_zen", "openai_chat"}
            or not key
            or "***" in key
            or key.startswith("sk-replace")
        ):
            continue
        raw_headers = profile.get("headers")
        headers = (
            {
                str(k): str(v)
                for k, v in raw_headers.items()
                if str(k).lower() == "x-opencode-session"
            }
            if isinstance(raw_headers, dict)
            else {}
        )
        return ProviderEndpoint(
            GO_PROVIDER, key, base_url.strip().rstrip("/"), api_format, headers,  # type: ignore[arg-type]
        )
    return None


def standalone_go_client(root: Path, pipe: PipelineConfig) -> MultiProviderLLMClient | None:
    """HTTP and CLI read the same opt-in at process startup. Injected test clients stay isolated."""
    runtime_file = os.environ.get("QQ_RUNTIME_SETTINGS_FILE", "").strip()
    directory = (root / runtime_file).parent if runtime_file else root / "data"
    restore_reliability(pipe.web_search, directory)
    cfg_path = directory / "qq_llm_provider.json"
    if not cfg_path.is_file():
        pipe.web_search._strategy = "auto"
        return None
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError):
        raise ValueError("模型配置文件无法读取或校验失败，已停止自动回退。") from None
    strategy = raw.get("search_strategy", "auto")
    if strategy in {"auto", "free", "official", "fusion", "deep"}:
        pipe.web_search._strategy = strategy
    if raw.get("opencode_only") is not True:
        return None
    endpoint = _go_endpoint_from_raw(raw)
    if endpoint is None:
        raise ValueError("请先保存有效的 OpenCode Go 地址与独立 API Key。已阻止回退到官方 DeepSeek。")
    project_slots(pipe, GO_ROUTES, only=True)
    return MultiProviderLLMClient(
        {GO_PROVIDER: endpoint},
        default_provider=GO_PROVIDER,
        max_retries=pipe.llm_provider.max_retries,
        trust_env=pipe.llm_provider.trust_env,
    )


class MockLLMClient:
    """Offline deterministic LLM client for smoke testing without API calls."""

    async def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        chunks = [
            "[expr:happy]制作人早安呀，",
            "今天排练室见，记得请我喝热可可哦！",
        ]
        for ch in chunks:
            yield LlmChunk(delta=ch)
        yield LlmChunk(
            delta="",
            usage=CacheMetrics(
                prompt_tokens=1000,
                prompt_cache_hit_tokens=720,
                prompt_cache_miss_tokens=280,
                completion_tokens=24,
            ),
        )

    async def complete_text(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str:
        return "2026-12-22：制作人与角色进行了愉快的日常交流与排练讨论。"

    async def complete_json(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str:
        return "{}"
