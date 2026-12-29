"""Persistent, masked, hot-reconfigurable multi-provider LLM service for the QQ console."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, StrictBool

from backend.adapters.llm_client import UniversalLLMClient
from backend.adapters.llm_router_client import GO_PROVIDER, MultiProviderLLMClient, ProviderEndpoint
from backend.adapters.opencode_config import ApiFormat, parse_opencode_config
from backend.adapters.qq_bot.opencode_mode import (
    GO_MODELS,
    GO_ROUTES,
    mode_state,
    project_slots,
    require_go,
    slot_values,
    switch_mode,
)
from backend.engine.shared.config import SearchStrategy

MODEL_SLOT_KEYS = tuple(GO_MODELS)
VALID_API_FORMATS: tuple[ApiFormat, ...] = (
    "openai_chat",
    "openai_responses",
    "anthropic",
    "opencode_zen",
)
_PROVIDER_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$")


class ProviderProfile(BaseModel):
    id: str
    name: str = ""
    api_format: ApiFormat = "openai_chat"
    base_url: str = ""
    api_key: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    saved_models: list[str] = Field(default_factory=list)


class LLMProviderStoredConfig(BaseModel):
    opencode_only: StrictBool = False
    search_strategy: SearchStrategy = "auto"
    enabled: bool = False
    provider_name: str = "deepseek"
    api_format: ApiFormat = "openai_chat"
    base_url: str = ""
    api_key: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    slot_mode: Literal["unified", "per_slot"] = "unified"
    unified_model: str = ""
    slots: dict[str, str] = Field(default_factory=dict)
    keep_deepseek_for_research_and_vision: bool = True
    saved_models: list[str] = Field(default_factory=list)
    providers: dict[str, ProviderProfile] = Field(default_factory=dict)
    default_provider: str = "deepseek"
    slot_providers: dict[str, str] = Field(default_factory=dict)


def mask_api_key(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    if len(s) > 10:
        return f"{s[:4]}***{s[-4:]}"
    return "***"


def load_llm_provider_file(path: Path | None) -> LLMProviderStoredConfig:
    if path is None or not path.is_file():
        return LLMProviderStoredConfig()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return LLMProviderStoredConfig.model_validate(raw)
    except (OSError, ValueError):
        # The last selection may have been Go-only. Never auto-enable official DS on corruption.
        raise ValueError("模型配置文件无法读取或校验失败，已停止自动回退。") from None
    raise ValueError("模型配置必须是 JSON 对象，已停止自动回退。")


def save_llm_provider_file(path: Path, cfg: LLMProviderStoredConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(cfg.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _normalize_provider_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", (raw or "").strip()).strip("-_").lower()
    if not cleaned or not _PROVIDER_ID_RE.match(cleaned):
        raise ValueError("供应商 ID 仅支持字母、数字、- 和 _，且不能为空。")
    return cleaned[:48]


def _validate_base_url(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    if u and not u.startswith(("http://", "https://")):
        raise ValueError("API Base URL 必须以 http:// 或 https:// 开头。")
    parts = urlsplit(u)
    if u and (not parts.hostname or parts.username is not None or parts.query or parts.fragment):
        raise ValueError("请使用不含凭据、参数或片段的 API Base URL。")
    return u


def _public_headers(headers: dict[str, str]) -> dict[str, str]:
    return {k: "***" if re.search("auth|cookie|key|secret|token|session", k, re.I) else v
            for k, v in headers.items()}


def _resolve_draft_key(raw_key: str | None, stored_key: str, env_key: str) -> str:
    if raw_key is None:
        return stored_key or env_key
    trimmed = raw_key.strip()
    if not trimmed or "***" in trimmed:
        return stored_key or env_key
    return trimmed


def _clean_headers(raw: Any, fallback: dict[str, str] | None = None) -> dict[str, str]:
    if not isinstance(raw, dict):
        return dict(fallback or {})
    out: dict[str, str] = {}
    for name, value in raw.items():
        key, clean = str(name or "").strip(), str(value or "").strip()
        if clean == "***":
            clean = (fallback or {}).get(key, "")
        if key and clean:
            out[key] = clean
    return out


def _dedupe_models(raw: Any, fallback: list[str] | None = None) -> list[str]:
    if not isinstance(raw, list):
        return list(fallback or [])
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        ms = str(item or "").strip()
        if ms and ms not in seen:
            seen.add(ms)
            out.append(ms)
    return out[:200]


def _strip_provider_prefix(model: str, provider_id: str) -> str:
    m = (model or "").strip()
    prefix = f"{provider_id}/"
    return m[len(prefix) :] if m.startswith(prefix) else m


def build_runtime_endpoints(
    stored: LLMProviderStoredConfig,
    *,
    default_base_url: str,
    env_key: str,
) -> tuple[dict[str, ProviderEndpoint], str]:
    """Build active runtime endpoints from stored multi-provider config + .env DeepSeek fallback."""
    if stored.opencode_only:
        return {GO_PROVIDER: require_go(stored)}, GO_PROVIDER
    endpoints: dict[str, ProviderEndpoint] = {}

    ds_profile = stored.providers.get("deepseek")
    if ds_profile is not None:
        ds_url = (ds_profile.base_url or default_base_url).rstrip("/")
        ds_key = ds_profile.api_key or env_key
        ds_fmt = ds_profile.api_format
        ds_hdrs = dict(ds_profile.headers)
    else:
        ds_url = default_base_url.rstrip("/")
        ds_key = env_key
        ds_fmt = "openai_chat"
        ds_hdrs = {}
    if ds_url and ds_key:
        endpoints["deepseek"] = ProviderEndpoint(
            provider_id="deepseek",
            api_key=ds_key,
            base_url=ds_url,
            api_format=ds_fmt,
            headers=ds_hdrs,
        )

    for pid, profile in stored.providers.items():
        if pid == "deepseek":
            continue
        url = (profile.base_url or "").rstrip("/")
        key = (profile.api_key or "").strip()
        if url and key:
            endpoints[pid] = ProviderEndpoint(
                provider_id=pid,
                api_key=key,
                base_url=url,
                api_format=profile.api_format,
                headers=dict(profile.headers),
            )

    # Legacy single-provider compatibility (when providers dict has not been populated yet).
    if stored.enabled and not stored.providers and stored.base_url:
        legacy_key = stored.api_key or env_key
        if legacy_key:
            legacy_id = _normalize_provider_id(stored.provider_name or "custom")
            endpoints[legacy_id] = ProviderEndpoint(
                provider_id=legacy_id,
                api_key=legacy_key,
                base_url=stored.base_url.rstrip("/"),
                api_format=stored.api_format,
                headers=dict(stored.headers),
            )
            return endpoints, legacy_id

    candidate = (stored.default_provider or "deepseek").strip()
    if candidate in endpoints:
        return endpoints, candidate
    if "deepseek" in endpoints:
        return endpoints, "deepseek"
    if endpoints:
        return endpoints, next(iter(endpoints))
    return endpoints, "deepseek"


def apply_stored_models(
    pipe: Any,
    stored: LLMProviderStoredConfig,
    *,
    active_provider_ids: set[str] | None = None,
    default_provider: str = "deepseek",
) -> None:
    """Apply saved unified/per-slot model names (with optional provider prefix) onto PipelineConfig."""
    pipe.web_search._strategy = stored.search_strategy
    if stored.opencode_only:
        require_go(stored)
        project_slots(pipe, GO_ROUTES, only=True)
        return
    if pipe.llm_provider.opencode_only:
        project_slots(pipe, pipe.llm_provider._original_slots, only=False)
    if not stored.enabled and not stored.slot_providers:
        return
    if not pipe.llm_provider._original_slots:
        pipe.llm_provider._original_slots = slot_values(pipe)
    fallback = stored.unified_model.strip()
    multi = active_provider_ids is not None and len(active_provider_ids) > 1
    for slot in MODEL_SLOT_KEYS:
        chosen = (
            (stored.slots.get(slot) or "").strip() or fallback
            if stored.slot_mode == "per_slot"
            else fallback
        )
        if not chosen:
            continue
        pid = (stored.slot_providers.get(slot) or default_provider).strip()
        if active_provider_ids is not None:
            if pid not in active_provider_ids:
                pid = default_provider
            clean_model = _strip_provider_prefix(chosen, pid)
            if multi or (pid != default_provider and pid in active_provider_ids):
                encoded = f"{pid}/{clean_model}"
            else:
                encoded = clean_model
        else:
            encoded = chosen
        if slot == "understanding":
            pipe.understanding.model = encoded
        else:
            setattr(pipe.models, slot, encoded)


class LLMProviderService:
    """Manages multi-provider LLM endpoints, masked keys, per-slot routing & hot reload."""

    def __init__(self, bridge: Any, *, config_path: Path | None = None) -> None:
        self.bridge = bridge
        if config_path is not None:
            self._path: Path | None = config_path
        else:
            rt_file = str(getattr(bridge.config, "runtime_settings_file", "") or "").strip()
            self._path = Path(rt_file).parent / "qq_llm_provider.json" if rt_file else None

        pipe = bridge.assets.get_config().pipeline
        self._probes = 0
        self._default_models = dict(pipe.llm_provider._original_slots or slot_values(pipe))
        self._default_env_name = str(pipe.llm_provider.api_key_env or "DEEPSEEK_API_KEY")
        self._default_base_url = (
            os.environ.get("DEEPSEEK_BASE_URL", "").strip() or str(pipe.llm_provider.base_url)
        ).rstrip("/")
        self._stored = load_llm_provider_file(self._path)
        self._migrate_legacy_profile()
        if self._stored.opencode_only or self._stored.enabled or self._stored.providers or self._stored.slot_providers:
            self.apply_to_runtime()

    def _migrate_legacy_profile(self) -> None:
        if not self._stored.providers and self._stored.enabled and self._stored.base_url:
            try:
                pid = _normalize_provider_id(self._stored.provider_name or "custom")
            except ValueError:
                pid = "custom"
            self._stored.providers[pid] = ProviderProfile(
                id=pid,
                name=self._stored.provider_name or pid,
                api_format=self._stored.api_format,
                base_url=self._stored.base_url,
                api_key=self._stored.api_key,
                headers=dict(self._stored.headers),
                saved_models=list(self._stored.saved_models),
            )
            self._stored.default_provider = pid

    def _env_key(self) -> str:
        raw = os.environ.get(self._default_env_name, "").strip()
        return "" if raw.startswith("sk-replace") else raw

    def _active_endpoints(self) -> tuple[dict[str, ProviderEndpoint], str]:
        return build_runtime_endpoints(
            self._stored,
            default_base_url=self._default_base_url,
            env_key="" if self._stored.opencode_only else self._env_key(),
        )

    def _effective_slot_provider(self, slot: str, endpoints: dict[str, ProviderEndpoint], def_pid: str) -> str:
        chosen = (self._stored.slot_providers.get(slot) or "").strip()
        if chosen and chosen in endpoints:
            return chosen
        return def_pid

    def _effective_models(self) -> tuple[dict[str, str], dict[str, str]]:
        endpoints, def_pid = self._active_endpoints()
        if self._stored.opencode_only:
            return dict(GO_ROUTES), dict.fromkeys(MODEL_SLOT_KEYS, GO_PROVIDER)
        active_ids = set(endpoints.keys())
        multi = len(active_ids) > 1
        fallback = self._stored.unified_model.strip()
        models_out: dict[str, str] = {}
        provs_out: dict[str, str] = {}
        for slot in MODEL_SLOT_KEYS:
            pid = self._effective_slot_provider(slot, endpoints, def_pid)
            provs_out[slot] = pid
            if not self._stored.enabled and not self._stored.slot_providers:
                base_model = self._default_models[slot]
            elif self._stored.slot_mode == "per_slot":
                base_model = (
                    (self._stored.slots.get(slot) or "").strip()
                    or fallback
                    or self._default_models[slot]
                )
            else:
                base_model = fallback or self._default_models[slot]
            clean = _strip_provider_prefix(base_model, pid)
            if multi or (pid != def_pid and pid in active_ids):
                models_out[slot] = f"{pid}/{clean}"
            else:
                models_out[slot] = clean
        return models_out, provs_out

    def _effective_default_endpoint(self) -> tuple[ApiFormat, str, str, dict[str, str]]:
        endpoints, def_pid = self._active_endpoints()
        ep = endpoints.get(def_pid)
        if ep is not None:
            return ep.api_format, ep.base_url, ep.api_key, dict(ep.headers)
        if self._stored.enabled:
            return (
                self._stored.api_format,
                self._stored.base_url or self._default_base_url,
                self._stored.api_key or self._env_key(),
                dict(self._stored.headers),
            )
        return "openai_chat", self._default_base_url, self._env_key(), {}

    def _public_providers(self) -> list[dict[str, Any]]:
        if self._stored.opencode_only:
            ep = require_go(self._stored)
            return [{
                "id": GO_PROVIDER, "name": "OpenCode Go", "builtin": False,
                "api_format": ep.api_format, "base_url": ep.base_url, "has_api_key": True,
                "api_key_masked": mask_api_key(ep.api_key), "api_key_source": "stored",
                "headers": {}, "saved_models": sorted(set(GO_MODELS.values())),
            }]
        env_key = self._env_key()
        ds_prof = self._stored.providers.get("deepseek")
        ds_key = (ds_prof.api_key if ds_prof else "") or env_key
        ds_source = "stored" if (ds_prof and ds_prof.api_key) else ("env" if env_key else "none")
        ds_models = list(ds_prof.saved_models) if ds_prof and ds_prof.saved_models else [
            "deepseek-chat",
            "deepseek-reasoner",
        ]
        items: list[dict[str, Any]] = [
            {
                "id": "deepseek",
                "name": (ds_prof.name if ds_prof and ds_prof.name else "DeepSeek"),
                "builtin": True,
                "api_format": ds_prof.api_format if ds_prof else "openai_chat",
                "base_url": (ds_prof.base_url if ds_prof and ds_prof.base_url else self._default_base_url),
                "has_api_key": bool(ds_key),
                "api_key_masked": mask_api_key(ds_key),
                "api_key_source": ds_source,
                "headers": _public_headers(ds_prof.headers) if ds_prof else {},
                "saved_models": ds_models,
            }
        ]
        for pid, prof in self._stored.providers.items():
            if pid == "deepseek":
                continue
            items.append(
                {
                    "id": pid,
                    "name": prof.name or pid,
                    "builtin": False,
                    "api_format": prof.api_format,
                    "base_url": prof.base_url,
                    "has_api_key": bool(prof.api_key),
                    "api_key_masked": mask_api_key(prof.api_key),
                    "api_key_source": "stored" if prof.api_key else "none",
                    "headers": _public_headers(prof.headers),
                    "saved_models": list(prof.saved_models),
                }
            )
        return items

    def get_public_state(self) -> dict[str, Any]:
        fmt, url, key, headers = self._effective_default_endpoint()
        key_source = "stored" if (self._stored.enabled and self._stored.api_key) else ("env" if key else "none")
        llm_obj = getattr(self.bridge.orchestrator, "_llm", None)
        eff_models, eff_provs = self._effective_models()
        endpoints, def_pid = self._active_endpoints()
        return {
            "enabled": self._stored.enabled,
            "provider_name": self._stored.provider_name,
            "api_format": self._stored.api_format if self._stored.enabled else fmt,
            "base_url": self._stored.base_url if self._stored.enabled else url,
            "has_api_key": bool(key),
            "api_key_masked": mask_api_key(key),
            "api_key_source": key_source,
            "headers": _public_headers(headers),
            "default_provider": def_pid,
            "active_providers": list(endpoints.keys()),
            "providers": self._public_providers(),
            "slot_mode": self._stored.slot_mode,
            "unified_model": self._stored.unified_model or self._default_models["dialogue_generator"],
            "slots": {slot: self._stored.slots.get(slot, "") for slot in MODEL_SLOT_KEYS},
            "slot_providers": {slot: eff_provs[slot] for slot in MODEL_SLOT_KEYS},
            "effective_models": eff_models,
            "default_models": dict(self._default_models),
            "keep_deepseek_for_research_and_vision": self._stored.keep_deepseek_for_research_and_vision,
            "saved_models": list(self._stored.saved_models),
            "supported_formats": list(VALID_API_FORMATS),
            "supports_hot_reload": isinstance(llm_obj, (MultiProviderLLMClient, UniversalLLMClient)),
            "persisted": self._path is not None,
            **mode_state(self),
        }

    def set_opencode_only(self, enabled: bool) -> dict[str, Any]:
        return switch_mode(self, enabled)

    def set_search_strategy(self, strategy: str) -> dict[str, Any]:
        return switch_mode(self, self._stored.opencode_only, search=strategy)

    def _ensure_editable(self) -> None:
        if self._stored.opencode_only:
            raise ValueError("请先切回混合模式，再编辑或测试供应商。")

    def apply_to_runtime(self) -> None:
        pipe = self.bridge.assets.get_config().pipeline
        eff_models, providers = self._effective_models()
        llm_obj = getattr(self.bridge.orchestrator, "_llm", None)
        # Only the router consumes the local endpoint prefix. The single client sends wire IDs.
        if isinstance(llm_obj, UniversalLLMClient):
            eff_models = {k: _strip_provider_prefix(v, providers[k]) for k, v in eff_models.items()}
        pipe.web_search._strategy = self._stored.search_strategy
        project_slots(pipe, eff_models, only=self._stored.opencode_only)
        endpoints, def_pid = self._active_endpoints()
        if isinstance(llm_obj, MultiProviderLLMClient) and endpoints:
            llm_obj.set_providers(endpoints, default_provider=def_pid)
        elif isinstance(llm_obj, UniversalLLMClient):
            fmt, url, key, headers = self._effective_default_endpoint()
            if url and key:
                llm_obj.reconfigure(api_key=key, base_url=url, api_format=fmt, headers=headers)

    def _audit(self, action: str, note: str = "") -> None:
        ops = getattr(self.bridge, "ops", None)
        if ops is not None and hasattr(ops, "audit"):
            only = self._stored.opencode_only
            active, default = self._active_endpoints()
            ops.audit(
                action,
                target=default,
                after={
                    "enabled": only or self._stored.enabled,
                    "opencode_only": only,
                    "search_strategy": self._stored.search_strategy,
                    "default_provider": default,
                    "providers": sorted(active),
                    "slot_mode": "per_slot" if only else self._stored.slot_mode,
                    "slot_providers": self._effective_models()[1],
                },
                note=note,
            )

    def _persist_and_apply(self, action: str, note: str) -> dict[str, Any]:
        if self._path is not None:
            save_llm_provider_file(self._path, self._stored)
        self.apply_to_runtime()
        self._audit(action, note=note)
        return self.get_public_state()

    def upsert_provider(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._ensure_editable()
        pid = _normalize_provider_id(str(payload.get("id") or payload.get("provider_name") or ""))
        existing = self._stored.providers.get(pid)
        fmt_raw = str(payload.get("api_format") or (existing.api_format if existing else "openai_chat")).strip()
        if fmt_raw not in VALID_API_FORMATS:
            raise ValueError(f"不支持的协议格式：{fmt_raw}")
        api_format: ApiFormat = fmt_raw  # type: ignore[assignment]
        base_url = _validate_base_url(
            str(payload.get("base_url") or (existing.base_url if existing else (self._default_base_url if pid == "deepseek" else "")))
        )
        if not base_url:
            raise ValueError("API Base URL 不能为空。")
        raw_key = payload.get("api_key")
        if bool(payload.get("clear_api_key", False)):
            api_key = ""
        elif raw_key is None or str(raw_key).strip() == "" or "***" in str(raw_key):
            api_key = existing.api_key if existing and existing.base_url.rstrip("/") == base_url else ""
        else:
            api_key = str(raw_key).strip()
        same = existing is not None and existing.base_url.rstrip("/") == base_url
        headers = _clean_headers(payload.get("headers"), existing.headers if existing and same else None)
        saved_models = _dedupe_models(payload.get("saved_models"), existing.saved_models if existing else None)
        name = str(payload.get("name") or (existing.name if existing else pid)).strip()[:48] or pid

        self._stored.providers[pid] = ProviderProfile(
            id=pid,
            name=name,
            api_format=api_format,
            base_url=base_url,
            api_key=api_key,
            headers=headers,
            saved_models=saved_models,
        )
        self._stored.enabled = True
        if pid == self._stored.default_provider or not self._stored.base_url:
            self._stored.provider_name = name
            self._stored.api_format = api_format
            self._stored.base_url = base_url
            self._stored.api_key = api_key
            self._stored.headers = dict(headers)
        return self._persist_and_apply("llm.upsert_provider", f"保存供应商 {pid}")

    def delete_provider(self, provider_id: str) -> dict[str, Any]:
        self._ensure_editable()
        pid = _normalize_provider_id(provider_id)
        if pid == "deepseek":
            raise ValueError("内置 deepseek 供应商不可删除，可修改其 Key 或清空配置。")
        removed = self._stored.providers.pop(pid, None)
        if removed is None:
            raise ValueError(f"未找到供应商：{pid}")
        if self._stored.default_provider == pid:
            self._stored.default_provider = "deepseek"
        # Clear legacy single-provider mirror if it pointed at the deleted provider
        # so build_runtime_endpoints() cannot resurrect it when providers becomes empty.
        if (
            self._stored.base_url == removed.base_url
            and self._stored.api_key == removed.api_key
        ) or not self._stored.providers:
            self._stored.provider_name = "deepseek"
            self._stored.api_format = "openai_chat"
            self._stored.base_url = ""
            self._stored.api_key = ""
            self._stored.headers = {}
        for slot in list(self._stored.slot_providers.keys()):
            if self._stored.slot_providers.get(slot) == pid:
                self._stored.slot_providers[slot] = "deepseek"
        return self._persist_and_apply("llm.delete_provider", f"删除供应商 {pid}")

    def update_routing(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._ensure_editable()
        slot_mode_raw = str(payload.get("slot_mode") or self._stored.slot_mode).strip()
        if slot_mode_raw not in ("unified", "per_slot"):
            raise ValueError("slot_mode 必须是 unified 或 per_slot。")
        self._stored.slot_mode = slot_mode_raw  # type: ignore[assignment]

        if "default_provider" in payload and payload.get("default_provider"):
            def_pid = _normalize_provider_id(str(payload["default_provider"]))
            self._stored.default_provider = def_pid
        if "unified_model" in payload:
            self._stored.unified_model = str(payload.get("unified_model") or "").strip()

        raw_slots = payload.get("slots")
        if isinstance(raw_slots, dict):
            self._stored.slots = {
                slot: str(raw_slots.get(slot) or "").strip()
                for slot in MODEL_SLOT_KEYS
                if str(raw_slots.get(slot) or "").strip()
            }
        raw_slot_provs = payload.get("slot_providers")
        if isinstance(raw_slot_provs, dict):
            cleaned_provs: dict[str, str] = {}
            for slot in MODEL_SLOT_KEYS:
                val = str(raw_slot_provs.get(slot) or "").strip()
                if val:
                    cleaned_provs[slot] = _normalize_provider_id(val)
            self._stored.slot_providers = cleaned_provs
        if "keep_deepseek_for_research_and_vision" in payload:
            self._stored.keep_deepseek_for_research_and_vision = bool(
                payload["keep_deepseek_for_research_and_vision"]
            )
        self._stored.enabled = True
        return self._persist_and_apply("llm.update_routing", "更新多供应商槽位分工")

    def update_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Backward-compatible single-provider save that also syncs into ``providers``."""
        self._ensure_editable()
        enabled = bool(payload.get("enabled", True))
        api_format_raw = str(payload.get("api_format") or self._stored.api_format).strip()
        if api_format_raw not in VALID_API_FORMATS:
            raise ValueError(f"不支持的协议格式：{api_format_raw}")
        api_format: ApiFormat = api_format_raw  # type: ignore[assignment]
        base_url = _validate_base_url(str(payload.get("base_url") or self._stored.base_url))
        if enabled and not base_url:
            raise ValueError("启用自定义配置时 Base URL 不能为空。")

        raw_key = payload.get("api_key")
        if bool(payload.get("clear_api_key", False)):
            api_key = ""
        elif raw_key is None or str(raw_key).strip() == "" or "***" in str(raw_key):
            api_key = self._stored.api_key if self._stored.base_url.rstrip("/") == base_url else ""
        else:
            api_key = str(raw_key).strip()

        same = self._stored.base_url.rstrip("/") == base_url
        headers = _clean_headers(payload.get("headers"), self._stored.headers if same else None)
        slot_mode_raw = str(payload.get("slot_mode") or self._stored.slot_mode).strip()
        if slot_mode_raw not in ("unified", "per_slot"):
            raise ValueError("slot_mode 必须是 unified 或 per_slot。")
        slot_mode: Literal["unified", "per_slot"] = slot_mode_raw  # type: ignore[assignment]

        raw_slots = payload.get("slots")
        slots = (
            {
                slot: str(raw_slots.get(slot) or "").strip()
                for slot in MODEL_SLOT_KEYS
                if str(raw_slots.get(slot) or "").strip()
            }
            if isinstance(raw_slots, dict)
            else dict(self._stored.slots)
        )
        unified_model = str(payload.get("unified_model") or "").strip()
        saved_models = _dedupe_models(payload.get("saved_models"), self._stored.saved_models)
        prov_name = str(payload.get("provider_name") or "custom").strip()[:48]
        prov_id = _normalize_provider_id(str(payload.get("provider_id") or prov_name or "custom"))

        providers = dict(self._stored.providers)
        if enabled and base_url:
            providers[prov_id] = ProviderProfile(
                id=prov_id,
                name=prov_name,
                api_format=api_format,
                base_url=base_url,
                api_key=api_key,
                headers=dict(headers),
                saved_models=list(saved_models),
            )

        self._stored = LLMProviderStoredConfig(
            search_strategy=self._stored.search_strategy,
            enabled=enabled,
            provider_name=prov_name,
            api_format=api_format,
            base_url=base_url,
            api_key=api_key,
            headers=headers,
            slot_mode=slot_mode,
            unified_model=unified_model,
            slots=slots,
            keep_deepseek_for_research_and_vision=bool(
                payload.get(
                    "keep_deepseek_for_research_and_vision",
                    self._stored.keep_deepseek_for_research_and_vision,
                )
            ),
            saved_models=saved_models,
            providers=providers,
            default_provider=prov_id if enabled else "deepseek",
            slot_providers=dict(self._stored.slot_providers),
        )
        return self._persist_and_apply("llm.update_config", "热更新 LLM 提供商与模型")

    def reset_config(self) -> dict[str, Any]:
        self._ensure_editable()
        self._stored = LLMProviderStoredConfig(search_strategy=self._stored.search_strategy)
        if self._path is not None:
            if self._stored.search_strategy == "auto":
                self._path.unlink(missing_ok=True)
            else:
                save_llm_provider_file(self._path, self._stored)
        self.apply_to_runtime()
        self._audit("llm.reset_config", note="恢复 .env 与 pipeline.config.yaml 默认配置")
        return self.get_public_state()

    def _draft_client(self, payload: dict[str, Any]) -> tuple[UniversalLLMClient, str]:
        self._ensure_editable()
        raw_pid = str(payload.get("provider_id") or payload.get("id") or "").strip()
        prof = self._stored.providers.get(raw_pid) if raw_pid else None
        fmt_raw = str(
            payload.get("api_format")
            or (prof.api_format if prof else self._stored.api_format)
            or "openai_chat"
        ).strip()
        if fmt_raw not in VALID_API_FORMATS:
            raise ValueError(f"不支持的协议格式：{fmt_raw}")
        fmt: ApiFormat = fmt_raw  # type: ignore[assignment]
        base_url = _validate_base_url(
            str(
                payload.get("base_url")
                or (prof.base_url if prof else self._stored.base_url)
                or self._default_base_url
            )
        )
        if not base_url:
            raise ValueError("请先填写 API Base URL。")
        source = prof or self._stored
        same = source.base_url.rstrip("/") == base_url and (prof is not None or not raw_pid)
        stored_key = source.api_key if same else ""
        allow_env = (not raw_pid or raw_pid == "deepseek") and base_url == self._default_base_url
        fallback_env = self._env_key() if allow_env else ""
        key = _resolve_draft_key(
            payload.get("api_key") if "api_key" in payload else None,
            stored_key,
            fallback_env,
        )
        if not key:
            raise ValueError("请先填写 API Key。")
        headers = _clean_headers(
            payload.get("headers"),
            source.headers if same else None,
        )
        pipe = self.bridge.assets.get_config().pipeline
        client = UniversalLLMClient(
            api_key=key,
            base_url=base_url,
            api_format=fmt,
            headers=headers,
            max_retries=0,
            trust_env=bool(pipe.llm_provider.trust_env),
        )
        raw_model = str(
            payload.get("model")
            or payload.get("unified_model")
            or (prof.saved_models[0] if prof and prof.saved_models else "")
            or self._effective_models()[0]["dialogue_generator"]
        ).strip()
        model = _strip_provider_prefix(raw_model, raw_pid) if raw_pid else raw_model
        return client, model

    async def test_connection(self, payload: dict[str, Any]) -> dict[str, Any]:
        client, model = self._draft_client(payload)
        if not model:
            await client.close()
            raise ValueError("请先填写要测试的模型名称。")
        self._probes += 1
        try:
            return await client.test_connection(model=model)
        finally:
            self._probes -= 1
            await client.close()

    async def discover_models(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_pid = str(payload.get("provider_id") or payload.get("id") or "").strip()
        prof = self._stored.providers.get(raw_pid) if raw_pid else None
        existing = list(prof.saved_models) if prof else list(self._stored.saved_models)
        client, _ = self._draft_client(payload)
        self._probes += 1
        try:
            fetched = await client.list_models()
            merged = sorted(set(fetched) | set(existing))
            return {"ok": True, "models": merged, "fetched_count": len(fetched)}
        except Exception as exc:
            return {
                "ok": False,
                "models": existing,
                "fetched_count": 0,
                "error": f"{type(exc).__name__}: {exc}"[:260],
            }
        finally:
            self._probes -= 1
            await client.close()

    def parse_opencode(self, raw_text: str) -> dict[str, Any]:
        providers = parse_opencode_config(raw_text)
        return {"providers": [p.model_dump(mode="json") for p in providers]}
