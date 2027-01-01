"""URL/SSRF validation, secret masking, atomic key storage, and strict LLM route schemas."""

from __future__ import annotations

import ipaddress
import os
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from backend.adapters.opencode_config import ApiFormat

_ALWAYS_BLOCKED_NETS = (
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("::/128"),
)
_LOCAL_PRIVATE_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
)
_LOCAL_HOST_SUFFIXES = (".localhost", ".local", ".internal")


def _allow_local_llm_url() -> bool:
    raw = os.environ.get("QQ_ALLOW_LOCAL_LLM_URL", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def validate_base_url(url: str) -> str:
    """Validate an LLM API base URL, blocking cloud metadata and (by default) local/private hosts."""
    u = (url or "").strip().rstrip("/")
    if not u:
        return ""
    if not u.startswith(("http://", "https://")):
        raise ValueError("API Base URL 必须以 http:// 或 https:// 开头。")
    parts = urlsplit(u)
    if not parts.hostname or parts.username is not None or parts.query or parts.fragment:
        raise ValueError("请使用不含凭据、参数或片段的 API Base URL。")
    host = parts.hostname.strip().lower().rstrip(".")
    allow_local = _allow_local_llm_url()
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        if not allow_local and (host == "localhost" or host.endswith(_LOCAL_HOST_SUFFIXES)):
            raise ValueError(
                "默认禁止访问本机或内网 LLM 地址（如需本地 Ollama/vLLM，请设置 QQ_ALLOW_LOCAL_LLM_URL=1）。"
            ) from None
        return u
    if ip.is_multicast or ip.is_unspecified or any(ip in net for net in _ALWAYS_BLOCKED_NETS):
        raise ValueError("禁止访问链路本地、云元数据或未指定地址。")
    if not allow_local and (ip.is_loopback or ip.is_private or any(ip in net for net in _LOCAL_PRIVATE_NETS)):
        raise ValueError(
            "默认禁止访问本机或内网 LLM 地址（如需本地 Ollama/vLLM，请设置 QQ_ALLOW_LOCAL_LLM_URL=1）。"
        )
    return u


def mask_api_key(raw: str) -> str:
    """Mask an API key showing at most the last 4 characters."""
    s = (raw or "").strip()
    if not s:
        return ""
    if len(s) > 4:
        return f"***{s[-4:]}"
    return "***"


def write_secret_json_atomic(path: os.PathLike[str] | str, text: str) -> None:
    """Atomically write secret JSON with restrictive 0o600 permissions on POSIX."""
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(f"{target.suffix}.tmp")
    if os.name != "nt":
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)


class _StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProviderUpsertBody(_StrictBody):
    id: str = Field(default="", max_length=64)
    provider_name: str = Field(default="", max_length=64)
    name: str = Field(default="", max_length=64)
    api_format: ApiFormat | None = None
    base_url: str = Field(default="", max_length=512)
    api_key: str | None = Field(default=None, max_length=512)
    clear_api_key: bool = False
    headers: dict[str, str] = Field(default_factory=dict)
    saved_models: list[str] = Field(default_factory=list, max_length=200)
    model: str = Field(default="", max_length=200)


class LLMRoutingBody(_StrictBody):
    slot_mode: Literal["unified", "per_slot"] | None = None
    default_provider: str = Field(default="", max_length=64)
    unified_model: str = Field(default="", max_length=200)
    slots: dict[str, str] | None = None
    slot_providers: dict[str, str] | None = None
    keep_deepseek_for_research_and_vision: bool | None = None


class LLMConfigBody(_StrictBody):
    enabled: bool = True
    provider_id: str = Field(default="", max_length=64)
    provider_name: str = Field(default="", max_length=64)
    api_format: ApiFormat | None = None
    base_url: str = Field(default="", max_length=512)
    api_key: str | None = Field(default=None, max_length=512)
    clear_api_key: bool = False
    headers: dict[str, str] = Field(default_factory=dict)
    slot_mode: Literal["unified", "per_slot"] | None = None
    unified_model: str = Field(default="", max_length=200)
    slots: dict[str, str] | None = None
    saved_models: list[str] = Field(default_factory=list, max_length=200)
    keep_deepseek_for_research_and_vision: bool | None = None


class LLMProbeBody(_StrictBody):
    provider_id: str = Field(default="", max_length=64)
    id: str = Field(default="", max_length=64)
    name: str = Field(default="", max_length=64)
    api_format: ApiFormat | None = None
    base_url: str = Field(default="", max_length=512)
    api_key: str | None = Field(default=None, max_length=512)
    headers: dict[str, str] = Field(default_factory=dict)
    saved_models: list[str] = Field(default_factory=list, max_length=200)
    model: str = Field(default="", max_length=200)
    unified_model: str = Field(default="", max_length=200)
