"""Pure JSONC parser for OpenCode V1 (`provider`) and V2 (`providers`) configurations."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

ApiFormat = Literal["openai_chat", "openai_responses", "anthropic", "opencode_zen"]

_ENV_REF_RE = re.compile(r"^\{env:([A-Za-z_][A-Za-z0-9_]*)\}$")
_TRAILING_COMMA_RE = re.compile(r",\s*(?=[}\]])")


class ParsedOpenCodeProvider(BaseModel):
    id: str
    name: str = ""
    api_format: ApiFormat = "openai_chat"
    base_url: str = ""
    api_key: str = ""
    env_vars: list[str] = Field(default_factory=list)
    headers: dict[str, str] = Field(default_factory=dict)
    models: list[dict[str, str]] = Field(default_factory=list)
    default_model: str = ""
    small_model: str = ""


def _strip_jsonc(raw: str) -> str:
    """Strip // and /* */ comments outside double-quoted strings, plus trailing commas."""
    out: list[str] = []
    i = 0
    n = len(raw)
    in_string = False
    while i < n:
        ch = raw[i]
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(raw[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and raw[i + 1] == "/":
            i += 2
            while i < n and raw[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and raw[i + 1] == "*":
            i += 2
            while i + 1 < n and not (raw[i] == "*" and raw[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return _TRAILING_COMMA_RE.sub("", "".join(out))


def infer_api_format(pkg: str, base_url: str, provider_id: str = "") -> ApiFormat:
    p = (pkg or "").strip().lower()
    u = (base_url or "").strip().lower()
    pid = (provider_id or "").strip().lower()
    if "opencode.ai/zen" in u or (pid in {"opencode", "opencode-zen"} and not p):
        return "opencode_zen"
    if "anthropic" in p or "/anthropic" in u:
        return "anthropic"
    if (
        "responses" in p
        or u.rstrip("/").endswith("/responses")
        or p in {"@ai-sdk/openai", "@opencode/ai/providers/openai"}
    ):
        return "openai_responses"
    return "openai_chat"


def _parse_models(raw_models: Any) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    if isinstance(raw_models, dict):
        for mid, meta in raw_models.items():
            clean_id = str(mid or "").strip()
            if not clean_id or clean_id in seen:
                continue
            seen.add(clean_id)
            if isinstance(meta, dict):
                label = str(meta.get("name") or meta.get("id") or clean_id).strip()
            elif isinstance(meta, str) and meta.strip():
                label = meta.strip()
            else:
                label = clean_id
            out.append({"id": clean_id, "name": label})
    elif isinstance(raw_models, list):
        for item in raw_models:
            if isinstance(item, str):
                clean_id = item.strip()
                if clean_id and clean_id not in seen:
                    seen.add(clean_id)
                    out.append({"id": clean_id, "name": clean_id})
            elif isinstance(item, dict):
                clean_id = str(item.get("id") or item.get("model") or "").strip()
                if clean_id and clean_id not in seen:
                    seen.add(clean_id)
                    label = str(item.get("name") or clean_id).strip()
                    out.append({"id": clean_id, "name": label})
    return out


def _split_model_ref(ref: str) -> tuple[str, str]:
    clean = (ref or "").strip()
    if "/" not in clean:
        return "", clean
    pid, mid = clean.split("/", 1)
    return pid.strip(), mid.strip()


def _parse_one_provider(
    pid: str,
    spec: dict[str, Any],
    *,
    top_model_ref: str = "",
    top_small_ref: str = "",
) -> ParsedOpenCodeProvider:
    settings_raw = spec.get("settings")
    options_raw = spec.get("options")
    opts: dict[str, Any] = (
        settings_raw
        if isinstance(settings_raw, dict)
        else options_raw
        if isinstance(options_raw, dict)
        else {}
    )
    pkg = str(spec.get("package") or spec.get("npm") or "").strip()
    base_url = str(opts.get("baseURL") or opts.get("base_url") or spec.get("baseURL") or "").strip()
    api_format = infer_api_format(pkg, base_url, pid)

    env_vars: list[str] = []
    raw_env = spec.get("env")
    if isinstance(raw_env, list):
        for ev in raw_env:
            s = str(ev or "").strip()
            if s and s not in env_vars:
                env_vars.append(s)

    raw_key = str(opts.get("apiKey") or opts.get("api_key") or spec.get("apiKey") or "").strip()
    api_key = ""
    if raw_key:
        m = _ENV_REF_RE.match(raw_key)
        if m:
            var_name = m.group(1)
            if var_name not in env_vars:
                env_vars.append(var_name)
        else:
            api_key = raw_key

    headers: dict[str, str] = {}
    raw_headers = opts.get("headers") or spec.get("headers")
    if isinstance(raw_headers, dict):
        for k, v in raw_headers.items():
            ks, vs = str(k or "").strip(), str(v or "").strip()
            if ks and vs:
                headers[ks] = vs

    models = _parse_models(spec.get("models"))
    model_ids = [m["id"] for m in models]

    def_pid, def_mid = _split_model_ref(top_model_ref)
    sm_pid, sm_mid = _split_model_ref(top_small_ref)
    default_model = def_mid if (def_pid == pid or (not def_pid and def_mid in model_ids)) else ""
    if not default_model and model_ids:
        default_model = model_ids[0]
    small_model = sm_mid if (sm_pid == pid or (not sm_pid and sm_mid in model_ids)) else ""
    if not small_model:
        small_model = default_model

    return ParsedOpenCodeProvider(
        id=pid,
        name=str(spec.get("name") or pid).strip(),
        api_format=api_format,
        base_url=base_url,
        api_key=api_key,
        env_vars=env_vars,
        headers=headers,
        models=models,
        default_model=default_model,
        small_model=small_model,
    )


def parse_opencode_config(raw_text: str) -> list[ParsedOpenCodeProvider]:
    """Parse OpenCode V1/V2 JSON or JSONC config text into provider definitions."""
    cleaned = _strip_jsonc(raw_text or "").strip()
    if not cleaned:
        raise ValueError("配置内容为空，请粘贴 opencode.json / JSONC 内容。")
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON/JSONC 解析失败：{exc.msg}（第 {exc.lineno} 行）") from exc
    if not isinstance(data, dict):
        raise ValueError("配置根节点必须是 JSON 对象。")

    top_model = str(data.get("model") or "").strip()
    top_small = str(data.get("small_model") or "").strip()

    providers_map: dict[str, Any] = {}
    if isinstance(data.get("providers"), dict):
        providers_map.update(data["providers"])
    if isinstance(data.get("provider"), dict):
        for k, v in data["provider"].items():
            providers_map.setdefault(k, v)

    results: list[ParsedOpenCodeProvider] = []
    if providers_map:
        for pid, spec in providers_map.items():
            if not isinstance(spec, dict):
                continue
            results.append(
                _parse_one_provider(
                    str(pid).strip() or "custom",
                    spec,
                    top_model_ref=top_model,
                    top_small_ref=top_small,
                )
            )
    elif any(k in data for k in ("options", "settings", "baseURL", "base_url", "models")):
        pid = str(data.get("id") or "custom").strip() or "custom"
        results.append(
            _parse_one_provider(pid, data, top_model_ref=top_model, top_small_ref=top_small)
        )

    if not results:
        raise ValueError("未在配置中找到 providers / provider 或 baseURL 字段。")
    return results
