"""Multi-protocol hot-reconfigurable LLM adapter (OpenAI Chat / Responses / Anthropic / OpenCode Zen)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import suppress
from typing import Any, Literal

import httpx
import openai
from openai import AsyncOpenAI, BadRequestError, DefaultAsyncHttpxClient

from backend.adapters.opencode_config import ApiFormat
from backend.adapters.usage_meter import extract_cache_metrics, record_usage
from backend.engine.shared.errors import ContentModerationError, ParallelToolCallsError
from backend.engine.shared.models import LlmChunk, ToolCall

EffectiveFormat = Literal["openai_chat", "openai_responses", "anthropic"]
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)
_ANTHROPIC_VERSION = "2023-06-01"


def resolve_effective_format(api_format: ApiFormat, model: str) -> EffectiveFormat:
    if api_format != "opencode_zen":
        return api_format
    m = (model or "").strip().lower()
    if m.startswith("claude") or "/claude" in m:
        return "anthropic"
    if m.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4", "codex")) or "/gpt-5" in m or "/gpt-6" in m:
        return "openai_responses"
    return "openai_chat"


def _strip_json_fences(text: str) -> str:
    s = (text or "").strip()
    m = _CODE_FENCE_RE.match(s)
    return m.group(1).strip() if m else s


def _is_content_moderation_error(exc: openai.APIStatusError) -> bool:
    msg = str(exc).lower()
    return "content exists risk" in msg or "content_filter" in msg or "moderation" in msg


def _split_system_and_turns(messages: list[dict[str, str]]) -> tuple[str, list[dict[str, str]]]:
    sys_parts: list[str] = []
    turns: list[dict[str, str]] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        content = str(msg.get("content") or "")
        if role == "system":
            if content:
                sys_parts.append(content)
        else:
            mapped = "assistant" if role == "assistant" else "user"
            turns.append({"role": mapped, "content": content})
    if not turns:
        turns.append({"role": "user", "content": ""})
    return "\n\n".join(sys_parts), turns


def _normalize_anthropic_messages(turns: list[dict[str, str]]) -> list[dict[str, str]]:
    merged: list[dict[str, str]] = []
    for msg in turns:
        role = "assistant" if msg["role"] == "assistant" else "user"
        if merged and merged[-1]["role"] == role:
            merged[-1]["content"] = f"{merged[-1]['content']}\n\n{msg['content']}".strip()
        else:
            merged.append({"role": role, "content": msg["content"]})
    if merged and merged[0]["role"] != "user":
        merged.insert(0, {"role": "user", "content": "继续"})
    return merged or [{"role": "user", "content": ""}]


def _responses_url(base_url: str) -> str:
    b = base_url.rstrip("/")
    return b if b.lower().endswith("/responses") else f"{b}/responses"


def _anthropic_url(base_url: str) -> str:
    b = base_url.rstrip("/")
    if b.lower().endswith("/messages"):
        return b
    return f"{b}/messages" if b.lower().endswith("/v1") else f"{b}/v1/messages"


def _models_url(base_url: str) -> str:
    b = base_url.rstrip("/")
    for suffix in ("/chat/completions", "/responses", "/messages"):
        if b.lower().endswith(suffix):
            b = b[: -len(suffix)]
            break
    return b if b.lower().endswith("/models") else f"{b}/models"


def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "***") if secret and len(secret) >= 6 else text


class _ProviderHTTPError(RuntimeError):
    def __init__(self, provider: str, response: httpx.Response, key: str):
        self.status_code = response.status_code
        super().__init__(f"{provider} HTTP {self.status_code}: {_redact(response.text[:300], key)}")


async def _observe_response(response: httpx.Response) -> None:
    if response.status_code == 429 or response.status_code >= 500:
        logging.getLogger(__name__).warning("llm_upstream_status=%d", response.status_code)


async def _iter_sse_json(response: httpx.Response) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    event_name = ""
    async for raw_line in response.aiter_lines():
        line = raw_line.strip()
        if not line:
            event_name = ""
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
            continue
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield event_name or str(obj.get("type") or ""), obj


class UniversalLLMClient:
    """Hot-reconfigurable multi-protocol client implementing LLMClientProtocol + ToolPlannerProtocol."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        api_format: ApiFormat = "openai_chat",
        headers: dict[str, str] | None = None,
        max_retries: int = 2,
        trust_env: bool = True,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._api_format: ApiFormat = api_format
        self._headers = dict(headers or {})
        self._max_retries = max_retries
        self._trust_env = trust_env
        self._injected_http = http_client
        self._retired_openai: list[AsyncOpenAI] = []
        self._retired_http: list[httpx.AsyncClient] = []
        self._openai: AsyncOpenAI
        self._http: httpx.AsyncClient
        self._init_clients()

    def _make_http(self) -> httpx.AsyncClient:
        if self._injected_http is not None:
            return self._injected_http
        hooks: dict[str, list[Any]] = {"response": [_observe_response]}
        try:
            return DefaultAsyncHttpxClient(trust_env=self._trust_env, event_hooks=hooks)
        except httpx.InvalidURL as exc:
            logging.getLogger(__name__).warning("llm_proxy_env_invalid_fallback error=%s", exc)
            return DefaultAsyncHttpxClient(trust_env=False, event_hooks=hooks)

    def _init_clients(self) -> None:
        self._http = self._make_http()
        oai_http = self._make_http()
        self._openai = AsyncOpenAI(
            api_key=self._api_key or "unused",
            base_url=self._base_url or "https://api.deepseek.com",
            default_headers=self._effective_headers() or None,
            max_retries=self._max_retries,
            http_client=oai_http,
        )

    def reconfigure(
        self,
        *,
        api_key: str,
        base_url: str,
        api_format: ApiFormat = "openai_chat",
        headers: dict[str, str] | None = None,
        max_retries: int | None = None,
    ) -> None:
        self._retired_openai.append(self._openai)
        if self._injected_http is None:
            self._retired_http.append(self._http)
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._api_format = api_format
        self._headers = dict(headers or {})
        if max_retries is not None:
            self._max_retries = max_retries
        self._init_clients()

    async def close(self) -> None:
        for client in [*self._retired_openai, self._openai]:
            with suppress(Exception):
                await client.close()
        self._retired_openai.clear()
        if self._injected_http is None:
            for hc in [*self._retired_http, self._http]:
                with suppress(Exception):
                    await hc.aclose()
        self._retired_http.clear()

    def _is_deepseek(self, model: str) -> bool:
        return "deepseek" in self._base_url.lower() or "deepseek" in (model or "").lower()

    def _effective_max_tokens(self, model: str, requested: int) -> int:
        req = int(requested or 320)
        m, b = (model or "").strip().lower(), self._base_url.lower()
        if "deepseek-chat" in m and "opencode.ai" not in b:
            return req
        if "opencode.ai" in b or self._api_format == "opencode_zen" or m.startswith(
            ("o1", "o3", "o4", "gpt-5", "gpt-6", "kimi-", "glm-", "minimax-", "qwen", "deepseek-r", "deepseek-v4")
        ):
            return max(req, 1536)
        return req

    def _effective_headers(self) -> dict[str, str]:
        hdrs = dict(self._headers)
        if "opencode.ai" in self._base_url.lower() and not any(
            k.lower() == "x-opencode-session" for k in hdrs
        ):
            digest = hashlib.sha256(f"qqbot:{self._base_url}".encode()).hexdigest()[:32]
            hdrs["x-opencode-session"] = f"ses_{digest}"
        return hdrs

    def _auth_headers(self, fmt: EffectiveFormat) -> dict[str, str]:
        base = {"content-type": "application/json", **self._effective_headers()}
        if fmt == "anthropic":
            base.setdefault("x-api-key", self._api_key)
            base.setdefault("anthropic-version", _ANTHROPIC_VERSION)
        else:
            if self._api_key:
                base.setdefault("Authorization", f"Bearer {self._api_key}")
        return base

    # Stream chat
    async def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        fmt = resolve_effective_format(self._api_format, model)
        if fmt == "openai_responses":
            async for chunk in self._stream_responses(messages, model, sampling, timeout_seconds):
                yield chunk
            return
        if fmt == "anthropic":
            async for chunk in self._stream_anthropic(messages, model, sampling, timeout_seconds):
                yield chunk
            return
        async for chunk in self._stream_openai_chat(messages, model, sampling, timeout_seconds):
            yield chunk

    async def _stream_openai_chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
        *,
        group_attempt: Literal["primary", "backup"] | None = None,
    ) -> AsyncGenerator[LlmChunk]:
        stream: Any = None
        # GLM-5.3 can spend the entire 1536-token allowance before its first visible delta.
        # Only the dialogue stream needs the extra room. Leave JSON and non-GLM budgets alone.
        allowance = self._effective_max_tokens(model, int(sampling.get("max_tokens", 320)))
        if model.lower() == "glm-5.3" and self._api_format == "opencode_zen":
            allowance = max(allowance, 3072)
        base_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": sampling.get("temperature", 1.2),
            "top_p": sampling.get("top_p", 0.9),
            "frequency_penalty": sampling.get("frequency_penalty", 0.25),
            "presence_penalty": sampling.get("presence_penalty", 0.20),
            "max_tokens": allowance,
            "timeout": timeout_seconds,
        }
        # A bounded group attempt is exactly one request, including on transient SDK errors.
        client = self._openai.with_options(max_retries=0) if group_attempt else self._openai
        if group_attempt == "primary" or (sampling.get("private_fast") and model == "kimi-k3.1-pro"):
            base_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        try:
            try:
                stream = await client.chat.completions.create(
                    **base_kwargs, stream_options={"include_usage": True}
                )
            except BadRequestError as exc:
                if _is_content_moderation_error(exc):
                    raise ContentModerationError(str(exc)) from exc
                if group_attempt or "stream_options" not in str(exc).lower():
                    raise
                stream = await client.chat.completions.create(**base_kwargs)
            async for event in stream:
                usage_obj = getattr(event, "usage", None)
                if usage_obj is not None:
                    record_usage("dialogue", usage_obj, model)
                    yield LlmChunk(delta="", usage=extract_cache_metrics(usage_obj))
                choices = getattr(event, "choices", None)
                if not choices:
                    continue
                if group_attempt and (
                    getattr(choices[0], "finish_reason", None) == "content_filter"
                    or getattr(choices[0].delta, "refusal", None)
                ):
                    raise ContentModerationError("content_filter")
                delta = getattr(choices[0].delta, "content", None)
                if delta:
                    yield LlmChunk(delta=str(delta))
        except BadRequestError as exc:
            if _is_content_moderation_error(exc):
                raise ContentModerationError(str(exc)) from exc
            raise
        finally:
            if stream is not None:
                import inspect

                closer = getattr(stream, "close", None) or getattr(stream, "aclose", None)
                if closer is not None:
                    with suppress(Exception):
                        res = closer()
                        if inspect.isawaitable(res):
                            await res

    async def _stream_responses(
        self,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        instructions, turns = _split_system_and_turns(messages)
        payload: dict[str, Any] = {
            "model": model,
            "input": turns,
            "stream": True,
            "max_output_tokens": self._effective_max_tokens(model, int(sampling.get("max_tokens", 320))),
        }
        if instructions:
            payload["instructions"] = instructions
        if "temperature" in sampling:
            payload["temperature"] = float(sampling["temperature"])
        async with self._http.stream(
            "POST",
            _responses_url(self._base_url),
            headers=self._auth_headers("openai_responses"),
            json=payload,
            timeout=timeout_seconds,
        ) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="ignore")
                if resp.status_code == 400 and "content" in body.lower() and "filter" in body.lower():
                    raise ContentModerationError(_redact(body[:300], self._api_key))
                raise RuntimeError(f"Responses HTTP {resp.status_code}: {_redact(body[:300], self._api_key)}")
            async for evt_name, obj in _iter_sse_json(resp):
                kind = str(obj.get("type") or evt_name)
                if kind == "response.output_text.delta":
                    delta = str(obj.get("delta") or "")
                    if delta:
                        yield LlmChunk(delta=delta)
                elif kind == "response.completed":
                    usage = (obj.get("response") or {}).get("usage")
                    if usage is not None:
                        record_usage("dialogue", usage, model)
                        yield LlmChunk(delta="", usage=extract_cache_metrics(usage))

    async def _stream_anthropic(
        self,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        system, turns = _split_system_and_turns(messages)
        payload: dict[str, Any] = {
            "model": model,
            "messages": _normalize_anthropic_messages(turns),
            "max_tokens": int(sampling.get("max_tokens", 320)),
            "stream": True,
        }
        if system:
            payload["system"] = system
        if "temperature" in sampling:
            payload["temperature"] = min(1.0, max(0.0, float(sampling["temperature"])))
        usage_acc: dict[str, int] = {"input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0}
        async with self._http.stream(
            "POST",
            _anthropic_url(self._base_url),
            headers=self._auth_headers("anthropic"),
            json=payload,
            timeout=timeout_seconds,
        ) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="ignore")
                redacted = _redact(body[:300], self._api_key)
                if resp.status_code == 400 and any(
                    k in redacted.lower() for k in ("content_filter", "content exists risk", "safety", "moderation")
                ):
                    raise ContentModerationError(redacted)
                raise RuntimeError(f"Anthropic HTTP {resp.status_code}: {redacted}")
            async for evt_name, obj in _iter_sse_json(resp):
                kind = str(obj.get("type") or evt_name)
                if kind == "message_start":
                    u = (obj.get("message") or {}).get("usage") or {}
                    usage_acc["input_tokens"] = int(u.get("input_tokens") or 0)
                    usage_acc["cache_read_input_tokens"] = int(u.get("cache_read_input_tokens") or 0)
                elif kind == "content_block_delta":
                    delta = (obj.get("delta") or {}).get("text")
                    if delta:
                        yield LlmChunk(delta=str(delta))
                elif kind == "message_delta":
                    u = obj.get("usage") or {}
                    if "output_tokens" in u:
                        usage_acc["output_tokens"] = int(u.get("output_tokens") or 0)
                elif kind == "message_stop" and (usage_acc["input_tokens"] or usage_acc["output_tokens"]):
                    record_usage("dialogue", usage_acc, model)
                    yield LlmChunk(delta="", usage=extract_cache_metrics(usage_acc))

    # Non-streaming text / JSON / understanding / tools
    async def _post_responses(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        instructions, turns = _split_system_and_turns(messages)
        payload: dict[str, Any] = {
            "model": model,
            "input": turns,
            "stream": False,
            "max_output_tokens": self._effective_max_tokens(model, max_tokens),
            "temperature": temperature,
        }
        if instructions:
            payload["instructions"] = instructions
        if tools:
            flat_tools: list[dict[str, Any]] = []
            for t in tools:
                raw_fn = t.get("function")
                fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else t
                flat_tools.append(
                    {
                        "type": "function",
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )
            payload["tools"] = flat_tools
        resp = await self._http.post(
            _responses_url(self._base_url),
            headers=self._auth_headers("openai_responses"),
            json=payload,
            timeout=timeout_seconds,
        )
        if resp.status_code >= 400:
            raise _ProviderHTTPError("Responses", resp, self._api_key)
        data: dict[str, Any] = resp.json()
        return data

    @staticmethod
    def _extract_responses_text(data: dict[str, Any]) -> str:
        direct = data.get("output_text")
        if isinstance(direct, str) and direct.strip():
            return direct.strip()
        parts: list[str] = []
        for item in data.get("output") or []:
            if not isinstance(item, dict):
                continue
            for block in item.get("content") or []:
                if isinstance(block, dict) and block.get("type") in ("output_text", "text"):
                    parts.append(str(block.get("text") or ""))
        return "".join(parts).strip()

    async def _post_anthropic(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        system, turns = _split_system_and_turns(messages)
        payload: dict[str, Any] = {
            "model": model,
            "messages": _normalize_anthropic_messages(turns),
            "max_tokens": max_tokens,
            "temperature": min(1.0, max(0.0, temperature)),
        }
        if system:
            payload["system"] = system
        if tools:
            anth_tools: list[dict[str, Any]] = []
            for t in tools:
                raw_fn = t.get("function")
                fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else t
                anth_tools.append(
                    {
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )
            payload["tools"] = anth_tools
        resp = await self._http.post(
            _anthropic_url(self._base_url),
            headers=self._auth_headers("anthropic"),
            json=payload,
            timeout=timeout_seconds,
        )
        if resp.status_code >= 400:
            raise _ProviderHTTPError("Anthropic", resp, self._api_key)
        data: dict[str, Any] = resp.json()
        return data

    @staticmethod
    def _extract_anthropic_text(data: dict[str, Any]) -> str:
        parts: list[str] = []
        for block in data.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
        return "".join(parts).strip()

    async def complete_text(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str:
        eff_max = self._effective_max_tokens(model, max_tokens)
        fmt = resolve_effective_format(self._api_format, model)
        if fmt == "openai_responses":
            data = await self._post_responses(
                messages, model=model, temperature=temperature, max_tokens=eff_max, timeout_seconds=timeout_seconds
            )
            record_usage("text", data.get("usage"), model)
            return self._extract_responses_text(data)
        if fmt == "anthropic":
            data = await self._post_anthropic(
                messages, model=model, temperature=temperature, max_tokens=eff_max, timeout_seconds=timeout_seconds
            )
            record_usage("text", data.get("usage"), model)
            return self._extract_anthropic_text(data)
        try:
            resp: Any = await self._openai.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                stream=False,
                temperature=temperature,
                max_tokens=eff_max,
                timeout=timeout_seconds,
            )
            record_usage("text", getattr(resp, "usage", None), model)
            if not resp.choices:
                return ""
            return str(resp.choices[0].message.content or "").strip()
        except BadRequestError as exc:
            if _is_content_moderation_error(exc):
                return ""
            raise

    async def complete_json(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str:
        eff_max = self._effective_max_tokens(model, max_tokens)
        fmt = resolve_effective_format(self._api_format, model)
        if fmt == "openai_responses":
            data = await self._post_responses(
                messages, model=model, temperature=temperature, max_tokens=eff_max, timeout_seconds=timeout_seconds
            )
            record_usage("analysis_json", data.get("usage"), model)
            return _strip_json_fences(self._extract_responses_text(data)) or "{}"
        if fmt == "anthropic":
            data = await self._post_anthropic(
                messages, model=model, temperature=temperature, max_tokens=eff_max, timeout_seconds=timeout_seconds
            )
            record_usage("analysis_json", data.get("usage"), model)
            return _strip_json_fences(self._extract_anthropic_text(data)) or "{}"
        try:
            try:
                resp: Any = await self._openai.chat.completions.create(  # type: ignore[call-overload]
                    model=model,
                    messages=messages,
                    stream=False,
                    temperature=temperature,
                    max_tokens=eff_max,
                    response_format={"type": "json_object"},
                    timeout=timeout_seconds,
                )
            except BadRequestError as exc:
                if _is_content_moderation_error(exc):
                    return "{}"
                resp = await self._openai.chat.completions.create(  # type: ignore[call-overload]
                    model=model,
                    messages=messages,  # type: ignore[arg-type]
                    stream=False,
                    temperature=temperature,
                    max_tokens=eff_max,
                    timeout=timeout_seconds,
                )
            record_usage("analysis_json", getattr(resp, "usage", None), model)
            if not resp.choices:
                return "{}"
            return _strip_json_fences(str(resp.choices[0].message.content or "")) or "{}"
        except BadRequestError as exc:
            if _is_content_moderation_error(exc):
                return "{}"
            raise

    async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        try:
            return await self._read_understanding(**kwargs)
        except (openai.APITimeoutError, httpx.TimeoutException) as exc:
            raise TimeoutError("understanding request timed out") from exc
        except (openai.APIStatusError, _ProviderHTTPError) as exc:
            if exc.status_code == 408:
                raise TimeoutError("understanding request timed out") from exc
            if 400 <= exc.status_code < 500 and exc.status_code != 429:
                raise ValueError("understanding request rejected") from exc
            raise

    async def _read_understanding(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        model = str(kwargs["model"])
        timeout = float(kwargs.pop("timeout_seconds"))
        messages = list(kwargs.get("messages") or [])
        temperature = float(kwargs.get("temperature", 0.0))
        max_tokens = self._effective_max_tokens(model, int(kwargs.get("max_tokens", 320)))
        kwargs["max_tokens"] = max_tokens
        fmt = resolve_effective_format(self._api_format, model)
        if fmt != "openai_chat":
            post = self._post_responses if fmt == "openai_responses" else self._post_anthropic
            extract = self._extract_responses_text if fmt == "openai_responses" else self._extract_anthropic_text
            data = await post(messages, model=model, temperature=temperature, max_tokens=max_tokens,
                              timeout_seconds=timeout)
            return _strip_json_fences(extract(data)) or "{}", record_usage("understanding", data.get("usage"), model)
        extra: dict[str, Any] = {"extra_body": {"thinking": {"type": "disabled"}}} if self._is_deepseek(model) else {}
        try:
            response: Any = await self._openai.with_options(max_retries=0).chat.completions.create(
                **kwargs, timeout=timeout, stream=False, response_format={"type": "json_object"}, **extra,
            )
        except BadRequestError as exc:
            if _is_content_moderation_error(exc) or not re.search("response_format|json_object|thinking", str(exc), re.I):
                raise
            response = await self._openai.with_options(max_retries=0).chat.completions.create(**kwargs, timeout=timeout)
        usage = record_usage("understanding", getattr(response, "usage", None), model)
        content = _strip_json_fences(str(response.choices[0].message.content or ""))
        return content or "{}", usage

    async def plan_tool(
        self,
        *,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]],
        model: str,
        timeout_seconds: float,
        temperature: float,
        max_tokens: int,
    ) -> ToolCall | None:
        fmt = resolve_effective_format(self._api_format, model)
        if fmt == "openai_responses":
            data = await self._post_responses(
                messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
                tools=tools,
            )
            calls = [i for i in (data.get("output") or []) if isinstance(i, dict) and i.get("type") == "function_call"]
            if not calls:
                return None
            if len(calls) != 1:
                raise ParallelToolCallsError("Only one tool per planning step is allowed")
            return ToolCall(name=str(calls[0].get("name") or ""), arguments=str(calls[0].get("arguments") or "{}"))
        if fmt == "anthropic":
            data = await self._post_anthropic(
                messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
                tools=tools,
            )
            uses = [b for b in (data.get("content") or []) if isinstance(b, dict) and b.get("type") == "tool_use"]
            if not uses:
                return None
            if len(uses) != 1:
                raise ParallelToolCallsError("Only one tool per planning step is allowed")
            return ToolCall(
                name=str(uses[0].get("name") or ""),
                arguments=json.dumps(uses[0].get("input") or {}, ensure_ascii=False),
            )
        oai_messages: Any = messages
        response = await self._openai.chat.completions.create(  # type: ignore[call-overload]
            model=model,
            messages=oai_messages,
            tools=tools,
            tool_choice="auto",
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout_seconds,
            stream=False,
        )
        tcalls = response.choices[0].message.tool_calls
        if not tcalls:
            return None
        if len(tcalls) != 1:
            raise ParallelToolCallsError("Only one tool per planning step is allowed")
        fn = tcalls[0].function
        return ToolCall(name=fn.name, arguments=fn.arguments)

    # Discovery & connectivity probe
    async def list_models(self, *, timeout_seconds: float = 8.0) -> list[str]:
        url = _models_url(self._base_url)
        fmt = resolve_effective_format(self._api_format, "")
        resp = await self._http.get(url, headers=self._auth_headers(fmt), timeout=timeout_seconds)
        if resp.status_code >= 400:
            raise RuntimeError(f"Models HTTP {resp.status_code}: {_redact(resp.text[:240], self._api_key)}")
        data = resp.json()
        raw_items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(raw_items, list) and isinstance(data, dict):
            raw_items = data.get("models")
        ids: set[str] = set()
        if isinstance(raw_items, list):
            for item in raw_items:
                if isinstance(item, dict):
                    mid = str(item.get("id") or item.get("name") or "").strip()
                    if mid:
                        ids.add(mid)
                elif isinstance(item, str) and item.strip():
                    ids.add(item.strip())
        return sorted(ids)

    async def test_connection(self, *, model: str, timeout_seconds: float = 12.0) -> dict[str, Any]:
        started = time.perf_counter()
        eff_fmt = resolve_effective_format(self._api_format, model)
        try:
            reply = await self.complete_text(
                messages=[{"role": "user", "content": "Reply with OK"}],
                model=model,
                temperature=0.0,
                max_tokens=16,
                timeout_seconds=timeout_seconds,
            )
            return {
                "ok": True,
                "latency_ms": round((time.perf_counter() - started) * 1000),
                "model": model,
                "api_format": eff_fmt,
                "reply_preview": (reply or "")[:120],
            }
        except Exception as exc:
            return {
                "ok": False,
                "latency_ms": round((time.perf_counter() - started) * 1000),
                "model": model,
                "api_format": eff_fmt,
                "error": _redact(f"{type(exc).__name__}: {exc}", self._api_key)[:300],
            }
