"""Offline tests for OpenCode config parsing, UniversalLLMClient, and console LLM API routes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.llm_client import UniversalLLMClient, resolve_effective_format
from backend.adapters.llm_router_client import MultiProviderLLMClient, ProviderEndpoint
from backend.adapters.opencode_config import infer_api_format, parse_opencode_config
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.console import create_qq_console_app
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.tests.conftest import REPO_ROOT
from fastapi.testclient import TestClient


def test_parse_opencode_v2_and_v1_jsonc() -> None:
    v2_jsonc = """
    {
      // OpenCode V2 config with comments & trailing comma
      "$schema": "https://opencode.ai/config.json",
      "providers": {
        "my-custom": {
          "name": "My Custom",
          "package": "@opencode/ai/providers/openai-compatible",
          "env": ["CUSTOM_API_KEY"],
          "settings": {
            "baseURL": "https://api.example.com/v1",
            "apiKey": "{env:MY_SECRET_KEY}",
            "headers": {"X-Test": "1",},
          },
          "models": {
            "fast-chat": {"name": "Fast Chat"},
            "deep-chat": {"name": "Deep Chat"},
          },
        },
      },
      "model": "my-custom/deep-chat",
      "small_model": "my-custom/fast-chat",
    }
    """
    parsed = parse_opencode_config(v2_jsonc)
    assert len(parsed) == 1
    p = parsed[0]
    assert p.id == "my-custom"
    assert p.api_format == "openai_chat"
    assert p.base_url == "https://api.example.com/v1"
    assert p.api_key == ""  # {env:...} must NOT be saved as raw secret
    assert "CUSTOM_API_KEY" in p.env_vars and "MY_SECRET_KEY" in p.env_vars
    assert p.headers == {"X-Test": "1"}
    assert p.default_model == "deep-chat"
    assert p.small_model == "fast-chat"
    assert len(p.models) == 2

    v1_json = json.dumps(
        {
            "provider": {
                "claude-proxy": {
                    "name": "Claude Proxy",
                    "npm": "@ai-sdk/anthropic",
                    "options": {
                        "baseURL": "https://proxy.example.com/v1",
                        "apiKey": "sk-ant-literal-123456",
                    },
                    "models": {"claude-sonnet-4-5": {"name": "Sonnet 4.5"}},
                }
            },
            "model": "claude-proxy/claude-sonnet-4-5",
        }
    )
    parsed_v1 = parse_opencode_config(v1_json)
    assert len(parsed_v1) == 1
    p1 = parsed_v1[0]
    assert p1.api_format == "anthropic"
    assert p1.api_key == "sk-ant-literal-123456"
    assert p1.default_model == "claude-sonnet-4-5"

    assert infer_api_format("", "https://opencode.ai/zen/v1", "opencode") == "opencode_zen"
    assert infer_api_format("@ai-sdk/openai", "https://api.openai.com/v1") == "openai_responses"
    assert resolve_effective_format("opencode_zen", "claude-sonnet-4-5") == "anthropic"
    assert resolve_effective_format("opencode_zen", "gpt-5") == "openai_responses"
    assert resolve_effective_format("opencode_zen", "gpt-6-luna") == "openai_responses"
    assert resolve_effective_format("opencode_zen", "deepseek-chat") == "openai_chat"


@pytest.mark.asyncio
async def test_universal_client_responses_and_anthropic_protocols() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/responses"):
            body = json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                sse = (
                    'data: {"type":"response.output_text.delta","delta":"你好"}\n\n'
                    'data: {"type":"response.output_text.delta","delta":"呀"}\n\n'
                    'data: {"type":"response.completed","response":{"usage":{"input_tokens":10,"output_tokens":2,"input_tokens_details":{"cached_tokens":4}}}}\n\n'
                )
                return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
            return httpx.Response(
                200,
                json={
                    "output_text": '```json\n{"ok":true}\n```',
                    "usage": {"input_tokens": 5, "output_tokens": 3},
                },
            )
        if str(request.url).endswith("/messages"):
            body = json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                sse = (
                    'event: message_start\n'
                    'data: {"type":"message_start","message":{"usage":{"input_tokens":12,"cache_read_input_tokens":8}}}\n\n'
                    'event: content_block_delta\n'
                    'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"嗨~"}}\n\n'
                    'event: message_delta\n'
                    'data: {"type":"message_delta","usage":{"output_tokens":4}}\n\n'
                    'event: message_stop\n'
                    'data: {"type":"message_stop"}\n\n'
                )
                return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": '```json\n{"intent":"chat"}\n```'}],
                    "usage": {"input_tokens": 6, "output_tokens": 2},
                },
            )
        return httpx.Response(404)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        client = UniversalLLMClient(
            api_key="sk-test-secret-1234",
            base_url="https://opencode.ai/zen/v1",
            api_format="opencode_zen",
            http_client=http,
        )
        # Responses stream + JSON fence strip
        chunks = [
            c
            async for c in client.stream_chat(
                messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                model="gpt-5",
                sampling={"max_tokens": 32},
                timeout_seconds=5.0,
            )
        ]
        assert "".join(c.delta for c in chunks) == "你好呀"
        usage_chunk = next(c.usage for c in chunks if c.usage is not None)
        assert usage_chunk.prompt_tokens == 10 and usage_chunk.prompt_cache_hit_tokens == 4
        assert await client.complete_json(
            messages=[{"role": "user", "content": "json"}],
            model="gpt-5",
            temperature=0.0,
            max_tokens=32,
            timeout_seconds=5.0,
        ) == '{"ok":true}'

        # Anthropic stream + understand_json
        anth_chunks = [
            c
            async for c in client.stream_chat(
                messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                model="claude-sonnet-4-5",
                sampling={"max_tokens": 32},
                timeout_seconds=5.0,
            )
        ]
        assert "".join(c.delta for c in anth_chunks) == "嗨~"
        anth_usage = next(c.usage for c in anth_chunks if c.usage is not None)
        assert anth_usage.prompt_tokens == 12 and anth_usage.prompt_cache_hit_tokens == 8
        raw, _ = await client.understand_json(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-4-5",
            temperature=0.0,
            max_tokens=32,
            timeout_seconds=5.0,
        )
        assert raw == '{"intent":"chat"}'

        # Reconfigure in place
        client.reconfigure(
            api_key="sk-new-secret-9999",
            base_url="https://api.example.com/v1",
            api_format="openai_chat",
        )
        assert client._api_format == "openai_chat"
        assert client._base_url == "https://api.example.com/v1"
        await client.close()
    finally:
        await http.aclose()


@pytest.mark.asyncio
async def test_console_llm_routes_persist_mask_and_hot_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    llm = UniversalLLMClient(
        api_key="sk-env-initial-111111",
        base_url="https://api.deepseek.com",
        api_format="openai_chat",
    )
    orch = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
    cfg = QQBotConfig(
        default_character_id=assets.list_characters()[0].id,
        runtime_settings_file=str(tmp_path / "qq_runtime_settings.json"),
        bindings_file="",
        aliases_file="",
    )
    bridge = QQBotBridge(
        config=cfg,
        assets=assets,
        store=store,
        orchestrator=orch,
        sender=NoopReplySender(cfg),
    )

    # Stub probe calls so routes stay 100% offline.
    async def fake_test(self: UniversalLLMClient, *, model: str, timeout_seconds: float = 12.0) -> dict[str, Any]:
        return {"ok": True, "latency_ms": 42, "model": model, "api_format": "anthropic", "reply_preview": "OK"}

    async def fake_models(self: UniversalLLMClient, *, timeout_seconds: float = 8.0) -> list[str]:
        return ["claude-sonnet-4-5", "gpt-5"]

    monkeypatch.setattr(UniversalLLMClient, "test_connection", fake_test)
    monkeypatch.setattr(UniversalLLMClient, "list_models", fake_models)

    try:
        app = create_qq_console_app(bridge=bridge, telemetry=bridge.telemetry, mode_label="mock")
        with TestClient(
            app,
            base_url="http://127.0.0.1:8088",
            client=("127.0.0.1", 50000),
            headers={"X-QQ-Console": "llm"},
        ) as client:
            html = client.get("/").text
            assert 'id="ops-llm"' in html
            assert 'id="llmProbeModelSelect"' in html
            assert "opencode_go" in html
            assert "llmLoadConfig" in html
            assert "llmParseOpenCode" in html

            # Save custom provider & unified model
            saved = client.post(
                "/api/qq/ops/llm/config",
                json={
                    "enabled": True,
                    "provider_name": "opencode-zen",
                    "api_format": "opencode_zen",
                    "base_url": "https://opencode.ai/zen/v1",
                    "api_key": "sk-secret-abcd-9876",
                    "slot_mode": "unified",
                    "unified_model": "claude-sonnet-4-5",
                },
            )
            assert saved.status_code == 200
            st = saved.json()
            assert st["has_api_key"] is True
            assert "sk-secret-abcd-9876" not in json.dumps(st)
            assert "***" in st["api_key_masked"]
            assert st["supports_hot_reload"] is True
            assert assets.get_config().pipeline.models.dialogue_generator == "claude-sonnet-4-5"
            assert assets.get_config().pipeline.understanding.model == "claude-sonnet-4-5"
            assert (tmp_path / "qq_llm_provider.json").is_file()

            # Updating with blank key preserves existing stored key & supports per_slot
            saved2 = client.post(
                "/api/qq/ops/llm/config",
                json={
                    "enabled": True,
                    "provider_name": "opencode-zen",
                    "api_format": "opencode_zen",
                    "base_url": "https://opencode.ai/zen/v1",
                    "api_key": "",
                    "slot_mode": "per_slot",
                    "unified_model": "claude-sonnet-4-5",
                    "slots": {"understanding": "gpt-5"},
                },
            )
            assert saved2.status_code == 200
            assert saved2.json()["has_api_key"] is True
            assert assets.get_config().pipeline.models.dialogue_generator == "claude-sonnet-4-5"
            assert assets.get_config().pipeline.understanding.model == "gpt-5"

            # Connectivity test & model list discovery
            probe = client.post("/api/qq/ops/llm/test", json={"model": "claude-sonnet-4-5"})
            assert probe.status_code == 200 and probe.json()["ok"] is True
            models_resp = client.post("/api/qq/ops/llm/models", json={})
            assert models_resp.status_code == 200
            assert "claude-sonnet-4-5" in models_resp.json()["models"]

            # OpenCode parse endpoint
            oc = client.post(
                "/api/qq/ops/llm/parse-opencode",
                json={
                    "raw_text": '{"providers":{"zen":{"settings":{"baseURL":"https://opencode.ai/zen/v1"},"models":{"gpt-5":{}}}},"model":"zen/gpt-5"}'
                },
            )
            assert oc.status_code == 200
            assert oc.json()["providers"][0]["api_format"] == "opencode_zen"

            # Reset restores defaults
            reset_resp = client.post("/api/qq/ops/llm/reset")
            assert reset_resp.status_code == 200
            assert reset_resp.json()["enabled"] is False
            assert not (tmp_path / "qq_llm_provider.json").exists()
    finally:
        await bridge.shutdown()
        await orch.shutdown()
        await llm.close()
        await store.close()


@pytest.mark.asyncio
async def test_multi_provider_router_dispatches_dialogue_and_understanding_to_different_apis() -> None:
    seen: list[tuple[str, str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        body = json.loads(request.content.decode("utf-8"))
        auth = request.headers.get("authorization") or request.headers.get("x-api-key") or ""
        seen.append((url, auth, str(body.get("model") or ""), "stream" if body.get("stream") else "sync"))
        if url.endswith("/messages"):
            if body.get("stream"):
                sse = (
                    'event: content_block_delta\n'
                    'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"来自OC"}}\n\n'
                    'event: message_stop\n'
                    'data: {"type":"message_stop"}\n\n'
                )
                return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={"content": [{"type": "text", "text": "oc-ok"}]})
        if url.endswith("/responses"):
            return httpx.Response(200, json={"output_text": "resp-ok"})
        if url.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"intent":"chat"}'}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}},
            )
        return httpx.Response(404)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = MultiProviderLLMClient(
        {
            "deepseek": ProviderEndpoint(
                provider_id="deepseek",
                api_key="sk-ds-111",
                base_url="https://api.deepseek.com",
                api_format="openai_chat",
            ),
            "opencode": ProviderEndpoint(
                provider_id="opencode",
                api_key="sk-oc-222",
                base_url="https://opencode.ai/zen/v1",
                api_format="opencode_zen",
            ),
        },
        default_provider="deepseek",
        http_client=http,
    )
    try:
        chunks = [
            c
            async for c in router.stream_chat(
                messages=[{"role": "user", "content": "hi"}],
                model="opencode/claude-sonnet-4-5",
                sampling={"max_tokens": 32},
                timeout_seconds=5.0,
            )
        ]
        assert "".join(c.delta for c in chunks) == "来自OC"

        raw, _ = await router.understand_json(
            messages=[{"role": "user", "content": "hi"}],
            model="deepseek/deepseek-chat",
            temperature=0.0,
            max_tokens=32,
            timeout_seconds=5.0,
        )
        assert raw == '{"intent":"chat"}'

        # Nested slash: only the leading provider prefix ("opencode/") is stripped.
        txt = await router.complete_text(
            messages=[{"role": "user", "content": "hi"}],
            model="opencode/openai/gpt-5",
            temperature=0.0,
            max_tokens=32,
            timeout_seconds=5.0,
        )
        assert txt == "resp-ok"

        assert seen[0][0].endswith("/messages") and seen[0][1] == "sk-oc-222" and seen[0][2] == "claude-sonnet-4-5"
        assert seen[1][0].endswith("/chat/completions") and "sk-ds-111" in seen[1][1] and seen[1][2] == "deepseek-chat"
        assert seen[2][0].endswith("/responses") and "sk-oc-222" in seen[2][1] and seen[2][2] == "openai/gpt-5"
    finally:
        await router.close()
        await http.aclose()


@pytest.mark.asyncio
async def test_console_multi_provider_ds_plus_opencode_routing_and_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-env-key-999999")
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    router = MultiProviderLLMClient(
        {
            "deepseek": ProviderEndpoint(
                provider_id="deepseek",
                api_key="sk-ds-env-key-999999",
                base_url="https://api.deepseek.com",
                api_format="openai_chat",
            )
        },
        default_provider="deepseek",
    )
    orch = TurnOrchestrator(assets=assets, store=store, llm_client=router)
    cfg = QQBotConfig(
        default_character_id=assets.list_characters()[0].id,
        runtime_settings_file=str(tmp_path / "qq_runtime_settings.json"),
        bindings_file="",
        aliases_file="",
    )
    bridge = QQBotBridge(
        config=cfg,
        assets=assets,
        store=store,
        orchestrator=orch,
        sender=NoopReplySender(cfg),
    )
    try:
        app = create_qq_console_app(bridge=bridge, telemetry=bridge.telemetry, mode_label="mock")
        with TestClient(
            app,
            base_url="http://127.0.0.1:8088",
            client=("127.0.0.1", 50000),
            headers={"X-QQ-Console": "llm"},
        ) as client:
            # Add OpenCode alongside built-in DeepSeek
            add = client.post(
                "/api/qq/ops/llm/providers",
                json={
                    "id": "opencode",
                    "name": "OpenCode Zen",
                    "api_format": "opencode_zen",
                    "base_url": "https://opencode.ai/zen/v1",
                    "api_key": "sk-oc-secret-555555",
                    "saved_models": ["claude-sonnet-4-5", "gpt-5"],
                },
            )
            assert add.status_code == 200
            st = add.json()
            assert "sk-oc-secret-555555" not in json.dumps(st)
            assert set(st["active_providers"]) == {"deepseek", "opencode"}
            assert router.active_provider_ids() == ["deepseek", "opencode"]

            # Route dialogue_generator -> opencode, understanding & post_turn_analyzer -> deepseek
            rt = client.post(
                "/api/qq/ops/llm/routing",
                json={
                    "slot_mode": "per_slot",
                    "default_provider": "deepseek",
                    "unified_model": "deepseek-chat",
                    "slot_providers": {
                        "dialogue_generator": "opencode",
                        "understanding": "deepseek",
                        "post_turn_analyzer": "deepseek",
                    },
                    "slots": {
                        "dialogue_generator": "claude-sonnet-4-5",
                        "understanding": "deepseek-chat",
                        "post_turn_analyzer": "deepseek-chat",
                    },
                },
            )
            assert rt.status_code == 200
            pipe = assets.get_config().pipeline
            assert pipe.models.dialogue_generator == "opencode/claude-sonnet-4-5"
            assert pipe.understanding.model == "deepseek/deepseek-chat"
            assert pipe.models.post_turn_analyzer == "deepseek/deepseek-chat"

            # Deleting built-in deepseek is rejected
            bad_del = client.delete("/api/qq/ops/llm/providers/deepseek")
            assert bad_del.status_code == 400

            # Deleting opencode falls back cleanly to deepseek
            good_del = client.delete("/api/qq/ops/llm/providers/opencode")
            assert good_del.status_code == 200
            st_after = good_del.json()
            assert st_after["active_providers"] == ["deepseek"]
            assert st_after["slot_providers"]["dialogue_generator"] == "deepseek"
    finally:
        await bridge.shutdown()
        await orch.shutdown()
        await router.close()
        await store.close()


@pytest.mark.asyncio
async def test_opencode_go_auto_injects_session_header() -> None:
    seen_headers: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append((str(request.url), request.headers.get("x-opencode-session") or ""))
        if str(request.url).endswith("/responses"):
            return httpx.Response(200, json={"output_text": "ok"})
        if str(request.url).endswith("/messages"):
            return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        client = UniversalLLMClient(
            api_key="sk-go-test",
            base_url="https://opencode.ai/zen/go/v1",
            api_format="opencode_zen",
            http_client=http,
        )
        await client.complete_text(
            messages=[{"role": "user", "content": "hi"}],
            model="deepseek-chat",
            temperature=0.0,
            max_tokens=8,
            timeout_seconds=5.0,
        )
        await client.complete_text(
            messages=[{"role": "user", "content": "hi"}],
            model="gpt-5",
            temperature=0.0,
            max_tokens=8,
            timeout_seconds=5.0,
        )
        await client.complete_text(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-4-5",
            temperature=0.0,
            max_tokens=8,
            timeout_seconds=5.0,
        )
        assert len(seen_headers) == 3
        for _, sid in seen_headers:
            assert sid.startswith("ses_") and len(sid) == 36

        # Explicit header must be preserved without overwrite
        seen_headers.clear()
        custom = UniversalLLMClient(
            api_key="sk-go-test",
            base_url="https://opencode.ai/zen/go/v1",
            api_format="opencode_zen",
            headers={"x-opencode-session": "ses_custom123"},
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        await custom.complete_text(
            messages=[{"role": "user", "content": "hi"}],
            model="deepseek-chat",
            temperature=0.0,
            max_tokens=8,
            timeout_seconds=5.0,
        )
        assert seen_headers[0][1] == "ses_custom123"
        await custom.close()
        await client.close()
    finally:
        await http.aclose()


@pytest.mark.asyncio
async def test_reasoning_model_raises_max_tokens_budget() -> None:
    seen_max: list[tuple[str, int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_max.append((str(body.get("model") or ""), int(body.get("max_tokens") or 0)))
        sse = 'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    oc = UniversalLLMClient(
        api_key="sk-go-test",
        base_url="https://opencode.ai/zen/go/v1",
        api_format="opencode_zen",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    ds = UniversalLLMClient(
        api_key="sk-ds-test",
        base_url="https://api.deepseek.com",
        api_format="openai_chat",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        async for _ in oc.stream_chat(
            messages=[{"role": "user", "content": "hi"}],
            model="kimi-k3.1-pro",
            sampling={"max_tokens": 160},
            timeout_seconds=5.0,
        ):
            pass
        async for _ in ds.stream_chat(
            messages=[{"role": "user", "content": "hi"}],
            model="deepseek-chat",
            sampling={"max_tokens": 160},
            timeout_seconds=5.0,
        ):
            pass
        async for _ in oc.stream_chat(
            messages=[{"role": "user", "content": "hi"}],
            model="glm-5.3",
            sampling={"max_tokens": 96},
            timeout_seconds=5.0,
        ):
            pass
        assert seen_max == [("kimi-k3.1-pro", 1536), ("deepseek-chat", 160), ("glm-5.3", 3072)]
    finally:
        await oc.close()
        await ds.close()


def test_validate_base_url_blocks_ssrf_and_masks_secret_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.adapters.qq_bot.llm_url_guard import mask_api_key, validate_base_url

    assert mask_api_key("sk-1234567890abcd") == "***abcd"
    assert mask_api_key("1234") == "***"
    monkeypatch.delenv("QQ_ALLOW_LOCAL_LLM_URL", raising=False)
    for bad in (
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.1:8080/v1",
        "http://127.0.0.1:11434/v1",
        "http://localhost:11434/v1",
    ):
        with pytest.raises(ValueError):
            validate_base_url(bad)

    monkeypatch.setenv("QQ_ALLOW_LOCAL_LLM_URL", "1")
    assert validate_base_url("http://127.0.0.1:11434/v1") == "http://127.0.0.1:11434/v1"
    with pytest.raises(ValueError):
        validate_base_url("http://169.254.169.254/latest/meta-data")


def test_llm_routes_reject_unknown_extra_fields(tmp_path: Path) -> None:
    from unittest.mock import Mock

    from backend.adapters.qq_bot import console_llm_routes
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    svc = Mock()
    svc.get_public_state.return_value = {"opencode_only": False}
    app = FastAPI()
    monkeypatch_svc = console_llm_routes.LLMProviderService
    try:
        console_llm_routes.LLMProviderService = lambda _bridge: svc  # type: ignore[assignment,misc]
        console_llm_routes.register_llm_routes(app, Mock())
    finally:
        console_llm_routes.LLMProviderService = monkeypatch_svc  # type: ignore[misc]
    with TestClient(
        app, base_url="http://127.0.0.1:8088", client=("127.0.0.1", 50000),
        headers={"X-QQ-Console": "llm"},
    ) as client:
        for path in ("/config", "/providers", "/routing", "/test", "/models"):
            resp = client.post(f"/api/qq/ops/llm{path}", json={"unexpected_field": 1})
            assert resp.status_code == 422
