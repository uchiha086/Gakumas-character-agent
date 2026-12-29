"""Exercise image downloads and vision requests against in-memory HTTP transports."""

from __future__ import annotations

import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from backend.adapters.llm_router_client import ProviderEndpoint
from backend.adapters.qq_bot.bridge_media import _BridgeMediaMixin
from backend.adapters.qq_bot.config import QQBotConfig
from backend.engine.shared.models import ResearchBrief
from PIL import Image

_IMAGE = "https://multimedia.nt.qq.com.cn/demo.png"
_GO = "https://opencode.ai/zen/go/v1"
_OTHER = "https://configured.invalid/v1"
_HINT = "用户本轮说的话：查一下这个玩偶的出处"


def _bridge(endpoint: ProviderEndpoint | None) -> _BridgeMediaMixin:
    bridge = _BridgeMediaMixin()
    dummy = "(?!)"
    cfg = SimpleNamespace(
        gates=SimpleNamespace(
            web_search_exclude=dummy,
            web_search_sensitive=dummy,
            web_subjective=dummy,
            web_personal_skip=dummy,
        ),
        pipeline=SimpleNamespace(
            vision_max_pixels=100_000,
            visual_match=SimpleNamespace(enabled=False),
            web_search=SimpleNamespace(enabled=True, _strategy="auto"),
            llm_provider=SimpleNamespace(opencode_only=True),
        ),
    )
    bridge.config = QQBotConfig(vision_enabled=True, vision_web_research_enabled=True)
    bridge._known_entity_terms_cache = set()
    bridge._vision_captioner = None
    bridge.assets = Mock(get_config=Mock(return_value=cfg))
    bridge.orchestrator = Mock(_llm=Mock(get_opencode_endpoint=Mock(return_value=endpoint)))
    return bridge


@pytest.fixture
def traffic(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    requests: list[httpx.Request] = []
    png = BytesIO()
    Image.new("RGB", (8, 8), "white").save(png, format="PNG")
    client = httpx.AsyncClient

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(
                200, content=png.getvalue(), headers={"content-type": "image/png"}
            )
        if request.headers.get("x-test-redirect"):
            return httpx.Response(307, headers={"location": _OTHER + "/chat/completions"})
        caption = f"玩偶，{request.url.host}[TAGS]类型=玩偶;候选名=无;不确定=是[/TAGS]"
        return httpx.Response(200, json={"choices": [{"message": {"content": caption}}]})

    def offline(**kwargs):
        return client(transport=httpx.MockTransport(handle), follow_redirects=True, **kwargs)

    monkeypatch.setenv("DEEPSEEK_API_KEY", "mixed-only")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", _OTHER)
    monkeypatch.setattr(httpx, "AsyncClient", offline)
    return requests


@pytest.mark.parametrize(
    "endpoint",
    [
        None,
        ProviderEndpoint("opencode-go", "mock", "https://api.deepseek.com", "opencode_zen"),
        ProviderEndpoint("opencode-go", "mock", "https://opencode.ai.evil.invalid/zen/go/v1"),
        ProviderEndpoint("opencode-go", "mock", _GO, "anthropic"),
        ProviderEndpoint("opencode-go", "", _GO),
    ],
)
def test_go_only_does_not_fall_back_to_environment(endpoint, traffic):
    bridge = _bridge(endpoint)
    assert bridge._get_vision_captioner() is None
    assert not traffic


def test_go_only_rejects_a_client_without_the_go_route(traffic):
    bridge = _bridge(None)
    bridge.orchestrator = Mock(_llm=object())
    assert bridge._get_vision_captioner() is None
    assert not traffic


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/zen/go/v1", "/inference/go/v1"])
async def test_go_caption_has_private_provider_headers_and_no_image_research(path, traffic):
    endpoint = ProviderEndpoint(
        "opencode-go",
        "mock-go",
        " https://opencode.ai" + path + "/ ",
        "opencode_zen",
        {"X-Provider": "demo", "authorization": "wrong-key"},
    )
    bridge = _bridge(endpoint)
    cap = bridge._get_vision_captioner()
    assert cap and cap is bridge._get_vision_captioner()
    try:
        for _ in range(2):
            assert await cap.describe(_IMAGE, context_hint=_HINT) == "玩偶，opencode.ai"
        assert cap._get_web_research() is None
        download, post = traffic
        assert str(download.url) == _IMAGE
        for h in ("authorization", "x-provider", "x-opencode-session"):
            assert h not in download.headers
        assert (
            post.method == "POST"
            and str(post.url) == "https://opencode.ai" + path + "/chat/completions"
        )
        assert post.headers["authorization"] == "Bearer mock-go"
        assert post.headers["x-provider"] == "demo"
        assert post.headers["x-opencode-session"].startswith("ses_")
        payload = json.loads(post.content)
        assert payload["model"] == "deepseek-v4.1-flash" and "tools" not in payload
        assert payload["messages"][0]["content"][1]["image_url"]["url"].startswith(
            "data:image/jpeg;base64,"
        )
    finally:
        await cap.aclose()


@pytest.mark.asyncio
async def test_switch_rebuilds_vision_without_reusing_mixed_cache(traffic):
    bridge = _bridge(
        ProviderEndpoint(
            "opencode-go", "mock-go", _GO, headers={"X-OpenCode-Session": "ses_from_config"}
        )
    )
    provider = bridge.assets.get_config().pipeline.llm_provider
    provider.opencode_only = False
    bridge.config.vision_web_research_enabled = False
    old = bridge._get_vision_captioner()
    assert old
    try:
        assert await old.describe(_IMAGE) == "玩偶，configured.invalid"
        assert traffic[-1].headers["authorization"] == "Bearer mixed-only"
        assert json.loads(traffic[-1].content)["model"] == bridge.config.vision_model
    finally:
        await old.aclose()
    # Runtime provider reload retires the previous client.
    bridge._vision_captioner = None
    provider.opencode_only = True
    current = bridge._get_vision_captioner()
    assert current and current is not old
    try:
        assert await current.describe(_IMAGE) == "玩偶，opencode.ai"
        assert traffic[-1].headers["x-opencode-session"] == "ses_from_config"
        assert [r.method for r in traffic] == ["GET", "POST", "GET", "POST"]
    finally:
        await current.aclose()


@pytest.mark.asyncio
async def test_reload_rechecks_native_image_research_and_isolates_cached_results(traffic):
    bridge = _bridge(None)
    bridge.assets.get_config().pipeline.llm_provider.opencode_only = False
    cap = bridge._get_vision_captioner()
    web = AsyncMock()
    web.research_image.return_value = ResearchBrief(summary="模拟资料", searched=True)
    cap._web_research = web
    try:
        assert "模拟资料" in await cap.describe(_IMAGE, context_hint=_HINT)
        web.research_image.assert_awaited_once()
        # Reload replaces the config object while the bridge still owns the same captioner.
        updated = _bridge(None).assets.get_config()
        updated.pipeline.llm_provider.opencode_only = False
        updated.pipeline.web_search.enabled = False
        bridge.assets.get_config.return_value = updated
        assert bridge._get_vision_captioner() is cap and cap._get_web_research() is None
        for url in (_IMAGE, _IMAGE + "?new"):
            assert await cap.describe(url, context_hint=_HINT) == "玩偶，configured.invalid"
        updated.pipeline.web_search.enabled = True
        updated.pipeline.web_search._strategy = "fusion"
        assert await cap.describe(_IMAGE, context_hint=_HINT) == "玩偶，configured.invalid"
        web.research_image.assert_awaited_once()
        updated.pipeline.web_search._strategy = "auto"
        assert "模拟资料" in await cap.describe(_IMAGE + "?new", context_hint=_HINT)
        assert web.research_image.await_count == 2
        assert [r.method for r in traffic] == ["GET", "POST", "GET", "POST"]
    finally:
        await cap.aclose()
    web.aclose.assert_not_called()


@pytest.mark.asyncio
async def test_go_redirect_never_forwards_the_image_or_retries(traffic):
    cap = _bridge(ProviderEndpoint("opencode-go", "mock-go", _GO, headers={"X-Test-Redirect": "1"}))
    reader = cap._get_vision_captioner()
    assert reader
    try:
        assert await reader.describe(_IMAGE, context_hint=_HINT) == ""
        assert [r.url.host for r in traffic] == ["multimedia.nt.qq.com.cn", "opencode.ai"]
    finally:
        await reader.aclose()
