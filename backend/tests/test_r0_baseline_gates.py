"""R0 baseline gate tests: proxy resilience, import side-effects, jieba rebuild, input cap, gear str."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.app.main import create_app
from backend.engine.layer1_perception.pre_gate import PreGate
from backend.engine.layer4_post_gate.bubble_splitter import BubbleStream
from backend.engine.shared.config import OutputBubblesConfig
from backend.engine.shared.models import StyleExemplar
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient
from fastapi.testclient import TestClient


@pytest.mark.asyncio
async def test_deepseek_client_invalid_url_fallback_preserves_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.adapters import deepseek_client as dc

    real_factory = dc.DefaultAsyncHttpxClient
    calls: list[dict[str, Any]] = []

    def fake_httpx_factory(**kwargs: Any) -> httpx.AsyncClient:
        calls.append(dict(kwargs))
        if kwargs.get("trust_env", True):
            raise httpx.InvalidURL("Invalid port: ':1]'")
        return real_factory(trust_env=False, event_hooks=kwargs.get("event_hooks"))

    monkeypatch.setattr(dc, "DefaultAsyncHttpxClient", fake_httpx_factory)
    client = dc.DeepSeekLLMClient(
        api_key="sk-test", base_url="https://api.deepseek.com", trust_env=True
    )
    try:
        assert len(calls) == 2
        assert calls[0]["trust_env"] is True
        assert calls[1]["trust_env"] is False
        assert calls[1].get("event_hooks") == calls[0].get("event_hooks")
        assert calls[1].get("event_hooks", {}).get("response")
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_deepseek_client_real_bracket_no_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.adapters.deepseek_client import DeepSeekLLMClient

    monkeypatch.setenv("NO_PROXY", "localhost,[::1]")
    monkeypatch.setenv("no_proxy", "localhost,[::1]")
    client = DeepSeekLLMClient(api_key="sk-test", base_url="https://api.deepseek.com")
    await client.close()


def test_import_backend_app_main_no_side_effect_under_bad_proxy_and_under_1s() -> None:
    code = (
        "import os, sys, time\n"
        "os.environ['NO_PROXY'] = 'localhost,[::1]'\n"
        "os.environ['no_proxy'] = 'localhost,[::1]'\n"
        "t = time.perf_counter()\n"
        "import backend.app.main as m\n"
        "dt = time.perf_counter() - t\n"
        "assert 'app' not in m.__dict__, 'module-level app built during import'\n"
        "assert 'backend.engine.shared.config' not in sys.modules, 'runtime config loaded before create_app'\n"
        "assert 'backend.engine.shared.models' not in sys.modules, 'HTTP models loaded before create_app'\n"
        "assert dt < 1.0, f'import too slow: {dt:.3f}s'\n"
        "from backend.app.main import ChatStreamRequest, TurnResponse\n"
        "assert ChatStreamRequest(session_id='s', user_input='hi').user_input == 'hi'\n"
        "assert TurnResponse is m.TurnResponse and 'app' not in m.__dict__\n"
        "print(f'import_dt={dt:.3f}')\n"
    )
    env = dict(os.environ)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_jieba_load_character_terms_replaces_dictionary_removing_deleted_words() -> None:
    tok = PerCharacterJiebaTokenizer()
    tok.load_character_terms("char_rebuild", ["雾切星轨测字", "保留专有词测字"])
    before = tok.segment_for_fts("char_rebuild", "我去了雾切星轨测字")
    assert "雾切星轨测字" in before

    # Hot reload drops one term: fresh jieba.Tokenizer must not keep stale tokenization.
    tok.load_character_terms("char_rebuild", ["保留专有词测字"])
    after = tok.segment_for_fts("char_rebuild", "我去了雾切星轨测字")
    assert "雾切星轨测字" not in after
    assert "保留专有词测字" in tok.segment_for_fts("char_rebuild", "保留专有词测字真棒")


def test_over_limit_input_rejected_not_silently_truncated_into_llm(tmp_path: Path) -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    max_chars = assets.get_config().gates.pre_gate.max_user_input_chars
    res = PreGate(assets.get_config()).check("长" * (max_chars + 50))
    assert res.too_long is True and res.passed is False
    assert res.sanitized_input == "" and res.truncated is False

    llm = ScriptedLLMClient()
    app = create_app(root=REPO_ROOT, db_path=tmp_path / "r0_len.db", llm_client=llm)
    with TestClient(app) as client:
        created = client.post(
            "/api/sessions",
            json={"character_id": "fujita_kotone", "session_id": "s_overlong"},
        )
        assert created.status_code == 200
        resp = client.post(
            "/api/chat/stream",
            json={"session_id": "s_overlong", "user_input": "长" * (max_chars + 50)},
        )
        assert resp.status_code == 413
        assert llm.recorded_messages == []

    import asyncio

    async def _run_engine_stream() -> list[Any]:
        await app.state.store.initialize()
        try:
            orch = app.state.orchestrator
            return [
                evt
                async for evt in orch.run_turn_stream(
                    session_id="s_overlong", user_input="长" * (max_chars + 50)
                )
            ]
        finally:
            await app.state.store.close()

    events = asyncio.run(_run_engine_stream())
    err_events = [e for e in events if e.event == "error"]
    assert err_events and err_events[0].data.get("code") == "input_too_long"
    assert llm.recorded_messages == []


def test_mood_gear_is_plain_str_without_schema_enum() -> None:
    ex = StyleExemplar(
        id="ex_custom",
        story_id="s1",
        mood_gear="synthetic_arc_gear",
        situation="测试",
        zh_exemplar="测试台词",
    )
    assert ex.mood_gear == "synthetic_arc_gear"
    schema = json.loads((REPO_ROOT / "schemas/style_exemplars.schema.json").read_text(encoding="utf-8"))
    gear_schema = schema["$defs"]["style_exemplar"]["properties"]["mood_gear"]
    assert gear_schema.get("type") == "string"
    assert "enum" not in gear_schema


def test_bubble_stream_items_carry_configured_delays() -> None:
    cfg = OutputBubblesConfig(
        enabled=True, max_bubbles=3, min_split_chars=10, base_delay_ms=300, per_char_delay_ms=10, max_delay_ms=900
    )
    stream = BubbleStream(cfg)
    for part in stream.feed("第一句来啦，测试长度足够长。第二句也来啦，测试长度足够长。"):
        _ = part
    items = stream.items()
    assert len(items) == 2
    assert items[0].delay_ms == 0
    assert 300 <= items[1].delay_ms <= 900
