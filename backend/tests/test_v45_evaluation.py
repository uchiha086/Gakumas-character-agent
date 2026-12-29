"""The comparison runner charges attempts before network I/O, across process restarts."""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from backend.adapters.qq_bot.config import load_qq_bot_config
from evals.run_v45_web import LIMITS, Meter

pytestmark = pytest.mark.asyncio


async def test_offline_suite_blocks_real_http_before_dns() -> None:
    async with httpx.AsyncClient(trust_env=False) as client:
        with pytest.raises(pytest.fail.Exception, match="External HTTP denied"):
            await client.get("https://offline-test.invalid/")
    with httpx.Client(trust_env=False) as sync:
        with pytest.raises(pytest.fail.Exception, match="External HTTP denied"):
            sync.get("https://offline-test.invalid/")


async def test_relative_runtime_directory_uses_repo_for_qq_as_well_as_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QQ_RUNTIME_SETTINGS_FILE", "custom/example.json")
    assert Path(load_qq_bot_config().runtime_settings_file) == Path(__file__).resolve().parents[2] / "custom/example.json"


async def test_attempt_meter_reserves_before_io_and_reuses_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "temp.sqlite"
    monkeypatch.setitem(LIMITS, "model", 1)
    monkeypatch.setitem(LIMITS, "tools", 2)
    meter = Meter(path)
    second = Meter(path)
    try:
        base = "https://api.deepseek.com/v1/tools/"
        model = httpx.Request("POST", "https://opencode.ai/zen/go/v1/chat/completions", json={"model": "test"})
        await meter.charge(model)
        await meter.record(httpx.Response(429, request=model))
        await meter.charge(httpx.Request("POST", base + "search"))
        await second.charge(httpx.Request("POST", base + "fetch"))
        with pytest.raises(ValueError, match="exhausted"):
            await second.charge(model)
        with pytest.raises(ValueError, match="exhausted"):
            await meter.charge(httpx.Request("POST", base + "fetch"))
        assert second.counts() == meter.counts() == {"tools": 2, "model": 1}
    finally:
        meter.db.close()
        second.db.close()


@pytest.mark.parametrize("url", [
    "http://api.deepseek.com/v1/tools/search",
    "https://api.deepseek.com/v1/chat/completions",
    "https://opencode.ai:8443/zen/go/v1/chat/completions",
    "https://unknown.example/zen/go/v1/chat/completions",
])
async def test_meter_denies_unknown_endpoints(tmp_path: Path, url: str) -> None:
    meter = Meter(tmp_path / "temp.sqlite")
    try:
        with pytest.raises(ValueError):
            await meter.charge(httpx.Request("POST", url))
        assert meter.counts() == {}
    finally:
        meter.db.close()
