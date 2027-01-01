"""B8b route-table and HTML-hash contract tests for backend.adapters.qq_bot.console."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot import console as qq_console
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.console import create_qq_console_app
from backend.adapters.qq_bot.session_router import QQAliasStore, QQBindingStore
from backend.adapters.qq_bot.telemetry import QQTelemetryHub


class _DummyOps:
    async def close_sandbox(self) -> None:
        return None


class _DummyBridge:
    def __init__(self, tmp_dir: Path) -> None:
        self.config = QQBotConfig(appid="test", secret="test", runtime_settings_file="")
        self.assets = FileSystemAssetProvider(Path(__file__).resolve().parents[2])
        self.bindings = QQBindingStore(default_character_id="fujita_kotone")
        self.aliases = QQAliasStore()
        self.telemetry = QQTelemetryHub()
        self.ops = _DummyOps()


def collect_b8b_contracts() -> dict[str, Any]:
    html_hash = hashlib.sha256(qq_console._CONSOLE_HTML.encode("utf-8")).hexdigest()
    tmp_dir = Path(sys.argv[1]).parent if len(sys.argv) > 1 else Path(".")
    b = _DummyBridge(tmp_dir)
    app = create_qq_console_app(bridge=b, telemetry=b.telemetry)  # type: ignore[arg-type]
    routes = sorted(
        (route.path, sorted(m for m in (route.methods or set()) if m != "HEAD"))
        for route in app.routes
        if hasattr(route, "path") and hasattr(route, "methods")
    )
    return {"html_sha256": html_hash, "routes": routes}


def test_b8b_console_html_and_routes_contract(tmp_path: Path) -> None:
    html_hash = hashlib.sha256(qq_console._CONSOLE_HTML.encode("utf-8")).hexdigest()
    assert len(html_hash) == 64
    b = _DummyBridge(tmp_path)
    app = create_qq_console_app(bridge=b, telemetry=b.telemetry)  # type: ignore[arg-type]
    paths = {r.path for r in app.routes if hasattr(r, "path")}
    assert "/api/qq/ops/llm/config" in paths
    assert "/" in paths
    assert len(paths) >= 10


def test_mutating_qq_console_routes_require_local_operator(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    b = _DummyBridge(tmp_path)
    app = create_qq_console_app(bridge=b, telemetry=b.telemetry)  # type: ignore[arg-type]
    cases = [
        ("POST", "/api/qq/owners", {"actor_openid": "u1", "is_owner": True}, "console"),
        ("POST", "/api/qq/ops/recovery/restart", {"confirm": False}, "ops"),
        ("POST", "/api/qq/ops/llm/mode", {"opencode_only": False}, "llm"),
        ("POST", "/api/qq/ops/llm/test", {"model": "deepseek-chat"}, "llm"),
    ]
    with TestClient(app, base_url="http://127.0.0.1:8088", client=("127.0.0.1", 50000)) as client:
        for method, path, body, panel in cases:
            # Missing X-QQ-Console header
            assert client.request(method, path, json=body).status_code == 403
            # Wrong panel header
            assert client.request(method, path, json=body, headers={"X-QQ-Console": "wrong"}).status_code == 403
            # Cross-site fetch metadata
            assert client.request(
                method, path, json=body,
                headers={"X-QQ-Console": panel, "Sec-Fetch-Site": "cross-site"},
            ).status_code == 403
            # DNS rebinding Host header
            assert client.request(
                method, path, json=body,
                headers={"X-QQ-Console": panel, "Host": "evil.example:8088"},
            ).status_code == 403
    with TestClient(app, base_url="http://127.0.0.1:8088", client=("192.0.2.1", 12345)) as remote:
        for method, path, body, panel in cases:
            assert remote.request(method, path, json=body, headers={"X-QQ-Console": panel}).status_code == 403


if __name__ == "__main__":
    out_path = Path(sys.argv[1])
    data = collect_b8b_contracts()
    out_path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    print(f"Wrote B8b contracts (routes={len(data['routes'])}, html={data['html_sha256'][:12]}) to {out_path}")
