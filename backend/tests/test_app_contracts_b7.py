"""B7a HTTP/SSE and OpenAPI contract baseline tests for backend.app.main."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from backend.app.main import create_app
from backend.tests.conftest import FakeEmbeddingProvider, ScriptedLLMClient
from fastapi.testclient import TestClient


def collect_b7a_openapi() -> dict[str, Any]:
    app = create_app(
        db_path=":memory:",
        llm_client=ScriptedLLMClient(),
        embedding_provider=FakeEmbeddingProvider(),
    )
    return app.openapi()


def test_b7a_openapi_and_core_routes() -> None:
    app = create_app(
        db_path=":memory:",
        llm_client=ScriptedLLMClient(responses=[["[expr:happy]你好呀！"]]),
        embedding_provider=FakeEmbeddingProvider(),
    )
    schema = app.openapi()
    paths = set(schema["paths"].keys())
    assert {
        "/api/health",
        "/api/characters",
        "/api/sessions",
        "/api/sessions/{session_id}",
        "/api/chat/stream",
        "/api/sessions/{session_id}/events",
        "/api/sessions/{session_id}/regenerate",
        "/api/sessions/{session_id}/rollback",
        "/api/sessions/{session_id}/state",
        "/api/sessions/{session_id}/traces",
        "/api/sessions/{session_id}/messages",
        "/api/sessions/{session_id}/memories",
        "/api/chat/replay",
        "/api/config/reload",
    }.issubset(paths)

    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_chars = client.get("/api/characters")
        assert r_chars.status_code == 200
        char_id = r_chars.json()[0]["id"]

        r_create = client.post("/api/sessions", json={"character_id": char_id, "session_id": "b7a_s"})
        assert r_create.status_code == 200

        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"session_id": "b7a_s", "user_input": "早安"},
        ) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
        assert "event: trace_complete" in body
        assert "data: " in body

        r_reload = client.post("/api/config/reload")
        assert r_reload.status_code == 200
        assert r_reload.json()["reloaded"] is True

        r_del = client.delete("/api/sessions/b7a_s")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True


if __name__ == "__main__":
    out_path = Path(sys.argv[1])
    data = collect_b7a_openapi()
    out_path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    print(f"Wrote OpenAPI schema ({len(data['paths'])} paths) to {out_path}")
