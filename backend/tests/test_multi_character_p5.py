"""Phase 5 multi-character & zero-engine-edit validation tests (fujita_kotone + arimura_mao)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.app.main import create_app
from backend.engine.shared.models import CacheMetrics, LlmChunk
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class _FakeEmbedder:
    async def warmup(self) -> None:
        return None

    async def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class _StubLLM:
    async def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        sys_text = messages[0]["content"]
        if "有村麻央" in sys_text:
            yield LlmChunk(delta="[expr:happy]下午好，制作人。刚才在寮里稍微整理了一下，交给我吧。")
        else:
            yield LlmChunk(delta="[expr:happy]嗯——下午好呀，今天也辛苦了呢～")
        yield LlmChunk(
            delta="",
            usage=CacheMetrics(
                prompt_tokens=100,
                prompt_cache_hit_tokens=80,
                prompt_cache_miss_tokens=20,
                completion_tokens=14,
            ),
        )

    async def complete_text(self, **kwargs: Any) -> str:
        return "摘要"

    async def complete_json(self, **kwargs: Any) -> str:
        return json.dumps(
            {
                "profile_slot_updates": [],
                "new_milestones": [],
                "new_episodic_memories": [],
                "state_proposal": {},
                "ooc_review": {"ooc_detected": False, "issues": [], "next_turn_anchor": ""},
            }
        )


def test_per_character_jieba_isolation() -> None:
    tok = PerCharacterJiebaTokenizer()
    tok.load_character_terms("fujita_kotone", ["世界第一可爱"])
    tok.load_character_terms("arimura_mao", ["小王子寮长"])
    assert "fujita_kotone" in tok._tokenizers
    assert "arimura_mao" in tok._tokenizers
    assert tok._tokenizers["fujita_kotone"] is not tok._tokenizers["arimura_mao"]


def test_dual_character_app_boots_and_lightweight_3file_pack_runs() -> None:
    app = create_app(
        root=REPO_ROOT,
        db_path=":memory:",
        llm_client=_StubLLM(),
        embedding_provider=_FakeEmbedder(),
        warmup_embeddings=False,
    )
    with TestClient(app) as client:
        chars_resp = client.get("/api/characters")
        assert chars_resp.status_code == 200
        ids = {c["id"] for c in chars_resp.json()}
        assert "fujita_kotone" in ids
        assert "arimura_mao" in ids

        # Create session for lightweight 3-file pack arimura_mao (no optional JSON packs!)
        s_resp = client.post(
            "/api/sessions",
            json={"character_id": "arimura_mao", "session_id": "p5_mao_s1"},
        )
        assert s_resp.status_code == 200

        chat_resp = client.post(
            "/api/chat/stream",
            json={"session_id": "p5_mao_s1", "user_input": "麻央前辈，小王子这个绰号你习惯了吗？"},
        )
        assert chat_resp.status_code == 200
        assert "交给我吧" in chat_resp.text
        assert "event: trace_complete" in chat_resp.text
        assert "小王子" in chat_resp.text
