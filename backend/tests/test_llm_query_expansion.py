"""Best-effort LLM query-expansion round: fallback, subject-aware prompt, trigger gating."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.config import LlmQueryExpansionConfig

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class _StubLLM:
    def __init__(self, raw: str | None = None, raise_exc: bool = False) -> None:
        self.raw = raw
        self.raise_exc = raise_exc
        self.messages: list[dict[str, str]] = []

    async def complete_json(self, **kw: Any) -> str:
        self.messages = kw.get("messages", [])
        if self.raise_exc:
            raise RuntimeError("llm down")
        return self.raw or "{}"


def _call(stub: _StubLLM, query: str) -> str | None:
    fake = SimpleNamespace(_llm=stub)
    return asyncio.run(
        TurnOrchestrator._expand_retrieval_query(
            cast(TurnOrchestrator, fake), query, "藤田琴音",
            LlmQueryExpansionConfig(), "deepseek-chat",
        )
    )


def test_expansion_returns_canonical_query() -> None:
    stub = _StubLLM('{"queries": ["藤田琴音 与 咲季 舞蹈对决 胜负"]}')
    out = _call(stub, "你是怎么打败saki的")
    assert out == "藤田琴音 与 咲季 舞蹈对决 胜负"


def test_expansion_best_effort_on_failure_and_bad_json() -> None:
    assert _call(_StubLLM(raise_exc=True), "你是怎么打败saki的") is None
    assert _call(_StubLLM("not json"), "你是怎么打败saki的") is None
    assert _call(_StubLLM('{"queries": []}'), "你是怎么打败saki的") is None


def test_expansion_prompt_is_subject_aware() -> None:
    stub = _StubLLM('{"queries": ["莉莉娅 与 清夏 组合结成"]}')
    _call(stub, "宝宝莉莉娅和smk是怎么组成组合的")
    system = stub.messages[0]["content"]
    assert "不要强行加上主角名字" in system
    assert "主语" in system


def test_trigger_gates_knowledge_questions_only() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    trig = assets.get_config().pipeline.llm_query_expansion.trigger
    assert re.search(trig, "你是怎么打败saki的")
    assert re.search(trig, "你刚开始见面的时候和saki比跳舞你忘了吗")
    assert not re.search(trig, "哈哈哈今天好累")
    assert not re.search(trig, "早安")
