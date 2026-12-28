"""Keep the public term distinct from the person addressed in group chat."""

from datetime import date
from pathlib import Path

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.research import research_public
from backend.engine.layer2_context_rag.turn_planning import public_question
from backend.engine.layer2_context_rag.web_retriever import (
    build_search_query,
    definition_subject,
    lookup_text,
)
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    FactDecision,
    GroupContext,
    ResearchBrief,
    RetrievalPlan,
    TopicContext,
    WorldCanonPack,
)


@pytest.fixture(scope="module")
def cfg() -> RuntimeConfig:
    return FileSystemAssetProvider(Path(__file__).resolve().parents[2]).get_config()


@pytest.mark.parametrize(("question", "term"), [
    ("什么是swarm it 宝宝", "swarm it"),
    ("宝宝，什么是 pair programming？", "pair programming"),
    ("什么是 宝宝", "宝宝"),
    ("宝宝 是什么意思", "宝宝"),
    ("宝宝是什么意思", "宝宝"),
    ("“宝宝”是什么意思", "宝宝"),
    ("宝宝巴士是什么意思", "宝宝巴士"),
    ("什么是海绵宝宝", "海绵宝宝"),
    ("什么是“海绵 宝宝”", "海绵 宝宝"),
])
def test_public_term_vs_address(question: str, term: str, cfg: RuntimeConfig) -> None:
    assert definition_subject(question, cfg) == term
    clean = lookup_text(question, cfg)
    assert lookup_text(clean, cfg) == clean
    assert term in build_search_query(question, cfg.pipeline.web_search, date(2026, 12, 27), cfg)


@pytest.mark.asyncio
async def test_group_term_is_clean_on_initial_and_retry_calls(cfg: RuntimeConfig) -> None:
    queries: list[str] = []

    class Offline:
        async def research_text(self, question: str, *, context: str = "") -> ResearchBrief:
            queries.append(question)
            return ResearchBrief()

    raw = "什么是swarm it 宝宝"
    plan = RetrievalPlan(intent="chat", knowledge_gap=True, confidence="low")
    q, hint = public_question(raw, TopicContext(), plan, GroupContext(mode="group"), cfg)
    assert q == "什么是swarm it" and hint == "public_info"
    assert lookup_text(q, cfg) == q
    result = await research_public(Offline(), cfg, raw, date(2026, 12, 27), WorldCanonPack(), FactDecision())
    assert result.query == q
    assert queries == [q, q]
