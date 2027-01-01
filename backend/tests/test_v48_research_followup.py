"""A challenge about network access must follow transport history, even after rollback."""
from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from backend.adapters.asset_loader import load_config_yaml
from backend.engine.layer1_perception.research_followup import followup_action
from backend.engine.shared.config import GatesConfig, PipelineConfig, ReliabilityMode, RuntimeConfig
from backend.engine.shared.models import TurnTrace
from backend.tests.conftest import REPO_ROOT


@pytest.fixture(scope="module")
def gates() -> GatesConfig:
    return GatesConfig.from_raw(load_config_yaml(REPO_ROOT / "configs" / "gates.rules.yaml"))


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "prior", "transport", "coverage", "expected"), [
    ("guide", "guide", "cache", "partial", "previous_cached"),
    ("enforce", "guide", "failed", "missing", "previous_unknown"),
    ("off", "guide", "fresh", "partial", "previous_web"),
    ("observe", "enforce", "fresh", "conflict", "previous_web"),
    ("guide", "observe", "fresh", "missing", "previous_web"),
    ("guide", "guide", "fresh", "partial", "previous_inconclusive"),
    ("enforce", "guide", "mixed", "missing", "previous_inconclusive"),
    ("guide", "enforce", "mixed", "full", "previous_web"),
    ("enforce", "guide", "fresh", "not_checked", "previous_web"),
    ("observe", "guide", "trimmed", "trimmed", "previous_inconclusive"),
])
async def test_challenge_uses_transport_before_coverage(
    gates: GatesConfig, mode: ReliabilityMode, prior: str, transport: str, coverage: str, expected: str,
) -> None:
    cfg = RuntimeConfig(pipeline=PipelineConfig(), gates=gates)
    cfg.pipeline.web_search.reliability_mode = mode
    now = datetime(2026, 12, 30, tzinfo=UTC)
    trace = TurnTrace(
        session_id="session", trace_id="synthetic", turn_index=1, character_id="actor",
        timestamp=now, user_input="星海票价", final_output="我没核实到。",
    )
    rounds = [{"cache": True}] if transport in {"cache", "mixed"} else []
    if transport != "cache":
        rounds.append({"cache": False, "searched": transport != "failed"})
    trace.rag_retrieval.retrieval_status["research"] = {
        "attempted": True, "searched": transport not in {"cache", "failed"}, "rounds": rounds,
        "delivered": transport not in {"failed", "trimmed"},
        "reliability": {"mode": prior, "coverage": coverage},
    }
    store = AsyncMock()
    store.get_trace_by_turn.return_value = trace
    action = await followup_action(store, "session", 1, "你真的搜过吗？", None, now, cfg)
    assert action == expected
