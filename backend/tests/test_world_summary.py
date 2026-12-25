"""Synthetic tests for world summary drift, independent of model/cache history."""

from typing import Any

import pytest
from scripts.world_summary import static_counts, summary_errors


def sample() -> dict[str, Any]:
    return {
        "entities": [{"id": "a"}], "relations": [], "events": [],
        "facts": [{"fact_layer": "world_rule", "verification_status": "verified", "continuity": "game_main"}],
    }


@pytest.mark.parametrize("size", [0, 2])
def test_entity_add_delete(size: int) -> None:
    world = sample()
    saved = static_counts(world)
    world["entities"] = [{}] * size
    errors = summary_errors(world, saved)
    assert len(errors) == 1 and "build_summary.json: entities" in errors[0]


def test_reclassification_flags_old_and_new_buckets() -> None:
    world = sample()
    saved = static_counts(world)
    world["facts"][0]["fact_layer"] = "entity_bio"
    errors = summary_errors(world, saved)
    assert len(errors) == 2
    assert any("fact_layer.world_rule" in e for e in errors)
    assert any("fact_layer.entity_bio" in e for e in errors)


def test_stale_summary_and_preserved_run_metadata() -> None:
    world = sample()
    saved = dict(static_counts(world), llm_cache_hits=17, llm_api_calls_this_run=9, version="old")
    assert not summary_errors(world, saved)
    saved["facts"] = 10
    assert "facts" in summary_errors(world, saved)[0]
    assert saved["llm_cache_hits"] == 17 and saved["llm_api_calls_this_run"] == 9
