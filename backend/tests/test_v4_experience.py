"""The development panel may compare real, complete, paired synthetic turns only."""
from __future__ import annotations

import asyncio

import pytest
from evals.run_v4_experience import blind, plan, run, scenes, verify_control
from evals.voice_pairs import fingerprint


def _batch(recheck=()):
    return {"status": "complete", "mode": "live", "rows": [
        {"scene": scene, "arm": label, "turn": idx, "user": text, "answer": f"reply {idx}",
         "audience": spec["audience"], "model": "fixture", "sampling": {"temperature": 1.2}}
        for scene, label, spec in plan(list(recheck))
        for idx, text in enumerate(spec["turns"], 1)
    ]}


def test_budget_and_recheck_are_frozen(tmp_path):
    assert len(_batch()["rows"]) == 80
    assert len(_batch(("banter", "listener"))["rows"]) == 64
    for picks in [["care", "care"], ["care", "unknown"]]:
        with pytest.raises(ValueError):
            plan(picks)
    for yes, limit in [(False, 80), (True, 81), (True, 1)]:
        with pytest.raises(ValueError):
            asyncio.run(run(tmp_path, [], live=True, yes=yes, limit=limit))
    assert not list(tmp_path.iterdir())


def test_anonymous_experience_panels_handle_reused_control_and_reject_incomplete():
    old = _batch()
    retest = _batch(("practice", "snack"))
    for batch, previous in [(old, None), (retest, old)]:
        panel, key = blind(batch, previous)
        assert len(panel) == len(key) == 5
        assert {p["audience"] for p in panel.values()} == {"owner", "friend"}
        for tag, story in panel.items():
            assert set(story) == {"audience", "turns"}
            assert len(story["turns"]) == 8
            assert all(set(t) == {"user", "left", "right"} for t in story["turns"])
            labels = {key[tag]["left"], key[tag]["right"]}
            if previous:
                assert labels == ({"G", "G2"} if key[tag]["scene"] in {"practice", "snack"} else {"A", "G2"})
            else:
                assert labels == {"A", "G"}
    for field, value in [("user", "different"), ("model", "other"), ("answer", "")]:
        bad = _batch()
        bad["rows"][0][field] = value
        with pytest.raises(ValueError):
            blind(bad)
    with pytest.raises(ValueError):
        blind(dict(old, mode="offline"))
    with pytest.raises(ValueError):
        blind(dict(old, status="failed"))
    with pytest.raises(ValueError):
        blind(retest)


def test_recheck_rejects_unchanged_candidate_or_swapped_model():
    meta = {"models": {"base": "fixture"}, "sampling": {}, "files": {
        "characters/fujita_kotone/character_card.json": "card", "configs/pipeline.config.yaml": "pipeline",
        "configs/gates.rules.yaml": "rules",
    }}
    old = dict(_batch(), provenance=meta, calls=80, scenes_hash=fingerprint(scenes()))
    with pytest.raises(ValueError, match="unchanged"):
        verify_control(old, meta, "same")
    old["treatment_hash"] = "same"
    with pytest.raises(ValueError, match="unchanged"):
        verify_control(old, meta, "same")
    with pytest.raises(ValueError, match="model"):
        verify_control(old, dict(meta, models={"base": "other"}), "new")
    verify_control(old, meta, "new")
