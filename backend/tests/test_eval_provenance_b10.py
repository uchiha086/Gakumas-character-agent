"""B10 #34 evaluation provenance and untested-subset reporting tests."""

from __future__ import annotations

from pathlib import Path

from evals.input_fingerprint import (
    ROOT,
    code_tree_hash,
    collect_eval_provenance,
    fingerprints,
)
from evals.run_holdout import ALL_SUBSETS, OFFLINE_CAPABLE_SUBSETS


def test_fingerprints_preserves_exact_five_keys() -> None:
    fps = fingerprints(ROOT)
    assert set(fps.keys()) == {
        "configs",
        "characters",
        "shared_canon",
        "evals/datasets",
        "prompts",
    }
    assert all(len(v) == 64 for v in fps.values())


def test_code_tree_hash_changes_when_py_file_changes(tmp_path: Path) -> None:
    b = tmp_path / "backend"
    b.mkdir()
    target = b / "mod.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")
    h1 = code_tree_hash(tmp_path)
    target.write_text("VALUE = 2\n", encoding="utf-8")
    h2 = code_tree_hash(tmp_path)
    assert h1 != h2
    assert len(h1) == 64


def test_collect_eval_provenance_contains_required_fields() -> None:
    prov = collect_eval_provenance(
        ROOT,
        embedding_model="bge-test",
        dialogue_model="ds-test",
    )
    assert set(prov.keys()) == {
        "git_head",
        "working_tree_dirty",
        "dirty_file_count",
        "code_tree_hash",
        "input_hashes",
        "embedding_model",
        "dialogue_model",
    }
    assert isinstance(prov["working_tree_dirty"], bool)
    assert isinstance(prov["dirty_file_count"], int)
    assert prov["embedding_model"] == "bge-test"
    assert prov["dialogue_model"] == "ds-test"
    assert set(prov["input_hashes"].keys()) == set(fingerprints(ROOT).keys())


def test_holdout_subset_partition_distinguishes_untested() -> None:
    wanted = set(OFFLINE_CAPABLE_SUBSETS)
    untested = sorted(set(ALL_SUBSETS) - wanted)
    assert untested == ["preference_rollback", "voice_distinctiveness"]
