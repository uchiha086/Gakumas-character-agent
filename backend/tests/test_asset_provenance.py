"""Synthetic mutations only. No fixture is written to a real character pack."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scripts.asset_provenance import check_corpus, check_pack, check_visual_profiles
from scripts.import_corpus import _assign_split


def _story(split: str) -> str:
    return next(f"sample_{i}" for i in range(1000) if _assign_split(f"sample_{i}") == split)


def _save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf8")


@pytest.mark.parametrize("split", ["blind", "dev"])
def test_non_train_source_cannot_self_authorize(tmp_path: Path, split: str) -> None:
    sid = _story(split)
    pack = tmp_path / "characters/example"
    _save(pack / "voice_model.json", {"split_policy": "all", "source_story_ids": [sid]})
    _save(pack / "conversation_profile.json", {"events": [{"cause": "ep_" + sid}]})
    errors: list[str] = []
    check_pack(pack, {sid: split}, errors)
    assert any("voice_model.json" in e and "all" in e for e in errors)
    assert any("conversation_profile.json" in e and split in e for e in errors)


def test_third_party_and_unknown_registry(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus/example"
    sid = _story("dev")
    _save(corpus / "sources.json", {"sources": [{"source_id": "known"}]})
    _save(corpus / "dialogue/mentions_by_others.jsonl",
          {"story_id": sid, "split": "train", "source_id": "unknown"})
    _save(corpus / "behavior/third_party_profile.jsonl",
          {"story_id": sid, "split": "dev", "is_character_known": True, "usage": "profile"})
    errors: list[str] = []
    check_corpus(corpus, tmp_path / "characters/example", errors)
    assert any("source_id" in e for e in errors)
    assert any("split" in e for e in errors)
    assert any("third_party_profile" in e for e in errors)


@pytest.mark.parametrize(("field", "bad"), [
    ("episode_id", "missing"), ("split", "dev"), ("start_line", 0), ("required_flags", []),
    ("enabled", False), ("source_ref", "different"), ("speaker", "other"),
    ("jp_text", "changed"), ("zh_ref", "changed"), ("line_index", 2),
])
def test_scene_evidence_must_match_parent_and_source(tmp_path: Path, field: str, bad: Any) -> None:
    corpus, pack = tmp_path / "corpus/example", tmp_path / "characters/example"
    sid = _story("train")
    text = {"speaker": "speaker", "jp_text": "原文", "zh_ref": "参考"}
    base = {"story_id": sid, "split": "train"}
    source = {**base, "source_id": "registry", "source_ref": "file"}
    _save(corpus / "sources.json", {"sources": [{"source_id": "registry"}]})
    _save(corpus / "dialogue/stories_full.jsonl",
          {**source, "line_count": 1, "lines": [{**text, "line_index": 0}]})
    _save(corpus / "dialogue/multi_turn_scenes.jsonl", {
        **source, "source_ref": "file:0-0", "id": "scene", "start_line": 0,
        "end_line": 0, "turn_count": 1, "turns": [text],
    })
    gates = {"required_flags": ["met"], "enabled": True, "min_relationship_stage": "close"}
    _save(pack / "canon_episodes.json", {"episodes": [{**base, **gates, "id": "ep"}]})
    scene: dict[str, Any] = {
        **base, **gates, "source_ref": "file:0-0", "id": "scene", "episode_id": "ep",
        "start_line": 1, "end_line": 1, "turns": [{**text, "line_index": 1}],
    }
    errors: list[str] = []
    _save(pack / "canon_scenes.json", {"scenes": [scene]})
    check_corpus(corpus, pack, errors)
    assert not errors
    dest = scene["turns"][0] if field in {*text, "line_index"} else scene
    dest[field] = bad
    _save(pack / "canon_scenes.json", {"scenes": [scene]})
    check_corpus(corpus, pack, errors)
    assert any("canon_scenes.json" in e for e in errors)


def test_visual_profiles_and_optional_index(tmp_path: Path) -> None:
    path = tmp_path / "shared_canon/visual_profiles.json"
    profiles = [
        {"slug": slug, "name": slug, "hair": "hair", "feature": "face",
         "source": f"https://gakuen.idolmaster-official.jp/idol/{slug}/"}
        for slug in ("first", "second")
    ]
    _save(path, profiles)
    errors: list[str] = []
    check_visual_profiles(tmp_path, errors)
    assert not errors
    folder = tmp_path / "data/models"
    folder.mkdir(parents=True)
    np.savez(folder / "gakumas_reference.npz", keys=["second", "first"], vectors=np.ones((2, 2, 512)))
    check_visual_profiles(tmp_path, errors)
    assert any("index" in e for e in errors)
    _save(path, [profiles[0], {**profiles[0], "source": "http://invalid"}])
    check_visual_profiles(tmp_path, errors)
    assert any("duplicate" in e for e in errors)
    assert any("source" in e for e in errors)


def test_derived_source_and_missing_manifest_rows(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus/example"
    _save(corpus / "sources.json", {"sources": []})
    _save(corpus / "manifest.json", {"counts": {"dialogue_lines": 1}})
    _save(corpus / "derived/few_shot_candidates.jsonl", {
        "story_id": _story("train"), "split": "train",
    })
    errors: list[str] = []
    check_corpus(corpus, tmp_path / "characters/example", errors)
    assert any("unknown story_id" in e for e in errors)
    assert any("dialogue_lines" in e for e in errors)


def test_approved_view_still_separates_public_knowledge(tmp_path: Path) -> None:
    pack = tmp_path / "arimura_mao"
    _save(pack / "knowledge_view.json", {
        "split_policy": "all", "experienced_story_ids": ["same"], "public_known_story_ids": ["same"],
    })
    errors: list[str] = []
    check_pack(pack, {}, errors)
    assert len(errors) == 1 and "overlap" in errors[0]
