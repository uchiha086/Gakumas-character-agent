"""Portable checks for optional character references. No model, internet or chat data needed."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from backend.adapters.qq_bot.visual_index import (
    INDEX_NAME,
    INSUFFICIENT,
    MANIFEST,
    SUPPLEMENT_NAME,
    VisualIndex,
    gallery_version,
    single_plush,
)
from backend.engine.shared.config import VisualMatchConfig
from scripts.visual_gallery import Sample, samples

ROOT = Path(__file__).resolve().parents[2]
QUERY = np.array([1.0, 0.0])


def _directions(*scores: float) -> np.ndarray:
    return np.asarray([[s, np.sqrt(1.0 - s * s)] for s in scores])


def _gallery(tmp_path: Path, base: tuple[float, float], extra: tuple[float, ...]) -> VisualIndex:
    profiles = [
        {"slug": "a", "name": "甲", "hair": "金色双麻花辫", "feature": "棕眼"},
        {"slug": "b", "name": "乙", "hair": "银白短发", "feature": "蓝眼"},
    ]
    folder = tmp_path / "data/models"
    folder.mkdir(parents=True)
    (tmp_path / MANIFEST).parent.mkdir()
    (tmp_path / MANIFEST).write_text("{}", encoding="utf8")
    (tmp_path / "shared_canon/visual_profiles.json").write_text(json.dumps(profiles), encoding="utf8")
    np.savez(folder / INDEX_NAME, keys=["a", "b"], vectors=_directions(*base)[:, None])
    np.savez(folder / SUPPLEMENT_NAME, version=gallery_version(tmp_path),
             slugs=["a", "a", "b"], vectors=_directions(*extra))
    return VisualIndex(tmp_path, VisualMatchConfig())


def test_character_margin_pools_poses_and_preserves_official_match(tmp_path: Path) -> None:
    gallery = _gallery(tmp_path, (0.72, 0.71), (0.93, 0.92, 0.76))
    assert gallery.candidate(QUERY).startswith("外观候选（非确认）：甲，")
    assert "冲突" in gallery.candidate(QUERY, "乙")
    assert VisualIndex(tmp_path, gallery.config, supplement=False).candidate(QUERY) == INSUFFICIENT
    assert gallery.extra is not None
    gallery.vectors = _directions(0.81, 0.94)[:, None]
    assert "冲突" in gallery.candidate(QUERY)
    gallery.extra = gallery.extra[0], _directions(0.96, 0.91, 0.95)
    assert gallery.candidate(QUERY).startswith("外观候选（非确认）：乙，")


def test_weak_match_requires_independent_unique_clues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gallery = _gallery(tmp_path, (0.71, 0.69), (0.50, 0.45, 0.40))
    assert gallery.match_with_caption("invalid", "真人照片，金色双麻花辫") == ""
    monkeypatch.setattr(gallery, "_embed", lambda _: QUERY)
    assert gallery.match("test") == INSUFFICIENT
    assert gallery.match_with_caption("test", "动漫插画，金发") == INSUFFICIENT
    hint = gallery.match_with_caption("test", "动漫插画，金色双麻花辫")
    assert hint.startswith("外观候选（非确认）：甲，") and "弱匹配" in hint
    assert "冲突" in gallery.match_with_caption("test", "动漫插画，银白短发，蓝眼")
    gallery.vectors = _directions(0.64, 0.51)[:, None]
    assert gallery.match_with_caption("test", "动漫插画，金色双麻花辫") == INSUFFICIENT


def test_corrupt_and_stale_supplement_fall_back(tmp_path: Path) -> None:
    gallery = _gallery(tmp_path, (0.80, 0.60), (0.82, 0.90, 0.70))
    (tmp_path / MANIFEST).write_text("changed", encoding="utf8")
    assert VisualIndex(tmp_path, gallery.config).extra is None
    (gallery.folder / SUPPLEMENT_NAME).write_bytes(b"broken")
    assert VisualIndex(tmp_path, gallery.config).candidate(QUERY).startswith("外观候选（非确认）：甲，")


def test_single_plush_uses_only_the_subject_line() -> None:
    assert single_plush("主体外观：居中一只毛绒玩偶，正面")
    assert single_plush("主体外观：戴头套的玩偶")
    for caption in ("一个真人拿着一只玩偶", "一只玩偶偏左", "单只玩偶的侧面",
                    "两只玩偶，戴着头套", "动漫插画\n正文：单只居中的玩偶", "两个公仔居中"):
        assert not single_plush(caption)


def test_local_weak_vote_needs_matching_color_and_no_competing_evidence(tmp_path: Path) -> None:
    gallery = _gallery(tmp_path, (0.62, 0.61), (0.50, 0.45, 0.40))
    colors = np.array([[41, 149, 210], [223, 180, 20]], dtype=np.float32)
    gallery.plush = np.array([0, 1]), _directions(0.84, 0.82), colors
    local = (QUERY, colors[0])
    assert gallery.candidate(QUERY) == INSUFFICIENT
    assert gallery.candidate(QUERY, local=local).startswith("外观候选（非确认）：甲，玩偶局部")
    assert gallery.candidate(QUERY, local=(QUERY, colors[1])) == INSUFFICIENT
    assert gallery.candidate(QUERY, local=(QUERY, colors.mean(axis=0))) == INSUFFICIENT
    assert "冲突" in gallery.candidate(QUERY, "乙", local)
    gallery.vectors = _directions(0.51, 0.95)[:, None]
    assert "冲突" in gallery.candidate(QUERY, local=local)
    gallery.plush = np.array([0, 1]), _directions(0.91, 0.65), colors
    assert "冲突" in gallery.candidate(QUERY, local=local)


def test_reviewed_artworks_keep_all_animation_frames_on_reference_side(tmp_path: Path) -> None:
    profiles = json.loads((ROOT / "shared_canon/visual_profiles.json").read_text(encoding="utf8"))
    keys = {p["slug"] for p in profiles}
    refs = samples(ROOT, keys)
    holdouts = [s for s in refs if s.holdout]
    assert all(s.path.suffix != ".gif" for s in holdouts)
    assert {s.slug for s in holdouts if s.kind == "chibi"} == {s.slug for s in holdouts if s.kind == "plush"}
    assert not {s.sha256 for s in holdouts}.intersection(s.sha256 for s in refs if not s.holdout)
    # Reject a duplicated static counterpart, even when the manifest has been edited by hand.
    doc = json.loads((ROOT / MANIFEST).read_text(encoding="utf8"))
    first = doc["chibi"][0]
    first["holdout"] = first["paired"][0]
    (tmp_path / MANIFEST).parent.mkdir()
    (tmp_path / MANIFEST).write_text(json.dumps(doc), encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate"):
        samples(tmp_path, keys)


def test_changed_product_not_cached(tmp_path: Path) -> None:
    sample = Sample("a", tmp_path / "test.jpg", hashlib.sha256(b"ok").hexdigest(),
                    "plush", image_url="https://shop.asobistore.jp/simages/product_image_large/1.jpg")
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"changed"))) as client:
        with pytest.raises(ValueError, match="Unexpected content"):
            sample.read(client)
    assert not sample.path.exists()
