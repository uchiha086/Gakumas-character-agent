"""M1 keeps the M0 manifest while recording the exact reviewed configuration in use."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from evals import v4_c2c_cases as cases
from evals.run_v4_c2c import run
from evals.v4_c2c_replay import ReplayAssets


def _mock_pair(monkeypatch: pytest.MonkeyPatch, pipeline: str, gates: str) -> None:
    original = cases.file_digest
    replacements = {cases.ROOT / cases.PIPELINE_CONFIG: pipeline, cases.ROOT / cases.GATE_RULES: gates}
    monkeypatch.setattr(cases, "file_digest", lambda p: replacements[p] if p in replacements else original(p))


@pytest.mark.parametrize(("pipeline", "gates", "revision"), [
    (cases.M0_PIPELINE, cases.M0_GATES, "m0"),
    (cases.M0_PIPELINE, cases.TEXT_ONLY_GATES, "qq-text-only-v1"),
    (cases.G3_IMAGE_PIPELINE, cases.G3_IMAGE_GATES, "qq-g3-c2c-image-stickers-v1"),
    (cases.SHORT_COOLDOWN_PIPELINE, cases.EVERYDAY_GATES, "qq-everyday-room-v3"),
    (cases.BANTER_PIPELINE, cases.BANTER_GATES, "qq-banter-v1"),
    (cases.GROUP_IMAGE_PIPELINE, cases.BANTER_GATES, "qq-banter-v1"),
    (cases.GROUP_IMAGE_PIPELINE, cases.STICKER_CONTEXT_GATES, "qq-sticker-context-v3"),
    (cases.V4_PIPELINE, cases.V4_GATES, "v4-private-voice-evidence-v1"),
    (cases.V4_PIPELINE, cases.V4_EXPERIENCE_GATES, "v4-private-voice-experience-v1"),
    (cases.V4_PIPELINE, cases.V4_EXPERIENCE_REVIEW, "v4-private-voice-review-v2"),
])
def test_reviewed_pairs_preserve_gate_versions(
    monkeypatch: pytest.MonkeyPatch, pipeline: str, gates: str, revision: str,
) -> None:
    _mock_pair(monkeypatch, pipeline, gates)
    assert cases.reviewed_config_pair() == (pipeline, gates)
    assert cases.GATE_REVISIONS[gates] == revision


@pytest.mark.parametrize(("pipeline", "gates"), [
    ("unknown", cases.G3_IMAGE_GATES),
    (cases.G3_IMAGE_PIPELINE, "unknown"),
    (cases.G3_IMAGE_PIPELINE, cases.M0_GATES),
    (cases.G3_IMAGE_PIPELINE, cases.TEXT_ONLY_GATES),
    (cases.M0_PIPELINE, cases.G3_IMAGE_GATES),
    (cases.SHORT_COOLDOWN_PIPELINE, cases.TEXT_ONLY_GATES),
    (cases.SHORT_COOLDOWN_PIPELINE, cases.G3_IMAGE_GATES),
    (cases.G3_IMAGE_PIPELINE, cases.EVERYDAY_GATES),
    (cases.SHORT_COOLDOWN_PIPELINE, cases.BANTER_GATES),
    (cases.BANTER_PIPELINE, cases.EVERYDAY_GATES),
    (cases.GROUP_IMAGE_PIPELINE, cases.EVERYDAY_GATES),
    (cases.SHORT_COOLDOWN_PIPELINE, cases.STICKER_CONTEXT_GATES),
    (cases.V4_PIPELINE, cases.STICKER_CONTEXT_GATES),
    (cases.GROUP_IMAGE_PIPELINE, cases.V4_GATES),
])
def test_reject_unknown_or_mixed_pair_before_loading(
    monkeypatch: pytest.MonkeyPatch, pipeline: str, gates: str,
) -> None:
    _mock_pair(monkeypatch, pipeline, gates)
    with pytest.raises(ValueError, match=r"pipeline\.config\.yaml.*gates\.rules\.yaml"):
        ReplayAssets()


@pytest.mark.parametrize("change", ["pipeline", "gates", "remove_anchor"])
def test_a_new_pair_cannot_replace_the_m0_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str,
) -> None:
    manifest = json.loads(cases.BASELINE.read_bytes())
    hashes = manifest["file_hashes"]
    if change == "pipeline":
        hashes[cases.PIPELINE_CONFIG] = cases.G3_IMAGE_PIPELINE
    elif change == "gates":
        hashes[cases.GATE_RULES] = cases.G3_IMAGE_GATES
    else:
        del hashes[f"characters/{cases.CID}/voice_anchors.json"]
    altered = tmp_path / "baseline.json"
    altered.write_text(json.dumps(manifest), encoding="utf8")
    monkeypatch.setattr(cases, "BASELINE", altered)
    with pytest.raises(ValueError, match="M0 manifest"):
        ReplayAssets()


def test_reject_change_between_two_approved_pairs_during_load(monkeypatch: pytest.MonkeyPatch) -> None:
    original = FileSystemAssetProvider.__init__

    def load_then_change_pair(self: FileSystemAssetProvider, root: Path) -> None:
        original(self, root)
        _mock_pair(monkeypatch, cases.M0_PIPELINE, cases.M0_GATES)

    _mock_pair(monkeypatch, cases.G3_IMAGE_PIPELINE, cases.G3_IMAGE_GATES)
    monkeypatch.setattr(FileSystemAssetProvider, "__init__", load_then_change_pair)
    with pytest.raises(ValueError, match="changed while loading"):
        ReplayAssets()


@pytest.mark.asyncio
async def test_offline_report_identifies_runtime_pair_and_frozen_manifest(tmp_path: Path) -> None:
    report = await run(tmp_path / "out", selector="appetite", html=False)
    assert report["status"] == "pass", report["errors"]
    provenance = report["provenance"]
    hashes = provenance["input_hashes"]
    pair = hashes["pipeline_config"], hashes["gate_rules"]
    assert pair == cases.reviewed_config_pair()
    assert hashes["baseline"] == cases.file_digest(cases.BASELINE) == cases.M0_MANIFEST_SHA256
    assert provenance["config_revision"] == cases.CONFIG_REVISIONS[pair]
    assert provenance["gate_revision"] == cases.GATE_REVISIONS[pair[1]]
