"""Offline M1 deployment checks. No SDK, web or QQ calls."""
from __future__ import annotations

import csv
import json
from collections.abc import AsyncIterator
from copy import deepcopy
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.shared.models import CacheMetrics, CharacterCard, LlmChunk
from evals import v4_c2c_cases
from evals.run_v4_c2c import MeteredGenerator, blind_report, run, score_sheet
from evals.v4_c2c_cases import (
    CANDIDATE,
    CID,
    ROOT,
    Candidate,
    file_digest,
    load_cases,
    prepare_cards,
)
from evals.v4_c2c_replay import Replay, ReplayClient, check_deltas
from evals.v4_c2c_results import detect_arm
from evals.voice_pairs import score_pairs


class FakeGenerator(ReplayClient):
    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.fail = fail
        self.inputs: list[list[dict[str, str]]] = []

    async def stream_chat(self, **kwargs: Any) -> AsyncIterator[LlmChunk]:
        self.inputs.append(kwargs["messages"])
        if self.fail:
            raise TimeoutError("sensitive detail should not be in report")
        yield LlmChunk(delta="[expr:happy]这一小段最有意思了。")
        yield LlmChunk(usage=CacheMetrics(prompt_tokens=120, completion_tokens=12))


def test_cases_sources_and_immutable_overlay() -> None:
    cases = load_cases(audience="all", history="all")
    assert len({case.id for case in cases}) == 14 * 4 * 3
    assert len({case.fixture_hash for case in cases}) == len(cases)
    assert all(x.history is None for x in load_cases(history="empty"))
    with pytest.raises(ValueError):
        load_cases(selector="unlisted")
    assets = FileSystemAssetProvider(ROOT)
    original = assets.get_character_card(CID).model_dump()
    candidate = Candidate.model_validate_json(CANDIDATE.read_bytes())
    variants = prepare_cards(assets, candidate)
    frozen = CharacterCard.model_validate_json(v4_c2c_cases.M1_BASE_CARD.read_bytes())
    assert variants["A"] == variants["B"] == frozen
    assert variants["C"].few_shot_examples == variants["A"].few_shot_examples
    assert variants["D"].few_shot_examples[6:] == variants["A"].few_shot_examples[6:]
    assert variants["D"].voice_contrasts == variants["A"].voice_contrasts
    assert variants["D"].speech_style == variants["A"].speech_style
    assert sum("\n" not in ex.assistant for ex in variants["D"].few_shot_examples[:6]) >= 3
    with pytest.raises(ValueError):
        prepare_cards(assets, candidate.model_copy(update={"base_version": "wrong"}))
    candidate.few_shot_examples[0].assistant = "[expr:happy]制作人"
    with pytest.raises(ValueError):
        prepare_cards(assets, candidate)
    assert assets.get_character_card(CID).model_dump() == original


def test_unreviewed_gate_rules_still_block_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    assets = FileSystemAssetProvider(ROOT)
    candidate = Candidate.model_validate_json(CANDIDATE.read_bytes())
    rules = ROOT / v4_c2c_cases.GATE_RULES
    monkeypatch.setattr(v4_c2c_cases, "file_digest", lambda p: "unknown" if p == rules else file_digest(p))
    with pytest.raises(ValueError, match="gates.rules.yaml"):
        prepare_cards(assets, candidate)


def test_frozen_baseline_does_not_rebase_onto_a_promoted_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assets = FileSystemAssetProvider(ROOT)
    active = assets.get_character_card(CID)
    active.version = "future-card"
    active.speech_style.owner_private_register = "正式卡私聊措辞"
    active.few_shot_examples[0].assistant = "后续正式示例"
    candidate = Candidate.model_validate_json(CANDIDATE.read_bytes())
    variants = prepare_cards(assets, candidate)
    assert variants["A"].version == candidate.base_version
    assert not variants["A"].speech_style.owner_private_register
    assert all("后续正式示例" not in card.model_dump_json() for card in variants.values())
    assert assets.get_character_card(CID) is active and active.version == "future-card"

    # Re-sealing the candidate against a replacement card must not bypass the M0 manifest.
    snapshot = tmp_path / "replacement.json"
    snapshot.write_bytes(v4_c2c_cases.M1_BASE_CARD.read_bytes() + b" ")
    monkeypatch.setattr(v4_c2c_cases, "M1_BASE_CARD", snapshot)
    candidate.base_card_sha256 = file_digest(snapshot)
    with pytest.raises(ValueError, match="Frozen experiment input"):
        prepare_cards(assets, candidate)


@pytest.mark.asyncio
async def test_controls_through_engine_and_history(tmp_path: Path) -> None:
    # Same words with four audiences. The shorter D examples can naturally change budget decisions.
    report = await run(tmp_path / "out", selector="appetite", audience="all", html=False)
    assert report["status"] == "pass", report["errors"]
    assert report["summary"]["requests_checked"] == 32
    assert report["provenance"]["input_hashes"]["m1_base_card"] == file_digest(v4_c2c_cases.M1_BASE_CARD)
    rules_hash = file_digest(ROOT / v4_c2c_cases.GATE_RULES)
    assert report["provenance"]["input_hashes"]["gate_rules"] == rules_hash
    assert report["provenance"]["gate_revision"] == v4_c2c_cases.GATE_REVISIONS[rules_hash]
    assert not (tmp_path / "out/calls.jsonl").exists()
    assert not list(tmp_path.rglob("*.csv"))
    for row in report["rows"]:
        a, b, c, d = row["arms"].values()
        assert all(arm["answer"] is None for arm in (a, b, c, d))
        assert a["system_hash"] == b["system_hash"] == c["system_hash"] != d["system_hash"]
        assert a["trimmed"] == b["trimmed"] == d["trimmed"]
        assert a["selected"] == b["selected"] and not b["anchor_ids"]
        assert (a["request_hash"] == c["request_hash"]) == (row["audience"] != "owner")
        assert a["canon_ids"] == d["canon_ids"]
    assert "这段话我记得很清楚" not in json.dumps(report, ensure_ascii=False)
    with pytest.raises(ValueError):
        blind_report(report, "A")


@pytest.mark.asyncio
async def test_injected_end_to_end_blind_review(tmp_path: Path) -> None:
    model = FakeGenerator()
    directory = tmp_path / "stub"
    report = await run(directory, selector="pilot", injected=model, html=False)
    assert report["status"] == "pass", report["errors"]
    assert len(model.inputs) == 8 == report["summary"]["generated"]
    assert report["mode"] == "injected"
    assert report["summary"]["paid_limit"] == 0
    assert report["declared_cases"] == {r["id"]: r["fixture_hash"] for r in report["rows"]}
    with pytest.raises(ValueError):
        blind_report({**report, "preflight_hash": "old-run"}, "C")
    with pytest.raises(ValueError):
        blind_report({**report, "declared_cases": {}}, "C")
    with pytest.raises(ValueError):
        blind_report({**report, "summary": {**report["summary"], "generated": 7}}, "C")
    assert all(row["expected_behavior"] not in str(model.inputs) for row in report["rows"])
    for field, changed in (("question", "偷换输入"), ("history", None)):
        other = deepcopy(report)
        other["rows"][0][field] = changed
        with pytest.raises(ValueError, match="out-of-scope"):
            blind_report(other, "B")
    with pytest.raises(ValueError, match="manifest"):
        blind_report({**report, "mode": "live"}, "B")
    assert len((directory / "calls.jsonl").read_text().splitlines()) == 8
    ballot = directory / "ballots/A_vs_C/voice_bench_blind_sheet.csv"
    key = directory / "keys/A_vs_C.csv"
    assert not list(ballot.parent.glob("*key*"))
    assert detect_arm(ballot, directory) == "C"
    assert (directory / "blind/panel.html").is_file() and (directory / "keys/panel.json").is_file()
    assert (directory / "keys/panel_scores.html").is_file()
    assert not (directory / "blind/panel_scores.html").exists()
    with ZipFile(directory / "blind.zip") as bundle:
        assert len(bundle.namelist()) == 3
        for filename in bundle.namelist():
            assert filename.startswith("vote_") and filename.endswith(".html")
            content = bundle.read(filename).decode("utf-8")
            assert "left_label" not in content and "A_vs_" not in content and "run_hash" not in content
    with ballot.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 3
    for row in rows[1:]:
        row[-1] = "Tie"
    with ballot.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)
    assert score_pairs(ballot, key, blind_report(report, "A"), blind_report(report, "C"))["preference"] == 0.5
    assert score_sheet(report, directory, ballot)["preference"] == 0.5


@pytest.mark.asyncio
async def test_cost_gate_and_hard_limit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--yes"):
        await run(tmp_path / "no", live=True)
    with pytest.raises(ValueError, match="limited"):
        await run(tmp_path / "no", live=True, yes=True, audience="all")
    with pytest.raises(ValueError, match="14-case"):
        await run(tmp_path / "no", live=True, yes=True, bge=True, selector="pilot")
    assert not (tmp_path / "no").exists()
    model = FakeGenerator()
    meter = MeteredGenerator(model, tmp_path, 1)
    meter.current = "same"
    assert [x async for x in meter.stream_chat(messages=[])]
    for key in ("same", "another"):
        meter.current = key
        with pytest.raises(RuntimeError):
            _ = [x async for x in meter.stream_chat(messages=[])]
    assert len(model.inputs) == 1
    with pytest.raises(FileExistsError):
        MeteredGenerator(model, tmp_path, 1)


@pytest.mark.asyncio
async def test_failed_generation_cannot_create_ballots_or_repeat_calls(tmp_path: Path) -> None:
    model = FakeGenerator(fail=True)
    report = await run(tmp_path / "fail", selector="pilot", injected=model, html=False)
    assert report["status"] == "fail" and report["errors"]
    assert len(model.inputs) == len(report["errors"]) <= 8
    assert "sensitive detail" not in json.dumps(report)
    assert not list(tmp_path.rglob("*.csv"))


@pytest.mark.asyncio
async def test_reject_before_external_request_if_frozen_input_changed() -> None:
    model = FakeGenerator()
    async with Replay() as lab:
        assert lab.assets.get_character_card(CID) is lab.ctx.cards["A"]
        assert next(c for c in lab.assets.list_characters() if c.id == CID) is lab.ctx.cards["A"]
        assert lab.ctx.cards["A"].version == "4.0.0-rc1"
        fixture = load_cases()[0]
        with pytest.raises(RuntimeError):
            await lab.generate(fixture, "A", model, expected="different")
        assert model.inputs == []
        gap = await lab.compare(load_cases(history="gap")[0])
        empty = await lab.compare(load_cases(history="empty")[0])
        assert gap["arms"]["A"]["history_ids"]
        assert not empty["arms"]["A"]["history_ids"]
        assert gap["arms"]["A"]["gap"] != empty["arms"]["A"]["gap"]
        prompts = {label: (await lab._run(fixture, label))[1] for label in lab.ctx.cards}
        check_deltas(fixture, prompts, lab.ctx.cards, lab.ctx.anchors)
        for label in ("B", "C"):
            broken = deepcopy(prompts)
            broken[label].messages[-1]["content"] = "不同的问题"
            with pytest.raises(ValueError, match="user message"):
                check_deltas(fixture, broken, lab.ctx.cards, lab.ctx.anchors)
