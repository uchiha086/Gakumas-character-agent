"""Unit tests for R2 voice-route 4-arm isolation and blind-sheet scoring / G1 rules."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.shared.models import (
    StyleExemplar,
    TimeDeltaInfo,
    VoiceDialoguePair,
    VoiceGuidancePlan,
    VoicePolicy,
)
from evals.voice_route_ab import (
    arm_specs,
    build_blind_sheets,
    decide_g1,
    load_dataset,
    score_sheet,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_holdout_40_items_8x5_and_disjoint_from_v3_open() -> None:
    ds = load_dataset()
    assert len(ds["items"]) == 40
    v3 = json.loads((REPO_ROOT / "evals/datasets/v3_chat.json").read_text(encoding="utf-8"))
    overlap = {it["input"] for it in ds["items"]} & set(v3["open"])
    assert not overlap, f"holdout overlaps v3 open set: {overlap}"


def test_four_arm_prompt_isolation_via_overrides() -> None:
    card = FileSystemAssetProvider(REPO_ROOT).get_character_card("fujita_kotone")
    state = FileSystemAssetProvider(REPO_ROOT).get_initial_state(card.id, "s_arms")
    plan = VoiceGuidancePlan(
        policy=VoicePolicy(id="p1", label="调侃", target_sentences="1~2句"),
        director_cue="情绪偏调侃，句长短一些，避开重复的口癖开头。" * 4,  # >80 chars to test cap
        demo_pairs=[VoiceDialoguePair(other="夸你可爱", reply="少来这套啦～")],
    )
    from backend.engine.shared.models import VoiceFingerprint

    plan.voice_fingerprint = VoiceFingerprint(
        char_length_p25=9, char_length_median=16, char_length_p75=24, short_burst_ratio=0.4
    )
    ex = [StyleExemplar(id="e1", story_id="s", mood_gear="m", situation="逗", zh_exemplar="才不是呢")]

    tails: dict[str, str] = {}
    for arm, spec in arm_specs().items():
        assets = FileSystemAssetProvider(REPO_ROOT, pipeline_overrides=spec["overrides"])
        cfg = assets.get_config()
        ctx = ContextOrchestrator(
            budget_config=cfg.pipeline.context_budget,
            dialogue_template=assets.get_prompt_template("dialogue_generator"),
            eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
        )
        style_on = cfg.pipeline.context_budget.style_exemplar_rag.enabled
        voice_on = cfg.pipeline.context_budget.voice_guidance.enabled
        out = ctx.assemble(
            card=card, state=state, history=[], user_input="别闹啦",
            time_delta=TimeDeltaInfo(elapsed_seconds=0), time_delta_text="午后",
            execution_path="fast_path", lorebook_hits=[], episodic_hits=[], deflect_in_character=False,
            next_turn_anchor="", style_hits=ex if style_on else [], voice_plan=plan if voice_on else None,
        )
        tails[arm] = out.ephemeral_tail

    assert "<trusted_style_reference>" not in tails["A0"]
    assert "少来这套啦～" not in tails["A1"] and "才不是呢" in tails["A1"]
    assert "<trusted_style_reference>" in tails["A1"]
    assert "少来这套啦～" in tails["B1"] and "才不是呢" in tails["B1"]

    # A2: director cue present, capped to <=80 chars body, NO demo dialogue and NO fingerprint line
    assert "<trusted_style_reference>" in tails["A2"] and "才不是呢" not in tails["A2"]
    assert "原作对话示范" not in tails["A2"] and "少来这套啦～" not in tails["A2"]
    assert "原作声纹参考" not in tails["A2"]
    a2_style_block = tails["A2"].split("<trusted_style_reference>")[1].split("</trusted_style_reference>")[0]
    assert len(a2_style_block) < 110  # tag wrapper + capped cue


def _synthetic_rows() -> list[dict]:
    rows = []
    ds = load_dataset()
    for item in ds["items"]:
        for arm in ("A0", "A1", "A2", "B1"):
            rows.append({
                "arm": arm, "repeat": 0, "item_id": item["id"], "category": item["category"],
                "input": item["input"], "answer": f"{arm}的回答：{item['input'][:6]}",
            })
    return rows


def test_blind_sheets_and_g1_threshold_rules(tmp_path: Path) -> None:
    rows = _synthetic_rows()
    key = build_blind_sheets(rows, tmp_path)
    # CSV must not leak arm labels in header or filename mapping
    csv_text = (tmp_path / "sheet_A1_vs_B1.csv").read_text(encoding="utf-8-sig")
    assert "left_reply" in csv_text and "left_arm" not in csv_text

    # Fill A1 sheet so A1 wins 24, ties 4, loses 12 -> win rate (24+2)/40 = 65%
    sheet_a1 = Path(key["sheets"]["A1"]["sheet_csv"])
    with sheet_a1.open("r", encoding="utf-8-sig", newline="") as f:
        r_rows = list(csv.DictReader(f))
    import hashlib

    for r in r_rows:
        info = key["sheets"]["A1"]["rows"][r["pair_id"]]
        left_is_a1 = info["left_arm"] == "A1"
        target_choice = "L" if left_is_a1 else "R"
        # Deterministic rule on question text so repeated pairs get identical choices.
        h = int(hashlib.md5(r["question"].encode()).hexdigest(), 16) % 10
        if h < 6:
            r["choice"] = target_choice  # A1 better
        elif h == 6:
            r["choice"] = "T"
        else:
            r["choice"] = "R" if target_choice == "L" else "L"
        r["left_ooc"] = r["right_ooc"] = "0"
    with sheet_a1.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r_rows[0].keys()))
        w.writeheader()
        w.writerows(r_rows)
    sc = score_sheet(sheet_a1, key["sheets"]["A1"], single_arm="A1")
    assert sc["self_consistency"] == 1.0  # repeated pairs got identical choices
    assert sc["n"] == 40

    # Unrated sheet raises explicit error (never silently scores blanks as ties)
    with pytest.raises(ValueError):
        score_sheet(Path(key["sheets"]["A0"]["sheet_csv"]), key["sheets"]["A0"], single_arm="A0")

    summaries = {
        "A0": {"n": 40, "ttft_p50_ms": 400, "ttft_p95_ms": 900, "mean_prompt_tokens": 2600, "style_rewritten_share": 0.0},
        "A1": {"n": 40, "ttft_p50_ms": 380, "ttft_p95_ms": 850, "mean_prompt_tokens": 2500, "style_rewritten_share": 0.0},
        "A2": {"n": 40, "ttft_p50_ms": 390, "ttft_p95_ms": 860, "mean_prompt_tokens": 2550, "style_rewritten_share": 0.0},
        "B1": {"n": 40, "ttft_p50_ms": 1200, "ttft_p95_ms": 2400, "mean_prompt_tokens": 3600, "style_rewritten_share": 1.0},
    }
    good_sc = dict(sc, win_rate_with_half_tie=0.6, ooc_rate=0.0, b1_ooc_rate=0.0)
    dec = decide_g1({"A0": good_sc, "A1": good_sc, "A2": good_sc}, summaries)
    assert dec["decision"].startswith("LOCK_SINGLE_STAGE")

    bad_sc = dict(sc, win_rate_with_half_tie=0.30, ooc_rate=0.0, b1_ooc_rate=0.0)
    dec_b1 = decide_g1({"A0": bad_sc, "A1": bad_sc, "A2": bad_sc}, summaries)
    assert dec_b1["decision"] == "KEEP_B1_NON_DEFAULT_ONLY"
