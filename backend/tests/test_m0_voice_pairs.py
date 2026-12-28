import json
from pathlib import Path
from typing import Any

import pytest
from evals.run_voice_bench import write_blind_sheet


@pytest.mark.parametrize("bad", ["missing", "duplicate", "text", "empty", "history", "policy", "model", "inputs"])
def test_blind_pair_fails_before_writing_on_mismatch(tmp_path: Path, bad: str) -> None:
    question = {"id": "x", "question": "最近如何？", "answer": "挺好。", "history": [], "speaker_policy": {}}
    first = {"label": "A", "character_id": "test", "drift_items": [question],
             "input_hashes": {"prompts": "fixed"}, "pair_context": {"model": "same"}}
    second = {**first, "label": "B", "drift_items": [{**question, "answer": "这两天忙。"}]}
    if bad == "missing":
        second["drift_items"] = []
    elif bad == "duplicate":
        second["drift_items"] = [question, question]
    elif bad == "model":
        second["pair_context"] = {"model": "other"}
    elif bad == "inputs":
        second["input_hashes"] = {}
    else:
        second["drift_items"] = [{**question, {
            "text": "question", "empty": "answer", "history": "history", "policy": "speaker_policy"
        }[bad]: "" if bad == "empty" else "changed"}]
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for p, payload in ((a, first), (b, second)):
        p.write_text(json.dumps(payload), encoding="utf8")
    with pytest.raises(ValueError):
        write_blind_sheet(a, b, tmp_path)
    assert not list(tmp_path.glob("*.csv"))


@pytest.mark.asyncio
async def test_fake_llm_may_not_bypass_paid_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals import run_voice_bench

    seen: list[bool] = []

    def decline(est: object, *, yes: bool, purpose: str) -> bool:
        seen.append(yes)
        return False

    monkeypatch.setattr(run_voice_bench, "confirm_online_cost", decline)
    code, result = await run_voice_bench.run_live_bench(
        label="test", llm_client=object(), judge_model="paid", yes=False,
    )
    assert code == 2 and result == {"error": "cost_not_confirmed"} and seen == [False]


def test_predeclared_vote_key_cases_and_missing_votes(tmp_path: Path) -> None:
    import csv

    from evals.voice_pairs import case_manifest, export_pairs, score_pairs
    items = [{"id": f"t{i}", "question": f"问题 {i}", "answer": "旧"} for i in range(3)]
    a: dict[str, Any] = {"label": "A", "character_id": "cid", "drift_items": items,
         "input_hashes": {"prompts": "frozen"},
         "pair_context": {"model": "test", "sampling": "default", "build": "git",
                          "manifest": case_manifest(items)}}
    b = {**a, "label": "B", "drift_items": [{**x, "answer": "新"} for x in items]}
    ballot, key = export_pairs(a, b, tmp_path)
    with pytest.raises(ValueError, match="Missing"):
        score_pairs(ballot, key, a, b)
    rows = list(csv.reader(ballot.read_text(encoding="utf-8-sig").splitlines()))
    rows[1][-1] = "L" if rows[1][2] == "新" else "R"
    rows[2][-1] = "Tie"
    rows[3][-1] = "Neither"
    with ballot.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows(rows)
    result = score_pairs(ballot, key, a, b)
    assert result["preference"] == 0.5 and result["n"] == 3
    changed_context = {**a["pair_context"], "build": "new"}
    with pytest.raises(ValueError, match="changed"):
        score_pairs(ballot, key, {**a, "pair_context": changed_context}, {**b, "pair_context": changed_context})
    rows[1][2] = "偷换回答"
    with ballot.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows(rows)
    with pytest.raises(ValueError, match="changed"):
        score_pairs(ballot, key, a, b)
