"""Only synthetic fixtures. No real approvals, human votes, charges or platform activity."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest
from evals.run_acceptance import main as acceptance
from evals.run_v4_faults import cases
from evals.run_v4_release import _read
from evals.v4_human import (
    ENGINEERING,
    GROUP,
    GROUP_SCORES,
    JUDGED,
    PRIVATE,
    SCORES,
    Pair,
    Responses,
    Scenario,
    Study,
    export,
    independent_check,
    score,
)
from evals.v4_metrics import Charge, PerformanceTask, Sample, Trial, performance, trial
from evals.v4_release_inputs import (
    Approval,
    Evidence,
    Judgment,
    gate_approvals,
    judge_coverage,
    minimal_compatibility,
    real_long_runs,
    verify_faults,
)
from evals.voice_pairs import fingerprint
from pydantic import ValidationError


@pytest.fixture(scope="module")
def study() -> Study:
    tasks = []
    for name, count in (("nonweb", 4), ("weather", 100), ("text_search", 100), ("short", 4)):
        for i in range(count):
            tasks.append(PerformanceTask.model_validate({
                "case_id": f"{name}_{i}", "fixture_hash": fingerprint([name, i]), "lane": name,
                "audience": "owner", "period": f"p{i % 3}", "cache": "hot", "image": False,
            }))
    scenarios = []
    for kind, topics, n in (("private", PRIVATE, 10), ("voice", ("open",), 30),
                            ("group", GROUP, 20), ("script", ("turn",), 3)):
        for topic in topics:
            for i in range(n):
                key = f"{kind}_{topic}_{i}"
                audience = {"private": "owner", "voice": "friend", "script": "all",
                            "group": "member" if i % 2 else "group_owner"}[kind]
                scenarios.append(Scenario.model_validate({
                    "case_id": key, "task": kind, "topic": topic, "audience": audience, "thread": key,
                    "intent": topic, "actor_alias": "tester", "checks": [2, 6] if kind == "script" else [],
                    "prompts": [fingerprint([key, j]) for j in range(8 if kind == "script" else 1)],
                }))
    return Study(run_id="synthetic", baseline_build="a" * 64, candidate_build="b" * 64,
                 model="fictional-model", custodian="keeper", retrieval_disclosure="fixture",
                 independent_author="author", approved_new_cases=True, machine="local", currency="CNY",
                 bypass_enabled=True, cases=scenarios, performance=tasks,
                 gate_cases={name: [name + "-1", name + "-2"] for name in ENGINEERING},
                 judge_cases={name: [name + "-1", name + "-2"] for name in JUDGED})


def _samples(study: Study) -> list[Sample]:
    charge = Charge(model="mock", purpose="generator", cache_hit=10, cache_miss=20, output=30,
                    token_cost=.4, image_cost=0, tool_cost=0, failed=False)
    rows = []
    for i, task in enumerate(study.performance):
        for label in (("A", "G") if not i % 2 else ("G", "A")):
            rows.append(Sample.model_validate({
                "case_id": task.case_id, "fixture_hash": task.fixture_hash, "arm": label,
                "cache": task.cache, "audience": task.audience, "period": task.period,
                "actual": task.lane if task.lane in {"weather", "text_search"} else "local",
                "status": "complete", "ttft_ms": 400 if label == "G" else 500, "prompt_tokens": 1400,
                "correct_target": True, "correction_ok": True, "critical_error": False,
                "source_found": True, "supported": True, "gave_next_step": False,
                "queue_ms": 20, "vision_ms": 0, "search_ms": 10, "generation_ms": 400, "send_ms": 100,
                "next_wait_ms": 0, "participation": "direct", "uploaded": False, "image_accepted": False,
                "charges": [charge],
            }))
    return rows


def test_fixed_denominator_tails_bypass_and_cost(study):
    rows = _samples(study)
    result = performance(study.performance, rows, bypass=True)
    assert result["status"] == "pass"
    assert result["metrics"]["all/G"]["cost_per_complete"] == pytest.approx(.4)
    with pytest.raises(ValueError, match="including failures"):
        performance(study.performance, rows[:-1], bypass=True)
    rows[1].actual = "weather"
    rows[1].ttft_ms = 2000
    result = performance(study.performance, rows, bypass=True)
    assert "hot" in result["failures"]
    assert result["metrics"]["nonweb/G"]["actual"]["weather"] == 1
    rows[1].ttft_ms = None
    assert performance(study.performance, rows, bypass=True)["status"] == "incomplete"
    rows[1].status = "failed"
    result = performance(study.performance, rows, bypass=True)
    assert result["status"] == "fail" and result["metrics"]["all/G"]["waste"] == .4
    rows = _samples(study)
    next(r for r in rows if r.case_id.startswith("short") and r.arm == "G").correction_ok = False
    assert "correction_ok" in performance(study.performance, rows, bypass=True)["failures"]
    rows[1].case_id = rows[3].case_id
    with pytest.raises(ValueError, match="order"):
        performance(study.performance, rows, bypass=True)


def test_no_score_with_missing_recovery_and_no_channel_pooling():
    rows = [
        Trial.model_validate({
            "case_id": f"s{i}", "participant_alias": f"participant_{i % 3}",
            "audience": "private" if i < 30 else ("member" if i % 3 else "group_owner"),
            "consent": True, "simulated": False, "expected": True, "delivery": "complete",
            "reason": "confirmed", "first_ms": 250, "last_ms": 400,
            "task": 2, "natural": 2, "wait": 1, "recovery": None, "critical_error": False,
            "reset": False, "had_failure": False,
        }) for i in range(60)
    ]
    assert trial(rows)["status"] == "pass"
    assert trial(rows)["experience"]["member"]["overall"] is None
    with pytest.raises(ValidationError):
        Trial.model_validate({**rows[0].model_dump(), "simulated": True})
    for i in range(2):
        rows[i] = Trial.model_validate({**rows[i].model_dump(), "reason": "timeout",
                                        "delivery": "partial", "last_ms": None,
                                        "recovery": 1, "had_failure": True})
    report = trial(rows)
    assert report["status"] == "fail" and report["experience"]["private"]["overall"] == pytest.approx(80)
    assert report["channels"]["group"]["complete"] == 30


def test_independent_overlap_and_script_inventory(study):
    assert independent_check(study)["independent_cases"] == 213
    assert len(study.questions()) == 234
    modified = study.model_copy(deep=True)
    modified.cases[0].prompts[0] = "这么一练，明天下楼梯可别扶着栏杆一步一步挪哦？"
    with pytest.raises(ValueError, match="overlap"):
        independent_check(modified)
    data = study.model_dump()
    data["cases"].pop()
    with pytest.raises(ValidationError):
        Study.model_validate(data)


def _answers(study: Study) -> Responses:
    pairs = []
    for pid, case in study.questions().items():
        length = case["check"] - 1
        pairs.append(Pair(case_id=pid, case_hash=case["case_hash"], a="左边还是右边？",
                          g="琴音说～这边♪", a_context=["左边还是右边？"] * length,
                          g_context=["琴音说～这边♪"] * length))
    return Responses(run_id=study.run_id, study_hash=study.digest, baseline_build=study.baseline_build,
                     candidate_build=study.candidate_build, actual_model=study.model,
                     injected_clients=False, pairs=pairs)


@pytest.mark.parametrize("missing", ["", "script", "group"])
def test_export_import_rejects_stale_modified_and_duplicates(study, missing):
    answers = _answers(study)
    if missing:
        for pair in answers.pairs:
            if pair.case_id.startswith(missing + "_"):
                pair.a = pair.g = None
    wrong = answers.model_copy(update={"candidate_build": "e" * 64})
    with pytest.raises(ValueError, match="Wrong builds"):
        export(study, wrong)
    sheet, key = export(study, answers)
    for row in sheet["tickets"]:
        identity = key["mapping"][row["ticket"]]
        task = row["task"]
        assert "reverse" not in row and "second" not in row and "id" not in row
        if task == "anonymous":
            assert "琴音" not in str(row) and "♪" not in str(row)
        fields = () if task == "voice" else (GROUP_SCORES if task == "group" else SCORES)
        rating = {k: 2 for k in fields}
        good = "left" if identity["reverse"] else "right"
        if task == "voice":
            good = "mao" if identity["reverse"] else "kotone"
        row["vote"] = {"human": True, "reviewer": f"{task}-{identity['second']}",
                       "choice": good, "left": rating, "right": rating, "critical_error": False}
    def evaluate():
        return score(study, answers, sheet, key, key_hash=sheet["key_hash"])

    report = evaluate()
    if missing:
        assert report["status"] == "incomplete"
        assert len(report["missing"]) == report["tasks"][missing]["n"]
        return
    assert report["status"] == "pass"
    assert report["tasks"]["private"]["n"] == 60 and report["tasks"]["voice"]["n"] == 30
    assert report["tasks"]["script"]["n"] == 24 and report["tasks"]["group"]["n"] == 120
    assert report["tasks"]["private"]["repeated"] == 12
    first = sheet["tickets"][0]
    first["vote"]["critical_error"] = True
    assert evaluate()["status"] == "fail"
    sheet["tickets"].append(first)
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate()
    sheet["tickets"].pop()
    first["prompts"] = ["被替换的问题"]
    with pytest.raises(ValueError, match="Modified"):
        evaluate()
    key["run_id"] = "other"
    with pytest.raises(ValueError, match="Wrong blind key"):
        evaluate()


@pytest.mark.parametrize("arm,index", [("a_context", 0), ("g_context", 1)])
def test_script_checkpoint_cannot_rewrite_earlier_dialogue(study, arm, index):
    answers = _answers(study)
    pair = next(p for p in answers.pairs if p.case_id.startswith("script_") and p.case_id.endswith(".6"))
    getattr(pair, arm)[index] = "改过的对话"
    with pytest.raises(ValueError, match="script prefix"):
        export(study, answers)


@pytest.mark.parametrize("field", ["gate_cases", "judge_cases"])
def test_no_empty_or_duplicate_evidence_registration(study, field):
    data = study.model_dump()
    key = next(iter(data[field]))
    for ids in ([], ["x", "x"], ["   "]):
        data[field][key] = ids
        with pytest.raises(ValidationError):
            Study.model_validate(data)


def test_judge_coverage_bound_to_registered_ids(study):
    evidence = Evidence.model_construct(judges=[
        Judgment.model_validate(dict(subset=key, expected=2, attempted=2, scored=2, errors=0,
                                     scored_ids=list(ids), model="qwen-test"))
        for key, ids in study.judge_cases.items()
    ])
    assert judge_coverage(study, evidence)["status"] == "pass"
    row = evidence.judges[0]
    for ids in (["canon-2", "canon-2"], ["canon-1", "new"], ["canon-1"]):
        row.expected = row.attempted = row.scored = len(ids)
        row.scored_ids = ids
        assert judge_coverage(study, evidence)["status"] == "fail"


@pytest.mark.parametrize("ids", [["G0-1"], ["G0-1", "wrong"], ["G0-1", "G0-1"]])
def test_signed_report_cannot_shrink_or_substitute_case_list(tmp_path, study, ids):
    data = dict(gate="G0", candidate_build=study.candidate_build, run_id=study.run_id,
                checks=[{"case_id": key, "status": "pass"} for key in ids])
    (tmp_path / "g0.json").write_text(json.dumps(data), encoding="utf8")
    record = Approval(reviewer="r", evidence_file="g0.json", hash=fingerprint(data),
                      applicable=len(ids), tested=len(ids), failures=0)
    evidence = Evidence.model_construct(
        study_hash=study.digest, run_id=study.run_id, candidate_build=study.candidate_build,
        baseline_build=study.baseline_build, machine=study.machine, currency=study.currency,
        gate_approvals={gate: record for gate in ENGINEERING},
    )
    with pytest.raises(ValueError, match="unregistered G0"):
        gate_approvals(tmp_path, study, evidence)


def test_g4_rejects_status_only_and_wrong_injection():
    assert not verify_faults({"attempts": 1000, "passed": True})
    rows = []
    for case in cases():
        media = {"ok": "complete", "expired": "expired", "upload": "upload_failed",
                 "missing": "unknown"}.get(case.fault.split("_")[-1], "")
        rows.append({**asdict(case), "passed": True, "actual": case.expected, "media": media})
    report = {"scope": "synthetic_component_replay", "attempts": 1000, "passed": True, "rows": rows}
    assert verify_faults(report)
    rows[0]["actual"] = "unknown"
    assert not verify_faults(report)


def test_incomplete_local_release_never_authorizes(tmp_path: Path, study: Study):
    assert minimal_compatibility() == {"status": "pass", "core_files": 3}
    assert acceptance(["--v4-release", str(tmp_path)]) == 4
    path = tmp_path / "long-0.json"
    path.write_text(json.dumps([{"scripted": True, "i": i + 1} for i in range(80)]))
    with pytest.raises(ValueError, match="wrong fixture"):
        real_long_runs(tmp_path, study)
    path.write_text('{"status":"fail","status":"pass"}')
    with pytest.raises(ValueError, match="Duplicate"):
        _read(path)
