"""Validate frozen builds, engine long runs, compatibility, rollback and independent judging."""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from backend.adapters.asset_loader import FileSystemAssetProvider
from pydantic import Field

from evals.eval_gates import has_internal_markup, provider_family
from evals.input_fingerprint import code_tree_hash, fingerprints
from evals.v4_c2c_cases import ROOT
from evals.v4_human import ENGINEERING, JUDGED, Study
from evals.v4_metrics import Sample, Strict, Trial
from evals.voice_pairs import fingerprint


def current_build() -> str:
    return fingerprint({"code": code_tree_hash(ROOT), "inputs": fingerprints(ROOT)})


def minimal_compatibility() -> dict[str, Any]:
    """Load a truly three-file pack in isolation without starting an app or an API client."""
    cid = "arimura_mao"
    with TemporaryDirectory(prefix="v4-minimal-") as folder:
        directory = Path(folder)
        pack = Path("characters") / cid
        (directory / pack).mkdir(parents=True)
        for name in ("initial_state.json", "character_card.json", "lorebook.json"):
            shutil.copyfile(ROOT / pack / name, directory / pack / name)
        for name, ext in (("configs", "*.yaml"), ("prompts", "*.md")):
            (directory / name).mkdir()
            for path in (ROOT / name).glob(ext):
                shutil.copyfile(path, directory / name / path.name)
        provider = FileSystemAssetProvider(directory)
        valid = bool(
            len(provider.list_characters()) == 1 and provider.get_character_card(cid).id == cid
            and provider.get_lorebook(cid).entries and provider.get_initial_state(cid, "test").character_id == cid
            and not provider.get_voice_anchors(cid).pairs
        )
        return {"status": "pass" if valid else "fail", "core_files": len(list((directory / pack).iterdir()))}


class Judgment(Strict):
    subset: Literal["canon", "behavior"]
    scored_ids: list[str]
    expected: int = Field(gt=0)
    attempted: int = Field(gt=0)
    scored: int = Field(gt=0)
    errors: int = Field(ge=0)
    model: str


class Approval(Strict):
    reviewer: str
    evidence_file: str
    hash: str = Field(pattern="^[a-f0-9]{64}$")
    applicable: int = Field(gt=0)
    tested: int = Field(gt=0)
    failures: int = Field(ge=0)


class Rollback(Strict):
    stopped_ingress: bool
    drained_or_cancelled: bool
    retained_deduplication: bool
    reconciled_confirmed: bool
    applied_deletions_before_replay: bool
    verified_clean_restart: bool
    reset_static_cache: bool
    resumed_after_validation: bool
    media_resends: int = Field(ge=0)
    text_resends: int = Field(ge=0)
    operator: str
    incident: str
    prior_build: str
    scope: str
    regression_id: str
    restored_at: str


class Evidence(Strict):
    study_hash: str
    run_id: str
    candidate_build: str
    baseline_build: str
    machine: str
    currency: str
    live: Literal[True]
    injected_clients: Literal[False]
    gate_approvals: dict[str, Approval]
    performance: list[Sample]
    judges: list[Judgment]
    trials: list[Trial]
    rollback: Rollback
    improvements: str
    regressions: str
    missing_evidence: list[str]
    pilot_consent: Literal[True]


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def gate_approvals(folder: Path, study: Study, e: Evidence) -> dict[str, Any]:
    if (e.study_hash != study.digest or e.run_id != study.run_id or e.candidate_build != study.candidate_build
            or e.baseline_build != study.baseline_build or e.machine != study.machine or e.currency != study.currency):
        raise ValueError("Evidence does not match the registered study")
    if set(e.gate_approvals) != set(ENGINEERING):
        raise ValueError("Missing or extra engineering evidence scope")
    reports: dict[str, Any] = {}
    seen: set[Path] = set()
    for gate, record in e.gate_approvals.items():
        report = (folder / record.evidence_file).resolve()
        if not report.is_relative_to(folder.resolve()) or report.suffix != ".json" or report in seen:
            raise ValueError("Evidence must be a unique JSON file inside the study folder")
        seen.add(report)
        data = _read(report)
        if (fingerprint(data) != record.hash or data.get("candidate_build") != study.candidate_build
                or data.get("run_id") != study.run_id or data.get("gate") != gate):
            raise ValueError(f"Unbound or modified {gate} evidence")
        registered = study.gate_cases[gate]
        if (not isinstance(data.get("checks"), list) or len(data["checks"]) != record.applicable
                or record.applicable != len(registered)
                or not all(isinstance(item, dict) and isinstance(item.get("case_id"), str) for item in data["checks"])
                or {i["case_id"] for i in data["checks"]} != set(registered)):
            raise ValueError(f"Missing, duplicate or unregistered {gate} checks")
        all_pass = all(i.get("status") == "pass" for i in data["checks"])
        ok = record.tested == record.applicable and not record.failures and all_pass
        if gate == "G4":
            fault_report = _read(folder / "faults.json")
            ok = ok and fingerprint(fault_report) == data.get("faults_hash") and verify_faults(fault_report)
        if gate in {"full", "minimal"}:
            ok = ok and data.get("injected_clients") is False and data.get("model") == study.model
        reports[gate] = {"status": "pass" if ok else "fail", "n": record.applicable, "reviewer": record.reviewer}
    return reports


def verify_faults(report: dict[str, Any]) -> bool:
    """Synthetic coverage is a prerequisite, never proof of a real QQ acceptance."""
    from evals.run_v4_faults import cases

    rows = report.get("rows", [])
    if (report.get("scope") != "synthetic_component_replay" or report.get("attempts") != 1000
            or len(rows) != 1000 or report.get("passed") is not True):
        return False
    for row, case in zip(rows, cases(), strict=True):
        media = {"ok": "complete", "expired": "expired", "upload": "upload_failed",
                 "missing": "unknown"}.get(case.fault.split("_")[-1], "")
        if (any(row.get(k) != v for k, v in asdict(case).items()) or row.get("passed") is not True
                or row.get("actual") != case.expected or row.get("media") != media):
            return False
    return True


def rollback(study: Study, e: Evidence) -> dict[str, Any]:
    rb = e.rollback
    checks = [f for f, value in rb.model_dump().items() if value is False]
    if rb.media_resends or rb.text_resends or rb.prior_build != study.baseline_build:
        checks.append("unapproved_replay_or_build")
    return {"status": "fail" if checks else "pass", "issues": checks, "operator": rb.operator}


def judge_coverage(study: Study, e: Evidence) -> dict[str, Any]:
    if len(e.judges) != len(JUDGED) or {j.subset for j in e.judges} != set(JUDGED):
        raise ValueError("Independent judge missing an applicable subset")
    failed = []
    for j in e.judges:
        judge_family, actual_family = provider_family(j.model), provider_family(study.model)
        registered = study.judge_cases[j.subset]
        if (j.errors or j.expected != len(registered) or len(j.scored_ids) != j.scored
                or set(j.scored_ids) != set(registered)
                or j.expected != j.scored or j.scored != j.attempted or judge_family == actual_family
                or "unknown" in (actual_family, judge_family)):
            failed.append(j.subset)
    return {"status": "fail" if failed else "pass", "issues": failed}


def real_long_runs(folder: Path, study: Study) -> dict[str, Any]:
    suite = _read(ROOT / "evals/datasets/v3_chat.json")
    ids = set()
    results = []
    for i in range(4):
        rows = _read(folder / f"long-{i}.json")
        if not isinstance(rows, list) or len(rows) != len(suite["long"]) or len(rows) != 80:
            raise ValueError(f"Long run {i} must contain exactly 80 turns")
        for n, row in enumerate(rows, 1):
            if (row.get("i") != n or row.get("q") != suite["long"][n - 1] or row.get("scripted") is not False
                    or row.get("drained") is not (i == 0 or n == 1 or n % 4 == 0)
                    or row.get("markup") is not False or not row.get("answer") or has_internal_markup(row["answer"])
                    or row.get("ttft") is None or row.get("failed") != 0):
                raise ValueError(f"Long run {i}, turn {n}: wrong fixture, fake, missing or invalid response")
        checks = suite["long_checks"]
        missed = [n for n, pattern in checks.items() if not re.search(pattern, rows[int(n) - 1]["answer"])]
        result = rows[-1]["long_verification"]
        windows = result.get("evicted_windows", [])
        uid = result.get("execution_id")
        if (not uid or uid in ids or result.get("candidate_build") != study.candidate_build
                or result.get("model") != study.model or result.get("eligible_for_live_acceptance") is not True
                or result.get("scripted") is not False or result.get("reopened_matches") is not True
                or result.get("settled_turns") != 80 or result.get("async_completed") != 80
                or result.get("async_failed") != 0 or result.get("skipped_drains") != (59 if i else 0)
                or len(windows) < 5 or sorted(set(windows)) != windows or len(checks) != 9 or missed
                or result.get("failures") != [] or result.get("missed_checkpoints") != []):
            raise ValueError(f"Insufficient or repeated long-run evidence: {i}")
        ids.add(uid)
        results.append({"evictions": len(windows), "checks": len(checks), "peak": result["peak_unsettled_analysis"]})
    return {"status": "pass", "runs": results}
