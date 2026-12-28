"""Local v4 evidence registration and validation. No service, API or deployment calls.

python -m evals.run_v4_release build
python -m evals.run_v4_release schema
python -m evals.run_v4_release seal|export|score|check DIRECTORY
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider
from pydantic import ValidationError

from evals.v4_c2c_cases import ROOT
from evals.v4_human import Responses, Study, Vote, export, independent_check, score
from evals.v4_metrics import performance, trial
from evals.v4_release_inputs import (
    Evidence,
    current_build,
    gate_approvals,
    judge_coverage,
    minimal_compatibility,
    real_long_runs,
    rollback,
)


def _save(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(document, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return values


def validate_study(study: Study) -> None:
    if study.candidate_build != current_build():
        raise ValueError("Current checkout differs from the sealed candidate build")
    cfg = FileSystemAssetProvider(ROOT).get_config().pipeline
    if (study.model != cfg.models.dialogue_generator
            or study.bypass_enabled != cfg.understanding.short_chat_bypass):
        raise ValueError("Current model or short-chat policy differs from the sealed configuration")


def execute(stage: str, folder: Path) -> dict[str, Any]:
    if stage == "build":
        return {"candidate_build": current_build(), "minimal_compatibility": minimal_compatibility(),
                "status": "incomplete", "reason": "Build identity only. No release evidence evaluated."}
    if stage == "schema":
        return {model.__name__: model.model_json_schema() for model in (Study, Responses, Vote, Evidence)}
    study = Study.model_validate(_read(folder / "study.json"))
    validate_study(study)
    if stage == "seal":
        overlap = independent_check(study)
        result = {"run_id": study.run_id, "study_hash": study.digest, "status": "incomplete",
                  "sealed_at": datetime.now(UTC).isoformat(), "overlap": overlap,
                  "questions": study.questions(), "candidate_build": study.candidate_build,
                  "baseline_build": study.baseline_build}
        _save(folder / "private/lock.json", result)
        return {key: value for key, value in result.items() if key != "questions"}
    lock = _read(folder / "private/lock.json")
    if (lock["study_hash"] != study.digest or lock["run_id"] != study.run_id
            or lock["questions"] != study.questions() or lock["overlap"] != independent_check(study)):
        raise ValueError("Sealed study changed")
    responses = Responses.model_validate(_read(folder / "responses.json"))
    if stage == "export":
        ballot, key = export(study, responses)
        _save(folder / "private/key.json", key)
        _save(folder / "blind.json", ballot)
        return {"run_id": study.run_id, "tickets": len(ballot["tickets"]), "status": "incomplete"}
    blank = _read(folder / "blind.json")
    if any(v["vote"] is not None for v in blank["tickets"]):
        raise ValueError("The frozen blank ballot must be kept separate from ratings")
    human = score(study, responses, _read(folder / "ratings.json"), _read(folder / "private/key.json"),
                  key_hash=blank["key_hash"])
    if stage == "score":
        return human
    if stage != "check":
        raise ValueError("Unknown registration stage")
    evidence = Evidence.model_validate(_read(folder / "evidence.json"))
    gates = gate_approvals(folder, study, evidence)
    gates.update({
        "G5": performance(study.performance, evidence.performance, bypass=study.bypass_enabled),
        "G6": human,
        "G6_judge": judge_coverage(study, evidence),
        "G6_three_files": minimal_compatibility(),
        "G6_long": real_long_runs(folder, study),
        "G7": trial(evidence.trials),
        "G7_rollback": rollback(study, evidence),
    })
    failures = [k for k, v in gates.items() if v["status"] == "fail"]
    missing = [k for k, v in gates.items() if v["status"] == "incomplete"] + evidence.missing_evidence
    return {"status": "fail" if failures else "incomplete" if missing else "pass",
            "run_id": study.run_id, "study_hash": study.digest, "baseline_build": study.baseline_build,
            "candidate_build": study.candidate_build, "gates": gates, "failures": failures, "missing": missing,
            "improvements": evidence.improvements, "regressions": evidence.regressions,
            "authorization_to_deploy": False}


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("stage", choices=["build", "schema", "seal", "export", "score", "check"])
    cli.add_argument("folder", nargs="?", type=Path)
    cli.add_argument("--out", type=Path, help="New file; never overwrite prior evidence")
    args = cli.parse_args(argv)
    if not args.folder and args.stage not in {"build", "schema"}:
        cli.error("A local study folder is required")
    try:
        result = execute(args.stage, args.folder or Path())
        if args.out:
            _save(args.out, result)
    except FileNotFoundError as exc:
        result = {"status": "incomplete", "missing": Path(exc.filename or "unknown").name}
    except ValidationError as exc:
        result = {"status": "fail", "validation": [
            {"field": list(issue["loc"]), "type": issue["type"]}
            for issue in exc.errors(include_input=False)[:10]
        ]}
    except (OSError, TypeError, ValueError, KeyError, IndexError, AttributeError) as exc:
        result = {"status": "fail", "error": type(exc).__name__,
                  "detail": str(exc)[:160] if type(exc) is ValueError else "Malformed or inaccessible evidence"}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    if result.get("status") == "fail":
        return 1
    if result.get("status") == "incomplete" and (
        args.stage in {"check", "score"} or result.get("missing")
    ):
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
