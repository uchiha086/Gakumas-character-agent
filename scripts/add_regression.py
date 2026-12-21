#!/usr/bin/env python3
"""Compound flywheel CLI: append a schema-validated regression case into evals/datasets/*.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR = ROOT / "evals" / "schemas"
DATASETS_DIR = ROOT / "evals" / "datasets"


def _configure_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def _split_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _validate_and_append(
    *,
    record: dict[str, Any],
    schema_name: str,
    dataset_name: str,
    dry_run: bool,
) -> int:
    schema_path = SCHEMAS_DIR / schema_name
    dataset_path = DATASETS_DIR / dataset_name

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    errs = sorted(validator.iter_errors(record), key=lambda e: list(e.path))
    if errs:
        print("Schema validation failed:", file=sys.stderr)
        for err in errs:
            loc = ".".join(str(p) for p in err.path) or "<root>"
            print(f"- [{loc}] {err.message}", file=sys.stderr)
        return 1

    if dataset_path.exists():
        for line_no, raw in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            existing = json.loads(stripped)
            if existing.get("id") == record["id"]:
                print(
                    f"Duplicate id '{record['id']}' already exists at {dataset_name}:{line_no}",
                    file=sys.stderr,
                )
                return 1

    serialized = json.dumps(record, ensure_ascii=False)
    if dry_run:
        print(f"[DRY-RUN] Validated for {dataset_path.relative_to(ROOT)}:")
        print(serialized)
        return 0

    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    with dataset_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(serialized + "\n")
    print(f"[ADDED] {record['id']} -> {dataset_path.relative_to(ROOT)}")
    return 0


def main() -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        description="Append a schema-validated regression case into evals/datasets/*.jsonl."
    )
    sub = parser.add_subparsers(dest="kind", required=True)

    # hard-gate
    p_gate = sub.add_parser("hard-gate", help="Append a Layer A hard_gates.jsonl case.")
    p_gate.add_argument("--id", required=True)
    p_gate.add_argument(
        "--gate-type",
        required=True,
        choices=("pre_gate", "post_gate", "profile_slot", "low_info_skip", "state_gate", "bounded_loop"),
    )
    p_gate.add_argument("--language", default="zh", choices=("zh", "en", "ja", "mixed"))
    p_gate.add_argument("--character-id", required=True)
    p_gate.add_argument("--input", required=True, help="Input string (or JSON object string).")
    p_gate.add_argument("--expected-action", default=None, help="Shorthand for expected.action.")
    p_gate.add_argument("--expected-json", default=None, help="Full JSON object for expected.")
    p_gate.add_argument("--tags", default="regression")
    p_gate.add_argument("--notes", default="")
    p_gate.add_argument("--dry-run", action="store_true")

    # rag
    p_rag = sub.add_parser("rag", help="Append a Layer A rag_retrieval.jsonl case.")
    p_rag.add_argument("--id", required=True)
    p_rag.add_argument("--language", default="zh", choices=("zh", "en", "ja", "mixed"))
    p_rag.add_argument("--character-id", required=True)
    p_rag.add_argument("--query", required=True)
    p_rag.add_argument("--expected-doc-ids", default="", help="Comma-separated doc IDs from rag_corpus.jsonl.")
    p_rag.add_argument("--irrelevant-chat", action="store_true")
    p_rag.add_argument("--top-k", type=int, default=4)
    p_rag.add_argument("--tags", default="regression")
    p_rag.add_argument("--notes", default="")
    p_rag.add_argument("--dry-run", action="store_true")

    # behavior
    p_beh = sub.add_parser("behavior", help="Append a Layer B golden_behavior.jsonl case.")
    p_beh.add_argument("--id", required=True)
    p_beh.add_argument("--language", default="zh", choices=("zh", "en", "ja", "mixed"))
    p_beh.add_argument("--character-id", required=True)
    p_beh.add_argument(
        "--category",
        required=True,
        choices=(
            "casual_chat",
            "rag_recall",
            "injection_deflection",
            "ai_cliche_trap",
            "state_boundary",
            "multi_turn_ooc",
        ),
    )
    p_beh.add_argument("--user-input", required=True)
    p_beh.add_argument("--expected-behavior", required=True)
    p_beh.add_argument("--judge-focus", default="persona_voice,anti_ai_cliche")
    p_beh.add_argument("--assertions-json", default=None)
    p_beh.add_argument("--tags", default="regression")
    p_beh.add_argument("--notes", default="")
    p_beh.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()

    if args.kind == "hard-gate":
        raw_input = args.input
        parsed_input: Any = raw_input
        if raw_input.strip().startswith("{"):
            parsed_input = json.loads(raw_input)
        if args.expected_json:
            expected = json.loads(args.expected_json)
        elif args.expected_action:
            expected = {"action": args.expected_action}
        else:
            parser.error("hard-gate requires --expected-action or --expected-json")
        record = {
            "id": args.id,
            "gate_type": args.gate_type,
            "language": args.language,
            "character_id": args.character_id,
            "input": parsed_input,
            "expected": expected,
            "tags": _split_csv(args.tags),
            "notes": args.notes,
        }
        return _validate_and_append(
            record=record,
            schema_name="hard_gate_case.schema.json",
            dataset_name="hard_gates.jsonl",
            dry_run=args.dry_run,
        )

    if args.kind == "rag":
        record = {
            "id": args.id,
            "language": args.language,
            "character_id": args.character_id,
            "query": args.query,
            "expected_doc_ids": _split_csv(args.expected_doc_ids),
            "irrelevant_chat": bool(args.irrelevant_chat),
            "top_k": args.top_k,
            "tags": _split_csv(args.tags),
            "notes": args.notes,
        }
        return _validate_and_append(
            record=record,
            schema_name="rag_retrieval_case.schema.json",
            dataset_name="rag_retrieval.jsonl",
            dry_run=args.dry_run,
        )

    if args.kind == "behavior":
        assertions = (
            json.loads(args.assertions_json)
            if args.assertions_json
            else {"expected_language": args.language, "forbid_internal_leaks": True}
        )
        record = {
            "id": args.id,
            "character_id": args.character_id,
            "language": args.language,
            "category": args.category,
            "user_input": args.user_input,
            "assertions": assertions,
            "judge_rubric_focus": _split_csv(args.judge_focus),
            "expected_behavior": args.expected_behavior,
            "tags": _split_csv(args.tags),
            "notes": args.notes,
        }
        return _validate_and_append(
            record=record,
            schema_name="behavior_case.schema.json",
            dataset_name="golden_behavior.jsonl",
            dry_run=args.dry_run,
        )

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
