#!/usr/bin/env python3
"""Layered Eval runner scaffold for anime-character-agent.

Modes:
  - scaffold (default): validate JSONL datasets against evals/schemas/*.json,
    check unique IDs, check RAG corpus referential integrity, and print matrix stats.
  - offline / live: reserved for Phase 1-4 runtime wiring (exits 2 while backend/engine/ is absent).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
EVALS_DIR = ROOT / "evals"
SCHEMAS_DIR = EVALS_DIR / "schemas"
DATASETS_DIR = EVALS_DIR / "datasets"
BACKEND_ENGINE_DIR = ROOT / "backend" / "engine"

SCAFFOLD_TAG = "scaffold_example"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    layer: str
    dataset_file: str
    schema_file: str
    id_field: str


DATASET_SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec("hard_gates", "a", "hard_gates.jsonl", "hard_gate_case.schema.json", "id"),
    DatasetSpec("rag_corpus", "a", "rag_corpus.jsonl", "rag_corpus_doc.schema.json", "doc_id"),
    DatasetSpec("rag_retrieval", "a", "rag_retrieval.jsonl", "rag_retrieval_case.schema.json", "id"),
    DatasetSpec("golden_behavior", "b", "golden_behavior.jsonl", "behavior_case.schema.json", "id"),
)


def _configure_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def load_schema(schema_path: Path) -> Draft202012Validator:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def load_jsonl(path: Path) -> tuple[list[tuple[int, dict[str, Any]]], list[str]]:
    records: list[tuple[int, dict[str, Any]]] = []
    errors: list[str] = []
    if not path.exists():
        return records, [f"Missing dataset file: {path.relative_to(ROOT)}"]

    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            errors.append(f"{path.name}:{line_no}: invalid JSON: {exc.msg}")
            continue
        if not isinstance(obj, dict):
            errors.append(f"{path.name}:{line_no}: expected JSON object")
            continue
        records.append((line_no, obj))
    return records, errors


def _selected_specs(layer: str) -> list[DatasetSpec]:
    if layer == "all":
        return list(DATASET_SPECS)
    # rag_corpus is required for Layer A integrity checks
    return [spec for spec in DATASET_SPECS if spec.layer == layer]


def run_scaffold(layer: str) -> int:
    specs = _selected_specs(layer)
    all_errors: list[str] = []
    loaded: dict[str, list[dict[str, Any]]] = {}
    summary_rows: list[str] = []

    for spec in specs:
        schema_path = SCHEMAS_DIR / spec.schema_file
        dataset_path = DATASETS_DIR / spec.dataset_file
        if not schema_path.exists():
            all_errors.append(f"Missing schema file: {schema_path.relative_to(ROOT)}")
            continue

        validator = load_schema(schema_path)
        records, parse_errors = load_jsonl(dataset_path)
        all_errors.extend(parse_errors)

        seen_ids: dict[str, int] = {}
        valid_docs: list[dict[str, Any]] = []
        scaffold_count = 0
        real_count = 0
        langs: Counter[str] = Counter()
        chars: Counter[str] = Counter()

        for line_no, obj in records:
            errs = sorted(validator.iter_errors(obj), key=lambda e: list(e.path))
            if errs:
                for err in errs:
                    loc = ".".join(str(p) for p in err.path) or "<root>"
                    all_errors.append(f"{dataset_path.name}:{line_no}: [{loc}] {err.message}")
                continue

            item_id = str(obj[spec.id_field])
            if item_id in seen_ids:
                all_errors.append(
                    f"{dataset_path.name}:{line_no}: duplicate {spec.id_field} '{item_id}' "
                    f"(first seen on line {seen_ids[item_id]})"
                )
            else:
                seen_ids[item_id] = line_no

            valid_docs.append(obj)
            tags = obj.get("tags", [])
            if SCAFFOLD_TAG in tags:
                scaffold_count += 1
            else:
                real_count += 1
            if "language" in obj:
                langs[str(obj["language"])] += 1
            if "character_id" in obj:
                chars[str(obj["character_id"])] += 1

        loaded[spec.name] = valid_docs
        lang_str = ", ".join(f"{k}:{v}" for k, v in sorted(langs.items())) or "-"
        char_str = ", ".join(f"{k}:{v}" for k, v in sorted(chars.items())) or "-"
        summary_rows.append(
            f"| {spec.layer.upper()} | `{spec.dataset_file}` | {len(valid_docs)} "
            f"| {real_count} | {scaffold_count} | {lang_str} | {char_str} |"
        )

    # Referential integrity check: rag_retrieval.expected_doc_ids must exist in rag_corpus
    if "rag_corpus" in loaded and "rag_retrieval" in loaded:
        corpus_ids = {str(doc["doc_id"]) for doc in loaded["rag_corpus"]}
        for query in loaded["rag_retrieval"]:
            qid = query["id"]
            for doc_id in query.get("expected_doc_ids", []):
                if doc_id not in corpus_ids:
                    all_errors.append(
                        f"rag_retrieval.jsonl ({qid}): expected_doc_id '{doc_id}' not found in rag_corpus.jsonl"
                    )

    print("### Eval Scaffold Summary")
    print("| Layer | Dataset | Valid | Real | Scaffold | Languages | Characters |")
    print("| :--- | :--- | ---: | ---: | ---: | :--- | :--- |")
    for row in summary_rows:
        print(row)

    if all_errors:
        print("\nErrors:", file=sys.stderr)
        for err in all_errors:
            print(f"- {err}", file=sys.stderr)
        return 1
    return 0


def run_runtime(layer: str, mode: str) -> int:
    has_engine = BACKEND_ENGINE_DIR.exists() and any(BACKEND_ENGINE_DIR.rglob("*.py"))
    if not has_engine:
        print(
            f"Eval mode '{mode}' (layer={layer}) is not available yet: "
            "backend/engine/ has no Python implementation (planned for Phases 1-4). "
            "Use --mode scaffold to validate datasets and schemas.",
            file=sys.stderr,
        )
        return 2
    print(
        f"Eval mode '{mode}' (layer={layer}) runtime hook is not wired yet. "
        "Wire backend/engine adapters before executing live or offline model evals.",
        file=sys.stderr,
    )
    return 2


def main() -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Layered Eval runner for anime-character-agent.")
    parser.add_argument(
        "--layer",
        choices=("a", "b", "all"),
        default="all",
        help="Eval layer to check/run (default: all).",
    )
    parser.add_argument(
        "--mode",
        choices=("scaffold", "offline", "live"),
        default="scaffold",
        help="scaffold validates JSONL schemas & links; offline/live require backend/engine/.",
    )
    args = parser.parse_args()

    if args.mode == "scaffold":
        return run_scaffold(args.layer)
    return run_runtime(args.layer, args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
