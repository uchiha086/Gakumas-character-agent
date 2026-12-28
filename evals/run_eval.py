#!/usr/bin/env python3
"""Layered Eval runner scaffold for anime-character-agent.

Modes:
  - scaffold (default): validate JSONL datasets against evals/schemas/*.json,
    check unique IDs, check RAG corpus referential integrity, and print matrix stats.
  - offline / live: reserved for Phase 1-4 runtime wiring (exits 2 while backend/engine/ is absent).
"""

from __future__ import annotations

import argparse
import asyncio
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

BLIND_DATASET_SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec("blind_hard_gates", "a", "blind/hard_gates_blind.jsonl", "hard_gate_case.schema.json", "id"),
    DatasetSpec("blind_rag_corpus", "a", "blind/rag_corpus_blind.jsonl", "rag_corpus_doc.schema.json", "doc_id"),
    DatasetSpec("blind_rag_retrieval", "a", "blind/rag_retrieval_blind.jsonl", "rag_retrieval_case.schema.json", "id"),
    DatasetSpec("blind_golden_behavior", "b", "blind/golden_behavior_blind.jsonl", "behavior_case.schema.json", "id"),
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


def _validate_spec_group(
    specs: list[DatasetSpec],
    *,
    global_seen_ids: dict[str, tuple[str, int]],
    loaded: dict[str, list[dict[str, Any]]],
    all_errors: list[str],
) -> list[str]:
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
                    all_errors.append(f"{spec.dataset_file}:{line_no}: [{loc}] {err.message}")
                continue

            item_id = str(obj[spec.id_field])
            if item_id in global_seen_ids:
                first_file, first_line = global_seen_ids[item_id]
                all_errors.append(
                    f"{spec.dataset_file}:{line_no}: duplicate {spec.id_field} '{item_id}' "
                    f"(first seen in {first_file}:{first_line})"
                )
            else:
                global_seen_ids[item_id] = (spec.dataset_file, line_no)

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
    return summary_rows


def run_scaffold(layer: str) -> int:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from evals.behavior_fixture import validate_case

    specs = _selected_specs(layer)
    blind_specs = [
        spec
        for spec in BLIND_DATASET_SPECS
        if (layer == "all" or spec.layer == layer) and (DATASETS_DIR / spec.dataset_file).exists()
    ]
    all_errors: list[str] = []
    loaded: dict[str, list[dict[str, Any]]] = {}
    global_seen_ids: dict[str, tuple[str, int]] = {}

    summary_rows = _validate_spec_group(
        specs,
        global_seen_ids=global_seen_ids,
        loaded=loaded,
        all_errors=all_errors,
    )
    blind_rows = _validate_spec_group(
        blind_specs,
        global_seen_ids=global_seen_ids,
        loaded=loaded,
        all_errors=all_errors,
    )

    for spec in [*specs, *blind_specs]:
        if spec.layer == "b":
            for case in loaded.get(spec.name, []):
                try:
                    validate_case(case)
                except ValueError as exc:
                    all_errors.append(f"{spec.dataset_file} [{case['id']}] {exc}")

    # Referential integrity check: core & blind rag_retrieval -> rag_corpus
    for corpus_key, ret_key, label in (
        ("rag_corpus", "rag_retrieval", "rag_retrieval.jsonl"),
        ("blind_rag_corpus", "blind_rag_retrieval", "blind/rag_retrieval_blind.jsonl"),
    ):
        if corpus_key in loaded and ret_key in loaded:
            corpus_ids = {str(doc["doc_id"]) for doc in loaded[corpus_key]}
            for query in loaded[ret_key]:
                qid = query["id"]
                for doc_id in query.get("expected_doc_ids", []):
                    if doc_id not in corpus_ids:
                        all_errors.append(
                            f"{label} ({qid}): expected_doc_id '{doc_id}' not found in {corpus_key}"
                        )

    print("### Eval Scaffold Summary")
    print("| Layer | Dataset | Valid | Real | Scaffold | Languages | Characters |")
    print("| :--- | :--- | ---: | ---: | ---: | :--- | :--- |")
    for row in summary_rows:
        print(row)

    if blind_rows:
        print("\n### Legacy Blind Merged (legacy_blind_merged) Scaffold Summary")
        print("| Layer | Dataset | Valid | Real | Scaffold | Languages | Characters |")
        print("| :--- | :--- | ---: | ---: | ---: | :--- | :--- |")
        for row in blind_rows:
            print(row)

    if all_errors:
        print("\nErrors:", file=sys.stderr)
        for err in all_errors:
            print(f"- {err}", file=sys.stderr)
        return 1
    return 0


def run_runtime(args: argparse.Namespace) -> int:
    has_engine = BACKEND_ENGINE_DIR.exists() and any(BACKEND_ENGINE_DIR.rglob("*.py"))
    if not has_engine:
        print(
            f"Eval mode '{args.mode}' (layer={args.layer}) is not available yet: "
            "backend/engine/ has no Python implementation.",
            file=sys.stderr,
        )
        return 2

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    if args.mode == "offline":
        from evals.runner_offline import run_offline

        return asyncio.run(
            run_offline(
                suite=args.suite, out_dir=args.out_dir, require_rag=args.require_rag,
                layer=args.layer,
            )
        )

    from evals.runner_live import run_live

    tags = {t.strip() for t in args.tags.split(",") if t.strip()} if args.tags else set()
    return asyncio.run(
        run_live(
            suite=args.suite,
            preset=args.preset,
            category=args.category,
            tags=tags,
            limit=args.limit,
            concurrency=args.concurrency,
            resume_path=args.resume,
            no_judge=args.no_judge,
            judge_model=args.judge_model,
            judge_base_url=args.judge_base_url,
            judge_api_key_env=args.judge_api_key_env,
            out_dir=args.out_dir,
            layer=args.layer,
            allow_same_family_judge=args.allow_same_family_judge,
            require_independent_judge=args.require_independent_judge,
        )
    )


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
        help="scaffold validates JSONL schemas & links; offline/live execute real evaluators.",
    )
    parser.add_argument(
        "--require-rag",
        action="store_true",
        help="Offline mode: FAIL (exit 3) instead of SKIP when local BGE model files are missing.",
    )
    parser.add_argument(
        "--suite",
        choices=("core", "blind", "all"),
        default="core",
        help="Eval suite selection for offline/live runs.",
    )
    parser.add_argument(
        "--preset",
        choices=("p4_dev_stratified", "all"),
        default="p4_dev_stratified",
        help="Case selection preset for Layer B live runs.",
    )
    parser.add_argument("--category", default=None, help="Filter live cases by category.")
    parser.add_argument("--tags", default="", help="Comma-separated tag filter for live runs.")
    parser.add_argument("--limit", type=int, default=None, help="Max cases for live runs.")
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel sessions for live runs.")
    parser.add_argument("--resume", type=Path, default=None, help="Resume live run from JSONL checkpoint.")
    parser.add_argument("--no-judge", action="store_true", help="Skip judge in live runs.")
    parser.add_argument("--judge-model", default=None, help="Override judge model (e.g. non-DeepSeek).")
    parser.add_argument("--allow-same-family-judge", action="store_true",
                        help="Acknowledge same-family judge watermark (still watermarked self_family_judge).")
    parser.add_argument("--require-independent-judge", action="store_true",
                        help="Exit non-zero if judge is same provider family as dialogue model.")
    parser.add_argument("--judge-base-url", default=None, help="Override OpenAI-compatible judge base URL.")
    parser.add_argument("--judge-api-key-env", default=None, help="Env var holding judge API key.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "eval_runs")
    args = parser.parse_args()

    if args.mode == "scaffold":
        return run_scaffold(args.layer)
    return run_runtime(args)


if __name__ == "__main__":
    raise SystemExit(main())
