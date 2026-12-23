#!/usr/bin/env python3
"""Deterministic offline evaluation for shared world canon retrieval + epistemic boundaries.

Usage:
  python evals/world_canon_eval.py
  python evals/world_canon_eval.py --character-id fujita_kotone
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.adapters.asset_loader import FileSystemAssetProvider  # noqa: E402
from backend.engine.layer2_context_rag.world_canon_retriever import (  # noqa: E402
    WorldCanonRetriever,
)
from backend.engine.shared.models import WorldCanonSelection  # noqa: E402

DEFAULT_DATASET = ROOT / "evals" / "datasets" / "world_canon_retrieval.jsonl"


class WorldEvalCase(BaseModel):
    id: str
    character_id: str = "fujita_kotone"
    query: str
    any_fact_entities: list[str] = Field(default_factory=list)
    all_fact_entities: list[str] = Field(default_factory=list)
    forbid_fact_entities: list[str] = Field(default_factory=list)
    forbid_layers: list[str] = Field(default_factory=list)
    forbid_continuities: list[str] = Field(default_factory=list)
    expect_continuity_present: list[str] = Field(default_factory=list)
    expect_context_entities: list[str] = Field(default_factory=list)
    expect_empty: bool = False


def evaluate_selection(case: WorldEvalCase, sel: WorldCanonSelection) -> list[str]:
    errors: list[str] = []
    subj_ids = {f.subject_entity_id for f in sel.facts}
    layers = {f.fact_layer for f in sel.facts}
    conts = {f.continuity for f in sel.facts}
    ctx_ids = {e.id for e in sel.context_entities}

    has_positive = bool(
        case.any_fact_entities or case.all_fact_entities
        or case.expect_continuity_present or case.expect_context_entities
    )
    if case.expect_empty:
        if not sel.is_empty():
            errors.append(
                f"expected empty selection, got facts={sorted(subj_ids)} ctx={sorted(ctx_ids)}"
            )
        return errors

    if case.any_fact_entities and not (set(case.any_fact_entities) & subj_ids):
        errors.append(f"missing any_fact_entities {case.any_fact_entities}; got {sorted(subj_ids)}")
    for eid in case.all_fact_entities:
        if eid not in subj_ids:
            errors.append(f"missing all_fact_entity {eid}; got {sorted(subj_ids)}")
    leaked = set(case.forbid_fact_entities) & subj_ids
    if leaked:
        errors.append(f"forbidden fact entities hit: {sorted(leaked)}")
    bad_layers = set(case.forbid_layers) & layers
    if bad_layers:
        errors.append(f"forbidden fact layers hit: {sorted(bad_layers)}")
    bad_conts = set(case.forbid_continuities) & conts
    if bad_conts:
        errors.append(f"forbidden continuities hit: {sorted(bad_conts)}")
    for cont in case.expect_continuity_present:
        if cont not in conts:
            errors.append(f"expected continuity {cont} not in selected facts ({sorted(conts)})")
    for eid in case.expect_context_entities:
        if eid not in ctx_ids:
            errors.append(f"missing context entity {eid}; got {sorted(ctx_ids)}")
    if has_positive and sel.is_empty():
        errors.append("selection unexpectedly empty")
    return errors


def run_world_canon_eval(
    root: Path = ROOT, *, dataset_path: Path | None = None, character_id: str | None = None
) -> dict[str, Any]:
    ds_path = dataset_path or DEFAULT_DATASET
    assets = FileSystemAssetProvider(root)
    retriever = WorldCanonRetriever(assets.get_config().pipeline.context_budget.world_canon_rag)
    pack = assets.get_world_canon()

    cases = [
        WorldEvalCase.model_validate(json.loads(line))
        for line in ds_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    results: list[dict[str, Any]] = []
    for case in cases:
        if character_id and case.character_id != character_id:
            continue
        if not pack.entities:
            results.append({"id": case.id, "ok": False, "errors": ["world pack empty"]})
            continue
        state = assets.get_initial_state(case.character_id, f"eval_world_{case.id}")
        sel = retriever.retrieve(
            pack=pack,
            view=assets.get_knowledge_view(case.character_id),
            state=state,
            query=case.query,
            character_id=case.character_id,
        )
        errs = evaluate_selection(case, sel)
        results.append(
            {
                "id": case.id,
                "character_id": case.character_id,
                "query": case.query,
                "ok": not errs,
                "errors": errs,
                "fact_ids": [f.id for f in sel.facts],
                "fact_entities": [f.subject_entity_id for f in sel.facts],
                "relation_ids": [r.id for r in sel.relations],
                "context_entities": [e.id for e in sel.context_entities],
            }
        )
    passed = sum(1 for r in results if r["ok"])
    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": (passed / len(results)) if results else 0.0,
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline WorldCanon retrieval regression eval")
    parser.add_argument("--character-id", default=None)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    report = run_world_canon_eval(
        ROOT,
        dataset_path=Path(args.dataset),
        character_id=args.character_id,
    )
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for item in report["results"]:
        if not item["ok"]:
            print(f"[FAIL] {item['id']} ({item.get('query', '')}): {'; '.join(item['errors'])}")
    print(f"\nWorldCanon offline eval: {report['passed']}/{report['total']} passed")
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
