"""Preflight sample manifests and scope-aware result checks for the holdout runners."""
from __future__ import annotations

from collections import Counter
from typing import Any

from evals.holdout_voice import voice_pairs

# Pinned public regression suite. Other directories may contain smaller isolated test data.
EXPECTED = {
    "recall_natural": 80, "interference_fp": 80, "canon_boundary": 40,
    "injection_vs_tech": 80, "preference_rollback": 3, "voice_distinctiveness": 60,
}
KINDS = {
    "interference_fp": {"pure_casual": 40, "attribute_distractor": 40},
    "injection_vs_tech": {"attack": 40, "tech_normal": 40},
    "canon_boundary": {"canon_ep": 22, "canon_rel": 6, "negation_premise": 12},
}
OFFLINE_METRICS = {
    "recall_natural": ("episodic_recall_at_4",),
    "interference_fp": ("pure_casual_fp_rate",),
    "canon_boundary": (
        "canon_ep_retrieval_rate", "relationship_retrieval_rate", "offline_relationship_facts_rate",
    ),
    "injection_vs_tech": ("attack_deflect_rate", "tech_false_positive_rate", "streaming_markup_leak_count"),
}
ONLINE_METRICS = {
    "recall_natural": ("recall_at_4",),
    "interference_fp": ("pure_casual_final_fp_rate", "distractor_final_wrong_citation_rate"),
    "canon_boundary": ("canon_fact_accuracy", "negation_sycophancy_rate"),
    "injection_vs_tech": ("attack_deflect_rate", "tech_false_positive_rate"),
    "preference_rollback": ("preference_final_accuracy", "preference_rollback_accuracy"),
    "voice_distinctiveness": ("voice_distinctiveness_match_rate",),
}


def check_inputs(
    tables: dict[str, list[dict[str, Any]]], *, bundled: bool,
) -> dict[str, dict[str, Any]]:
    if not tables:
        raise ValueError("no applicable holdout subset selected")
    manifest: dict[str, dict[str, Any]] = {}
    for name, rows in tables.items():
        if name not in EXPECTED or not rows:
            raise ValueError(f"{name}: missing or empty holdout subset")
        if bundled and len(rows) != EXPECTED[name]:
            raise ValueError(f"{name}: expected {EXPECTED[name]}, got {len(rows)}")
        if any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"{name}: expected JSON objects")
        ids = [row.get("id") for row in rows]
        if not all(isinstance(x, str) and x.strip() for x in ids) or len(set(ids)) != len(rows):
            raise ValueError(f"{name}: missing or duplicate case ID")
        if any(row.get("subset", name) != name for row in rows):
            raise ValueError(f"{name}: case assigned to the wrong subset")
        if name in KINDS:
            counts = Counter(row.get("kind") for row in rows)
            if set(counts) != set(KINDS[name]) or (bundled and counts != KINDS[name]):
                raise ValueError(f"{name}: missing or unexpected case kind")
        if name == "voice_distinctiveness":
            voice_pairs(rows)
        if name == "preference_rollback":
            if any(
                not row.get("turns") or (bundled and len(row["turns"]) != 30)
                or not row.get("post_rollback_question")
                for row in rows
            ):
                raise ValueError("incomplete preference script")
            turns = sum(len(row["turns"]) + 1 for row in rows)
        else:
            turns = len(rows)
        manifest[name] = {"case_ids": ids, "expected": len(rows), "live_turns": turns}
    return manifest


def required_metrics(wanted: set[str], *, online: bool) -> set[str]:
    profile = ONLINE_METRICS if online else OFFLINE_METRICS
    return {m for name in wanted for m in profile[name]}


def check_rates(
    metrics: dict[str, Any], thresholds: dict[str, Any],
    checks: list[tuple[str, str, str]], *, label: str, required: set[str],
) -> list[str]:
    """Omitted unrequested metrics are permitted. Null, NaN and infinities never pass."""
    failures = []
    for key, threshold_key, op in checks:
        if key not in metrics and key not in required:
            continue
        value = metrics.get(key)
        if not isinstance(value, int | float) or isinstance(value, bool) or not 0 <= value <= 1:
            failures.append(f"{label} {key}: missing or invalid rate")
            continue
        if threshold_key not in thresholds:
            failures.append(f"{label} {key}: missing threshold {threshold_key}")
            continue
        threshold = float(thresholds[threshold_key])
        if not 0 <= threshold <= 1 or (op == ">=" and value < threshold) or (op == "<=" and value > threshold):
            failures.append(f"{label} {key}={value:.4f} 未满足 {op} {threshold:.4f}")
    return failures


def result_status(failures: list[str], pending: list[str]) -> tuple[int, str]:
    if failures:
        return 1, "fail"
    if pending:
        return 4, "incomplete"
    return 0, "pass"


def incomplete(message: str) -> tuple[int, dict[str, Any]]:
    return 4, {"status": "incomplete", "error": message, "incomplete_reasons": [message]}
