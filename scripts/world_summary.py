"""Pure counts for the final world pack. Build history is intentionally separate."""

from collections import Counter
from typing import Any


def static_counts(pack: dict[str, Any]) -> dict[str, Any]:
    facts = pack["facts"]
    events = pack["events"]

    def distribution(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
        return dict(sorted(Counter(row[key] for row in rows).items()))

    return {
        "entities": len(pack["entities"]),
        "facts": len(facts),
        "fact_layer": distribution(facts, "fact_layer"),
        "verification_status": distribution(facts, "verification_status"),
        "continuity": distribution(facts, "continuity"),
        "relations": len(pack["relations"]),
        "events": len(events),
        "event_by_category": distribution(events, "story_category"),
        "event_continuity": distribution(events, "continuity"),
        "event_split": distribution(events, "split"),
    }


def summary_errors(pack: dict[str, Any], summary: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    def compare(key: str, expected: Any, actual: Any) -> None:
        if isinstance(expected, dict) and isinstance(actual, dict):
            for name in sorted(expected.keys() | actual.keys()):
                compare(f"{key}.{name}", expected.get(name), actual.get(name))
        elif type(actual) is not int or expected != actual:
            errors.append(f"shared_canon/build_summary.json: {key} expected {expected}, found {actual}")

    for key, expected in static_counts(pack).items():
        compare(key, expected, summary.get(key))
    return errors
