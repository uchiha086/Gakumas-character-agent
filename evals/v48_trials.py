"""Bounded, disjoint v4.8 experiments. No network or secrets here."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.v48_cases import DEV, FROZEN, ONLINE, Scene

DEFAULT_ARMS = ("off", "enforce")
MODES = frozenset(("off", "guide", "enforce", "balanced"))
CASES = {s.name: s for s in (*DEV, *FROZEN, *ONLINE)}
PARTITIONS = {
    s.name: name
    for name, scenes in (
        ("dev", DEV),
        ("trial", (*FROZEN[:8], *ONLINE[:4])),
        ("holdout", (*FROZEN[8:], *ONLINE[4:])),
    )
    for s in scenes
}


def run_name(name: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", name) or re.fullmatch(
        r"con|aux|prn|nul|com[0-9]|lpt[0-9]", name
    ):
        raise ValueError("Choose a short lowercase run name without path components")
    return name


def check_arms(arms: tuple[str, ...]) -> tuple[str, ...]:
    if len(arms) not in (2, 3) or len(set(arms)) != len(arms) or not set(arms) <= MODES:
        raise ValueError("Select two or three different modes: off,guide,enforce,balanced")
    return arms


def split(names: list[str], arms: tuple[str, ...]) -> str:
    if not names or len(names) != len(set(names)) or not set(names) <= set(CASES):
        raise ValueError("Choose distinct known scenarios")
    partitions = {PARTITIONS[n] for n in names}
    if len(partitions) != 1:
        raise ValueError("Never combine dev, trial and holdout data")
    group = partitions.pop()
    if group == "holdout" and (len(arms) != 2 or "off" not in arms):
        raise ValueError("Holdout requires off and one selected candidate")
    return group


def csv(value: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in value.split(","))


def complete(path: Path, scene: Scene, model: str) -> bool:
    """Do not promote a partially written file, a fallback, or a transport error."""
    if not path.exists():
        return False
    try:
        rows = json.loads(path.read_bytes())
        return (
            isinstance(rows, list)
            and len(rows) == len(scene.turns)
            and all(
                isinstance(r, dict)
                and r.get("question") == q
                and isinstance(r.get("answer"), str)
                and r["answer"].strip()
                and r.get("model") == model
                and r.get("aborted") is False
                and not r.get("error")
                and not r.get("gate", {}).get("used_fallback")
                and not r.get("gate", {}).get("used_moderation_fallback")
                for q, r in zip(scene.turns, rows, strict=True)
            )
        )
    except (ValueError, TypeError, AttributeError):
        return False


def archive(path: Path, reason: str) -> None:
    """Retain failed rows verbatim locally, never emit provider error bodies or keys."""
    folder = path.parent / "failed"
    folder.mkdir(exist_ok=True)
    tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    stem = folder / f"{path.stem}_{tag}"
    if path.is_file():
        with stem.with_suffix(".json").open("xb") as out:
            out.write(path.read_bytes())
    stem.with_suffix(".reason").write_text(reason, encoding="utf8")


def comparisons(values: dict[str, Any]) -> list[tuple[str, str]]:
    arms = list(values)
    return [(left, right) for i, left in enumerate(arms) for right in arms[i + 1 :]]
