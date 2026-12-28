"""Aggregate internal AI comparisons only. Never acceptable as human release evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

AXES = ("character", "natural", "continuity", "task", "experience")
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Marks = Annotated[list[Annotated[int, Field(ge=0, le=10)]], Field(min_length=5, max_length=5)]
Arm = Literal["A", "G", "G2"]


class Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Key(Record):
    left: Arm
    right: Arm
    audience: Text
    scene: Text


class Turn(Record):
    user: Text
    left: Text
    right: Text


class Panel(Record):
    audience: Text
    turns: list[Turn] = Field(min_length=1)


class Vote(Record):
    left: Marks
    right: Marks
    pick: Literal["left", "right", "tie", "neither"]
    why: Text


class Ballot(Record):
    judge: Text
    blind_hash: str
    votes: dict[str, Vote]


def unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("Duplicate JSON field")
    return data


def means(rows: list[list[int]]) -> dict[str, Any]:
    return {
        "mean": round(fmean(v for row in rows for v in row), 4),
        "axes": {name: round(fmean(row[i] for row in rows), 4) for i, name in enumerate(AXES)},
    }


def aggregate(keys: dict[str, Key], ballots: list[Ballot]) -> dict[str, Any]:
    arms = sorted({next(iter(keys.values())).left, next(iter(keys.values())).right})
    counts = dict.fromkeys([*arms, "tie", "neither"], 0)
    votes = Counter(counts)
    majorities = Counter({**counts, "disagreement": 0})
    judges = {b.judge: Counter(counts) for b in ballots}
    marks: dict[str, list[list[int]]] = {a: [] for a in arms}
    topics = {}
    for tag, key in keys.items():
        choices = {}
        totals = Counter(counts)
        scores: dict[str, list[list[int]]] = {a: [] for a in arms}
        for b in ballots:
            v = b.votes[tag]
            pick = {"left": key.left, "right": key.right}.get(v.pick, v.pick)
            choices[b.judge] = {"pick": pick, "why": v.why}
            scores[key.left].append(v.left)
            scores[key.right].append(v.right)
            judges[b.judge][pick] += 1
            totals[pick] += 1
        for arm in arms:
            marks[arm].extend(scores[arm])
        votes.update(totals)
        top, n = totals.most_common(1)[0]
        winner = top if 2 * n > len(ballots) else "disagreement"
        majorities[winner] += 1
        topics[tag] = {
            "scene": key.scene, "audience": key.audience, "votes": totals, "majority": winner,
            "judges": choices, "scores": {a: means(scores[a]) for a in arms},
        }
    return {
        "topic_count": len(keys), "vote_count": votes.total(), "votes": votes,
        "majorities": majorities, "judges": judges, "topics": topics,
        "scores": {a: means(marks[a]) for a in arms},
    }


def score(folder: Path, files: list[Path]) -> dict[str, Any]:
    raw = (folder / "blind.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    panels = TypeAdapter(dict[str, Panel]).validate_python(json.loads(raw, object_pairs_hook=unique))
    keys = TypeAdapter(dict[str, Key]).validate_python(
        json.loads((folder / "key.json").read_bytes(), object_pairs_hook=unique)
    )
    if not keys or panels.keys() != keys.keys() or not files:
        raise ValueError("Need matching nonempty panels and key, and at least one ballot")
    groups: dict[str, dict[str, Key]] = defaultdict(dict)
    for tag, key in keys.items():
        if not tag.strip() or key.left == key.right or key.audience != panels[tag].audience:
            raise ValueError("Invalid arms, audience or panel ID")
        group = groups["_vs_".join(sorted([key.left, key.right]))]
        if any((k.scene, k.audience) == (key.scene, key.audience) for k in group.values()):
            raise ValueError("Duplicate topic")
        group[tag] = key
    ballots = [Ballot.model_validate(json.loads(p.read_bytes(), object_pairs_hook=unique)) for p in files]
    if len({b.judge.casefold() for b in ballots}) != len(ballots):
        raise ValueError("Duplicate judge")
    if any(b.blind_hash != digest or b.votes.keys() != keys.keys() for b in ballots):
        raise ValueError("Missing vote, extra vote or mismatched blind hash")
    return {
        "scope": "internal_ai_dev_only", "human_release_evidence": False,
        "blind_hash": digest, "judges": [b.judge for b in ballots], "axes": list(AXES),
        "majority_rule": "strictly more than half of judges per topic",
        "groups": {name: aggregate(group, ballots) for name, group in groups.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--ballots", nargs="+", required=True, type=Path)
    opt = parser.parse_args()
    result = score(opt.dir, opt.ballots)
    out = opt.dir / "scores.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
