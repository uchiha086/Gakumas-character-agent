"""Secondary v4.1 diagnostic. Judge only replies with titles, kana and symbols removed."""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import TypeAdapter

from evals.v4_experience_score import Key, Record, Text
from evals.v4_transfer_views import VIEWS, _encode, _hash, _load, _render, _save, _source

Guess = Literal["owner", "friend", "unknown"]


class Decision(Record):
    left: Guess
    right: Guess
    pick: Literal["left", "right", "tie"]
    why: Text


class Sheet(Record):
    judge: Text
    blind_hash: str
    votes: dict[str, Decision]


def strip_markers(text: str) -> str:
    text = re.sub(r"(?:制作人|製作人|プロデューサー|Producer|[PＰ]桑)(?:先生|桑|さん)?", "", text, flags=re.I)
    # Drop punctuation, line breaks, emoticons and kana on both sides.
    return re.sub(r"[^一-鿿A-Za-z0-9]+", " ", text).strip()


def sheets(folder: Path, *, prepare: bool) -> dict[str, Any]:
    digest, panels = _source(folder)
    info = _load((folder / "views.json").read_bytes())
    check = info.pop("manifest_hash")
    meta = _load((folder / "manifest.json").read_bytes())
    key_bytes = (folder / "key.json").read_bytes()
    if (info["source_hash"] != digest or check != _hash(_encode(info))
            or digest != meta["blind_sha256"] or _hash(key_bytes) != meta["key_sha256"]):
        raise ValueError("Panel or assignment changed")
    keys = TypeAdapter(dict[str, Key]).validate_python(_load(key_bytes))
    if keys.keys() != panels.keys():
        raise ValueError("Missing topic")
    seen: set[str] = set()
    totals: dict[str, Counter[str]] = {"A": Counter(), "G": Counter()}
    preferences: dict[str, Counter[str]] = {row.scene: Counter() for row in keys.values()}
    results = {}
    for name in VIEWS:
        view = info["views"][name]
        mapping = view["mapping"]
        raw = _render(panels, mapping, name)
        if _hash(raw) != view["blind_hash"]:
            raise ValueError("View mismatch")
        data = {tag: {k: [strip_markers(t[k]) for t in s["turns"]] for k in ("left", "right")}
                for tag, s in _load(raw).items()}
        sub = folder / "masked" / name
        packet = _encode(data)
        if prepare:
            sub.mkdir(parents=True, exist_ok=False)
            _save(sub / "blind.json", packet)
            continue
        sheet = Sheet.model_validate(_load((sub / "vote.json").read_bytes()))
        if (sheet.judge.casefold() in seen or sheet.votes.keys() != data.keys()
                or (sub / "blind.json").read_bytes() != packet or sheet.blind_hash != _hash(packet)):
            raise ValueError("Incomplete, duplicate or mismatched masked ballot")
        seen.add(sheet.judge.casefold())
        decisions = {}
        for tag, vote in sheet.votes.items():
            assignment = mapping[tag]
            key = keys[assignment["original"]]
            if key.audience != panels[assignment["original"]].audience or {key.left, key.right} != {"A", "G"}:
                raise ValueError("Inconsistent topic")
            left, right = (key.right, key.left) if assignment["flip"] else (key.left, key.right)
            chosen = {"left": left, "right": right, "tie": "tie"}[vote.pick]
            predictions = {left: vote.left, right: vote.right}
            for arm, guess in predictions.items():
                totals[arm][f"{key.audience}/{guess}"] += 1
            preferences[key.scene][chosen] += 1
            decisions[key.scene] = dict(pick=chosen, guesses=predictions, actual=key.audience, why=vote.why)
        results[sheet.judge] = decisions
    if prepare:
        return {}
    majority = {k: next((a for a, v in counts.items() if v >= 2), "disagreement")
                for k, counts in preferences.items()}
    return {"role_counts": totals, "majorities": Counter(majority.values()),
            "picks": sum(preferences.values(), Counter()), "topics": preferences, "judges": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["create", "collect"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    outcome = sheets(args.folder, prepare=args.action == "create")
    if outcome:
        _save(args.folder / "masked" / "scores.json", _encode(outcome))
