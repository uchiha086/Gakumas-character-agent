"""Reorder anonymous paired conversations and restore three judges' votes to source orientation."""
from __future__ import annotations

import argparse
import hashlib
import json
import secrets
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from evals.v4_experience_score import Ballot, Panel, unique

VIEWS = ("r1", "r2", "r3")
OUT = ("judge_a.json", "judge_b.json", "judge_c.json")


def _encode(data: Any) -> bytes:
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def _save(path: Path, raw: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(raw)


def _hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _load(raw: bytes) -> Any:
    return json.loads(raw, object_pairs_hook=unique)


def _source(folder: Path) -> tuple[str, dict[str, Panel]]:
    raw = (folder / "blind.json").read_bytes()
    data = TypeAdapter(dict[str, Panel]).validate_python(_load(raw))
    if not data or any(
        not name.strip() or p.audience not in ("owner", "friend") or len(p.turns) not in (6, 8)
        for name, p in data.items()
    ):
        raise ValueError("Invalid source labels, audience or conversation length")
    return _hash(raw), data


def _render(panels: dict[str, Panel], mapping: dict[str, Any], name: str) -> bytes:
    if not isinstance(mapping, dict) or set(mapping) != {f"P{i:02d}" for i in range(1, len(panels) + 1)}:
        raise ValueError("Incomplete view")
    seen: set[str] = set()
    result = {}
    for tag in sorted(mapping):
        item = mapping[tag]
        if not isinstance(item, dict) or set(item) != {"original", "flip"}:
            raise ValueError("Invalid view mapping")
        source, flip = item["original"], item["flip"]
        if not isinstance(source, str) or source not in panels or source in seen or type(flip) is not bool:
            raise ValueError("Unknown or repeated panel or invalid flip")
        if (name == "r1" and flip) or (name == "r2" and not flip):
            raise ValueError("Invalid orientation")
        seen.add(source)
        value = panels[source].model_dump()
        if flip:
            for t in value["turns"]:
                t["left"], t["right"] = t["right"], t["left"]
        result[tag] = value
    if name == "r3":
        for audience in ("owner", "friend"):
            group = [v["flip"] for v in mapping.values() if panels[v["original"]].audience == audience]
            if abs(len(group) - 2 * sum(group)) > 1:
                raise ValueError("Unbalanced audience flips")
    return _encode(result)


def create(folder: Path) -> None:
    digest, panels = _source(folder)
    if any((folder / f).exists() for f in (*VIEWS, *OUT, "views.json")):
        raise FileExistsError("Existing views or ballots must be preserved")
    rng = secrets.SystemRandom()
    flipped = set()
    for audience in ("owner", "friend"):
        subset = [k for k, p in panels.items() if p.audience == audience]
        flipped.update(rng.sample(subset, (len(subset) + rng.randrange(2)) // 2))
    views = {}
    for name in VIEWS:
        names = list(panels)
        rng.shuffle(names)
        mapping = {
            f"P{i:02d}": {"original": k, "flip": name == "r2" or (name == "r3" and k in flipped)}
            for i, k in enumerate(names, 1)
        }
        raw = _render(panels, mapping, name)
        (folder / name).mkdir()
        _save(folder / name / "blind.json", raw)
        views[name] = {"blind_hash": _hash(raw), "mapping": mapping}
    manifest = {"source_hash": digest, "views": views}
    _save(folder / "views.json", _encode({**manifest, "manifest_hash": _hash(_encode(manifest))}))


def collect(folder: Path) -> None:
    digest, panels = _source(folder)
    manifest = _load((folder / "views.json").read_bytes())
    if not isinstance(manifest, dict):
        raise ValueError("Invalid manifest")
    check = manifest.pop("manifest_hash", None)
    views = manifest.get("views")
    if (manifest.get("source_hash") != digest or check != _hash(_encode(manifest))
            or not isinstance(views, dict) or set(views) != set(VIEWS)):
        raise ValueError("Source or mapping changed")
    outputs: dict[Path, bytes] = {}
    judges: set[str] = set()
    for name, filename in zip(VIEWS, OUT, strict=True):
        view = views[name]
        if not isinstance(view, dict) or set(view) != {"blind_hash", "mapping"}:
            raise ValueError("Malformed view")
        mapping = view["mapping"]
        raw = (folder / name / "blind.json").read_bytes()
        if _hash(raw) != view["blind_hash"] or _render(panels, mapping, name) != raw:
            raise ValueError("Changed or mismatched view")
        ballot = Ballot.model_validate(_load((folder / name / "vote.json").read_bytes()))
        judge = ballot.judge.casefold()
        if judge in judges or ballot.votes.keys() != mapping.keys() or ballot.blind_hash != _hash(raw):
            raise ValueError("Duplicate judge, incomplete vote or wrong blind hash")
        judges.add(judge)
        votes = {}
        for tag, mark in ballot.votes.items():
            source, flip = mapping[tag]["original"], mapping[tag]["flip"]
            vote = mark.model_dump()
            if flip:
                vote["left"], vote["right"] = vote["right"], vote["left"]
                vote["pick"] = {"left": "right", "right": "left"}.get(mark.pick, mark.pick)
            direction = "评委左为原稿右，评委右为原稿左" if flip else "左右同原稿"
            vote["why"] = f"【{name}/{tag}，{direction}】{mark.why}"
            votes[source] = vote
        path = folder / filename
        if path.exists():
            raise FileExistsError("Existing ballot must be preserved")
        outputs[path] = _encode({"judge": ballot.judge, "blind_hash": digest, "votes": votes})
    for path, raw in outputs.items():
        _save(path, raw)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("create", "collect"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    (create if args.command == "create" else collect)(args.folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
