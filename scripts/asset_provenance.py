"""Read-only cross-file checks for registered Gakumas story evidence and visual references."""

import json
import re
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

from scripts.import_corpus import _assign_split

Row = dict[str, Any]

# Post-closure runtime exceptions only. No asset can grant itself permission by setting "all".
# See docs/P45_CLOSURE_EVAL_REPORT.md and the B3 inventory in docs/CONFIG_AND_ASSETS.md.
MERGED = {
    "fujita_kotone": {"canon_episodes.json", "canon_scenes.json", "knowledge_view.json"},
    "arimura_mao": {"canon_episodes.json", "canon_scenes.json", "knowledge_view.json"},
}


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf8"))


def _unique(rows: list[Row], key: str, label: str, errors: list[str]) -> dict[str, Row]:
    result = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value or value in result:
            errors.append(f"{label}: missing or duplicate {key} {value!r}")
        else:
            result[value] = row
    return result


def _check_train_refs(obj: Any, label: str, splits: dict[str, str], errors: list[str]) -> None:
    if isinstance(obj, list):
        for item in obj:
            _check_train_refs(item, label, splits, errors)
    elif isinstance(obj, dict):
        refs = list(obj.get("source_story_ids", []))
        if obj.get("story_id"):  # authored voice anchors have no story reference
            refs.append(obj["story_id"])
        for sid in refs:
            if splits.get(sid, _assign_split(sid)) != "train":
                errors.append(f"{label}: non-train story {sid}")
        for item in obj.values():
            _check_train_refs(item, label, splits, errors)


def check_pack(pack: Path, splits: dict[str, str], errors: list[str]) -> None:
    for path in sorted(pack.glob("*.json")):
        obj = _read(path)
        label = f"{pack.name}/{path.name}"
        if path.name == "knowledge_view.json" and set(obj.get("experienced_story_ids", [])) & set(
            obj.get("public_known_story_ids", [])
        ):
            errors.append(f"{label}: public and experienced story IDs overlap")
        if obj.get("character_id", pack.name) != pack.name:
            errors.append(f"{label}: character_id mismatch")
        if obj.get("split_policy") == "all":
            if path.name in MERGED.get(pack.name, set()):
                continue
            errors.append(f"{label}: unauthorized split_policy=all")
        _check_train_refs(obj, label, splits, errors)
        _check_text(path, splits, errors)


def _check_text(path: Path, splits: dict[str, str], errors: list[str]) -> None:
    text = path.read_text(encoding="utf8")
    for sid, split in splits.items():
        if split != "train" and re.search(rf"(?<![a-zA-Z0-9-]){re.escape(sid)}(?![a-zA-Z0-9_-])", text):
            errors.append(f"{path.name}: {split} story_id in train-only input: {sid}")
            break


def _matches(line: Row, src: Row) -> bool:
    return all(line.get(key) == src.get(key) for key in ("speaker", "jp_text", "zh_ref"))


def check_voice_sources(pack: Path, stories: dict[str, Row], sources: dict[str, Row], errors: list[str]) -> None:
    """The final line of an adapted window must belong to this character in a registered train episode."""
    from backend.engine.shared.models_canon import VoiceAnchor

    ep_path = pack / "canon_episodes.json"
    world = pack.parent.parent / "shared_canon/world_canon.json"
    names = {name for entity in (_read(world)["entities"] if world.exists() else [])
             if entity.get("character_id") == pack.name for name in entity.get("speaker_names", [])}
    episodes: dict[str, Row] = {}
    for path in (pack / "voice_anchors.json", pack / "private_voice_anchors.json"):
        if not path.exists():
            continue
        for key, raw in _unique(_read(path)["pairs"], "id", str(path), errors).items():
            row = VoiceAnchor.model_validate(raw)
            if path.name == "private_voice_anchors.json" and (
                not row.review or not row.intent or row.audience == "legacy" or row.source_kind == "legacy"
                or row.enabled == (row.review == "disable")
                or (row.review == "restrict" and row.audience != "owner_private")
            ):
                errors.append(f"{path}: missing or inconsistent review for {key}")
            if row.source_kind != "train_adaptation":
                continue
            if not episodes and ep_path.exists():
                episodes = _unique(_read(ep_path)["episodes"], "id", str(ep_path), errors)
            story = stories.get(row.story_id)
            parent = episodes.get(row.episode_id)
            first, last = row.start_line, row.end_line
            if (not story or not parent or parent.get("story_id") != row.story_id
                    or story.get("character_id") != pack.name or _assign_split(row.story_id) != "train"
                    or story.get("split") != "train" or parent.get("split") != "train"
                    or row.source_id not in sources or row.source_id != story.get("source_id")
                    or first is None or last is None or not 0 <= first <= last < len(story["lines"])
                    or row.source_ref != f"{story['source_ref']}:{first}-{last}"
                    or row.speaker not in names or story["lines"][last]["speaker"] != row.speaker):
                errors.append(f"{path}: invalid voice adaptation source for {key}")


def _check_scenes(
    pack: Path, stories: dict[str, Row], windows: dict[str, Row], errors: list[str],
) -> None:
    path = pack / "canon_scenes.json"
    ep_path = pack / "canon_episodes.json"
    episodes = _read(ep_path)["episodes"] if ep_path.exists() else []
    parents = _unique(episodes, "id", str(ep_path), errors)
    for ep in episodes:
        if ep.get("episode_kind") == "macro":
            continue
        story = stories.get(ep["story_id"])
        if not story or ep.get("split") != story["split"]:
            errors.append(f"{ep_path}: unknown or mismatched source for {ep['id']}")
    if not path.exists():
        return
    doc = _read(path)
    if doc.get("split_policy") == "all" and (
        not ep_path.exists() or _read(ep_path).get("split_policy") != "all"
    ):
        errors.append(f"{path}: merged scenes require merged episodes")
    for scene_id, scene in _unique(doc["scenes"], "id", str(path), errors).items():
        parent = parents.get(scene.get("episode_id", ""))
        src = windows.get(scene_id)
        fields = ("story_id", "split", "min_relationship_stage", "required_flags", "enabled")
        if not parent or any(scene.get(k) != parent.get(k) for k in fields):
            errors.append(f"{path}: {scene_id} parent or knowledge gate mismatch")
        turns = scene["turns"]
        if (not src or any(scene.get(k) != src.get(k) for k in ("story_id", "source_ref", "split"))
                or scene["start_line"] != src["start_line"] + 1
                or scene["end_line"] != src["start_line"] + len(turns)
                or not 0 < len(turns) <= len(src["turns"])):
            errors.append(f"{path}: {scene_id} invalid source window")
            continue
        # The builder can retain a prefix of a source window. Runtime line numbers start at one.
        for i, turn in enumerate(turns):
            if turn["line_index"] != scene["start_line"] + i or not _matches(turn, src["turns"][i]):
                errors.append(f"{path}: {scene_id} turn {i} does not match source")


def check_corpus(corpus: Path, pack: Path, errors: list[str]) -> None:
    registry = corpus / "sources.json"
    sources = _unique(_read(registry)["sources"], "source_id", str(registry), errors)
    tables: dict[str, list[Row]] = {}
    for path in sorted(corpus.rglob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
        tables[path.relative_to(corpus).as_posix()] = rows
        for n, row in enumerate(rows, 1):
            if ("source_id" in row or path.parent.name == "dialogue") and row.get("source_id") not in sources:
                errors.append(f"{path}:{n}: missing or unknown source_id")
            if row.get("story_id") and row.get("split") != _assign_split(row["story_id"]):
                errors.append(f"{path}:{n}: split disagrees with story_id")
    stories = _unique(tables.get("dialogue/stories_full.jsonl", []), "story_id", "stories_full", errors)
    mentions = _unique(tables.get("dialogue/mentions_by_others.jsonl", []), "story_id", "mentions", errors)
    profiles = tables.get("behavior/third_party_profile.jsonl", [])
    if profiles or "behavior/third_party_profile.jsonl" in tables:
        by_id = _unique(profiles, "story_id", "third_party_profile", errors)
        if by_id.keys() != mentions.keys() or stories.keys() & mentions.keys():
            errors.append(f"{corpus}: third_party_profile story set mismatch")
        for row in profiles:
            if row.get("is_character_known") is not False or row.get("usage") != "persona_profiling_only":
                errors.append(f"{corpus}: third_party_profile must remain unknown and profiling-only")
    splits = {key: row["split"] for key, row in {**stories, **mentions}.items()}
    manifest = corpus / "manifest.json"
    if manifest.exists():
        counts = _read(manifest)["counts"]
        actual = {
            "stories_full": len(stories),
            "stories_full_total_lines": sum(len(s["lines"]) for s in stories.values()),
            "mentions_by_others": len(mentions),
            "dialogue_lines": len(tables.get("dialogue/story_lines_all.jsonl", [])),
            "multi_turn_scenes": len(tables.get("dialogue/multi_turn_scenes.jsonl", [])),
        }
        for key, count in actual.items():
            if key in counts and counts[key] != count:
                errors.append(f"{manifest}: {key} expected {counts[key]}, found {count}")
    timeline = tables.get("canon/timeline.jsonl")
    if timeline is not None:
        by_story = _unique(timeline, "story_id", "timeline", errors)
        if stories.keys() != by_story.keys() or any(
            row.get(k) != by_story[sid].get(k)
            for sid, row in stories.items() for k in ("source_id", "source_ref", "split", "line_count")
        ):
            errors.append(f"{corpus}: timeline and stories_full disagree")
    for sid, row in stories.items():
        if len(row["lines"]) != row["line_count"] or any(
            line["line_index"] != i for i, line in enumerate(row["lines"])
        ):
            errors.append(f"{corpus}: {sid} invalid line indices or count")
    windows = _unique(tables.get("dialogue/multi_turn_scenes.jsonl", []), "id", "multi_turn_scenes", errors)
    for item in [*windows.values(), *tables.get("dialogue/story_lines_all.jsonl", [])]:
        story = stories.get(item["story_id"])
        start = item["line_index"] if "line_index" in item else item["start_line"]
        end = item.get("end_line", start)
        turns = item.get("turns", [item])
        suffix = f"{start}-{end}" if "turns" in item else str(start)
        if (not story or item.get("source_id") != story["source_id"]
                or item.get("source_ref") != f"{story['source_ref']}:{suffix}"
                or not 0 <= start <= end < len(story["lines"])
                or len(turns) != end - start + 1 or item.get("turn_count", len(turns)) != len(turns)
                or any(not _matches(t, story["lines"][start+i]) for i, t in enumerate(turns))):
            errors.append(f"{corpus}: source mismatch at {item.get('id')}")
    _check_scenes(pack, stories, windows, errors)
    check_voice_sources(pack, stories, sources, errors)
    check_pack(pack, splits, errors)
    ep_path = pack / "canon_episodes.json"
    for path in (corpus / "derived").glob("*.jsonl"):
        rows = tables[f"derived/{path.name}"]
        if (path.name == "canon_episodes_distilled.jsonl" and ep_path.name in MERGED.get(pack.name, set())
                and ep_path.exists() and _read(ep_path).get("split_policy") == "all"):
            if _unique(rows, "story_id", path.name, errors).keys() != stories.keys():
                errors.append(f"{path}: distilled stories disagree with stories_full")
            continue
        for row in rows:
            if "story_id" in row and row["story_id"] not in stories:
                errors.append(f"{path}: unknown story_id {row['story_id']}")
        if any(row.get("split") != "train" for row in rows):
            errors.append(f"{path}: derived candidates must be train-only")
        _check_text(path, splits, errors)


def check_visual_profiles(root: Path, errors: list[str]) -> None:
    path = root / "shared_canon/visual_profiles.json"
    profiles = _read(path)
    keys = list(_unique(profiles, "slug", str(path), errors))
    if len(keys) < 2:
        errors.append(f"{path}: visual matching needs two distinct candidates")
    for row in profiles:
        slug = row.get("slug", "")
        if not re.fullmatch("[a-z0-9_-]+", slug) or any(
            not isinstance(row.get(k), str) or not row[k].strip() for k in ("name", "hair", "feature")
        ):
            errors.append(f"{path}: invalid visual profile {slug!r}")
        if row.get("source") != f"https://gakuen.idolmaster-official.jp/idol/{slug}/":
            errors.append(f"{path}: invalid source for {slug}")
    index = root / "data/models/gakumas_reference.npz"
    if index.exists():
        import numpy as np

        with np.load(index, allow_pickle=False) as db:
            vectors = db["vectors"]
            if (list(db["keys"]) != keys or vectors.shape != (len(keys), 2, 512)
                    or not np.isfinite(vectors).all()):
                errors.append(f"{index}: visual index keys, shape or values invalid")


def validate_provenance(root: Path, errors: list[str]) -> None:
    corpora = root / "corpus"
    packs = root / "characters"
    try:
        for directory in sorted(corpora.glob("*")):
            if directory.is_dir() and not directory.name.startswith("."):
                check_corpus(directory, packs / directory.name, errors)
        for pack in sorted(packs.glob("*")):
            if pack.is_dir() and not (corpora / pack.name).is_dir():
                check_pack(pack, {}, errors)
                check_voice_sources(pack, {}, {}, errors)
        check_visual_profiles(root, errors)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, BadZipFile) as exc:
        errors.append(f"Invalid asset provenance: {exc}")
