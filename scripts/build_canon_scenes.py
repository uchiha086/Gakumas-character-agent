#!/usr/bin/env python3
"""Build a character's read-only canon_scenes.json pack from corpus scenes + canon_episodes.

Usage:
  python scripts/build_canon_scenes.py --character fujita_kotone
  python scripts/build_canon_scenes.py --character fujita_kotone --max-turns 10
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.asset_provenance import check_corpus  # noqa: E402
from scripts.build_outputs import BuildBatch, add_output_options, json_bytes  # noqa: E402

TOPIC_LABELS: dict[str, str] = {
    "praise_shyness": "被夸奖与害羞反应",
    "money_parttime": "赚钱、打工与性价比",
    "family_siblings": "家庭责任与弟妹",
    "self_doubt_failure": "自卑、失败与自我怀疑",
    "rivalry_comparison": "竞争对手与追赶压力",
    "producer_trust": "对制作人的信赖与依赖",
    "fans_stage_live": "粉丝、舞台与演唱会",
    "sena_awkwardness": "面对十王星南的不自在",
    "food_bento_daily": "日常饮食、便当与校园琐事",
    "apology_conflict": "冲突、拌嘴与和好",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def build_scenes(
    character_id: str,
    *,
    max_turns: int,
    episodes_path: Path,
    corpus_scenes_path: Path,
) -> dict[str, Any]:
    episode_doc = _load_json(episodes_path)
    if episode_doc.get("character_id") != character_id:
        raise ValueError("Wrong character for parent episodes")
    episodes = {
        str(ep["story_id"]): ep
        for ep in episode_doc.get("episodes", [])
        if ep.get("episode_kind", "episode") == "episode"
    }
    if len(episodes) != sum(ep.get("episode_kind", "episode") == "episode" for ep in episode_doc["episodes"]):
        raise ValueError("Ambiguous parent stories")
    scenes: list[dict[str, Any]] = []
    skipped_no_episode = 0
    skipped_bad = 0
    for row in _load_jsonl(corpus_scenes_path):
        story_id = str(row.get("story_id", ""))
        ep = episodes.get(story_id)
        if ep is None:
            if row.get("split") == "train" or episode_doc.get("split_policy") == "all":
                raise ValueError(f"Missing parent episode for {story_id}")
            skipped_no_episode += 1
            continue
        turns_in = row.get("turns") or []
        if not isinstance(turns_in, list) or not turns_in:
            skipped_bad += 1
            continue
        if max_turns > 0 and len(turns_in) > max_turns:
            turns_in = turns_in[:max_turns]
        start_line = int(row.get("start_line") or 0) + 1
        turns: list[dict[str, Any]] = []
        valid = True
        for idx, turn in enumerate(turns_in):
            jp_text = str(turn.get("jp_text") or "").strip()
            speaker = str(turn.get("speaker") or "").strip()
            if not jp_text or not speaker or len(jp_text) > 600:
                valid = False
                break
            zh_ref = turn.get("zh_ref")
            turns.append(
                {
                    "line_index": start_line + idx,
                    "speaker": speaker,
                    "jp_text": jp_text,
                    "zh_ref": str(zh_ref) if zh_ref else None,
                }
            )
        if not valid or not turns:
            skipped_bad += 1
            continue
        start_line = turns[0]["line_index"]
        end_line = turns[-1]["line_index"]
        topics = [str(t) for t in (row.get("topics") or []) if t]
        topic_labels = [TOPIC_LABELS.get(t, t) for t in topics]
        context_keywords: list[str] = []
        for term in [
            *(ep.get("entities") or []),
            *(ep.get("keywords") or []),
            *(row.get("co_speakers") or []),
        ]:
            text = str(term).strip()
            if text and text not in context_keywords:
                context_keywords.append(text)
        scene_id = str(row.get("id") or "")
        if not scene_id:
            scene_id = f"scene_{story_id}_{start_line:04d}_{end_line:04d}"
        scenes.append(
            {
                "id": scene_id,
                "story_id": story_id,
                "episode_id": str(ep.get("id") or f"ep_{story_id}"),
                "story_category": str(row.get("story_category") or ep.get("story_category") or ""),
                "title": str(ep.get("title") or story_id),
                "topics": topics,
                "topic_labels": topic_labels,
                "context_keywords": context_keywords,
                "co_speakers": [str(s) for s in (row.get("co_speakers") or []) if s],
                "start_line": start_line,
                "end_line": end_line,
                "turns": turns,
                "source_ref": str(row.get("source_ref") or ""),
                "min_relationship_stage": str(ep.get("min_relationship_stage") or "stranger"),
                "required_flags": [str(f) for f in (ep.get("required_flags") or [])],
                "priority": int(ep.get("priority") or 50),
                "split": str(row.get("split") or ep.get("split") or "train"),
                "enabled": bool(ep.get("enabled", True)),
            }
        )
    if not scenes or skipped_bad:
        raise ValueError("Empty or incomplete scene set")
    scenes.sort(key=lambda item: item["id"])
    print(
        f"[build_canon_scenes] {character_id}: scenes={len(scenes)} "
        f"skipped_no_episode={skipped_no_episode} skipped_bad={skipped_bad}",
        file=sys.stderr,
    )
    return {
        "version": "1.0.0",
        "character_id": character_id,
        "split_policy": str(episode_doc.get("split_policy") or "train_only"),
        "scenes": scenes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--character", required=True, help="character pack id, e.g. fujita_kotone")
    parser.add_argument("--corpus", default="", help="corpus dir (default corpus/<character>)")
    parser.add_argument("--episodes", default="", help="canon_episodes path (default characters/<character>/canon_episodes.json)")
    parser.add_argument("--output", default="", help="output path (default characters/<character>/canon_scenes.json)")
    parser.add_argument("--max-turns", type=int, default=0, help="cap turns per scene (0 = keep corpus window)")
    add_output_options(parser)
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    character = args.character
    if not character or not character.replace("_", "").replace("-", "").isalnum() or args.max_turns < 0:
        parser.error("Invalid character or max-turns")
    corpus_dir = Path(args.corpus) if args.corpus else ROOT / "corpus" / character
    episodes_path = (
        Path(args.episodes)
        if args.episodes
        else ROOT / "characters" / character / "canon_episodes.json"
    )
    output_path = ROOT / "characters" / character / "canon_scenes.json"
    if args.output and Path(args.output).resolve() != output_path:
        parser.error("Only the pack scene path is supported. Use --output-dir for exports.")
    if args.apply and (corpus_dir.resolve() != ROOT / "corpus" / character
                       or episodes_path.resolve() != output_path.with_name("canon_episodes.json")):
        parser.error("Publication requires canonical inputs")
    batch = BuildBatch(ROOT, [output_path])
    scenes_path = corpus_dir / "dialogue" / "multi_turn_scenes.jsonl"
    for path in (episodes_path, scenes_path):
        if not path.exists():
            print(f"ERROR: missing input {path}", file=sys.stderr)
            return 2

    parents = episodes_path.read_bytes()
    pack = build_scenes(
        character,
        max_turns=args.max_turns,
        episodes_path=episodes_path,
        corpus_scenes_path=scenes_path,
    )
    data = json_bytes(pack)
    errors: list[str] = []
    with tempfile.TemporaryDirectory() as folder:
        staged = Path(folder) / character
        staged.mkdir()
        (staged / "canon_episodes.json").write_bytes(parents)
        (staged / output_path.name).write_bytes(data)
        check_corpus(corpus_dir, staged, errors)
    if errors:
        raise ValueError("\n".join(errors[:10]))
    if parents != episodes_path.read_bytes():
        raise RuntimeError("Parent episodes changed while building")
    batch.publish({output_path: data}, apply=args.apply, output_dir=args.output_dir)
    turns = sum(len(s["turns"]) for s in pack["scenes"])
    chars = sum(len(t["jp_text"]) for s in pack["scenes"] for t in s["turns"])
    print(
        f"[build_canon_scenes] candidate {output_path} scenes={len(pack['scenes'])} "
        f"turns={turns} jp_chars={chars}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
