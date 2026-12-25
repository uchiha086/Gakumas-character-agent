"""Synthetic-only builder safety checks."""

import json

import pytest
from scripts import build_canon_scenes as scenes
from scripts import build_derived_and_evals as pools
from scripts import build_outputs as guard
from scripts import build_voice_anchors as voice


def test_group_preview_export_and_conflict(tmp_path, capsys):
    root = tmp_path / "project"
    root.mkdir()
    path = root / "character_card.json"
    path.write_bytes(b'{"old":true}')
    batch = guard.BuildBatch(root, [path])
    data = {path: b'{"new":true}'}
    batch.publish(data)
    assert '+{"new":true}' in capsys.readouterr().out
    batch.publish(data, output_dir=tmp_path / "export")
    assert (tmp_path / "export" / path.name).read_bytes() == data[path]
    assert path.read_bytes() == b'{"old":true}'
    with pytest.raises(ValueError):
        batch.publish(data, output_dir=root / "bad")
    with pytest.raises(ValueError):
        batch.publish({root / "other.json": b"{}"}, apply=True)
    with pytest.raises(ValueError):
        guard.BuildBatch(root, [root / ".." / "escape.json"])
    path.write_bytes(b'{"edited":true}')
    with pytest.raises(RuntimeError):
        batch.publish(data, apply=True)
    assert path.read_bytes() == b'{"edited":true}'


def test_world_group_preflight_and_rollback(tmp_path, monkeypatch):
    paths = [tmp_path / p for p in ("world.json", "a/view.json", "b/view.json", "summary.json")]
    paths[0].write_bytes(b'{"old":1}')
    batch = guard.BuildBatch(tmp_path, paths)
    data = dict.fromkeys(paths, b"{}")
    with pytest.raises(ValueError):
        batch.publish({**data, paths[-1]: b"{"}, apply=True)
    assert paths[0].read_bytes() == b'{"old":1}'
    replace = guard.os.replace

    def fail_last(src, dst):
        if dst == paths[-1]:
            raise OSError("synthetic failure")
        replace(src, dst)

    monkeypatch.setattr(guard.os, "replace", fail_last)
    with pytest.raises(OSError, match="synthetic"):
        batch.publish(data, apply=True)
    assert paths[0].read_bytes() == b'{"old":1}'
    assert not any(p.exists() for p in paths[1:])


def test_voice_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(voice, "ROOT", tmp_path)
    monkeypatch.setattr(voice, "build_voice_anchors", lambda *_: {"test": True})
    with pytest.raises(SystemExit):
        voice.main(["--apply"])
    voice.main([])
    assert not list(tmp_path.rglob("*.json"))
    voice.main(["--apply", "--target", "anchors"])
    assert [p.name for p in tmp_path.rglob("*.json")] == ["voice_anchors.json"]


@pytest.mark.parametrize(
    "flags",
    [
        ["--target", "dev"],
        ["--target", "blind", "--allow-evals"],
        ["--target", "blind", "--allow-blind"],
    ],
)
def test_eval_authorization(tmp_path, monkeypatch, flags):
    monkeypatch.setattr(pools, "ROOT", tmp_path)
    with pytest.raises(SystemExit):
        pools.main(["--apply", *flags])
    assert not list(tmp_path.rglob("*"))


@pytest.mark.parametrize(
    "fault", ["speaker", "jp_text", "zh_ref", "start_line", "required_flags", "episode_id", None]
)
def test_scene_preflight(tmp_path, monkeypatch, fault):
    from scripts.import_corpus import _assign_split

    monkeypatch.setattr(scenes, "ROOT", tmp_path)
    sid = next(s for s in map(str, range(100)) if _assign_split(s) == "train")
    corpus = tmp_path / "corpus/test"
    dialogue = corpus / "dialogue"
    pack = tmp_path / "characters/test"
    dialogue.mkdir(parents=True)
    pack.mkdir(parents=True)
    base = {"split": "train", "story_id": sid}
    meta = {**base, "source_id": "s"}
    line = {"speaker": "A", "jp_text": "例", "zh_ref": "例子"}
    parent = {
        **base,
        "id": "e",
        "min_relationship_stage": "close",
        "required_flags": ["f"],
        "enabled": True,
    }
    story = {**meta, "source_ref": "ref", "lines": [{**line, "line_index": 0}], "line_count": 1}
    window = {
        **meta,
        "id": "w",
        "source_ref": "ref:0-0",
        "start_line": 0,
        "end_line": 0,
        "turns": [line],
    }
    (corpus / "sources.json").write_bytes(guard.json_bytes({"sources": [{"source_id": "s"}]}))
    (pack / "canon_episodes.json").write_bytes(
        guard.json_bytes({"character_id": "test", "episodes": [parent]})
    )
    (dialogue / "stories_full.jsonl").write_bytes(json.dumps(story).encode())
    if fault in line:
        line[fault] = "wrong"
    elif fault == "start_line":
        window[fault] = 1
    elif fault:
        original = scenes.build_scenes

        def broken(*args, **kwargs):
            result = original(*args, **kwargs)
            result["scenes"][0][fault] = [] if fault == "required_flags" else "orphan"
            return result

        monkeypatch.setattr(scenes, "build_scenes", broken)
    (dialogue / "multi_turn_scenes.jsonl").write_bytes(json.dumps(window).encode())
    output = pack / "canon_scenes.json"
    args = ["--character", "test", "--apply"]
    if fault:
        with pytest.raises(ValueError, match="source mismatch|parent or knowledge"):
            scenes.main(args)
        assert not output.exists()
    else:
        assert scenes.main(args) == 0
        assert json.loads(output.read_bytes())["scenes"][0]["start_line"] == 1


@pytest.mark.parametrize("target", ["derived", "dev", "blind"])
def test_only_selected_group_published(tmp_path, monkeypatch, target):
    monkeypatch.setattr(pools, "ROOT", tmp_path)
    corpus = tmp_path / "corpus/test"
    corpus.mkdir(parents=True)
    manifest = corpus / "manifest.json"
    manifest.write_bytes(b"{}")
    datasets = tmp_path / "evals/datasets"
    groups = {
        "derived": [
            corpus / p
            for p in (
                "derived/lorebook_candidates.jsonl",
                "derived/few_shot_candidates.jsonl",
                "behavior/personality.jsonl",
                "behavior/anti_patterns.jsonl",
            )
        ],
        "dev": [datasets / p for p in ("hard_gates.jsonl", "golden_behavior.jsonl")],
        "blind": [
            datasets / "blind" / (p + "_blind.jsonl")
            for p in ("rag_corpus", "rag_retrieval", "golden_behavior", "hard_gates")
        ],
    }

    def selected(outputs, root, cid):
        for path in groups[target]:
            pools._queue_jsonl(outputs, path, [{"id": "dummy"}])
        return {"dummy": 1}

    monkeypatch.setattr(
        pools,
        {
            "derived": "_build_derived_and_behavior",
            "dev": "_build_dev_evals",
            "blind": "_build_blind_evals",
        }[target],
        selected,
    )
    flags = {
        "derived": [],
        "dev": ["--target", "dev", "--allow-evals"],
        "blind": ["--target", "blind", "--allow-evals", "--allow-blind"],
    }
    pools.main(["--character-id", "test", "--apply", *flags[target]])
    assert set(tmp_path.rglob("*.jsonl")) == set(groups[target])
    assert (manifest.read_bytes() != b"{}") == (target == "derived")


def test_world_default_offline_preview(monkeypatch):
    from scripts import build_shared_canon as world

    seen = []

    async def capture(args):
        seen.append((args.offline, args.apply, args.output_dir))

    monkeypatch.setattr(world, "run_build", capture)
    world.main([])
    for flags in (["--force-llm"], ["--online", "--dry-run"], ["--app"]):
        with pytest.raises(SystemExit):
            world.main(flags)
    assert seen == [(True, False, None)]


def test_card_selection(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(voice, "ROOT", tmp_path)
    monkeypatch.setattr(voice, "update_mao", lambda card: card.update(version="changed"))
    path = tmp_path / "characters/arimura_mao/character_card.json"
    path.parent.mkdir(parents=True)
    original = guard.json_bytes({"id": path.parent.name, "version": "original"})
    path.write_bytes(original)
    flags = ["--target", "mao-card"]
    voice.main(flags)
    assert "changed" in capsys.readouterr().out and path.read_bytes() == original
    voice.main([*flags, "--apply"])
    assert json.loads(path.read_bytes())["version"] == "changed"
    assert list(tmp_path.rglob("*.json")) == [path]
