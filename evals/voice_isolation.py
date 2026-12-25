"""Read-only evaluation inputs. Never import the runtime story packs in the independent arm."""

import json
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

EVIDENCE_KEYS = (
    "injected_canon_ids", "injected_canon_scene_ids", "injected_canon_line_ids",
    "injected_world_fact_ids",
)


def assert_no_references(text: str, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        for key in ("story_id", "reference_jp"):
            if not row.get(key) or row[key] in text:
                raise ValueError(f"Independent voice input contains or lacks a protected {key}")


def check_trace(trace: dict[str, Any], rows: list[dict[str, Any]]) -> list[str]:
    ids = [item for key in EVIDENCE_KEYS for item in trace.get(key, [])]
    rag = trace.get("rag_retrieval", {})
    hits = any(rag.get(key) for key in (
        "canon_story_hits", "canon_scene_hits", "canon_line_hits", "world_canon_hits",
        "style_exemplar_hits", "canon_top_candidates",
    ))
    if hits or ids or trace.get("lorebook_hits") or trace.get("search_sources") or trace.get("has_web_research"):
        raise ValueError("Unexpected evidence in independent voice run")
    if trace.get("aborted") or not trace.get("ephemeral_tail"):
        raise ValueError("Missing prompt evidence in independent voice run")
    assert_no_references(trace["ephemeral_tail"], rows)
    return ids


@contextmanager
def benchmark_root(
    root: Path, mode: str, character_id: str, rows: list[dict[str, Any]],
) -> Iterator[Path]:
    if mode == "retrieval_assisted":
        yield root
        return
    if mode != "independent" or character_id != "fujita_kotone":
        raise ValueError("Independent mode requires the character matched to canon_pairs")
    with tempfile.TemporaryDirectory(prefix="voice-bench-") as folder:
        target = Path(folder)
        pack = Path("characters") / character_id
        (target / pack).mkdir(parents=True)
        # Allowlist inputs instead of relying on individual retrieval flags.
        for name in ("character_card.json", "initial_state.json", "voice_anchors.json"):
            src = root / pack / name
            data = json.loads(src.read_text(encoding="utf-8"))
            assert_no_references(json.dumps(data, ensure_ascii=False), rows)
            shutil.copyfile(src, target / pack / name)
        (target / pack / "lorebook.json").write_text('{"entries":[]}', encoding="utf-8")
        for directory, pattern in (("configs", "*.yaml"), ("prompts", "*.md")):
            (target / directory).mkdir()
            for path in (root / directory).glob(pattern):
                assert_no_references(path.read_text(encoding="utf-8"), rows)
                shutil.copyfile(path, target / directory / path.name)
        yield target
