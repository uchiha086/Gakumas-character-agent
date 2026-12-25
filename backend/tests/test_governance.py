"""B1/B2 acceptance checks use local fixtures and never send real messages."""

import asyncio
import json
import re
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import LlmChunk
from backend.tests.conftest import FakeEmbeddingProvider, ScriptedLLMClient
from evals.run_voice_bench import run_live_bench

ROOT = Path(__file__).resolve().parents[2]


def test_holdout_direct_entry_outside_project(tmp_path: Path) -> None:
    p = subprocess.run([sys.executable, "-E", str(ROOT / "evals/run_holdout.py"), "--help"],
                       cwd=tmp_path, capture_output=True, timeout=45)
    assert p.returncode == 0, p.stderr
    assert b"--subsets" in p.stdout


def test_docs_relative_links() -> None:
    files = [ROOT / "README.md", ROOT / "evals/README.md", *(ROOT / "docs").rglob("*.md")]
    missing = []
    for f in files:
        for url in re.findall(r"\]\(([^)]+)\)", f.read_text(encoding="utf8")):
            if ":" not in url and not (f.parent / url.split("#")[0]).exists():
                missing.append((f.name, url))
    assert not missing


def test_packs_and_train_only_event_sources(tmp_path: Path) -> None:
    assets = FileSystemAssetProvider(ROOT)
    ids = {c.id for c in assets.list_characters()}
    assert {"arimura_mao", "fujita_kotone"} <= ids
    for cid in ids:
        episodes = {e.id: e for e in assets.get_canon_episodes(cid).episodes}
        for event in assets.get_conversation_profile(cid).events:
            for ref in [event.cause, event.outcome, *event.process]:
                assert episodes[ref].split == "train"
        view = assets.get_knowledge_view(cid)
        assert not set(view.experienced_story_ids).intersection(view.public_known_story_ids)
    for folder in ("configs", "prompts"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    dest = tmp_path / "characters/char_template_001"
    dest.mkdir(parents=True)
    for src in (ROOT / "templates").glob("*.template.json"):
        shutil.copyfile(src, dest / src.name.replace(".template", ""))
    minimal = FileSystemAssetProvider(tmp_path)
    cid = "char_template_001"
    assert [card.id for card in minimal.list_characters()] == [cid]
    assert not minimal.get_canon_scenes(cid).scenes
    assert not minimal.get_canon_episodes(cid).episodes
    assert not minimal.get_relationships(cid).entries
    assert minimal.get_initial_state(cid, "new").turn_count == 0


@pytest.mark.asyncio
async def test_cancel_releases_session_without_persisting_unflushed_turn() -> None:
    started = asyncio.Event()

    class Pending(ScriptedLLMClient):
        async def stream_chat(self, **kwargs: Any) -> AsyncIterator[LlmChunk]:
            started.set()
            await asyncio.Event().wait()
            yield LlmChunk(delta="unreachable")

    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        assets = FileSystemAssetProvider(ROOT)
        await store.create_session(assets.get_initial_state("arimura_mao", "cancel"))
        engine = TurnOrchestrator(assets=assets, store=store, llm_client=Pending())

        async def consume() -> None:
            async for _ in engine.run_turn_stream(session_id="cancel", user_input="你好"):
                pass

        task = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(started.wait(), 15)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        with engine.reserve_session("cancel"):
            assert (await store.get_state("cancel")).turn_count == 0
            assert not await store.get_messages("cancel")
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_independent_voice_run_excludes_story_assets(tmp_path: Path) -> None:
    client = ScriptedLLMClient()
    rc, result = await run_live_bench(
        label="independent", reference_mode="independent", canon_limit=2, drift_limit=2,
        long_turns=2, out_dir=tmp_path, llm_client=client, embedding_provider=FakeEmbeddingProvider(),
    )
    assert rc == 0 and result["reference_mode"] == "independent"
    assert len(result["canon_items"]) == 2
    assert all(not row["evidence_ids"] for row in result["canon_items"])
    messages = json.dumps(client.recorded_messages, ensure_ascii=False)
    for row in result["canon_items"]:
        assert row["reference_jp"] not in messages
        assert row["story_id"] not in messages


def test_reference_guard_fails_closed() -> None:
    from evals.voice_isolation import check_trace

    refs = [{"story_id": "blind-42", "reference_jp": "未公開の台詞"}]
    clean = {"ephemeral_tail": "没有命中"}
    assert not check_trace(clean, refs)
    for update in ({"injected_canon_scene_ids": ["other"]}, {"ephemeral_tail": "blind-42"},
                   {"rag_retrieval": {"canon_story_hits": ["x"]}},
                   {"ephemeral_tail": "未公開の台詞"}, {"search_sources": ["outside"]}):
        with pytest.raises(ValueError):
            check_trace({**clean, **update}, refs)


def test_mixed_modes_cannot_be_blind_compared(tmp_path: Path) -> None:
    from evals.run_voice_bench import write_blind_sheet

    reports = [tmp_path / "a.json", tmp_path / "b.json"]
    for report, mode in zip(reports, ["independent", "retrieval_assisted"], strict=True):
        report.write_text(json.dumps({"reference_mode": mode}), encoding="utf8")
    with pytest.raises(ValueError, match="different reference modes"):
        write_blind_sheet(reports[0], reports[1], tmp_path)
