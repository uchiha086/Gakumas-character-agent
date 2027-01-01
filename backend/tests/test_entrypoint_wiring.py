"""Entrypoint wiring parity and optional qq_bot isolation tests (Slice B1)."""

from __future__ import annotations

import ast

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.adapters.voice_model_store import InMemoryVoiceModelStore
from backend.qq_bot import build_live_orchestrator
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient


def test_core_modules_never_import_optional_qq_bot() -> None:
    backend_dir = REPO_ROOT / "backend"
    offenders: list[str] = []
    scan_targets = [
        *(backend_dir / "app").rglob("*.py"),
        *(backend_dir / "engine").rglob("*.py"),
        backend_dir / "cli.py",
        *(
            p for p in (backend_dir / "adapters").rglob("*.py")
            if "qq_bot" not in p.relative_to(backend_dir / "adapters").parts
        ),
    ]
    for py_file in sorted(set(scan_targets)):
        if "__pycache__" in py_file.parts:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "backend.adapters.qq_bot" or alias.name.startswith("backend.adapters.qq_bot."):
                        offenders.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "backend.adapters.qq_bot" or mod.startswith("backend.adapters.qq_bot."):
                    offenders.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}:{mod}")
    assert not offenders, f"Core modules import optional qq_bot: {offenders}"


@pytest.mark.asyncio
async def test_live_qq_orchestrator_wires_voice_store() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    try:
        voice = InMemoryVoiceModelStore(
            assets=assets,
            embedding_provider=None,
            tokenizer=PerCharacterJiebaTokenizer(),
        )
        orch = build_live_orchestrator(
            assets, store, ScriptedLLMClient(), None, None, None, voice_store=voice
        )
        assert orch._voice_store is voice
        await orch.shutdown()
    finally:
        await store.close()
