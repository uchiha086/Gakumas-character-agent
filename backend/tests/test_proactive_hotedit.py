"""Hot-editable proactive-reply params via console ops (live mutate + persist + clear)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.console_ops import ConsoleOps

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _ops(tmp_path: Path) -> tuple[ConsoleOps, Any]:
    assets = FileSystemAssetProvider(REPO_ROOT)
    reloads: list[int] = []
    orch = SimpleNamespace(
        async_queue=SimpleNamespace(add_event_listener=lambda fn: None),
        reload_config=lambda: reloads.append(1),
    )
    bridge = SimpleNamespace(
        assets=assets,
        orchestrator=orch,
        store=SimpleNamespace(db_file_path=tmp_path / "agent.db"),
        get_runtime_settings=lambda: {},
        update_runtime_settings=lambda u: {},
    )
    return ConsoleOps(bridge), assets.get_config()


def test_proactive_params_hot_edit_mutates_live_config(tmp_path: Path) -> None:
    ops, cfg = _ops(tmp_path)
    ops.update_group_params({"understanding": {
        "probabilities": {"direct": 1.0, "ambient": 0.05},
        "cooldown_seconds": 60,
        "quota_limit": 2,
        "quota_window": 300,
    }})
    uc = cfg.pipeline.understanding
    assert uc.probabilities["ambient"] == 0.05
    assert uc.probabilities["direct"] == 1.0
    assert uc.cooldown_seconds == 60
    assert uc.quota_limit == 2
    assert uc.quota_window == 300
    state = json.loads((tmp_path / "console_ops_state.json").read_text(encoding="utf-8"))
    assert state["understanding_overrides"]["cooldown_seconds"] == 60


def test_proactive_probabilities_clamped_to_unit_interval(tmp_path: Path) -> None:
    ops, cfg = _ops(tmp_path)
    ops.update_group_params({"understanding": {"probabilities": {"ambient": 5.0, "meme": -1.0}}})
    assert cfg.pipeline.understanding.probabilities["ambient"] == 1.0
    assert cfg.pipeline.understanding.probabilities["meme"] == 0.0


def test_proactive_overrides_reapplied_on_init_and_cleared(tmp_path: Path) -> None:
    ops, cfg = _ops(tmp_path)
    ops.update_group_params({"understanding": {"cooldown_seconds": 90}})
    assert cfg.pipeline.understanding.cooldown_seconds == 90
    # A fresh ConsoleOps over the same state file must re-apply persisted overrides.
    ops2, cfg2 = _ops(tmp_path)
    assert cfg2.pipeline.understanding.cooldown_seconds == 90
    ops2.clear_group_overrides()
    assert ops2._understanding_overrides == {}
    state = json.loads((tmp_path / "console_ops_state.json").read_text(encoding="utf-8"))
    assert state["understanding_overrides"] == {}
