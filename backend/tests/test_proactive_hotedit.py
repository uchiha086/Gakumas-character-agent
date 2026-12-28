"""Hot-editable proactive-reply params via console ops (live mutate + persist + clear)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.console_ops import ConsoleOps
from backend.adapters.qq_bot.console_ui_html import CONSOLE_HTML

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_console_only_unifies_manually_edited_scenes(tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to exercise the reply form")
    script = CONSOLE_HTML[CONSOLE_HTML.index("let runtimeSettings"):CONSOLE_HTML.index("/*__DEBUG_JS__")]
    probe = tmp_path / "reply.cjs"
    probe.write_text(script + """
const assert = require('node:assert/strict');
const fields = {};
const byId = id => fields[id] ??= {
  closest() { return this; }, setAttribute() {}, validity:{},
  get valueAsNumber() { return Number(this.value); },
};
const rates = ['conversationRate','relatedRate','casualRate'].map(byId);
const limit = {name:'quota_limit', validity:{}};
const inputs = [...rates,limit];
byId('replyForm').querySelectorAll = selector => selector === 'input' ? inputs : [limit];
byId('replyForm').reset = () => inputs.forEach(i => i.value = i.defaultValue);
byId('replyLimits').querySelectorAll = () => [limit];
byId('replyLimits').querySelector = () => null;
const data = {
  participation:{enabled:true,social_enabled:true}, group_chat:{mode:'normal'},
  understanding:{probabilities:{direct:1,continuation:1,personal:.7,familiar:.4,ambient:.2,meme:.1,open:.1},
                 passive_baseline:.02, quota_limit:3},
  runtime_settings:{random_reply_probability:.05},
};
renderReplySettings(data);
assert.deepEqual(rates.map(i=>i.value), ['100','','']);
assert.match(byId('relatedHint').textContent, /70%.*40%/);
assert.match(byId('casualHint').textContent, /20%.*10%.*10%/);
limit.valueAsNumber = limit.value = 4;
assert.deepEqual(replyChanges(), {understanding:{quota_limit:4}});
resetReplyForm();
rates[1].value = '33.75';
assert.deepEqual(replyChanges(), {understanding:{probabilities:{personal:.3375,familiar:.3375}}});
resetReplyForm();
rates[2].value = '0';
assert.deepEqual(replyChanges(), {understanding:{probabilities:{ambient:0,meme:0,open:0}}});
data.understanding.probabilities = {direct:.8,ambient:.2};
renderReplySettings(data);
rates[2].value = '30';
assert.deepEqual(replyChanges().understanding.probabilities,
    {ambient:.3,open:.3,meme:.3,continuation:.2,personal:.2,familiar:.2});
data.participation.enabled = false;
renderReplySettings(data);
assert.equal(rates[2].value, '5');
rates[2].value = '25';
assert.deepEqual(replyChanges(), {runtime_settings:{random_reply_probability:.25}});
""", encoding="utf-8")
    subprocess.run([node, str(probe)], check=True, timeout=15)


def _ops(tmp_path: Path, **defaults: float) -> tuple[ConsoleOps, Any]:
    assets = FileSystemAssetProvider(REPO_ROOT)
    assets.get_config().pipeline.understanding.probabilities.update(defaults)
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
    assert ops.get_group_params()["understanding_overrides"]["probabilities"] == {
        "ambient": 1.0, "meme": 0.0,
    }


def test_probability_patches_keep_unedited_values_and_follow_yaml_on_reload(tmp_path: Path) -> None:
    ops, cfg = _ops(tmp_path, future=0.012345, open=0.15836)
    uc = cfg.pipeline.understanding
    initial = dict(uc.probabilities)
    ops.update_group_params({"understanding": {"probabilities": {"ambient": 0.1765}}})
    patch = {"personal": 0.35, "familiar": 0.35}
    ops.update_group_params({"understanding": {"probabilities": patch}})
    edited = {"ambient": 0.1765, **patch}
    assert uc.probabilities == {**initial, **edited}
    probs = uc.probabilities
    ops.update_group_params({"understanding": {"quota_limit": 5}})
    assert uc.probabilities is probs
    state = json.loads((tmp_path / "console_ops_state.json").read_text(encoding="utf-8"))
    assert state["understanding_overrides"] == {"probabilities": edited, "quota_limit": 5}

    # Simulate a changed YAML file without touching the real configuration.
    _, fresh = _ops(tmp_path, future=0.2, open=0.01, personal=0.8)
    assert fresh.pipeline.understanding.probabilities == {
        **initial, "future": 0.2, "open": 0.01, **edited,
    }


def test_legacy_sparse_probabilities_keep_ambient_fallback_after_patch(tmp_path: Path) -> None:
    original = {"direct": 0.8, "custom": 0.456789}
    legacy = {"probabilities": original, "passive_baseline": 0.025}
    (tmp_path / "console_ops_state.json").write_text(
        json.dumps({"understanding_overrides": legacy}), encoding="utf-8",
    )
    ops, cfg = _ops(tmp_path)
    assert cfg.pipeline.understanding.probabilities == original
    ops.update_group_params({"understanding": {"probabilities": {"direct": 0.5}}})
    _, restored = _ops(tmp_path)
    uc = restored.pipeline.understanding
    assert uc.probabilities == {**original, "direct": 0.5}
    assert uc.probabilities.get("ambient", uc.passive_baseline) == 0.025


def test_legacy_runtime_probability_does_not_override_social_settings(tmp_path: Path) -> None:
    ops, cfg = _ops(tmp_path)
    cfg.pipeline.understanding.social_enabled = False
    before = dict(cfg.pipeline.understanding.probabilities)
    runtime: dict[str, Any] = {}
    ops.bridge.update_runtime_settings = runtime.update
    ops.bridge.get_runtime_settings = runtime.copy
    result = ops.update_group_params({"runtime_settings": {"random_reply_probability": 0.245}})
    assert result["runtime_settings"] == {"random_reply_probability": 0.245}
    assert result["understanding"]["probabilities"] == before
    assert not (tmp_path / "console_ops_state.json").exists()


@pytest.mark.parametrize("invalid", [
    {"group_chat": {"mode": "invalid"}},
    {"understanding": {"probabilities": {"open": "oops"}}},
    {"understanding": {"probabilities": {"open": "NaN"}}},
    {"understanding": {"probabilities": {"open": 0.6}, "quota_limit": 0}},
])
def test_invalid_combined_update_changes_nothing(tmp_path: Path, invalid: dict[str, Any]) -> None:
    ops, _ = _ops(tmp_path)
    runtime: dict[str, Any] = {}
    ops.bridge.update_runtime_settings = runtime.update
    before = ops.get_group_params()
    with pytest.raises(ValueError):
        ops.update_group_params({
            "runtime_settings": {"random_reply_probability": 0.55},
            "group_chat": {"mode": "quiet"},
            "understanding": {"probabilities": {"direct": 0.1}},
            **invalid,
        })
    assert runtime == {}
    assert ops.get_group_params() == before
    assert not (tmp_path / "console_ops_state.json").exists()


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
