"""Regression tests for scripts/gate.py environment and tool invocation."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_gate_module():
    spec = importlib.util.spec_from_file_location("gate_script", REPO_ROOT / "scripts" / "gate.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_clean_env_normalizes_bracketed_ipv6_in_no_proxy() -> None:
    gate = _load_gate_module()
    src = {
        "NO_PROXY": "localhost,.localhost,127.0.0.1,[::1],::1",
        "no_proxy": "127.0.0.1,[::1]",
        "HTTP_PROXY": "http://127.0.0.1:1106",
        "OTHER": "[keep]",
    }
    cleaned = gate._clean_env(src)
    assert cleaned["NO_PROXY"] == "localhost,.localhost,127.0.0.1,::1"
    assert cleaned["no_proxy"] == "127.0.0.1,::1"
    assert cleaned["HTTP_PROXY"] == "http://127.0.0.1:1106"
    assert cleaned["OTHER"] == "[keep]"


def test_tool_cmd_prefers_current_interpreter_module_when_available(monkeypatch) -> None:
    gate = _load_gate_module()
    monkeypatch.setattr(gate.importlib.util, "find_spec", lambda name: object())
    cmd = gate._tool_cmd("pytest")
    assert cmd == [sys.executable, "-m", "pytest"]


def test_tool_cmd_missing_module_returns_none_without_path_fallback(monkeypatch) -> None:
    gate = _load_gate_module()
    monkeypatch.setattr(gate.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(
        gate.shutil, "which", lambda name: f"/fake/bin/{name}"
    )
    assert gate._tool_cmd("pytest") is None
    assert gate._tool_cmd("missing") is None


def test_missing_frontend_tool_blocks_delivery(monkeypatch) -> None:
    gate = _load_gate_module()
    monkeypatch.setattr(gate.shutil, "which", lambda _: None)
    assert gate._frontend_build().status == "FAIL"


def test_frontend_build_propagates_nonzero_exit(monkeypatch, tmp_path) -> None:
    gate = _load_gate_module()
    (tmp_path / "frontend/node_modules").mkdir(parents=True)
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate.shutil, "which", lambda _: "npm")
    seen = []

    def fail(cmd, **kwargs):
        seen.append(cmd)
        return gate.subprocess.CompletedProcess(cmd, 1, "", "TypeScript error")

    monkeypatch.setattr(gate.subprocess, "run", fail)
    assert gate._frontend_build().status == "FAIL"
    assert seen == [["npm", "--prefix", "frontend", "run", "build"]]
