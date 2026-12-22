#!/usr/bin/env python3
"""Single-command local verification gate for anime-character-agent.

Runs:
  1. Architecture & boundary checks (scripts/check_architecture.py)
  2. Schema / template / config / prompt invariant checks (scripts/validate_assets.py)
  3. Layered Eval scaffold validation (evals/run_eval.py --layer all --mode scaffold)
  4. Backend quality tools (ruff / mypy / pytest) — auto-skipped until backend/ contains .py files.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"


@dataclass
class CheckResult:
    name: str
    status: str  # PASS | FAIL | SKIP
    elapsed_ms: int
    detail: str


def _configure_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def _clean_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Strip IPv6 brackets in NO_PROXY entries (e.g. [::1] -> ::1) that break httpx URLPattern."""
    env = dict(base if base is not None else os.environ)
    for key in ("NO_PROXY", "no_proxy"):
        if key not in env:
            continue
        tokens: list[str] = []
        for raw in env[key].split(","):
            item = raw.strip()
            if item.startswith("[") and item.endswith("]"):
                item = item[1:-1].strip()
            if item and item not in tokens:
                tokens.append(item)
        env[key] = ",".join(tokens)
    return env


def _tool_cmd(tool: str) -> list[str] | None:
    """Prefer current interpreter's module; fall back to PATH binary from another env."""
    if importlib.util.find_spec(tool) is not None:
        return [sys.executable, "-m", tool]
    found = shutil.which(tool)
    return [found] if found else None


def _run_step(name: str, cmd: list[str]) -> CheckResult:
    start = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_clean_env(),
    )
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    if proc.returncode == 0:
        return CheckResult(name, "PASS", elapsed_ms, "ok")

    if proc.stdout.strip():
        print(f"--- {name} stdout ---")
        print(proc.stdout.strip())
    if proc.stderr.strip():
        print(f"--- {name} stderr ---", file=sys.stderr)
        print(proc.stderr.strip(), file=sys.stderr)
    return CheckResult(name, "FAIL", elapsed_ms, f"exit {proc.returncode}")


def main() -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Run local verification gate.")
    parser.add_argument(
        "--strict-tools",
        action="store_true",
        help="Fail if ruff/mypy/pytest are not installed when backend/ contains Python code.",
    )
    args = parser.parse_args()

    results: list[CheckResult] = [
        _run_step("Architecture Check", [sys.executable, "scripts/check_architecture.py"]),
        _run_step("Asset & Invariant Validation", [sys.executable, "scripts/validate_assets.py"]),
        _run_step(
            "Eval Scaffold Validation",
            [sys.executable, "evals/run_eval.py", "--layer", "all", "--mode", "scaffold"],
        ),
    ]

    has_backend_py = BACKEND_DIR.exists() and any(BACKEND_DIR.rglob("*.py"))
    if not has_backend_py:
        results.append(
            CheckResult(
                "Backend Quality (ruff/mypy/pytest)",
                "SKIP",
                0,
                "backend/ not initialized yet",
            )
        )
    else:
        tool_specs = [
            ("Ruff Lint", "ruff", ["check", "backend", "scripts", "evals"]),
            ("Mypy Typecheck", "mypy", ["backend", "scripts", "evals"]),
            ("Pytest Unit Tests", "pytest", []),
        ]
        for label, binary, extra_args in tool_specs:
            base_cmd = _tool_cmd(binary)
            if base_cmd is None:
                if args.strict_tools:
                    results.append(CheckResult(label, "FAIL", 0, f"{binary} not installed"))
                else:
                    results.append(CheckResult(label, "SKIP", 0, f"{binary} not installed"))
            else:
                results.append(_run_step(label, [*base_cmd, *extra_args]))

    print("\n### Local Gate Summary")
    print("| Check | Status | Time | Detail |")
    print("| :--- | :--- | ---: | :--- |")
    for item in results:
        print(f"| {item.name} | {item.status} | {item.elapsed_ms} ms | {item.detail} |")

    failed = [item for item in results if item.status == "FAIL"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
