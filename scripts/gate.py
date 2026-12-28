#!/usr/bin/env python3
"""Single-command local verification gate for anime-character-agent.

Single runtime: Python 3.12 (see `.python-version`). When invoked with another interpreter
(e.g. system `python` = 3.10), the script re-execs itself with the Python 3.12 launcher/binary.

Runs:
  1. Architecture & boundary checks (scripts/check_architecture.py)
  2. Schema / template / config / prompt invariant checks (scripts/validate_assets.py)
  3. Layered Eval scaffold validation (evals/run_eval.py --layer all --mode scaffold)
  4. Offline hard gates + offline BGE RAG eval (evals/run_eval.py --mode offline --require-rag; --no-rag skips)
  5. TypeScript check and production build (npm --prefix frontend run build).
  6. Backend quality tools via `[sys.executable, -m, ruff/mypy/pytest]` — default strict, missing tool FAILs.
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
TARGET_PYTHON_MINOR = (3, 12)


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


def _resolve_python312() -> list[str] | None:
    """Return command prefix for a Python 3.12 interpreter (env override -> py launcher -> PATH)."""
    override = os.environ.get("AGENT_PYTHON", "").strip()
    if override:
        return [override]
    if os.name == "nt" and shutil.which("py"):
        try:
            probe = subprocess.run(
                ["py", "-3.12", "-c", "import sys; print(sys.executable)"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
            )
            if probe.returncode == 0 and probe.stdout.strip():
                exe = probe.stdout.strip().splitlines()[-1].strip()
                return [exe]
        except Exception:
            pass
    found = shutil.which("python3.12") or shutil.which("python3")
    if found:
        probe = subprocess.run(
            [found, "-c", "import sys; assert sys.version_info[:2] == (3, 12); print(sys.executable)"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        if probe.returncode == 0 and probe.stdout.strip():
            return [probe.stdout.strip().splitlines()[-1].strip()]
    return None


def _reexec_if_needed() -> None:
    if sys.version_info[:2] == TARGET_PYTHON_MINOR:
        return
    if os.environ.get("AGENT_GATE_REEXEC") == "1":
        print(
            f"[FAIL] gate requires Python {TARGET_PYTHON_MINOR[0]}.{TARGET_PYTHON_MINOR[1]}, "
            f"got {sys.version.split()[0]}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    target = _resolve_python312()
    if target is None:
        print(
            "[FAIL] Python 3.12 interpreter not found (set AGENT_PYTHON=/path/to/python3.12).",
            file=sys.stderr,
        )
        raise SystemExit(1)
    env = _clean_env()
    env["AGENT_GATE_REEXEC"] = "1"
    script = str(Path(__file__).resolve())
    print(f"[gate] re-exec with Python 3.12: {target[0]}")
    proc = subprocess.run([*target, script, *sys.argv[1:]], cwd=ROOT, env=env)
    raise SystemExit(proc.returncode)


def _tool_cmd(tool: str) -> list[str] | None:
    """Strictly use the current interpreter's module; missing module returns None (no PATH fallback)."""
    if importlib.util.find_spec(tool) is None:
        return None
    return [sys.executable, "-m", tool]


def _frontend_build() -> CheckResult:
    name = "Frontend TypeScript + Vite"
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        return CheckResult(name, "FAIL", 0, "Install Node.js and npm")
    if not (ROOT / "frontend/node_modules").is_dir():
        return CheckResult(name, "FAIL", 0, "Run npm --prefix frontend ci")
    return _run_step(name, [npm, "--prefix", "frontend", "run", "build"])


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
        detail = "ok"
        if name == "Pytest Unit Tests" and proc.stdout.strip():
            detail = proc.stdout.strip().splitlines()[-1]
            for line in proc.stdout.splitlines():
                if line.startswith("SKIPPED"):
                    print(line)
        return CheckResult(name, "PASS", elapsed_ms, detail)

    if proc.stdout.strip():
        print(f"--- {name} stdout ---")
        print(proc.stdout.strip())
    if proc.stderr.strip():
        print(f"--- {name} stderr ---", file=sys.stderr)
        print(proc.stderr.strip(), file=sys.stderr)
    return CheckResult(name, "FAIL", elapsed_ms, f"exit {proc.returncode}")


def main() -> int:
    _configure_utf8_stdio()
    _reexec_if_needed()
    parser = argparse.ArgumentParser(description="Run local verification gate.")
    parser.add_argument(
        "--strict-tools",
        action="store_true",
        help="Deprecated compatibility flag: missing ruff/mypy/pytest modules already FAIL by default.",
    )
    parser.add_argument(
        "--no-rag",
        action="store_true",
        help="Skip offline BGE RAG + hard-gate execution (for pure-doc edits only).",
    )
    args = parser.parse_args()

    results: list[CheckResult] = [
        _run_step("Architecture Check", [sys.executable, "scripts/check_architecture.py"]),
        _run_step("Asset & Invariant Validation", [sys.executable, "scripts/validate_assets.py"]),
        _run_step("Offline QQ Stickers", [sys.executable, "-m", "evals.run_qq_stickers"]),
        _run_step("Hygiene & Doc Links", [sys.executable, "scripts/check_hygiene.py"]),
        _run_step(
            "Eval Scaffold Validation",
            [sys.executable, "evals/run_eval.py", "--layer", "all", "--mode", "scaffold"],
        ),
    ]
    if not args.no_rag:
        results.append(
            _run_step(
                "Offline Hard Gates & RAG",
                [
                    sys.executable,
                    "evals/run_eval.py",
                    "--mode",
                    "offline",
                    "--suite",
                    "all",
                    "--require-rag",
                ],
            )
        )

    results.append(_frontend_build())
    has_backend_py = BACKEND_DIR.exists() and any(BACKEND_DIR.rglob("*.py"))
    if not has_backend_py:
        results.append(CheckResult("Backend Quality (ruff/mypy/pytest)", "FAIL", 0, "backend/ missing"))
    else:
        tool_specs = [
            ("Ruff Lint", "ruff", ["check", "backend", "scripts", "evals"]),
            ("Mypy Typecheck", "mypy", ["backend", "scripts", "evals"]),
            ("Pytest Unit Tests", "pytest", ["-ra", "-o", "addopts=", "-q"]),
        ]
        for label, binary, extra_args in tool_specs:
            base_cmd = _tool_cmd(binary)
            if base_cmd is None:
                results.append(
                    CheckResult(
                        label,
                        "FAIL",
                        0,
                        f"{binary} module not installed for {sys.executable}",
                    )
                )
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
