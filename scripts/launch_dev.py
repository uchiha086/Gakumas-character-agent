#!/usr/bin/env python3
"""Reliable Windows/cross-platform one-click launcher for backend + frontend.

Starts the single-worker FastAPI backend (127.0.0.1:8000) and Vite dev server
(127.0.0.1:5173, or falls back to frontend/dist served on :8000), waits until
HTTP endpoints respond 200, and opens the browser directly into chat.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8000
FRONTEND_HOST = "127.0.0.1"
FRONTEND_PORT = 5173
BACKEND_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"
FRONTEND_URL = f"http://{FRONTEND_HOST}:{FRONTEND_PORT}"


def _configure_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def _http_get_text(url: str, timeout: float = 1.5) -> tuple[int, str] | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            status = int(resp.status)
            body = resp.read().decode("utf-8", errors="replace")
            return status, body
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def _can_run_backend(py_exe: str) -> bool:
    if not Path(py_exe).exists() and shutil.which(py_exe) is None:
        return False
    try:
        proc = subprocess.run(
            [py_exe, "-c", "import fastapi, uvicorn, aiosqlite"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _resolve_python() -> str | None:
    candidates = [sys.executable, r"E:\Anaconda\python.exe"]
    seen: set[str] = set()
    for cand in candidates:
        norm = os.path.normcase(cand)
        if norm in seen:
            continue
        seen.add(norm)
        if _can_run_backend(cand):
            return cand
    return None


def _spawn_service(cmd: list[str], cwd: Path) -> subprocess.Popen[bytes]:
    if os.name == "nt":
        return subprocess.Popen(
            cmd,
            cwd=str(cwd),
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )
    return subprocess.Popen(cmd, cwd=str(cwd))


def _terminate_tree(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def _wait_ready(
    *,
    target_url: str,
    spawned: list[tuple[str, subprocess.Popen[bytes]]],
    timeout_seconds: float,
) -> bool:
    deadline = time.monotonic() + timeout_seconds
    be_ok = False
    fe_ok = False
    while time.monotonic() < deadline:
        for label, proc in spawned:
            code = proc.poll()
            if code is not None:
                print(f"[ERROR] {label} 进程提前退出（exit={code}），请检查对应窗口日志。", file=sys.stderr)
                return False
        if not be_ok:
            res = _http_get_text(f"{BACKEND_URL}/api/health", timeout=1.5)
            be_ok = res is not None and res[0] == 200
        if not fe_ok:
            if target_url == BACKEND_URL:
                fe_ok = be_ok
            else:
                res = _http_get_text(target_url, timeout=1.5)
                fe_ok = res is not None and res[0] == 200
        if be_ok and fe_ok:
            return True
        time.sleep(0.5)
    return False


def main() -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Start backend and frontend console.")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Start services, verify HTTP 200 endpoints, then terminate spawned processes.",
    )
    parser.add_argument("--timeout", type=float, default=60.0, help="Readiness timeout in seconds.")
    args = parser.parse_args()

    print("============================================================")
    print("  Anime Character Agent — 一键启动器")
    print("============================================================")

    env_path = ROOT / ".env"
    if not env_path.exists():
        try:
            runtime_path = os.environ.get("QQ_RUNTIME_SETTINGS_FILE", "").strip()
            directory = (ROOT / runtime_path).parent if runtime_path else ROOT / "data"
            profile = json.loads((directory / "qq_llm_provider.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            profile = None
        if not isinstance(profile, dict) or profile.get("opencode_only") is not True:
            print("[ERROR] 未找到 .env 或已保存的 OpenCode Only 配置。", file=sys.stderr)
            return 1

    py_exe = _resolve_python()
    if py_exe is None:
        print("[ERROR] 未找到安装了 fastapi / uvicorn / aiosqlite 的 Python 3.12 环境。", file=sys.stderr)
        return 1

    spawned: list[tuple[str, subprocess.Popen[bytes]]] = []
    try:
        # 1. Backend
        if _http_get_text(f"{BACKEND_URL}/api/health", timeout=1.0) is not None:
            print(f"[OK] 后端已在运行：{BACKEND_URL}")
        else:
            print(f"[START] 启动后端：{BACKEND_URL} ({py_exe})")
            be_cmd = [
                py_exe,
                "-m",
                "uvicorn",
                "backend.app.main:create_app",
                "--factory",
                "--host",
                BACKEND_HOST,
                "--port",
                str(BACKEND_PORT),
                "--workers",
                "1",
            ]
            spawned.append(("Backend", _spawn_service(be_cmd, ROOT)))

        # 2. Frontend
        target_url = ""
        npm_cmd = shutil.which("npm.cmd") or shutil.which("npm")
        frontend_dir = ROOT / "frontend"
        if (frontend_dir / "node_modules").is_dir() and npm_cmd:
            target_url = FRONTEND_URL
            if _http_get_text(FRONTEND_URL, timeout=1.0) is not None:
                print(f"[OK] 前端已在运行：{FRONTEND_URL}")
            else:
                print(f"[START] 启动前端开发服务：{FRONTEND_URL}")
                fe_cmd = [
                    npm_cmd,
                    "run",
                    "dev",
                    "--",
                    "--host",
                    FRONTEND_HOST,
                    "--port",
                    str(FRONTEND_PORT),
                ]
                spawned.append(("Frontend", _spawn_service(fe_cmd, frontend_dir)))
        elif (frontend_dir / "dist" / "index.html").is_file():
            target_url = BACKEND_URL
            print(f"[INFO] 使用已构建的 frontend/dist：{target_url}")
        else:
            print("[ERROR] 未找到 frontend/node_modules 或 frontend/dist，请先执行 cd frontend && npm install。", file=sys.stderr)
            return 1

        # 3. Wait until ready
        print(f"[WAIT] 正在等待前后端就绪（最长 {int(args.timeout)} 秒，首次加载 BGE 模型会稍慢）...")
        ready = _wait_ready(target_url=target_url, spawned=spawned, timeout_seconds=args.timeout)
        if not ready:
            print("[ERROR] 服务未能在超时时间内就绪，请检查弹出的后端/前端窗口日志。", file=sys.stderr)
            return 1

        # 4. Verify character list API
        chars_res = _http_get_text(f"{BACKEND_URL}/api/characters", timeout=3.0)
        if chars_res is None or chars_res[0] != 200:
            print("[ERROR] /api/characters 检查失败。", file=sys.stderr)
            return 1
        chars_data = json.loads(chars_res[1])
        char_ids = [str(c.get("id", "")) for c in chars_data] if isinstance(chars_data, list) else []
        _ = _http_get_text(f"{BACKEND_URL}/api/sessions", timeout=3.0)
        print(f"[OK] 服务全部就绪！已加载角色：{char_ids}")

        if args.smoke_test:
            fe_res = _http_get_text(target_url, timeout=3.0)
            assert fe_res is not None and fe_res[0] == 200, "Frontend HTTP check failed"
            print(f"[PASS] Smoke test passed: backend={BACKEND_URL}, frontend={target_url}, chars={char_ids}")
            return 0

        if not args.no_browser:
            print(f"[OPEN] 正在打开浏览器：{target_url}")
            webbrowser.open(target_url)

        print("\n启动完成！页面打开后会自动进入与藤田琴音的对话。")
        print("如需停止服务，直接关闭弹出的后端和前端控制台窗口即可。")
        return 0
    finally:
        if args.smoke_test:
            for _, proc in spawned:
                _terminate_tree(proc)


if __name__ == "__main__":
    raise SystemExit(main())
