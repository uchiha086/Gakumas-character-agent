"""Hash versioned evaluation inputs and code tree without relying on a clean Git index."""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
INPUTS = {
    "configs": "*.yaml", "characters": "*/*.json", "shared_canon": "*.json",
    "evals/datasets": "**/*.json*", "prompts": "*.md",
}
CODE_DIRS = ("backend", "evals", "scripts")


def fingerprints(root: Path = ROOT) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for directory, pattern in INPUTS.items():
        files = sorted((root / directory).glob(pattern))
        if not files:
            raise ValueError(f"Missing evaluation inputs in {directory}")
        digest = hashlib.sha256()
        for path in files:
            raw = path.read_bytes().replace(b"\r\n", b"\n")
            digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
            digest.update(hashlib.sha256(raw).digest())
        hashes[directory] = digest.hexdigest()
    return hashes


def code_tree_hash(root: Path = ROOT) -> str:
    """Hash all Python source files under backend/, evals/, and scripts/ (CRLF-normalized)."""
    digest = hashlib.sha256()
    files: list[Path] = []
    for sub in CODE_DIRS:
        base = root / sub
        if not base.is_dir():
            continue
        for path in base.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            files.append(path)
    for path in sorted(files):
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(raw).digest())
    return digest.hexdigest()


def git_working_tree_state(root: Path = ROOT) -> dict[str, Any]:
    """Capture Git HEAD and working-tree dirtiness safely without failing outside a repo."""
    git_head = "unknown"
    dirty_count = 0
    try:
        head_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if head_proc.returncode == 0 and head_proc.stdout.strip():
            git_head = head_proc.stdout.strip()
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if status_proc.returncode == 0:
            dirty_count = len([ln for ln in status_proc.stdout.splitlines() if ln.strip()])
    except Exception:
        pass
    return {
        "git_head": git_head,
        "working_tree_dirty": dirty_count > 0,
        "dirty_file_count": dirty_count,
    }


def collect_eval_provenance(
    root: Path = ROOT,
    *,
    embedding_model: str | None = None,
    dialogue_model: str | None = None,
) -> dict[str, Any]:
    """Collect reproducible provenance metadata for evaluation reports."""
    state = git_working_tree_state(root)
    return {
        **state,
        "code_tree_hash": code_tree_hash(root),
        "input_hashes": fingerprints(root),
        "embedding_model": embedding_model,
        "dialogue_model": dialogue_model,
    }


if __name__ == "__main__":
    print(json.dumps(fingerprints(), indent=2))
