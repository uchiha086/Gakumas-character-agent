#!/usr/bin/env python3
"""Incremental hygiene, markdown doc-link, and source-file scale check (B10 #33)."""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
_FENCE_RE = re.compile(r"```.*?```", flags=re.S)
_PRIVATE_DOC_NAMES = frozenset({"QQ_GROUP_REVIEW_20261223.md"})
_FORBIDDEN_LINK_SUBSTRINGS = ("botpy.log", "QQ_GROUP_REVIEW_")
_FORBIDDEN_LINK_PREFIXES = ("logs/", "data/", ".env")

# Legacy files already >800 lines post-B9b: warn until refactored down, fail if bloated past ceiling.
LEGACY_LINE_CEILINGS: dict[str, int] = {
    "backend/engine/orchestrator.py": 2650,
    "backend/adapters/qq_bot/console_ops.py": 1660,
    "backend/adapters/qq_bot/bridge.py": 1580,
    "backend/engine/layer2_context_rag/context_orchestrator.py": 1540,
    "backend/adapters/qq_bot/console_debug_ui.py": 1510,
    "backend/adapters/qq_bot/console_ui_html.py": 1450,
    "backend/adapters/sqlite_store.py": 1200,
    "backend/engine/layer2_context_rag/canon_retriever.py": 910,
    "backend/adapters/sqlite_store_writes.py": 890,
}


def _configure_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def _iter_doc_files(root: Path) -> list[Path]:
    docs: list[Path] = []
    for top in ("README.md", "AGENTS.md"):
        p = root / top
        if p.is_file():
            docs.append(p)
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        for p in sorted(docs_dir.rglob("*.md")):
            if p.name in _PRIVATE_DOC_NAMES:
                continue
            docs.append(p)
    return docs


def check_doc_links(root: Path = ROOT) -> list[str]:
    """Validate relative markdown links and reject links to private/ignored runtime paths."""
    errors: list[str] = []
    for md in _iter_doc_files(root):
        rel_md = md.relative_to(root).as_posix()
        text = _FENCE_RE.sub("", md.read_text(encoding="utf-8"))
        for match in _LINK_RE.finditer(text):
            raw_target = match.group(1).strip()
            path_part = raw_target.split("#", 1)[0].split("?", 1)[0].strip()
            if not path_part:
                continue
            if path_part.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            norm = re.sub(r"^(?:\.\.?/)+", "", path_part.replace("\\", "/"))
            if any(sub in norm for sub in _FORBIDDEN_LINK_SUBSTRINGS) or norm.startswith(
                _FORBIDDEN_LINK_PREFIXES
            ):
                errors.append(f"{rel_md}: forbidden link target '{raw_target}'")
                continue
            resolved = (md.parent / path_part).resolve()
            if not resolved.exists():
                errors.append(f"{rel_md}: broken relative link '{raw_target}'")
    return errors


def check_source_scale(
    root: Path = ROOT,
    *,
    max_new_file_lines: int = 800,
    legacy_ceilings: Mapping[str, int] | None = None,
) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for source file line counts."""
    ceilings = dict(LEGACY_LINE_CEILINGS if legacy_ceilings is None else legacy_ceilings)
    errors: list[str] = []
    warnings: list[str] = []
    scan_specs = (
        ("backend/engine", "*.py"),
        ("backend/adapters", "*.py"),
        ("backend/app", "*.py"),
        ("frontend/src", "*.ts"),
        ("frontend/src", "*.tsx"),
    )
    seen: set[Path] = set()
    for base, pattern in scan_specs:
        base_dir = root / base
        if not base_dir.is_dir():
            continue
        for path in sorted(base_dir.rglob(pattern)):
            if "__pycache__" in path.parts or path in seen:
                continue
            seen.add(path)
            rel = path.relative_to(root).as_posix()
            lines = len(path.read_text(encoding="utf-8").splitlines())
            if rel in ceilings:
                ceiling = ceilings[rel]
                if lines > ceiling:
                    errors.append(
                        f"{rel}: {lines} lines exceeds legacy ceiling {ceiling}"
                    )
                elif lines > max_new_file_lines:
                    warnings.append(
                        f"{rel}: {lines} lines (legacy ceiling {ceiling})"
                    )
            elif lines > max_new_file_lines:
                errors.append(
                    f"{rel}: {lines} lines exceeds new-file limit {max_new_file_lines}"
                )
    return errors, warnings


def main() -> int:
    _configure_utf8_stdio()
    link_errors = check_doc_links(ROOT)
    scale_errors, scale_warnings = check_source_scale(ROOT)
    for w in scale_warnings:
        print(f"[WARN] {w}")
    all_errors = [*link_errors, *scale_errors]
    for e in all_errors:
        print(f"[FAIL] {e}", file=sys.stderr)
    if all_errors:
        return 1
    print(
        f"[PASS] Hygiene & doc-link check passed "
        f"(link_errors=0, scale_errors=0, legacy_warnings={len(scale_warnings)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
