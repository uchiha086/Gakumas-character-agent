#!/usr/bin/env python3
"""Mechanical architecture & boundary guardrail checker for anime-character-agent.

Checks:
  1. AGENTS.md exists and is strictly <= 100 lines.
  2. Legacy root src/ directory does not exist.
  3. Required governance/config/eval/script scaffold files exist.
  4. AST import boundary check on backend/engine/** (auto-runs once backend/ has .py files):
     - Enforces 4-layer DAG: shared (0) -> layer1 (1) -> layer2 (2) -> layer3 (3) -> layer4 (4).
     - Forbids importing backend.app / app or concrete I/O SDKs inside backend/engine/**.
     - Forbids hardcoding concrete character IDs from characters/<id>/ inside backend/engine/**.

Use --self-test to verify the AST checker in-memory against synthetic valid and violating modules.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENTS_MD = ROOT / "AGENTS.md"
AGENTS_MAX_LINES = 100
LEGACY_SRC = ROOT / "src"
BACKEND_ENGINE = ROOT / "backend" / "engine"
CHARACTERS_DIR = ROOT / "characters"

REQUIRED_FILES = (
    "AGENTS.md",
    ".github/pull_request_template.md",
    "configs/pipeline.config.yaml",
    "configs/gates.rules.yaml",
    "evals/run_eval.py",
    "scripts/gate.py",
    "scripts/validate_assets.py",
    "scripts/add_regression.py",
)

LAYER_RANKS: dict[str, int] = {
    "shared": 0,
    "layer1_perception": 1,
    "layer2_context_rag": 2,
    "layer3_agent_loop": 3,
    "layer4_post_gate": 4,
}

FORBIDDEN_ENGINE_IO_ROOTS = frozenset(
    {"openai", "aiosqlite", "fastembed", "fastapi", "uvicorn", "httpx", "sqlite3"}
)
FORBIDDEN_APP_PREFIXES = ("app", "backend.app", "adapters", "backend.adapters")
COMPOSITION_RANK = max(LAYER_RANKS.values()) + 1

# Explicit ranks for modules directly under backend/engine/ (no implicit layer-skip loophole).
ROOT_MODULE_RANKS: dict[str, int] = {
    "orchestrator.py": COMPOSITION_RANK,
    "dialogue_pipeline.py": COMPOSITION_RANK,
    "retrieval_stage.py": LAYER_RANKS["layer2_context_rag"],
    "turn_research.py": LAYER_RANKS["layer2_context_rag"],
    "replay.py": LAYER_RANKS["layer4_post_gate"],
}

# Rare generic words that collide with a character name substring; reviewed when adding names.
CHARACTER_SUBSTRING_WHITELIST: frozenset[str] = frozenset()


def _configure_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def _extract_imported_modules(
    tree: ast.AST, package_parts: list[str] | None = None
) -> list[tuple[int, str]]:
    """Return list of (lineno, absolute_dotted_module) imported by an AST (incl. relative/alias imports)."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = list(package_parts or [])
                cut = max(0, len(base) - (node.level - 1))
                prefix_parts = base[:cut]
                if node.module:
                    prefix_parts.extend(node.module.split("."))
                base_mod = ".".join(prefix_parts)
            else:
                base_mod = node.module or ""
            if base_mod:
                found.append((node.lineno, base_mod))
            for alias in node.names:
                if alias.name != "*":
                    combined = f"{base_mod}.{alias.name}" if base_mod else alias.name
                    found.append((node.lineno, combined))
    return found


def _resolve_target_layer(module_name: str, current_layer: str | None) -> str | None:
    parts = module_name.split(".")
    for layer_name in LAYER_RANKS:
        if layer_name in parts:
            return layer_name
    if current_layer and parts[0] in LAYER_RANKS:
        return parts[0]
    return None


def _check_engine_module_source(
    *,
    source: str,
    rel_label: str,
    current_layer: str | None,
    character_ids: set[str],
    package_parts: list[str] | None = None,
    root_modules: set[str] | None = None,
    current_rank_override: int | None = None,
) -> list[str]:
    violations: list[str] = []
    try:
        tree = ast.parse(source, filename=rel_label)
    except SyntaxError as exc:
        return [f"{rel_label}:{exc.lineno}: syntax error: {exc.msg}"]

    if current_rank_override is not None:
        current_rank = current_rank_override
    else:
        current_rank = LAYER_RANKS[current_layer] if current_layer is not None else COMPOSITION_RANK
    current_label = current_layer if current_layer is not None else "engine_root"

    for lineno, mod in _extract_imported_modules(tree, package_parts):
        root_pkg = mod.split(".")[0]
        if root_pkg in FORBIDDEN_ENGINE_IO_ROOTS:
            violations.append(
                f"{rel_label}:{lineno}: forbidden concrete I/O SDK import '{mod}' inside backend/engine/"
            )
            continue

        if any(mod == prefix or mod.startswith(prefix + ".") for prefix in FORBIDDEN_APP_PREFIXES):
            violations.append(
                f"{rel_label}:{lineno}: forbidden backend app import '{mod}' inside backend/engine/"
            )
            continue

        if current_rank < COMPOSITION_RANK and root_modules and mod in root_modules:
            violations.append(
                f"{rel_label}:{lineno}: layer '{current_label}' must not import engine root module '{mod}'"
            )
            continue

        target_layer = _resolve_target_layer(mod, current_layer)
        if target_layer is not None and LAYER_RANKS[target_layer] > current_rank:
            violations.append(
                f"{rel_label}:{lineno}: upward layer dependency "
                f"'{current_label}' (rank {current_rank}) -> "
                f"'{target_layer}' (rank {LAYER_RANKS[target_layer]}) via '{mod}'"
            )

    if character_ids:
        substring_tokens = [
            tok for tok in character_ids
            if len(tok) >= 2 and tok not in CHARACTER_SUBSTRING_WHITELIST
        ]
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value
                if val in character_ids:
                    violations.append(
                        f"{rel_label}:{node.lineno}: hardcoded character ID/name '{val}' inside backend/engine/"
                    )
                elif any(tok in val for tok in substring_tokens):
                    violations.append(
                        f"{rel_label}:{node.lineno}: hardcoded character name/id substring inside '{val[:40]}' in backend/engine/"
                    )

    return violations


def _discover_character_ids(characters_dir: Path) -> set[str]:
    if not characters_dir.exists():
        return set()
    return {
        entry.name
        for entry in characters_dir.iterdir()
        if entry.is_dir() and not entry.name.startswith(".")
    }


def _discover_character_names(characters_dir: Path) -> set[str]:
    names: set[str] = set()
    if not characters_dir.exists():
        return names
    for entry in characters_dir.iterdir():
        card_path = entry / "character_card.json"
        if entry.is_dir() and not entry.name.startswith(".") and card_path.exists():
            try:
                data = json.loads(card_path.read_text(encoding="utf-8"))
                name = str(data.get("name", "")).strip()
                if len(name) >= 2:
                    names.add(name)
                for alias in data.get("aliases") or []:
                    alias_s = str(alias).strip()
                    if len(alias_s) >= 2:
                        names.add(alias_s)
            except Exception:
                continue
    return names


def check_prompts_decontamination(prompts_dir: Path, characters_dir: Path) -> list[str]:
    if not prompts_dir.exists():
        return []
    forbidden = _discover_character_ids(characters_dir) | _discover_character_names(characters_dir)
    if not forbidden:
        return []
    violations: list[str] = []
    for md_file in sorted(prompts_dir.glob("*.md")):
        text = md_file.read_text(encoding="utf-8")
        rel_label = str(md_file.relative_to(ROOT))
        for term in sorted(forbidden):
            if term in text:
                violations.append(
                    f"{rel_label}: hardcoded character id/name '{term}' inside generic prompts/"
                )
    return violations


def check_backend_ast(backend_engine_dir: Path, characters_dir: Path) -> tuple[list[str], int]:
    """Validate all Python files under backend/engine/. Returns (violations, files_checked)."""
    if not backend_engine_dir.exists():
        return [], 0
    py_files = sorted(backend_engine_dir.rglob("*.py"))
    if not py_files:
        return [], 0

    character_tokens = _discover_character_ids(characters_dir) | _discover_character_names(characters_dir)
    root_modules: set[str] = set()
    for direct in backend_engine_dir.glob("*.py"):
        if direct.stem != "__init__":
            root_modules.add(f"backend.engine.{direct.stem}")
    violations: list[str] = []
    for py_file in py_files:
        rel_parts = py_file.relative_to(backend_engine_dir).parts
        current_layer = rel_parts[0] if rel_parts and rel_parts[0] in LAYER_RANKS else None
        if (
            current_layer is None
            and rel_parts
            and rel_parts[0] != "__init__.py"
            and rel_parts[0] not in ROOT_MODULE_RANKS
        ):
            violations.append(
                f"{py_file.relative_to(ROOT)}: unregistered engine root module '{rel_parts[0]}'; "
                "declare explicit rank in ROOT_MODULE_RANKS"
            )
            continue
        root_rank = (
            ROOT_MODULE_RANKS.get(rel_parts[0], 0)
            if current_layer is None and rel_parts
            else None
        )
        pkg_parts = ["backend", "engine", *rel_parts[:-1]]
        source = py_file.read_text(encoding="utf-8")
        rel_label = str(py_file.relative_to(ROOT))
        violations.extend(
            _check_engine_module_source(
                source=source,
                rel_label=rel_label,
                current_layer=current_layer,
                character_ids=character_tokens,
                package_parts=pkg_parts,
                root_modules=root_modules,
                current_rank_override=root_rank,
            )
        )
    return violations, len(py_files)


def check_qq_bot_isolation(backend_dir: Path) -> list[str]:
    """Forbid non-qq_bot core modules from importing the optional backend.adapters.qq_bot package."""
    if not backend_dir.exists():
        return []
    targets = [
        *(backend_dir / "app").rglob("*.py"),
        *(backend_dir / "engine").rglob("*.py"),
        *(
            p for p in (backend_dir / "adapters").rglob("*.py")
            if "qq_bot" not in p.relative_to(backend_dir / "adapters").parts
        ),
    ]
    cli = backend_dir / "cli.py"
    if cli.exists():
        targets.append(cli)
    violations: list[str] = []
    for py_file in sorted(set(targets)):
        if "__pycache__" in py_file.parts:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for lineno, mod in _extract_imported_modules(tree):
            if mod == "backend.adapters.qq_bot" or mod.startswith("backend.adapters.qq_bot."):
                violations.append(
                    f"{py_file.relative_to(ROOT)}:{lineno}: forbidden import of optional '{mod}'"
                )
    return violations


def run_self_test() -> int:
    cases = [
        (
            "valid_downward_import",
            "layer2_context_rag",
            "from backend.engine.layer1_perception import pre_gate\nfrom backend.engine.shared import types\n",
            {"demo_char"},
            False,
        ),
        (
            "invalid_upward_import",
            "layer1_perception",
            "from backend.engine.layer3_agent_loop import generator\n",
            set(),
            True,
        ),
        (
            "invalid_io_sdk_import",
            "layer3_agent_loop",
            "import openai\n",
            set(),
            True,
        ),
        (
            "invalid_app_import",
            "layer4_post_gate",
            "from backend.app.api import chat_stream\n",
            set(),
            True,
        ),
        (
            "invalid_hardcoded_char_id",
            "layer2_context_rag",
            'DEFAULT_CHAR = "demo_char"\n',
            {"demo_char"},
            True,
        ),
        (
            "invalid_hardcoded_char_name",
            "layer2_context_rag",
            'GREETING = "示例角色"\n',
            {"demo_char", "示例角色"},
            True,
        ),
        (
            "invalid_relative_upward_import",
            "layer1_perception",
            "from ..layer3_agent_loop import dialogue_runner\n",
            set(),
            True,
        ),
        (
            "invalid_relative_from_import_alias",
            "layer2_context_rag",
            "from .. import layer4_post_gate\n",
            set(),
            True,
        ),
        (
            "valid_root_composition_imports_layers",
            None,
            "from backend.engine.layer4_post_gate import streaming_gate\n",
            set(),
            False,
        ),
        (
            "invalid_layer_imports_root_orchestrator",
            "layer3_agent_loop",
            "from backend.engine import orchestrator\n",
            set(),
            True,
        ),
        (
            "invalid_httpx_in_engine",
            "layer2_context_rag",
            "import httpx\n",
            set(),
            True,
        ),
        (
            "invalid_root_orchestrator_imports_app",
            None,
            "from backend.app.main import create_app\n",
            set(),
            True,
        ),
        (
            "invalid_root_orchestrator_imports_sdk",
            None,
            "import openai\n",
            set(),
            True,
        ),
        (
            "invalid_replay_root_imports_composition_root",
            None,
            "from backend.engine import orchestrator\n",
            set(),
            True,
        ),
        (
            "invalid_hardcoded_char_name_substring",
            "layer2_context_rag",
            'GREETING = "欢迎示例角色来到后台"\n',
            {"demo_char", "示例角色"},
            True,
        ),
        (
            "invalid_engine_imports_adapters",
            "layer2_context_rag",
            "from backend.adapters.asset_loader import load_config_yaml\n",
            set(),
            True,
        ),
        (
            "invalid_turn_research_imports_layer4",
            None,
            "from backend.engine.layer4_post_gate import evidence_gate\n",
            set(),
            True,
        ),
    ]

    failures: list[str] = []
    root_modules = {"backend.engine.orchestrator", "backend.engine.dialogue_pipeline"}
    for name, layer, source, char_ids, expect_violation in cases:
        override = (
            4 if name == "invalid_replay_root_imports_composition_root"
            else 2 if name == "invalid_turn_research_imports_layer4"
            else None
        )
        found = _check_engine_module_source(
            source=source,
            rel_label=f"<self-test:{name}>",
            current_layer=layer,
            character_ids=char_ids,
            package_parts=["backend", "engine", layer] if layer else ["backend", "engine"],
            root_modules=root_modules,
            current_rank_override=override,
        )
        has_violation = bool(found)
        if has_violation != expect_violation:
            failures.append(
                f"{name}: expected violation={expect_violation}, got {found}"
            )
        else:
            status = "CAUGHT" if has_violation else "ALLOWED"
            print(f"[PASS] {name}: {status}")

    if failures:
        for msg in failures:
            print(f"[FAIL] {msg}", file=sys.stderr)
        return 1
    print(f"AST boundary self-test passed ({len(cases)}/{len(cases)} cases).")
    return 0


def run_checks() -> int:
    errors: list[str] = []

    if not AGENTS_MD.exists():
        errors.append("Missing AGENTS.md at repository root.")
    else:
        line_count = len(AGENTS_MD.read_text(encoding="utf-8").splitlines())
        if line_count > AGENTS_MAX_LINES:
            errors.append(
                f"AGENTS.md has {line_count} lines (must be <= {AGENTS_MAX_LINES})."
            )
        else:
            print(f"[PASS] AGENTS.md line budget: {line_count}/{AGENTS_MAX_LINES} lines")

    if LEGACY_SRC.exists():
        errors.append("Legacy root src/ directory exists; keep it retired (engine code belongs in backend/engine/).")
    else:
        print("[PASS] Legacy src/ directory is retired")

    missing = [rel for rel in REQUIRED_FILES if not (ROOT / rel).exists()]
    if missing:
        for rel in missing:
            errors.append(f"Missing required scaffold file: {rel}")
    else:
        print(f"[PASS] Required scaffold files present ({len(REQUIRED_FILES)}/{len(REQUIRED_FILES)})")

    ast_violations, checked_count = check_backend_ast(BACKEND_ENGINE, CHARACTERS_DIR)
    if checked_count == 0:
        print("[SKIP] backend/engine/ AST boundary check (no Python files yet; run --self-test to verify rules)")
    elif ast_violations:
        errors.extend(ast_violations)
    else:
        print(f"[PASS] backend/engine/ AST boundary check ({checked_count} files)")

    prompt_violations = check_prompts_decontamination(ROOT / "prompts", CHARACTERS_DIR)
    if prompt_violations:
        errors.extend(prompt_violations)
    else:
        print("[PASS] prompts/ character-decontamination check")

    qq_iso_violations = check_qq_bot_isolation(ROOT / "backend")
    if qq_iso_violations:
        errors.extend(qq_iso_violations)
    else:
        print("[PASS] optional qq_bot isolation check")

    if errors:
        print("\nArchitecture check failed:", file=sys.stderr)
        for err in errors:
            print(f"- {err}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Check architecture & layer boundaries.")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run in-memory self-tests for the AST boundary checker.",
    )
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    return run_checks()


if __name__ == "__main__":
    raise SystemExit(main())
