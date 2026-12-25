"""B10 #33 hygiene, markdown link, and source-scale gate tests."""

from __future__ import annotations

from pathlib import Path

from scripts.check_hygiene import ROOT, check_doc_links, check_source_scale


def test_real_repo_passes_doc_links_and_source_scale() -> None:
    assert check_doc_links(ROOT) == []
    errors, warnings = check_source_scale(ROOT)
    assert errors == []
    assert any("backend/engine/orchestrator.py" in w for w in warnings)


def test_broken_relative_markdown_link_is_caught(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("See [missing](./does_not_exist.md)\n", encoding="utf-8")
    errors = check_doc_links(tmp_path)
    assert len(errors) == 1
    assert "does_not_exist.md" in errors[0]


def test_forbidden_private_and_runtime_links_are_caught(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "foo.log").write_text("x", encoding="utf-8")
    (tmp_path / ".env").write_text("KEY=1", encoding="utf-8")
    (docs / "bad.md").write_text(
        "[log](../logs/foo.log) and [env](../.env)\n",
        encoding="utf-8",
    )
    errors = check_doc_links(tmp_path)
    assert len(errors) == 2
    assert any("logs/foo.log" in e for e in errors)
    assert any(".env" in e for e in errors)


def test_new_oversized_file_and_legacy_ceiling_breach_are_caught(tmp_path: Path) -> None:
    eng = tmp_path / "backend" / "engine"
    eng.mkdir(parents=True)
    (eng / "new_big.py").write_text("x = 1\n" * 805, encoding="utf-8")
    (eng / "legacy_big.py").write_text("x = 1\n" * 920, encoding="utf-8")

    errors, warnings = check_source_scale(
        tmp_path,
        max_new_file_lines=800,
        legacy_ceilings={"backend/engine/legacy_big.py": 900},
    )
    assert warnings == []
    assert len(errors) == 2
    assert any("new_big.py" in e for e in errors)
    assert any("legacy_big.py" in e for e in errors)
