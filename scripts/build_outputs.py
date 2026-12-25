"""Allowlisted, preview-first publication for local JSON and JSONL builders."""

import argparse
import difflib
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def add_output_options(parser: argparse.ArgumentParser) -> None:
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview only (default)")
    mode.add_argument(
        "--apply", action="store_true", help="Publish the selected group to the repository"
    )
    mode.add_argument(
        "--output-dir", type=Path, help="Export to an empty directory outside the repository"
    )


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def _read(path: Path) -> bytes | None:
    return path.read_bytes() if path.exists() else None


def _replace(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class BuildBatch:
    """Snapshot every output before computing candidates, then publish or restore as a group."""

    def __init__(self, root: Path, paths: list[Path]) -> None:
        self.root = root.resolve()
        self.original: dict[Path, bytes | None] = {}
        for path in paths:
            if (
                not path.is_absolute()
                or not path.is_relative_to(self.root)
                or ".." in path.parts
                or path.resolve() != path
                or path in self.original
                or path.suffix not in {".json", ".jsonl"}
            ):
                raise ValueError(f"Unsafe or duplicate build target: {path}")
            self.original[path] = _read(path)

    def publish(
        self,
        outputs: dict[Path, bytes],
        *,
        apply: bool = False,
        output_dir: Path | None = None,
    ) -> None:
        if not self.original or self.original.keys() != outputs.keys():
            raise ValueError("Generated targets do not match the approved group")
        if apply and output_dir is not None:
            raise ValueError("Choose either export or apply")
        export = output_dir.resolve() if output_dir is not None else None
        if export and (
            export.is_relative_to(self.root) or (export.exists() and any(export.iterdir()))
        ):
            raise ValueError("Export requires an empty directory outside the repository")

        with tempfile.TemporaryDirectory(prefix="asset-build-") as folder:
            pending: dict[Path, tuple[Path, bytes | None]] = {}
            for path, old in self.original.items():
                rel = path.relative_to(self.root)
                data = outputs[path]
                if not data.strip():
                    raise ValueError(f"Empty output: {rel}")
                if path.suffix == ".jsonl":
                    for line in data.splitlines():
                        json.loads(line)
                else:
                    json.loads(data)
                stage = Path(folder) / rel
                stage.parent.mkdir(parents=True, exist_ok=True)
                stage.write_bytes(data)
                before = hashlib.sha256(old).hexdigest()[:12] if old is not None else "new"
                after = hashlib.sha256(data).hexdigest()[:12]
                print(f"{rel.as_posix()}  {before} -> {after} ({len(data)} bytes)")
                if old != data and path.name == "character_card.json":
                    print(
                        "\n".join(
                            difflib.unified_diff(
                                (old or b"").decode().splitlines(),
                                data.decode().splitlines(),
                                fromfile=rel.as_posix(),
                                tofile="candidate",
                                lineterm="",
                            )
                        )
                    )
                if export:
                    pending[export / rel] = (stage, None)
                elif apply and old != data:
                    pending[path] = (stage, old)

            if not apply and not export:
                print("Preview only. No assets written.")
                return
            for path, old in self.original.items():
                if path.resolve() != path or _read(path) != old:
                    raise RuntimeError(f"Target changed during build: {path}")

            written: list[Path] = []
            try:
                for path, (stage, expected) in pending.items():
                    if path.resolve() != path or _read(path) != expected:
                        raise RuntimeError(f"Target changed during publication: {path}")
                    _replace(path, stage.read_bytes())
                    written.append(path)
            except BaseException:
                failed: list[Path] = []
                for path in reversed(written):
                    candidate, previous = pending[path]
                    try:
                        if path.resolve() != path or _read(path) != candidate.read_bytes():
                            failed.append(path)
                        elif previous is None:
                            path.unlink()
                        else:
                            _replace(path, previous)
                    except OSError:
                        failed.append(path)
                if failed:
                    raise RuntimeError(f"Manual recovery required for {failed}") from None
                raise
            print(f"Published {len(written)} file(s) to {export or self.root}")
