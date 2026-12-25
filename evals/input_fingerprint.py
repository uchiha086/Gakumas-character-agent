"""Hash versioned evaluation inputs without relying on a clean Git index."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUTS = {
    "configs": "*.yaml", "characters": "*/*.json", "shared_canon": "*.json",
    "evals/datasets": "**/*.json*", "prompts": "*.md",
}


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


if __name__ == "__main__":
    print(json.dumps(fingerprints(), indent=2))
