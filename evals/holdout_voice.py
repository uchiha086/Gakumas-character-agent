"""Blind cross-character holdout sheets, kept separate from within-character A/B trials."""
from __future__ import annotations

import csv
import hashlib
import json
import secrets
from pathlib import Path
from typing import Any

KOTONE = "fujita_kotone"
MAO = "arimura_mao"
CHARACTERS = {KOTONE, MAO}
IMMUTABLE_FIELDS = ("run_id", "pair_id", "question", "left_answer", "right_answer")
VOTE_FIELD = "left_character_kotone_or_mao"
HEADERS = (*IMMUTABLE_FIELDS, VOTE_FIELD, "choice_confidence")


def voice_pairs(rows: list[dict[str, Any]]) -> dict[str, str]:
    """Every pair must have the same question and exactly one row per character."""
    questions: dict[str, str] = {}
    seen: dict[str, set[str]] = {}
    for row in rows:
        pid, cid, question = row.get("pair_id"), row.get("character_id"), row.get("question")
        if not isinstance(pid, str) or not pid.strip() or cid not in CHARACTERS:
            raise ValueError("invalid voice pair identity")
        if cid in seen.setdefault(pid, set()):
            raise ValueError(f"duplicate voice character for {pid}")
        seen[pid].add(cid)
        if not isinstance(question, str) or not question.strip() or questions.setdefault(pid, question) != question:
            raise ValueError(f"mismatched or empty voice prompt for {pid}")
    if not seen or any(cids != CHARACTERS for cids in seen.values()):
        raise ValueError("missing voice pair or character")
    return questions


def _fingerprint(row: dict[str, str]) -> str:
    payload = [row[key].replace("\r\n", "\n") for key in IMMUTABLE_FIELDS]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf8")).hexdigest()


def export_voice_sheet(
    questions: dict[str, str], answers: dict[tuple[str, str], str], out_dir: Path,
) -> dict[str, Any]:
    run_id = secrets.token_hex(16)
    out_dir.mkdir(parents=True, exist_ok=True)
    key_dir = out_dir / "private"
    key_dir.mkdir(exist_ok=True)
    blind_csv = out_dir / f"voice_holdout_blind_{run_id}.csv"
    key_path = key_dir / f"voice_holdout_key_{run_id}.json"
    keys: dict[str, dict[str, str]] = {}
    ids = list(questions)
    secrets.SystemRandom().shuffle(ids)
    with blind_csv.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HEADERS)
        writer.writeheader()
        for pid in ids:
            left, right = (KOTONE, MAO) if secrets.randbits(1) else (MAO, KOTONE)
            row = {
                "run_id": run_id, "pair_id": pid, "question": questions[pid],
                "left_answer": answers[pid, left], "right_answer": answers[pid, right],
            }
            keys[pid] = {"left": left, "fingerprint": _fingerprint(row)}
            writer.writerow(row)
    payload = json.dumps({"run_id": run_id, "pairs": keys}, ensure_ascii=False).encode("utf8")
    key_path.write_bytes(payload)
    return {
        "run_id": run_id, "blind_csv": str(blind_csv), "key_path": str(key_path),
        "key_hash": hashlib.sha256(payload).hexdigest(), "pairs": len(keys),
        "status": "incomplete", "match_rate": None, "proxy_metric": False,
        "note": "请仅分发 CSV。左侧角色填 kotone 或 mao，收齐后使用 --score-voice 回填。",
    }


def read_voice_votes(manifest: dict[str, Any], ratings: Path, key_path: Path) -> dict[str, Any]:
    payload = key_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["key_hash"]:
        raise ValueError("voice key does not match the original report")
    key = json.loads(payload)
    expected = key["pairs"]
    if not expected or key["run_id"] != manifest["run_id"] or len(expected) != manifest["pairs"]:
        raise ValueError("invalid voice run ID or pair count")
    aliases = {"kotone": KOTONE, "mao": MAO, KOTONE: KOTONE, MAO: MAO}
    seen: set[str] = set()
    correct = 0
    with ratings.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != list(HEADERS):
            raise ValueError("invalid voice rating columns")
        for row in reader:
            if None in row or any(field is None for field in row.values()):
                raise ValueError("malformed voice vote")
            pid = row["pair_id"]
            if pid in seen or pid not in expected:
                raise ValueError(f"duplicate or unknown voice pair {pid}")
            seen.add(pid)
            if row["run_id"] != key["run_id"] or _fingerprint(row) != expected[pid]["fingerprint"]:
                raise ValueError(f"voice input or answer changed for {pid}")
            choice = aliases.get(row[VOTE_FIELD].strip().lower())
            if choice is None:
                raise ValueError(f"missing or invalid voice rating for {pid}")
            correct += int(choice == expected[pid]["left"])
    if seen != set(expected):
        raise ValueError(f"missing votes for {len(expected) - len(seen)} voice pairs")
    return {
        "rated_pairs": len(seen), "correct": correct, "match_rate": correct / len(seen),
        "ratings_hash": hashlib.sha256(ratings.read_bytes()).hexdigest(),
    }
