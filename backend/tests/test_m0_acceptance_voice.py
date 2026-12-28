"""Voice holdout must be scorable offline with a complete, unchanged blind sheet."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest
from backend.tests.conftest import FakeEmbeddingProvider, ScriptedLLMClient
from evals import run_holdout


@pytest.mark.asyncio
async def test_voice_export_is_not_a_pass_and_import_checks_each_pair(tmp_path: Path) -> None:
    dataset = tmp_path / "fixtures"
    dataset.mkdir()
    source = dataset / "voice_distinctiveness.jsonl"
    rows = run_holdout.load_holdout_subset("voice_distinctiveness")[:4]

    def write(items: list[dict[str, Any]]) -> None:
        source.write_text("\n".join(json.dumps(r) for r in items), encoding="utf8")

    async def invoke() -> tuple[int, dict[str, Any]]:
        return await run_holdout.run_online_holdout(
            subsets={"voice_distinctiveness"}, holdout_dir=dataset, out_dir=tmp_path, yes=True,
            llm_client=ScriptedLLMClient(), embedding_provider=FakeEmbeddingProvider(),
        )

    for mutation in (rows[:-1], rows + [rows[0]], [dict(rows[0], question="换题"), *rows[1:]]):
        write(mutation)
        code, report = await invoke()
        assert code and report["status"] == "incomplete"
    write(rows)
    code, report = await invoke()
    assert code == 4 and report["status"] == "incomplete"
    voice = report["subsets"]["voice_distinctiveness"]
    blind = Path(voice["blind_csv"])
    key = Path(voice["key_path"])
    assert blind.parent != key.parent
    source_report = Path(report["saved_to"])
    key_data = json.loads(key.read_text(encoding="utf8"))
    with blind.open(encoding="utf-8-sig", newline="") as fh:
        ballots = list(csv.DictReader(fh))
    assert len(ballots) == voice["pairs"] == 2
    assert all(not b["left_character_kotone_or_mao"] for b in ballots)

    def score(votes: list[dict[str, str]]) -> tuple[int, dict[str, Any]]:
        path = tmp_path / "rated.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(ballots[0]))
            writer.writeheader()
            writer.writerows(votes)
        return run_holdout.score_voice_report(source_report, path, key, tmp_path)

    assert score(ballots)[0] != 0
    for ballot in ballots:
        ballot["left_character_kotone_or_mao"] = key_data["pairs"][ballot["pair_id"]]["left"]
    code, scored = score(ballots)
    assert code == 0 and scored["metrics"]["voice_distinctiveness_match_rate"] == 1.0
    assert json.loads(source_report.read_text(encoding="utf8"))["status"] == "incomplete"
    b1, b2 = ballots
    for invalid in (
        [b1], [b1, b1], [b1, dict(b2, question="换题")], [b1, dict(b2, left_answer="换答")],
        [b1, dict(b2, run_id="wrong")], [b1, dict(b2, left_character_kotone_or_mao="other")],
    ):
        assert score(invalid)[0] != 0
    wrong = "arimura_mao" if b2["left_character_kotone_or_mao"] == "fujita_kotone" else "fujita_kotone"
    code, bad = score([b1, dict(b2, left_character_kotone_or_mao=wrong)])
    assert code == 1 and bad["metrics"]["voice_distinctiveness_match_rate"] == 0.5
    key.write_text("{}", encoding="utf8")
    assert score(ballots)[0] != 0
