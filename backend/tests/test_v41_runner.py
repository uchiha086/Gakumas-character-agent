"""Do not spend a request unless the sealed scripts, arms and budget match."""
from __future__ import annotations

import pytest
from evals import run_v41 as bench


@pytest.mark.asyncio
@pytest.mark.parametrize(("yes", "limit"), [(False, 96), (True, 95), (True, 97), (True, 480)])
async def test_unauthorized_stage_never_starts(tmp_path, monkeypatch, yes, limit):
    monkeypatch.setattr(bench, "fixtures", lambda _: pytest.fail("Budget check must be first"))
    with pytest.raises(ValueError, match="--yes"):
        await bench.execute(tmp_path, "pilot", True, yes, limit)
    assert not list(tmp_path.iterdir())


def test_scripts_use_disjoint_stage_ranges_and_authentic_bytes(tmp_path, monkeypatch):
    dev = [key for stage in ("pilot", "refine", "confirm") for key in bench.fixtures(stage)]
    assert dev == [f"D{i:02}" for i in range(1, 21)]
    assert sum(bench.LIMITS.values()) == 480
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    path = tmp_path / "evals/datasets/v41_private_holdout.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="sealed"):
        bench.fixtures("holdout")


def test_comparison_holds_sampling_and_profile_baseline_constant():
    a, b = [bench.variant(arm).options.model_dump() for arm in ("A", "G")]
    assert a.pop("private_library") == "reviewed"
    assert b.pop("private_library") == "profile"
    assert a == b
    assert a["private_temperature"] == 0.82
    assert a["private_selective"] and a["private_rhythm"] and a["private_attunement"]
    with pytest.raises(ValueError):
        bench.variant("unrecognized")


def reports():
    specs = {"sample": {"audience": "friend", "turns": list("一二三四五六")}}
    batch = []
    for arm, lib in bench.LIBRARIES.items():
        rows = [dict(scene="sample", arm=arm, audience="friend", turn=i, user=t,
                     model="test", sampling={"temperature": 0.82}, system_hash="shared",
                     usage={"completion_tokens": 1}) for i, t in enumerate("一二三四五六", 1)]
        batch.append(dict(arm=arm, calls=6, status="complete", policy={"private_library": lib}, rows=rows))
    return specs, batch


@pytest.mark.parametrize("fault", ["system", "sampling", "usage", "arm", "incomplete", "both", "policy"])
def test_rejects_unmatched_comparisons(fault):
    specs, batch = reports()
    bench.verify(batch, specs, True)
    row = batch[0]["rows"][0]
    if fault == "system":
        row["system_hash"] = "other"
    elif fault == "sampling":
        row["sampling"]["temperature"] = 1.2
    elif fault == "usage":
        row["usage"]["completion_tokens"] = 0
    elif fault == "arm":
        row["arm"] = "G"
    elif fault == "incomplete":
        batch[1]["calls"] -= 1
    elif fault == "both":
        for report in batch:
            report["rows"].pop()
    elif fault == "policy":
        batch[0]["policy"]["changed"] = True
    with pytest.raises((ValueError, RuntimeError)):
        bench.verify(batch, specs, True)
