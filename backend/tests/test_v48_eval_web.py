"""Offline-only evaluation harness checks. No provider configuration or QQ data."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from evals import run_v48_web as runner
from evals.v48_ballot import FACT_FIELDS, ballots, facts_score, prepare, score, validate
from evals.v48_cases import DEV, FROZEN, ONLINE, FrozenPages


def test_splits_and_first_small_holdout_are_balanced() -> None:
    groups = (*DEV, *FROZEN, *ONLINE)
    assert len(set(s.name for s in groups)) == len(groups)
    assert len(set(s.turns[0] for s in groups)) == len(groups)
    assert [len(FROZEN), len(ONLINE)] == [24, 12]
    assert all(len(s.turns) == (2 if s.online else 3) for s in groups)
    assert all(len(s.pages) == 2 for s in FROZEN if not s.social)
    first = runner.scenes(runner.arguments(["test", "--limit", "8"]))
    assert len(first) == 12 and sum(s.group for s in first) == 6
    assert sum(s.online for s in first) == 4 and sum(s.social for s in first) == 2
    assert sum(len(s.turns) * 2 for s in first) == 64


@pytest.mark.parametrize("phase", ["dev", "test", "judge"])
def test_live_calls_require_explicit_ceiling(phase: str) -> None:
    with pytest.raises(SystemExit):
        runner.arguments([phase, "--live", "--models", "200", "--tools", "60"])
    with pytest.raises(SystemExit):
        runner.arguments([phase, "--live", "--yes", "--models", "201", "--tools", "60"])
    assert runner.arguments([phase, "--live", "--yes", "--models", "200", "--tools", "60"]).live
    assert not runner.arguments([phase, "--yes"]).live


@pytest.mark.asyncio
async def test_frozen_evidence_does_not_echo_query_or_judging_notes() -> None:
    provider = FrozenPages(FROZEN[0])
    batch = await provider.lookup("deepseek", "user-specified", limit=3)
    assert len(batch.hits) == 1
    assert "user-specified" not in str(batch.hits)
    assert FROZEN[0].expected not in str(batch.hits)
    assert not (await FrozenPages(FROZEN[4]).lookup("deepseek", "hello", limit=3)).hits
    assert await provider.read("https://a.example.com") == ("empty", "")


@pytest.mark.asyncio
async def test_meter_precharges_and_reopens_across_phases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "meter.sqlite"
    monkeypatch.setattr(runner, "CAP", {"model": 2, "tools": 1})
    meter = runner.Meter(path)
    token = runner.TAG.set("dev/D01/off/0")
    model = httpx.Request(
        "POST", "https://opencode.ai/zen/go/v1/chat/completions", json={"model": "m"}
    )
    tool = httpx.Request("POST", "https://api.deepseek.com/v1/tools/search")
    try:
        with pytest.raises(ValueError, match="outside"):
            await meter.charge(tool, "tools")
        with pytest.raises(ValueError, match="Cross-provider"):
            await meter.charge(model, "tools")
        with pytest.raises(ValueError, match="Unexpected"):
            await meter.charge(httpx.Request("POST", "https://example.org/post"), "model")
        await meter.charge(model, "model")
        meter.db.close()
        meter = runner.Meter(path)
        assert meter.counts() == {"model": 1}
        runner.TAG.set("test/L01/enforce/1")
        await meter.charge(tool, "tools")
        await meter.record(httpx.Response(503, request=tool))
        with pytest.raises(ValueError, match="Budget"):
            await meter.charge(tool, "tools")
        runner.TAG.set("judge/B001")
        attempts = await asyncio.gather(
            *(meter.charge(model, "model") for _ in range(3)),
            return_exceptions=True,
        )
        assert sum(isinstance(x, ValueError) for x in attempts) == 2
        assert meter.exhausted and meter.counts() == {"model": 2, "tools": 1}
        assert meter.db.execute("SELECT code FROM attempts WHERE kind='tools'").fetchone() == (503,)
    finally:
        meter.db.close()
        runner.TAG.reset(token)


def build(dest: Path, arms: tuple[str, ...] = runner.ARMS) -> None:
    manifest: dict[str, Any] = dict(live=False, files=runner.provenance(), scenes=["F01", "F02"])
    if arms != runner.ARMS:
        manifest.update(arms=list(arms), run="trial")
    runner.save(dest / "manifest.json", manifest)
    for s in FROZEN[:2]:
        for idx, arm in enumerate(arms):
            rows: list[dict[str, Any]] = [
                dict(
                    question=q,
                    answer="助手" + "甲乙丙"[idx],
                    system="same",
                    sampling={},
                    model=runner.GO_ROUTES["dialogue_generator"],
                    error="",
                    aborted=False,
                    research={},
                    sources=[],
                    latency={"visible_ttft_ms": i + 1},
                )
                for i, q in enumerate(s.turns)
            ]
            runner.save(dest / f"{s.name}_{arm}.json", rows)


def test_no_unbalanced_partial_or_dry_paid_votes(tmp_path: Path) -> None:
    build(tmp_path)
    with pytest.raises(ValueError, match="dry"):
        prepare(tmp_path, paid=True)
    case = tmp_path / "F01_off.json"
    rows = json.loads(case.read_bytes())
    rows[0]["sampling"] = {"temperature": 0.1}
    runner.save(case, rows)
    with pytest.raises(ValueError, match="Unequal"):
        prepare(tmp_path)
    runner.save(case, rows[:1])
    with pytest.raises(ValueError, match="Incomplete"):
        prepare(tmp_path)
    with pytest.raises(ValueError):
        validate({"X": {"scores": [10, 10, 10, 10], "why": "ok"}})
    with pytest.raises(ValueError):
        validate(dict.fromkeys("XY", {"scores": [10, True, 9, 8], "why": "x"}))


@pytest.mark.asyncio
async def test_blind_ratings_hide_research_and_separate_evidence(tmp_path: Path) -> None:
    build(tmp_path)
    manifest = tmp_path / "manifest.json"
    runner.save(manifest, {**json.loads(manifest.read_bytes()), "live": True})
    panel, keys = prepare(tmp_path)
    assert len(panel) == 4
    assert all(set(p) == {"channel", "user", "responses"} for p in panel.values())
    assert sorted(p["responses"]["X"][0] for p in panel.values()) == sorted(
        ["助手甲", "助手乙"] * 2
    )
    assert prepare(tmp_path) == (panel, keys)

    class FakeJudge:
        calls = 0

        async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
            self.calls += 1
            assert runner.TAG.get().startswith("judge/")
            assert kwargs["model"] != runner.GO_ROUTES["dialogue_generator"]
            raw = kwargs["messages"][-1]["content"]
            assert "off" not in raw and "enforce" not in raw and "research" not in raw
            return json.dumps(
                {
                    k: dict(scores=[7 if answers[0] == "助手甲" else 8] * 4, why="自然")
                    for k, answers in json.loads(raw)["responses"].items()
                }
            ), {}

    judge = FakeJudge()
    await ballots(tmp_path, "judge", judge, runner.TAG, 2)
    await ballots(tmp_path, "judge", judge, runner.TAG, 2)
    assert judge.calls == 4
    report = score(tmp_path, keys)
    assert report["overall"]["paired_difference"] == 1
    assert report["group"]["off"]["p95_ms"] == 3 and report["private"]["enforce"]["turns"] == 3
    assert report["facts"]["status"] == "pending_independent_review"
    data = {
        label: dict(dict.fromkeys(FACT_FIELDS, 0), review_note="已核对") for label in keys["facts"]
    }
    runner.save(tmp_path / "fact_scores.json", data)
    assert facts_score(tmp_path, keys)["off"]["objective"]["rate"] is None
    assert score(tmp_path, keys)["frozen"]["facts"]["off"]["supported"]["denominator"] == 0
    next(iter(data.values()))["supported_claims"] = 1
    runner.save(tmp_path / "fact_scores.json", data)
    with pytest.raises(ValueError):
        facts_score(tmp_path, keys)
    runner.save(tmp_path / "panel.json", {})
    with pytest.raises(ValueError, match="Changed"):
        prepare(tmp_path)


@pytest.mark.asyncio
async def test_engine_dry_preflight_is_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "BASE", tmp_path)
    monkeypatch.setattr(
        runner, "load_dotenv_file", lambda *_: pytest.fail("no credentials in dry run")
    )
    monkeypatch.setattr(
        runner, "load_llm_provider_file", lambda *_: pytest.fail("no profiles in dry run")
    )
    await runner.run(runner.arguments(["test", "--limit", "2", "--suite", "frozen"]))
    dest = tmp_path / "dry" / "test"
    await ballots(dest, "prepare", None, runner.TAG, 1)
    assert len(json.loads((dest / "panel.json").read_bytes())) == 4
    for s in FROZEN[:2]:
        for arm in runner.ARMS:
            rows = json.loads((dest / f"{s.name}_{arm}.json").read_bytes())
            assert rows[0]["research"]["attempted"]
            assert len(rows) == 3 and all(not row["totals"] for row in rows)


def test_named_experiments_are_disjoint() -> None:
    trial = ["test", "--run", "trial", "--arms", "guide,enforce,balanced", "--scenes"]
    assert runner.arguments([*trial, "F01,F08,L01,L04"]).arms == ("guide", "enforce", "balanced")
    holdout = ["test", "--run", "holdout", "--arms", "off,balanced", "--scenes"]
    assert runner.arguments([*holdout, "L05,F09,F24,L12"]).scenes == ("L05", "F09", "F24", "L12")
    for args in (
        [*trial, "F08,F09"],
        [*trial, "L05"],
        [*trial, "D01,F01"],
        [*trial, "F01,F01"],
        [*trial, "D01"],
        [*trial, "F25"],
        ["test", "--run", "../trial"],
        ["test", "--run", "abc", "--arms", "off,off", "--scenes", "F09"],
        ["test", "--run", "abc", "--arms", "guide,enforce", "--scenes", "L05"],
    ):
        with pytest.raises(SystemExit):
            runner.arguments(args)


@pytest.mark.asyncio
async def test_shared_budget_requires_history_and_enforces_cumulative_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "BASE", tmp_path)
    monkeypatch.setattr(
        runner, "load_dotenv_file", lambda *_: pytest.fail("no credentials before budget checks")
    )
    args = [
        "test",
        "--run",
        "trial",
        "--scenes",
        "F01",
        "--live",
        "--models",
        "1000",
        "--tools",
        "300",
    ]
    with pytest.raises(SystemExit):
        runner.arguments(args)
    with pytest.raises(SystemExit):
        runner.arguments([*args[:-1], "301", "--yes"])
    confirmed = runner.arguments([*args, "--yes"])
    with pytest.raises(ValueError, match="Missing shared"):
        await runner.run(confirmed)
    path = tmp_path / "budget.sqlite"
    runner.Meter(path).db.close()
    with pytest.raises(ValueError, match="original paid"):
        await runner.run(confirmed)
    meter = runner.Meter(path, caps={"model": 1200, "tools": 360})
    assert meter.caps == {"model": 1000, "tools": 300}
    token = runner.TAG.set("run/trial/test/L01/guide/1")
    try:
        for kind, nold, nnew, request in (
            (
                "model",
                188,
                811,
                httpx.Request(
                    "POST", "https://opencode.ai/zen/go/v1/chat/completions", json={"model": "m"}
                ),
            ),
            ("tools", 9, 290, httpx.Request("POST", "https://api.deepseek.com/v1/tools/fetch")),
        ):
            with meter.db:
                for tag, count in [("test/L01/off/1", nold), (runner.TAG.get(), nnew)]:
                    meter.db.executemany(
                        "INSERT INTO attempts(kind,tag) VALUES(?,?)", [(kind, tag)] * count
                    )
            await meter.charge(request, kind)
            with pytest.raises(ValueError, match="Budget"):
                await meter.charge(request, kind)
        assert meter.counts() == runner.CAP
    finally:
        meter.db.close()
        runner.TAG.reset(token)


@pytest.mark.asyncio
async def test_official_wrapper_lifetime_and_retry_preserve_complete_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = runner.arguments(
        ["test", "--run", "trial", "--arms", "guide,enforce,balanced", "--scenes", "L01,L02"]
    )
    monkeypatch.setattr(runner, "assets_for", lambda _: object())
    monkeypatch.setattr(runner, "provenance", lambda: {})
    monkeypatch.setattr(runner, "official_search_key", lambda: "dummy")
    wrappers: list[Any] = []
    attempts: list[tuple[str, str]] = []

    async def play(
        scene: Any, arm: str, assets: Any, model: Any, api: Any, dest: Path, *rest: Any
    ) -> None:
        assert runner.PREFIX.get() == "run/trial/test"
        attempts.append((scene.name, arm))
        wrappers.append(api)
        assert await api.search("public example", limit=1) == []
        await api.aclose()
        rows = [
            dict(
                question=q,
                answer="ok",
                error="",
                aborted=False,
                model=runner.GO_ROUTES["dialogue_generator"],
            )
            for q in scene.turns
        ]
        if (scene.name, arm) == ("L01", "enforce") and attempts.count(("L01", "enforce")) == 1:
            rows[0]["gate"] = {"used_fallback": True}
        runner.save(dest / f"{scene.name}_{arm}.json", rows)

    monkeypatch.setattr(runner, "play", play)
    meter = runner.Meter(tmp_path / "meter.sqlite")
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"results": []}))
    try:
        async with httpx.AsyncClient(transport=transport, trust_env=False) as tools:
            await runner.compare(args, tmp_path, object(), tools, meter)
            assert not tools.is_closed
            assert (
                len(attempts) == len(set(wrappers)) == 7 and attempts.count(("L01", "enforce")) == 2
            )
            saved = list((tmp_path / "failed").glob("L01_enforce*.json"))
            assert len(saved) == 1 and json.loads(saved[0].read_bytes())[0]["gate"]["used_fallback"]
            await runner.compare(args, tmp_path, object(), tools, meter)
            assert len(attempts) == 7
            args.scenes = ("F01",)
            with pytest.raises(ValueError, match="inputs changed"):
                await runner.compare(args, tmp_path, object(), tools, meter)
    finally:
        meter.db.close()


@pytest.mark.asyncio
async def test_xyz_rotation_and_only_bad_votes_retry(tmp_path: Path) -> None:
    arms = ("guide", "enforce", "balanced")
    build(tmp_path, arms)
    manifest = tmp_path / "manifest.json"
    runner.save(manifest, {**json.loads(manifest.read_bytes()), "live": True})
    panel, keys = prepare(tmp_path)
    assert len(panel) == 4 and len(keys["facts"]) == 6 and keys["arms"] == list(arms)
    for name in ("F01", "F02"):
        a, b = (entry["mapping"] for entry in keys["voice"].values() if entry["scene"] == name)
        assert all(a[k] != b[k] for k in "XYZ")
    for path in ("panel.json", "facts.json"):
        assert not any(mode in (tmp_path / path).read_text("utf8") for mode in arms)

    calls: list[str] = []

    class Judge:
        async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
            tag = runner.TAG.get()
            assert tag.startswith("run/trial/judge/")
            calls.append(tag)
            prompt = kwargs["messages"][0]["content"]
            assert "X、Y、Z" in prompt
            if tag.endswith("B001"):
                if calls.count(tag) == 1:
                    return "{}", {}
                assert "不允许小数" in prompt
                if calls.count(tag) == 2:
                    raise TimeoutError("failure details")
            answers = json.loads(kwargs["messages"][-1]["content"])["responses"]
            return json.dumps(
                {
                    k: dict(scores=[7 + "甲乙丙".index(text[0][-1])] * 4, why="自然")
                    for k, text in answers.items()
                }
            ), {}

    with pytest.raises(RuntimeError, match="1 votes incomplete"):
        await ballots(tmp_path, "judge", Judge(), runner.TAG, 2, retries=1)
    assert len(calls) == 5
    reasons = list((tmp_path / "votes/failed").glob("*.reason"))
    assert sorted(p.read_text() for p in reasons) == ["TimeoutError", "ValueError"]
    await ballots(tmp_path, "judge", Judge(), runner.TAG, 2, retries=0)
    assert len(calls) == 6 and calls[-1].endswith("B001")
    runner.save(tmp_path / "votes/B003.json", {"X": {}})
    await ballots(tmp_path, "judge", Judge(), runner.TAG, 2)
    assert len(calls) == 7 and calls[-1].endswith("B003")
    assert list((tmp_path / "votes/failed").glob("B003*.json"))
    runner.save(
        tmp_path / "fact_scores.json",
        {k: dict(dict.fromkeys(FACT_FIELDS, 0), review_note="核验") for k in keys["facts"]},
    )
    result = score(tmp_path, keys)
    assert set(result["facts"]) == set(arms)
    assert result["overall"]["overall"] == {"guide": 7, "enforce": 8, "balanced": 9}
    pairs = result["overall"]["pairwise"]
    assert len(pairs) == 3 and pairs["balanced-guide"]["paired_difference"] == 2
    assert pairs["balanced-enforce"]["wins"] == 2


@pytest.mark.asyncio
async def test_cached_probe_reports_missing_field_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evals import v48_search_probe as probe

    monkeypatch.setattr(probe, "BASE", tmp_path)
    monkeypatch.setattr(probe, "PUBLIC", ("测试塔的高度是多少米",))
    monkeypatch.setattr(probe, "Meter", lambda *_: pytest.fail("offline replay created a client"))
    dest = tmp_path / "runs" / "retrieval"
    dest.mkdir(parents=True)
    runner.save(dest / "Q01.json", {"question": probe.PUBLIC[0], "pages": []})
    await probe.probe(live=False, yes=False, tools=0)
    report = json.loads((dest / "counts.json").read_bytes())
    assert report == [{
        "index": 1, "candidates": 0, "baseline": 0, "guided": 0,
        "fields": [{"kind": "number", "status": "missing"}],
    }]
    with pytest.raises(ValueError, match="authorization"):
        await probe.probe(live=True, yes=False, tools=0)
    with pytest.raises(ValueError, match="shared cumulative"):
        await probe.probe(live=True, yes=True, tools=runner.CAP["tools"])
