"""G6 independent registration, detached answer keys and primary-only human scores."""
from __future__ import annotations

import json
import math
import random
import re
import secrets
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import fmean
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from evals.eval_gates import has_internal_markup, load_eval_thresholds, wilson_ci95
from evals.v4_c2c_cases import AUDIENCES, ROOT, load_cases
from evals.v4_metrics import PerformanceTask, Strict
from evals.v4_voice_lab import FOLLOWUPS
from evals.voice_pairs import fingerprint

PRIVATE = ("praise", "tease", "care", "money", "technique", "daily")
GROUP = ("banter", "comfort", "reference", "canon", "image", "search")
SCORES = ("task", "relationship", "second", "natural", "continue_chat")
GROUP_SCORES = ("task", "character", "continue_chat", "recovery")
ENGINEERING = ("G0", "G1", "G2", "G3", "G4", "resources", "full", "minimal", "memory", "rollback")
JUDGED = ("canon", "behavior")
_HASH = "^[a-f0-9]{64}$"


class Scenario(Strict):
    case_id: str
    task: Literal["private", "voice", "group", "script"]
    topic: str
    audience: Literal["owner", "member", "group_owner", "friend", "all"]
    prompts: list[str] = Field(min_length=1)
    checks: list[int] = Field(default_factory=list)
    thread: str
    intent: str
    actor_alias: str
    story_id: str | None = None

    @model_validator(mode="after")
    def expected(self) -> Self:
        if self.task == "script":
            if (self.audience != "all" or len(self.prompts) != 8 or len(self.checks) != 2 or len(set(self.checks)) != 2
                    or not all(1 <= i <= 8 for i in self.checks)):
                raise ValueError("A script requires eight turns and two distinct checkpoints for all audiences")
        elif len(self.prompts) != 1 or self.checks:
            raise ValueError("A single scenario requires exactly one prompt")
        if ((self.task == "private" and self.audience != "owner")
                or (self.task == "group" and self.audience not in {"member", "group_owner"})):
            raise ValueError("Audience does not match task")
        if self.task == "voice" and (
            self.audience != "friend" or re.search(r"名字|是谁|你叫|自我介绍|哪个角色|哪个偶像", self.prompts[0])
            or _mask(self.prompts[0]) != self.prompts[0]
        ):
            raise ValueError("Voice recognition requires an identity-blind, common open prompt")
        return self


class Study(Strict):
    run_id: str
    baseline_build: str = Field(pattern=_HASH)
    candidate_build: str = Field(pattern=_HASH)
    model: str
    custodian: str
    retrieval_disclosure: str
    independent_author: str
    approved_new_cases: Literal[True]
    machine: str
    currency: str
    bypass_enabled: bool
    cases: list[Scenario]
    performance: list[PerformanceTask]
    gate_cases: dict[str, list[str]]
    judge_cases: dict[str, list[str]]

    @model_validator(mode="after")
    def counts(self) -> Self:
        t = load_eval_thresholds()["v4_release"]
        if self.baseline_build == self.candidate_build:
            raise ValueError("Register both builds separately")
        if self.independent_author == self.custodian:
            raise ValueError("Independent author cannot also hold the answer key")
        for scope, inventory in ((ENGINEERING, self.gate_cases), (JUDGED, self.judge_cases)):
            if set(inventory) != set(scope) or any(
                not ids or len(ids) != len(set(ids)) for ids in inventory.values()
            ):
                raise ValueError("Incomplete or duplicate preregistered case IDs")
        if len({s.case_id for s in self.cases}) != len(self.cases):
            raise ValueError("Duplicate independent scenario")
        if len({s.thread for s in self.cases}) != len(self.cases):
            raise ValueError("A new independent scenario cannot be a continuation of another thread")
        for kind, topics, n in (("private", PRIVATE, t["preference_per_topic"]),
                                ("group", GROUP, t["group_per_topic"])):
            rows = [s for s in self.cases if s.task == kind]
            if Counter(s.topic for s in rows) != {k: n for k in topics}:
                raise ValueError(f"Incorrect {kind} strata")
            if kind == "group" and any(
                {s.audience for s in rows if s.topic == name} != {"member", "group_owner"} for name in topics
            ):
                raise ValueError("Every group topic requires both audiences")
        if sum(s.task == "voice" for s in self.cases) != t["voice_pairs"] or sum(
            s.task == "script" for s in self.cases
        ) != 3:
            raise ValueError("Missing independent voice or dialogue fixtures")
        if len({s.case_id for s in self.performance}) != len(self.performance):
            raise ValueError("Duplicate performance tasks")
        required = {"nonweb", "weather", "text_search"} | ({"short"} if self.bypass_enabled else set())
        if not required.issubset({s.lane for s in self.performance}):
            raise ValueError("Missing required performance tasks")
        for lane in ("weather", "text_search"):
            entries = [s for s in self.performance if s.lane == lane]
            if len({s.fixture_hash for s in entries}) < t["web_per_kind"] or len(
                {s.period for s in entries}
            ) < t["web_periods_min"]:
                raise ValueError("Insufficient distinct search tasks or periods")
        if not any(s.lane == "nonweb" and s.cache == "hot" for s in self.performance):
            raise ValueError("Missing hot cache tasks")
        return self

    @property
    def digest(self) -> str:
        return fingerprint(self.model_dump())

    def questions(self) -> dict[str, dict[str, Any]]:
        planned = {}
        digest = self.digest
        for s in self.cases:
            for audience in (AUDIENCES if s.task == "script" else (s.audience,)):
                for check in s.checks or [1]:
                    key = f"{s.case_id}.{audience}.{check}"
                    planned[key] = {
                        "task": s.task, "audience": audience, "topic": s.topic,
                        "prompts": s.prompts[:check], "thread": s.thread,
                        "actor": s.actor_alias, "check": check,
                        "case_hash": fingerprint([digest, key, s.model_dump()]),
                    }
        return planned


@lru_cache(maxsize=1)
def _names() -> tuple[tuple[str, str], ...]:
    entities = json.loads((ROOT / "shared_canon/world_canon.json").read_bytes())["entities"]
    result = {}
    for e in entities:
        if e.get("entity_type") != "person":
            continue
        for alias in [*e.get("aliases", []), e.get("name_zh"), e.get("name_ja")]:
            if alias and len(alias) >= 2:
                result[alias] = e["id"]
    return tuple(sorted(result.items(), key=lambda x: -len(x[0])))


def _mask(text: str) -> str:
    for alias, _ in _names():
        text = text.replace(alias, "某人")
    return re.sub(r"制作人(?:桑|先生|君)?|プロデューサー|\b(?:P|Owner)\b|[♪～~]", "", text, flags=re.I)


def _normalized(text: str) -> str:
    for alias, entity in _names():
        text = text.replace(alias, entity)
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def _grams(text: str) -> set[str]:
    return {text[i:i + 4] for i in range(len(text) - 3)}


def independent_check(study: Study) -> dict[str, int]:
    """Reject high overlap with known development and old voice prompts. No private history."""
    reference = [c.text for c in load_cases()]
    reference.extend(t for s in json.loads(FOLLOWUPS.read_bytes())["scripts"].values() for t in s["turns"])
    reference.extend(json.loads((ROOT / "evals/datasets/v3_chat.json").read_bytes())["open"])
    for path in (ROOT / "evals/datasets/holdout").glob("*.jsonl"):
        for line in path.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            reference.extend(row[k] for k in ("question", "user_input", "prompt") if isinstance(row.get(k), str))
    known = {_normalized(text) for text in reference}
    chunks = [_grams(text) for text in known]
    stories, intents = set(), set()
    threshold = load_eval_thresholds()["v4_release"]["independent_overlap_max"]
    for s in study.cases:
        if s.story_id and s.story_id in stories:
            raise ValueError(f"Repeated story: {s.case_id}")
        if s.story_id:
            stories.add(s.story_id)
        change = (s.topic, s.intent, tuple(_normalized(t) for t in s.prompts))
        if change in intents:
            raise ValueError(f"Repeated intent sequence: {s.case_id}")
        intents.add(change)
        for text in s.prompts:
            plain = _normalized(text)
            grams = _grams(plain)
            if (not plain or plain in known or (grams and any(
                    len(grams & other) / len(grams) >= threshold for other in chunks))):
                raise ValueError(f"Duplicate or overlapping independent question: {s.case_id}")
            known.add(plain)
            chunks.append(grams)
    return {"reference_count": len(reference), "story_groups": len(stories), "independent_cases": len(intents)}


class Pair(Strict):
    case_id: str
    case_hash: str
    a: str | None
    g: str | None
    a_context: list[str] = Field(default_factory=list)
    g_context: list[str] = Field(default_factory=list)


class Responses(Strict):
    run_id: str
    study_hash: str
    baseline_build: str
    candidate_build: str
    actual_model: str
    injected_clients: Literal[False]
    pairs: list[Pair]


def _bound(study: Study, responses: Responses) -> dict[str, Pair]:
    cases = study.questions()
    pairs = {p.case_id: p for p in responses.pairs}
    if (responses.study_hash != study.digest or responses.run_id != study.run_id
            or (responses.baseline_build, responses.candidate_build) != (study.baseline_build, study.candidate_build)
            or responses.actual_model != study.model
            or set(pairs) != set(cases) or len(pairs) != len(responses.pairs)):
        raise ValueError("Wrong builds, study, model, run ID or pair inventory")
    for key, spec in cases.items():
        p = pairs[key]
        if (p.case_hash != spec["case_hash"] or len(p.a_context) != spec["check"] - 1
                or len(p.g_context) != spec["check"] - 1):
            raise ValueError("Altered question or missing prior responses")
    # A later turn cannot silently replace an earlier answer from the same thread and arm.
    for scenario in study.cases:
        if scenario.task != "script":
            continue
        first, last = sorted(scenario.checks)
        for audience in AUDIENCES:
            early = pairs[f"{scenario.case_id}.{audience}.{first}"]
            later = pairs[f"{scenario.case_id}.{audience}.{last}"]
            for prior, answer, history in ((early.a_context, early.a, later.a_context),
                                           (early.g_context, early.g, later.g_context)):
                if history[:first - 1] != prior or (answer is not None and history[first - 1] != answer):
                    raise ValueError("Inconsistent script prefix across checkpoints")
    return pairs


def _display(spec: dict[str, Any], pair: Pair, task: str, reverse: bool) -> dict[str, Any]:
    def show(value: str) -> str:
        return _mask(value) if task in {"anonymous", "voice", "script"} else value

    def side(context: list[str], answer: str | None) -> list[str]:
        return [show(x) for x in (*context, answer or "（本轮无有效回答）")]

    left = side(pair.a_context, pair.a)
    right = side(pair.g_context, pair.g)
    return {"task": task, "prompts": [show(t) for t in spec["prompts"]], "audience": spec["audience"],
            "left": right if reverse else left, "right": left if reverse else right}


def export(study: Study, responses: Responses) -> tuple[dict[str, Any], dict[str, Any]]:
    """Private preference primary, anonymous recheck and repeats have separate ticket identifiers."""
    pairs = _bound(study, responses)
    randomizer = secrets.SystemRandom()
    tickets: list[dict[str, Any]] = []
    mapping = {}
    t = load_eval_thresholds()["v4_release"]
    cases = study.questions()
    for task in ("private", "anonymous", "group", "voice", "script"):
        keys = [k for k, s in cases.items() if s["task"] == ("private" if task == "anonymous" else task)]
        repeat = set(randomizer.sample(keys, math.ceil(len(keys) * t["repeat_review_fraction"])))
        for key in keys:
            for second in range(1 + int(key in repeat)):
                nonce = secrets.token_hex(16)
                reverse = bool(secrets.randbits(1))
                shown = _display(cases[key], pairs[key], task, reverse)
                body = {"ticket": nonce, "run_id": study.run_id, **shown}
                tickets.append({**body, "vote": None})
                mapping[nonce] = {"id": key, "second": bool(second), "reverse": reverse, "task": task}
    randomizer.shuffle(tickets)
    private = {"study_hash": study.digest, "run_id": study.run_id, "answers_hash": fingerprint(responses.model_dump()),
               "mapping": mapping}
    ballot = {"run_id": study.run_id, "key_hash": fingerprint(private),
              "study_hash": study.digest, "tickets": tickets, "resolutions": {}}
    return ballot, private


class Vote(Strict):
    reviewer: str
    human: Literal[True]
    choice: Literal["left", "right", "tie", "neither", "kotone", "mao"]
    left: dict[str, int | None]
    right: dict[str, int | None]
    critical_error: bool
    reason: str | None = None

    def validate_for(self, task: str) -> None:
        if (self.choice in {"kotone", "mao"}) != (task == "voice"):
            raise ValueError("Vote task mismatch")
        fields = set() if task == "voice" else set(GROUP_SCORES if task == "group" else SCORES)
        for side in (self.left, self.right):
            if set(side) != fields or any(
                not (value in (0, 1, 2) or (key == "second" and value is None)) for key, value in side.items()
            ):
                raise ValueError("Missing or invalid dimension")


def _ci(values: list[float]) -> list[float]:
    rng = random.Random(20261227)
    n = load_eval_thresholds()["v4_release"]["bootstrap_samples"]
    samples = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return [samples[math.ceil(q * n) - 1] for q in (.025, .975)]


def score(
    study: Study, responses: Responses, ballot: dict[str, Any], private: dict[str, Any], *, key_hash: str,
) -> dict[str, Any]:
    pairs = _bound(study, responses)
    specs = study.questions()
    if (not key_hash or fingerprint(private) != key_hash or ballot["key_hash"] != key_hash
            or ballot["study_hash"] != study.digest or private["study_hash"] != study.digest
            or private["answers_hash"] != fingerprint(responses.model_dump())
            or ballot["run_id"] != study.run_id or private["run_id"] != study.run_id):
        raise ValueError("Wrong blind key, build, study or answers")
    mapping = private["mapping"]
    votes: dict[tuple[str, str], dict[bool, dict[str, Any]]] = defaultdict(dict)
    seen = set()
    for row in ballot["tickets"]:
        ticket = row["ticket"]
        if ticket in seen or ticket not in mapping:
            raise ValueError("Duplicate or unknown blind ticket")
        seen.add(ticket)
        spec = mapping[ticket]
        key, task, reverse = spec["id"], spec["task"], spec["reverse"]
        shown = _display(specs[key], pairs[key], task, reverse)
        if {k: v for k, v in row.items() if k != "vote"} != {"ticket": ticket, "run_id": study.run_id, **shown}:
            raise ValueError("Modified blind question or response")
        vote = Vote.model_validate(row["vote"])
        vote.validate_for(task)
        if vote.reviewer in {study.independent_author, study.custodian}:
            raise ValueError("Blind raters must not be key custodians or scenario authors")
        choice: str = vote.choice
        if task == "voice":
            choice = "G" if choice == ("mao" if reverse else "kotone") else "A"
        elif choice in {"left", "right"}:
            choice = "G" if (choice == "left") == reverse else "A"
        group = votes[task, key]
        if spec["second"] in group:
            raise ValueError("Duplicate vote for a case")
        group[spec["second"]] = {"reviewer": vote.reviewer, "choice": choice, "critical": vote.critical_error,
                                 "G": vote.left if reverse else vote.right, "A": vote.right if reverse else vote.left,
                                 "ticket": ticket}
    if seen != set(mapping):
        raise ValueError("Missing human votes")
    t = load_eval_thresholds()
    limits = t["v4_release"]
    errors: list[str] = []
    missing: list[str] = []
    summaries: dict[str, Any] = {}
    reviewers: dict[str, set[str]] = defaultdict(set)
    for task in ("private", "anonymous", "voice", "group", "script"):
        expected = {k for k, s in specs.items() if s["task"] == ("private" if task == "anonymous" else task)}
        rows = {k: v for (kind, k), v in votes.items() if kind == task}
        if set(rows) != expected or sum(True in g for g in rows.values()) < math.ceil(
            len(rows) * limits["repeat_review_fraction"]
        ):
            raise ValueError("Insufficient primary or independent repeated reviews")
        points, disagreements, invalid = [], [], []
        means: dict[str, list[float]] = defaultdict(list)
        by_thread: dict[str, list[float]] = defaultdict(list)
        by_actor: dict[str, list[float]] = defaultdict(list)
        for key, group in rows.items():
            main = group[False]
            reviewers[task].update(r["reviewer"] for r in group.values())
            if True in group:
                second = group[True]
                if second["reviewer"] == main["reviewer"]:
                    raise ValueError("Repeat vote must come from a different reviewer")
                if second["choice"] != main["choice"]:
                    disagreements.append(main["ticket"])
                    resolution = ballot["resolutions"].get(main["ticket"])
                    if not isinstance(resolution, str) or not resolution.strip():
                        raise ValueError("Unresolved disagreement")
            pair = pairs[key]
            if any(r["critical"] for r in group.values()) or has_internal_markup(pair.g or ""):
                errors.append(task + ":critical")
            if pair.a is None or pair.g is None:
                invalid.append(key)
            value = 0.0 if not pair.a or not pair.g else {"G": 1.0, "tie": .5}.get(main["choice"], 0.0)
            points.append(value)
            by_thread[specs[key]["thread"]].append(value)
            by_actor[specs[key]["actor"]].append(value)
            for arm in ("A", "G"):
                for dimension, v in main[arm].items():
                    if v is not None:
                        means[f"{arm}/{dimension}"].append(float(v if (pair.a if arm == "A" else pair.g) else 0))
        rate = fmean(points)
        stats: dict[str, Any] = {
            "n": len(rows), "rate": rate, "invalid_pairs": invalid, "disagreements": disagreements,
            "means": {k: fmean(v) for k, v in means.items()},
            "counts": dict(Counter(g[False]["choice"] for g in rows.values())),
            "repeated": sum(True in g for g in rows.values()),
        }
        if task == "voice":
            stats["ci95"] = wilson_ci95(int(sum(points)), len(points))
            if rate < t["online_holdout"]["voice_distinctiveness_min"]:
                errors.append("voice_accuracy")
        elif task == "private":
            stats["ci95"] = _ci(points)
            if rate < limits["preference_min"]:
                errors.append("preference")
            for dim in ("task", "relationship", "natural"):
                if stats["means"][f"G/{dim}"] < stats["means"][f"A/{dim}"]:
                    errors.append(dim)
        elif task == "anonymous":
            stats["shift"] = rate - summaries["private"]["rate"]
            stats["agreement"] = fmean(v[False]["choice"] == votes["private", k][False]["choice"] for k, v in rows.items())
            if rate <= limits["anonymous_strict_min"]:
                errors.append("anonymous_recheck")
        elif task == "script":
            if stats["means"]["G/relationship"] < stats["means"]["A/relationship"]:
                errors.append("script_relationship")
        elif task == "group":
            stats["by_actor"] = {k: fmean(v) for k, v in by_actor.items()}
            stats["by_thread"] = {k: fmean(v) for k, v in by_thread.items()}
        summaries[task] = stats
        if task in ("group", "script") and invalid:
            missing.extend(f"{task}:{key}" for key in invalid)
    if reviewers["private"] & reviewers["anonymous"]:
        raise ValueError("Anonymous recheck requires a different panel")
    return {"run_id": study.run_id, "study_hash": study.digest,
            "status": "fail" if errors else "incomplete" if missing else "pass",
            "errors": errors, "missing": missing, "tasks": summaries, "proxy_metric": False}
