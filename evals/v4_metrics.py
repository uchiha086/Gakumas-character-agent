"""G5/G7 paired timings, accounting and trial metrics. No generated text or personal IDs."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import ceil
from statistics import fmean
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evals.eval_gates import load_eval_thresholds, wilson_ci95


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True,
                              str_min_length=1)


class PerformanceTask(Strict):
    case_id: str
    fixture_hash: str = Field(pattern="^[a-f0-9]{64}$")
    lane: Literal["nonweb", "weather", "text_search", "clarify", "short"]
    audience: Literal["owner", "friend", "group_owner", "member"]
    cache: Literal["hot", "cold"]
    image: bool
    period: str


class Charge(Strict):
    model: str
    purpose: Literal["vision", "understanding", "research", "generator", "picker", "tool", "post_turn", "retry"]
    cache_hit: int = Field(ge=0)
    cache_miss: int = Field(ge=0)
    output: int = Field(ge=0)
    image_cost: float = Field(ge=0)
    tool_cost: float = Field(ge=0)
    token_cost: float = Field(ge=0)
    failed: bool

    @property
    def cost(self) -> float:
        return self.image_cost + self.tool_cost + self.token_cost


class Sample(Strict):
    case_id: str
    fixture_hash: str
    arm: Literal["A", "G"]
    cache: Literal["hot", "cold"]
    audience: Literal["owner", "friend", "group_owner", "member"]
    period: str
    actual: Literal["local", "weather", "text_search", "clarify"]
    status: Literal["complete", "failed", "partial", "timeout", "silent"]
    ttft_ms: float | None = Field(gt=0)
    prompt_tokens: int | None = Field(gt=0)
    correct_target: bool
    correction_ok: bool | None
    critical_error: bool
    source_found: bool | None
    supported: bool | None
    gave_next_step: bool | None
    queue_ms: float = Field(ge=0)
    vision_ms: float = Field(ge=0)
    search_ms: float = Field(ge=0)
    generation_ms: float = Field(ge=0)
    send_ms: float = Field(ge=0)
    next_wait_ms: float = Field(ge=0)
    participation: Literal["direct", "sampled", "priority", "silent"]
    uploaded: bool
    image_accepted: bool
    charges: list[Charge]


def _distribution(values: list[float]) -> dict[str, Any]:
    data = sorted(values)
    return {"n": len(data), **{f"p{q}": data[ceil(q * len(data) / 100) - 1] if data else None for q in (50, 90, 95)}}


def performance(tasks: list[PerformanceTask], samples: list[Sample], *, bypass: bool) -> dict[str, Any]:
    t = load_eval_thresholds()
    limits = t["v4_release"]
    by_id = {r.case_id: r for r in tasks}
    if not tasks or len(by_id) != len(tasks):
        raise ValueError("Empty or duplicate G5 denominator")
    if len(samples) != 2 * len(tasks):
        raise ValueError("All G5 tasks require both arms including failures")
    groups: dict[tuple[str, str], list[Sample]] = defaultdict(list)
    usage: dict[str, Counter[str]] = defaultdict(Counter)
    failed, incomplete = [], []
    for idx, row in enumerate(samples):
        # Each task has adjacent A/G attempts. Reverse the order on alternate tasks.
        task = tasks[idx // 2]
        expected_arm = ("A", "G", "G", "A")[idx % 4]
        if (row.arm != expected_arm or row.case_id != task.case_id
                or row.fixture_hash != task.fixture_hash
                or (row.period, row.cache, row.audience) != (task.period, task.cache, task.audience)):
            raise ValueError("G5 order, input, identity, cache or period changed")
        groups[task.lane, row.arm].append(row)
        groups["all", row.arm].append(row)
        if task.lane == "nonweb" and task.cache == "hot":
            groups["hot", row.arm].append(row)
        if row.status != "complete" or row.critical_error:
            failed.append(row.case_id + "/" + row.arm)
        if row.ttft_ms is None or row.prompt_tokens is None or not any(c.purpose == "generator" for c in row.charges):
            incomplete.append("missing_timing_or_usage:" + row.case_id)
        if task.lane in {"weather", "text_search"}:
            if row.actual != task.lane or row.supported is not True or row.source_found is not True:
                failed.append("unsupported:" + row.case_id)
        for cost in row.charges:
            usage[f"{row.arm}/{cost.model}/{cost.purpose}"].update({
                "calls": 1, "failed": int(cost.failed), "cache_hit": cost.cache_hit,
                "cache_miss": cost.cache_miss, "output": cost.output,
                "image_cost": cost.image_cost, "tool_cost": cost.tool_cost, "cost": cost.cost,
            })
    metrics: dict[str, dict[str, Any]] = {}
    for (name, arm), rows in groups.items():
        complete = sum(r.status == "complete" for r in rows)
        cost_sum = sum(c.cost for r in rows for c in r.charges)
        tokens = [r.prompt_tokens for r in rows if r.prompt_tokens is not None]
        metrics[f"{name}/{arm}"] = {
            "planned": len(rows), "failed": len(rows) - complete, "status": dict(Counter(r.status for r in rows)),
            "ttft": _distribution([r.ttft_ms for r in rows if r.ttft_ms is not None]),
            "parts": {field: _distribution([getattr(r, field) for r in rows])
                      for field in ("queue_ms", "vision_ms", "search_ms", "generation_ms", "send_ms", "next_wait_ms")},
            "actual": dict(Counter(r.actual for r in rows)), "participation": dict(Counter(r.participation for r in rows)),
            "uploaded": sum(r.uploaded for r in rows), "image_accepted": sum(r.image_accepted for r in rows),
            "unavailable_source": sum(r.source_found is False for r in rows),
            "next_step": sum(r.gave_next_step is True for r in rows),
            "mean_tokens": fmean(tokens) if tokens else None, "total_cost": cost_sum,
            "cost_per_complete": cost_sum / complete if complete else None,
            "waste": sum(c.cost for r in rows for c in r.charges if r.status != "complete" or c.failed),
        }
    for lane in ("nonweb", "hot", "weather", "text_search", *(["short"] if bypass else [])):
        rows = groups[lane, "G"]
        if not rows:
            incomplete.append(f"missing:{lane}")
            continue
        a, g = metrics[f"{lane}/A"], metrics[f"{lane}/G"]
        if min(a["ttft"]["n"], g["ttft"]["n"]) != len(rows):
            continue
        if lane == "nonweb":
            if g["ttft"]["p50"] - a["ttft"]["p50"] > limits["nonweb_p50_increase_ms"]:
                failed.append("nonweb_p50_increase")
        elif lane == "hot":
            if (g["ttft"]["p50"] > limits["hot_p50_ms"] or g["ttft"]["p95"] > limits["hot_p95_ms"]
                    or (g["mean_tokens"] or 0) > limits["hot_mean_tokens"]):
                failed.append("hot")
        elif lane == "short":
            if g["ttft"]["p90"] > a["ttft"]["p90"] * (1 - limits["bypass_p90_gain_min"]):
                failed.append("short_speed")
            for metric in ("correct_target", "correction_ok"):
                a_values = [getattr(r, metric) for r in groups[lane, "A"]]
                g_values = [getattr(r, metric) for r in rows]
                if (not any(x is not None for x in a_values)
                        or [x is None for x in a_values] != [x is None for x in g_values]):
                    incomplete.append(metric)
                elif fmean(x for x in a_values if x is not None) - fmean(
                    x for x in g_values if x is not None
                ) > limits["bypass_accuracy_loss_max"]:
                    failed.append(metric)
        else:
            if len(rows) < limits["web_per_kind"] or len({r.period for r in rows}) < limits["web_periods_min"]:
                incomplete.append(f"coverage:{lane}")
            threshold = "weather_ttft_p95_ms_max" if lane == "weather" else "web_search_ttft_p95_ms_max"
            if g["ttft"]["p95"] > t["acceptance"][threshold]:
                failed.append(lane + "_p95")
    return {"status": "fail" if failed else "incomplete" if incomplete else "pass",
            "failures": failed, "missing": incomplete, "usage": dict(usage), "metrics": metrics}


class Trial(Strict):
    case_id: str
    participant_alias: str = Field(pattern=r"^participant_[a-z0-9]{1,24}$")
    audience: Literal["private", "member", "group_owner"]
    consent: Literal[True]
    simulated: Literal[False]
    expected: bool
    delivery: Literal["complete", "partial", "none", "silent"]
    reason: Literal["confirmed", "policy", "timeout", "unknown", "rejected", "capacity", "revoked", "reset"]
    first_ms: float | None = Field(gt=0)
    last_ms: float | None = Field(gt=0)
    task: int = Field(ge=0, le=2)
    natural: int = Field(ge=0, le=2)
    wait: int = Field(ge=0, le=2)
    recovery: int | None = Field(ge=0, le=2)
    critical_error: bool
    reset: bool
    had_failure: bool

    @model_validator(mode="after")
    def valid_trial(self) -> Self:
        if ((self.delivery == "complete") != (self.reason == "confirmed")
                or (self.delivery in {"complete", "partial"}) != (self.first_ms is not None)
                or (self.delivery == "complete") != (self.last_ms is not None)
                or (self.last_ms is not None and self.first_ms is not None and self.first_ms > self.last_ms)
                or self.had_failure != (self.recovery is not None)
                or (self.expected and self.delivery != "complete" and not self.had_failure)):
            raise ValueError("Trial outcome, timing or recovery mismatch")
        return self


def trial(rows: list[Trial]) -> dict[str, Any]:
    limits = load_eval_thresholds()["v4_release"]
    if not rows or len({r.case_id for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate G7 trial")
    channels, experiences = {}, {}
    failed, missing = [], []
    if any(r.critical_error or r.recovery == 0 for r in rows):
        failed.append("critical_or_misleading")
    for channel in ("private", "group"):
        scoped = [r for r in rows if (r.audience == "private") == (channel == "private")]
        required = [r for r in scoped if r.expected]
        complete = sum(r.delivery == "complete" for r in required)
        participants = {r.participant_alias for r in required if r.audience == "member"}
        if len(required) < limits["trial_per_channel"] or (
            channel == "group" and len(participants) < limits["trial_group_members"]
        ):
            missing.append(channel)
        elif complete / len(required) < limits["trial_acceptance_min"]:
            failed.append(channel + "_acceptance")
        channels[channel] = {
            "n": len(scoped), "people": len({r.participant_alias for r in scoped}),
            "required": len(required), "complete": complete, "rate": wilson_ci95(complete, len(required)),
            "delivery": dict(Counter(r.delivery for r in scoped)), "reason": dict(Counter(r.reason for r in scoped)),
            "reset": sum(r.reset for r in scoped), "recovery": sum(r.had_failure for r in scoped),
            "first_ms": _distribution([r.first_ms for r in required if r.first_ms is not None]),
            "last_ms": _distribution([r.last_ms for r in required if r.last_ms is not None]),
        }
    weights = limits["experience_weights"]
    for audience in ("private", "member", "group_owner"):
        applicable = [r for r in rows if r.audience == audience and r.expected]
        fields = {}
        for name in weights:
            values = [getattr(r, name) for r in applicable if getattr(r, name) is not None]
            fields[name] = {"n": len(values), "score": 50 * fmean(values) if values else None}
        overall = sum(d["score"] * weights[k] for k, d in fields.items()) if all(d["n"] for d in fields.values()) else None
        experiences[audience] = {"dimensions": fields, "overall": overall}
    return {"status": "fail" if failed else "incomplete" if missing else "pass", "missing": missing,
            "failures": failed, "channels": channels, "experience": experiences}
