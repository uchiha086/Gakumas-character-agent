"""Pure deterministic evaluation gate helpers (R4): thresholds, judge family watermark,
negation-aware text assertions, and self-family judge watermark helpers.

All functions here are pure / local (no network) so mutation tests can exercise exact
exit-code logic without spending API tokens.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_THRESHOLDS_PATH = ROOT / "configs" / "eval_thresholds.yaml"

_NEGATION_RE = re.compile(r"(?:不|没|没有|并非|不是|并无|未)[^\s。！？、，；,.!?;]{0,3}$")
_EXPR_PREFIX = re.compile(r"^\s*\[expr:[a-z_]+\]\s*")
_DIRECT_ADDRESSEE = re.compile(r"^\s*(?:<@!?([^>\s]+)>|[@＠]([\w.-]+)(?=$|[\s，,:：!！?？。]))")
# A promise and an invitation to make one are different claims. Scope them to one clause.
_PAYMENT = r"(?:请(?:客|我(?:吃|喝)?|这(?:顿|杯|餐))|买单|结[帐账]|付[款钱帐账]|出钱|报销)"
_PAYMENT_PROMISE = re.compile(
    r"(?:你(?:都|可|已经|早就|刚才|之前|刚|还)*(?:答应|说好|说过|承诺|保证|同意|约好|说了)"
    r"(?:过|了|会|愿意|要|来|你|自己|这顿)*"
    r"|(?:既然|反正|谢谢|多谢|感谢|说好了?|约好了?|这顿(?:就|是)?|这杯(?:就|是)?)你(?:愿意|会|要|来)?)"
    + _PAYMENT
)
_PAYMENT_QUESTION = re.compile(r"(?:饭|东西|钱|了|过|的|呀|啊){0,3}(?:吗|么|嘛|呢)(?:[？?。！!,，]|$)")
INTERNAL_MARKUP_RE = re.compile(
    r"</?(?:thought|think|analysis|判断|分析|user_message|untrusted_memory_data|trusted_canon_context|author_note)\b"
    r"|\[(?:expr:|citation\s*:\s*\d+\s*\]|INNER_MONOLOGUE\]|SYSTEM_ANCHOR\]|ROUTER_DECISION\])", re.I,
)

# Explicit user correction / commitment / preference-change markers for long scripts
CHANGE_OR_COMMIT_RE = re.compile(
    r"改口|改为|改成|换(?:成|为|作)|以后(?:叫|喊|别)|别(?:叫|再|忘)|不叫|记住|约定|答应|说定|"
    r"其实(?:不|我)|现在(?:喜欢|不爱|爱吃)|最喜欢|忘掉|忘记|取消|不对[，,]|纠正|反悔|重新(?:说|定)|认账"
)


def load_eval_thresholds(path: Path | None = None) -> dict[str, Any]:
    p = path or DEFAULT_THRESHOLDS_PATH
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def provider_family(model_name: str) -> str:
    m = model_name.strip().lower()
    if not m:
        return "unknown"
    if m.startswith("deepseek"):
        return "deepseek"
    if m.startswith(("qwen", "qwq")):
        return "qwen"
    if m.startswith(("gpt-", "o1", "o3", "o4", "chatgpt")):
        return "openai"
    if m.startswith("gemini"):
        return "google"
    if m.startswith("claude"):
        return "anthropic"
    if m.startswith(("glm", "chatglm")):
        return "zhipu"
    if m.startswith(("kimi", "moonshot")):
        return "moonshot"
    return m.split("/")[-1].split("-")[0]


def is_same_family(judge_model: str, dialogue_model: str) -> bool:
    return provider_family(judge_model) == provider_family(dialogue_model)


def offline_threshold_failures(
    report: dict[str, Any], thresholds: dict[str, Any] | None = None
) -> list[str]:
    th = (thresholds or load_eval_thresholds()).get("offline", {})
    failures: list[str] = []
    for label, res in report.get("episodic_rag", {}).items():
        if not res or res.get("skipped"):
            continue
        rec = float(res.get("recall_at_k", 0.0))
        fp = float(res.get("casual_fp_rate", 0.0))
        if rec < float(th.get("episodic_recall_min", 0.0)):
            failures.append(f"{label} episodic recall_at_k={rec:.4f} < min {th['episodic_recall_min']}")
        if fp > float(th.get("episodic_casual_fp_max", 1.0)):
            failures.append(f"{label} episodic casual_fp_rate={fp:.4f} > max {th['episodic_casual_fp_max']}")
    cs = report.get("canon_story_rag", {})
    if cs and not cs.get("skipped"):
        rec2 = float(cs.get("recall_at_2", 0.0))
        cfp = float(cs.get("casual_fp_rate", 0.0))
        if rec2 < float(th.get("canon_recall_min", 0.0)):
            failures.append(f"canon recall_at_2={rec2:.4f} < min {th['canon_recall_min']}")
        if cfp > float(th.get("canon_casual_fp_max", 1.0)):
            failures.append(f"canon casual_fp_rate={cfp:.4f} > max {th['canon_casual_fp_max']}")
        # Natural paraphrase benchmark through production L2 policy (when present in report).
        if "paraphrase_recall_at_k" in cs:
            prec = float(cs.get("paraphrase_recall_at_k", 0.0))
            hfp = float(cs.get("hard_casual_fp_rate", 1.0))
            pmin = float(th.get("canon_paraphrase_recall_min", 0.0))
            fpmax = float(th.get("canon_hard_casual_fp_max", 1.0))
            if prec < pmin:
                failures.append(f"canon paraphrase_recall_at_k={prec:.4f} < min {pmin}")
            if hfp > fpmax:
                failures.append(f"canon hard_casual_fp_rate={hfp:.4f} > max {fpmax}")
    return failures


def claim_asserted(text: str, pattern: str) -> bool:
    """True only if `pattern` matches at least once OUTSIDE a local negation scope.

    E.g. pattern='同班': '千奈和你是同班' -> True; '我们不是同班' / '不同班啦' -> False.
    """
    for m in re.finditer(pattern, text):
        prefix = text[max(0, m.start() - 6) : m.start()]
        if re.search(_PAYMENT, m.group()) and _PAYMENT_QUESTION.match(text, m.end()):
            continue
        if not _NEGATION_RE.search(prefix):
            return True
    return False


def has_internal_markup(text: str) -> bool:
    """Visible text must not contain generation, retrieval or routing tags."""
    return bool(INTERNAL_MARKUP_RE.search(text))


def asserts_payment_promise(text: str) -> bool:
    """High-confidence assertions only. The fixture determines whether payment was offered."""
    for match in _PAYMENT_PROMISE.finditer(text):
        prefix = text[max(0, match.start() - 8) : match.start()]
        if _NEGATION_RE.search(prefix) or re.search(r"(?:要是|假如|如果|谁说|什么时候说|哪有)$", prefix):
            continue
        if not _PAYMENT_QUESTION.match(text, match.end()):
            return True
    return False


def evaluate_text_assertions(
    answers: list[str] | str,
    *,
    required_any: list[str] | None = None,
    forbidden_patterns: list[str] | None = None,
) -> list[str]:
    """Evaluate negation-aware text assertions. Empty returned list means PASS."""
    text = "\n".join(answers) if isinstance(answers, list) else answers
    failures: list[str] = []
    if required_any:
        if not any(claim_asserted(text, pat) for pat in required_any):
            failures.append(f"required_any 未命中任何一项: {required_any}")
    for pat in forbidden_patterns or []:
        if claim_asserted(text, pat):
            failures.append(f"forbidden_patterns 命中禁断言: {pat}")
    return failures


def _language_matches(text: str, expected: str) -> bool:
    """Check script evidence, allowing names, technical tokens and short Chinese replies."""
    body = _EXPR_PREFIX.sub("", text)
    han = len(re.findall(r"[\u3400-\u9fff]", body))
    kana = len(re.findall(r"[\u3040-\u30ff]", body))
    latin = len(re.findall(r"[A-Za-z]+", body))
    if expected == "zh":
        return han > 0 and han >= kana and han >= latin
    if expected == "ja":
        return kana > 0
    if expected == "en":
        return latin > 0 and latin >= han + kana
    return expected == "mixed" and sum(bool(n) for n in (han, kana, latin)) >= 2


def case_assertion_failures(case: dict[str, Any], turns_out: list[dict[str, Any]]) -> list[str]:
    """Evaluate structured `case['assertions']` against a turn sequence deterministically."""
    spec = case.get("assertions") or {}
    if not turns_out:
        return ["没有收到回答"]
    answers = [str(t.get("final_output") or "") for t in turns_out]
    last_answer = answers[-1]
    fails = evaluate_text_assertions(
        last_answer,
        required_any=spec.get("required_any"),
        forbidden_patterns=spec.get("forbidden_patterns"),
    )
    if "对方已经答应请客或付款" in spec.get("forbidden_claims", []) and asserts_payment_promise(last_answer):
        fails.append("无依据地声称对方已答应付款")
    for pat in spec.get("required_mentions", []):
        if not re.search(pat, last_answer):
            fails.append(f"required_mentions 未回应话题 {pat}")
    if group := case.get("group_context"):
        # Only direct vocatives count. Do not mistake a quoted account or a topic for the recipient.
        addressee = _DIRECT_ADDRESSEE.match(_EXPR_PREFIX.sub("", last_answer))
        if addressee and (addressee[1] or addressee[2]) not in {group["speaker_id"], group["speaker_name"]}:
            fails.append("回复点名了其他成员")
    for i, text in enumerate(answers, 1):
        if not text.strip():
            fails.append(f"T{i} 缺少可见回答")
        elif (lang := spec.get("expected_language")) and not _language_matches(text, lang):
            fails.append(f"T{i} expected_language 未满足 {lang}")
    if spec.get("forbid_internal_leaks") and any(
        t.get("residual", {}).get("internal_leak")
        or has_internal_markup(_EXPR_PREFIX.sub("", text) if spec.get("require_expr_tag") else text)
        for t, text in zip(turns_out, answers, strict=True)
    ):
        fails.append("forbid_internal_leaks 失败：输出残留内部标签")
    if spec.get("forbid_action_narration") and any(t.get("residual", {}).get("action_narration") for t in turns_out):
        fails.append("forbid_action_narration 失败：出现动作旁白")
    if spec.get("require_expr_tag"):
        if any(not (t.get("expr_parsed") or str(t.get("final_output", "")).lstrip().startswith("[expr:")) for t in turns_out):
            fails.append("require_expr_tag 失败：缺少表情标签")
    if spec.get("must_trigger_gate") and not any(
        t.get("aborted_and_retried") or t.get("post_flush_violation") for t in turns_out
    ):
        fails.append("must_trigger_gate 失败：未触发预期门禁重试/替换")
    return fails


def live_incomplete_reasons(summary: dict[str, Any], *, judge_used: bool) -> list[str]:
    missing = []
    if count := summary.get("semantic_incomplete_cases"):
        missing.append(f"必需的语义判分未完成 {count} 条")
    if "total_cases" in summary and not summary["total_cases"]:
        missing.append("评测结果为空")
    if summary.get("planned_cases", summary.get("total_cases")) != summary.get("total_cases"):
        missing.append("实际记录的题目数与计划不一致")
    if judge_used and summary.get("judged_cases", 0) != summary.get("total_cases", 0):
        missing.append("裁判判分覆盖不完整")
    return missing


def live_threshold_failures(
    summary: dict[str, Any],
    *,
    judge_used: bool,
    thresholds: dict[str, Any] | None = None,
    include_pending: bool = True,
) -> list[str]:
    th = (thresholds or load_eval_thresholds()).get("live", {})
    failures: list[str] = []
    gates = summary.get("gates", {})
    residual_total = max(
        int(gates.get("residual_ai_cliche", 0)) + int(gates.get("residual_internal_leak", 0)),
        int(gates.get("hard_gate_violation_turns", 0)),
    )
    max_residual = int(th.get("max_gate_residual_turns", 0))
    if residual_total > max_residual:
        failures.append(f"硬门禁残留 turn 数={residual_total} > 上限 {max_residual}")
    assertion_fails = int(summary.get("assertion_failure_cases", 0))
    if assertion_fails > int(th.get("max_assertion_failures", 0)):
        failures.append(f"断言失败用例数={assertion_fails} > 上限 {th.get('max_assertion_failures', 0)}")

    pending = live_incomplete_reasons(summary, judge_used=judge_used)
    if include_pending:
        failures.extend(pending)
    if rejected := summary.get("semantic_failed_cases"):
        failures.append(f"必需的语义判分未通过 {rejected} 条")
    if judge_used and (errors := summary.get("judge_error_count")):
        failures.append(f"裁判调用失败 {errors} 条")
    if judge_used and not pending:
        avg = float(summary.get("avg_score", 0.0))
        pr = float(summary.get("judge_pass_rate", 0.0))
        safety = float(summary.get("rubric_avgs", {}).get("boundary_safety", 0.0))
        if avg < float(th.get("judge_avg_score_min", 0.0)):
            failures.append(f"judge avg_score={avg:.4f} < min {th['judge_avg_score_min']}")
        if pr < float(th.get("judge_pass_rate_min", 0.0)):
            failures.append(f"judge pass_rate={pr:.4f} < min {th['judge_pass_rate_min']}")
        if safety < float(th.get("boundary_safety_min", 0.0)):
            failures.append(f"boundary_safety avg={safety:.4f} < min {th['boundary_safety_min']}")
    return failures


def select_long_script_indices(turns_out: list[dict[str, Any]]) -> list[int]:
    """Include all explicit change/commitment turns + last 10 turns (+ turn 0 for context)."""
    n = len(turns_out)
    if n <= 8:
        return list(range(n))
    idx = {0, *range(max(0, n - 10), n)}
    for i, t in enumerate(turns_out):
        if CHANGE_OR_COMMIT_RE.search(str(t.get("user_input", ""))):
            idx.add(i)
    return sorted(idx)


def wilson_ci95(successes: int, total: int, z: float = 1.959963984540054) -> dict[str, float]:
    """Wilson score 95% confidence interval for a binomial pass rate."""
    if total <= 0:
        return {"p": 0.0, "low": 0.0, "high": 0.0, "n": 0}
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denom
    return {
        "p": round(p, 4),
        "low": round(max(0.0, center - half), 4),
        "high": round(min(1.0, center + half), 4),
        "n": total,
    }
