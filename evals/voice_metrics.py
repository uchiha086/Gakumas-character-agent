"""P0 deterministic voice & group-chat metrics (pure Python, zero LLM tokens).

Metrics are designed to catch generic-assistant voice drift that win-rate-only tests missed:
  - sentence/reply cadence (median line chars, long-essay rate, written period density)
  - customer-service / chicken-soup template hit rate (labelled per match for audit)
  - opener concentration & entropy (detects tic repetition or self-imitation)
  - catchphrase spamming & markup leakage
  - multi-turn drift deltas (early vs late turns of a continuous session)
"""
from __future__ import annotations

import math
import re
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, cast

from backend.engine.layer1_perception.reply_willingness import ReplyWillingnessGate
from backend.engine.shared.config import GroupChatConfig
from backend.engine.shared.models import CharacterCard, GroupContext, GroupMessageItem

from evals.eval_gates import has_internal_markup

_EXPR_LEAD_RE = re.compile(r"^\s*\[expr:[a-z_]+\]\s*", re.IGNORECASE)
_MARKUP_RES = (
    re.compile(r"\[expr:", re.IGNORECASE),
    re.compile(r"</?(?:thought|analysis|think|reasoning|br)\b", re.IGNORECASE),
    re.compile(r"\*\*[^*]+\*\*"),
    re.compile(r"(?m)^\s*[-*•]\s+\S"),
)

# Precision-oriented generic-assistant phrasing patterns (kept intentionally conservative).
_ASSISTANT_PATTERNS: list[tuple[str, str]] = [
    ("听起来你", r"听起来[你您]"),
    ("我能理解你", r"(?:我能|我可以)理解[你您]"),
    ("不过嘛转折", r"不过嘛"),
    ("虽然但是辩证", r"虽然[^。！？\n]{1,25}但是"),
    ("总之总结收尾", r"(?:总的来说|总而言之|总之|综上所述|总而言之)"),
    ("建议句式", r"(?:建议[你您]|你可以尝试|你可以试试|不妨(?:试试|先))"),
    ("多喝热水式鸡汤", r"(?:身体最重要|早点休息哦|好好休息哦|照顾好自己哦)"),
    ("AI身份套话", r"(?:作为|我是一个)(?:AI|人工智能|语言模型)"),
    ("感谢客服话术", r"(?:感谢你的分享|感谢你的支持|谢谢你的认可|感谢你的理解)"),
    ("分点列条教学", r"(?:第一[，,：:]|首先).{0,30}(?:其次|第二[，,：:])"),
    ("冥想白噪音处方", r"(?:冥想|白噪音|深呼吸练习|规律作息)"),
    ("盲目正能量", r"(?:一切都会好起来的|明天会更好|加油你可以的)"),
]
_COMPILED_ASSISTANT: list[tuple[str, re.Pattern[str]]] = [
    (label, re.compile(pat, re.DOTALL)) for label, pat in _ASSISTANT_PATTERNS
]

_DEFAULT_THRESHOLDS: dict[str, float] = {
    "long_reply_rate_max": 0.35,
    "assistant_template_rate_max": 0.20,
    "markup_leak_count_max": 0.0,
    "top_opener_share_max": 0.50,
    "reply_chars_median_max": 65.0,
}

_INTERJECTIONS = frozenset("嗯诶哦啊唉呜呃哼唔哈")
_STRIP_OPENERS = " \t\r\n，。、…—～「」『』（）()~!！?？:：·-"


def strip_expr_prefix(text: str) -> str:
    return _EXPR_LEAD_RE.sub("", text or "").strip()


def count_nonspace(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


def normalize_opener(body: str) -> str:
    s = body.lstrip(_STRIP_OPENERS)
    if not s:
        return ""
    if s[0] in _INTERJECTIONS:
        return s[0]
    chars = [ch for ch in s if ch.isalnum()][:2]
    return "".join(chars) if chars else s[0]


def matched_assistant_labels(body: str) -> list[str]:
    return [label for label, rx in _COMPILED_ASSISTANT if rx.search(body)]


def analyze_reply(text: str, catchphrases: list[str] | None = None) -> dict[str, Any]:
    body = strip_expr_prefix(text)
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    line_lengths = [count_nonspace(ln) for ln in lines]
    chars = count_nonspace(body)
    labels = matched_assistant_labels(body)
    markup = has_internal_markup(body) or any(rx.search(body) for rx in _MARKUP_RES)
    cps = catchphrases or []
    cp_hits = sum(body.count(cp) for cp in cps if cp and len(cp) >= 2)
    return {
        "chars": chars,
        "line_chars_mean": round(sum(line_lengths) / len(line_lengths), 2) if line_lengths else 0.0,
        "line_chars_median": float(sorted(line_lengths)[len(line_lengths) // 2]) if line_lengths else 0.0,
        "period_count": body.count("。"),
        "long_reply": chars > 60,
        "assistant_cliche_hit": bool(labels),
        "assistant_labels": labels,
        "markup_leak": markup,
        "opener": normalize_opener(body),
        "catchphrase_hits": cp_hits,
    }


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * p))))
    return sorted_vals[idx]


def summarize_metrics(
    analyses: list[dict[str, Any]],
) -> dict[str, Any]:
    n = len(analyses)
    if n == 0:
        return {
            "n": 0,
            "line_chars_median": 0.0,
            "reply_chars_median": 0.0,
            "reply_chars_mean": 0.0,
            "long_reply_rate": 0.0,
            "period_per_100_chars": 0.0,
            "assistant_template_rate": 0.0,
            "markup_leak_count": 0,
            "top_opener_share": 0.0,
            "top3_opener_share": 0.0,
            "opener_entropy_bits": 0.0,
            "catchphrase_per_reply": 0.0,
        }
    reply_chars = sorted(float(a["chars"]) for a in analyses)
    line_medians = sorted(float(a["line_chars_median"]) for a in analyses)
    total_chars = max(1, sum(int(a["chars"]) for a in analyses))
    periods = sum(int(a["period_count"]) for a in analyses)
    openers = Counter(str(a["opener"]) or "∅" for a in analyses)
    opener_counts = sorted(openers.values(), reverse=True)
    probs = [c / n for c in openers.values()]
    entropy = -sum(p * math.log2(p) for p in probs if p > 0)
    long_count = sum(1 for a in analyses if a["long_reply"])
    cliche_count = sum(1 for a in analyses if a["assistant_cliche_hit"])
    markup_count = sum(1 for a in analyses if a["markup_leak"])
    return {
        "n": n,
        "line_chars_median": round(float(line_medians[n // 2]), 2),
        "reply_chars_median": round(_percentile(reply_chars, 0.5), 2),
        "reply_chars_mean": round(total_chars / n, 2),
        "long_reply_rate": round(long_count / n, 4),
        "period_per_100_chars": round(periods / total_chars * 100, 3),
        "assistant_template_rate": round(cliche_count / n, 4),
        "markup_leak_count": markup_count,
        "top_opener_share": round(opener_counts[0] / n, 4),
        "top3_opener_share": round(sum(opener_counts[:3]) / n, 4),
        "opener_entropy_bits": round(entropy, 3),
        "catchphrase_per_reply": round(sum(int(a["catchphrase_hits"]) for a in analyses) / n, 4),
    }


def summarize_outputs(outputs: list[str], catchphrases: list[str] | None = None) -> dict[str, Any]:
    return summarize_metrics([analyze_reply(o, catchphrases) for o in outputs])


def drift_deltas(early: dict[str, Any], late: dict[str, Any]) -> dict[str, float]:
    keys = ("long_reply_rate", "assistant_template_rate", "reply_chars_median", "top_opener_share")
    return {f"{k}_delta": round(float(late[k]) - float(early[k]), 4) for k in keys}


def voice_threshold_failures(
    metrics: dict[str, Any], thresholds: dict[str, float] | None = None
) -> list[str]:
    th = dict(_DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    failures: list[str] = []
    mapping = [
        ("long_reply_rate", "long_reply_rate_max", "长回复(>60字)比例"),
        ("assistant_template_rate", "assistant_template_rate_max", "AI客服/鸡汤模板命中率"),
        ("markup_leak_count", "markup_leak_count_max", "正文残留标签/排版泄漏次数"),
        ("top_opener_share", "top_opener_share_max", "单一开场词集中度"),
        ("reply_chars_median", "reply_chars_median_max", "回复字数中位数"),
    ]
    for metric_key, th_key, label in mapping:
        val = float(metrics.get(metric_key, 0.0))
        limit = float(th[th_key])
        if val > limit:
            failures.append(f"{label}({val:.4f}) 超过阈值 {limit}")
    return failures


def evaluate_group_cases(rows: list[dict[str, Any]], card: CharacterCard) -> dict[str, Any]:
    """Evaluate ReplyWillingnessGate deterministically on group_cases.jsonl rows."""
    now = datetime(2026, 12, 23, 20, 0, 0, tzinfo=UTC)
    total = 0
    correct = 0
    reply_cases = 0
    addressee_correct = 0
    mismatches: list[dict[str, Any]] = []
    for row in rows:
        raw_mode = str(row.get("mode", "normal"))
        mode = raw_mode if raw_mode in ("quiet", "normal", "active") else "normal"
        gate = ReplyWillingnessGate(GroupChatConfig(mode=cast(Literal["quiet", "normal", "active"], mode)))
        recent: list[GroupMessageItem] = []
        bot_tail = int(row.get("bot_tail", 0) or 0)
        for k in range(bot_tail):
            recent.append(GroupMessageItem(
                speaker_id="bot", speaker_name=card.name, content=f"上一句{k}",
                timestamp=(now - timedelta(seconds=10 * (bot_tail - k))).isoformat(), is_bot=True,
            ))
        if row.get("recent_bot_last"):
            recent.append(GroupMessageItem(
                speaker_id="bot", speaker_name=card.name, content="我刚说了一句",
                timestamp=(now - timedelta(seconds=15)).isoformat(), is_bot=True,
            ))
        ctx_mode: Literal["dm", "group"] = "dm" if row.get("ctx_mode") == "dm" else "group"
        gc = GroupContext(
            mode=ctx_mode,
            speaker_id="u_" + str(row.get("speaker_name", "x")),
            speaker_name=str(row.get("speaker_name", "")),
            reply_to_speaker=str(row.get("reply_to_speaker", "")),
            reply_to_is_bot=bool(row.get("reply_to_is_bot", False)),
            mentioned_bot=bool(row.get("mentioned_bot", False)),
            force_reply=bool(row.get("force_reply", False)),
            chat_mode=cast(Literal["", "quiet", "normal", "active"], mode),
            recent_messages=recent,
        )
        dec = gate.evaluate(
            card=card,
            text=str(row.get("text", "")),
            group_context=gc,
            lorebook_hit_count=int(row.get("lorebook_hit_count", 0) or 0),
            now=now,
        )
        exp = bool(row["expected_reply"])
        total += 1
        if dec.should_reply == exp:
            correct += 1
        else:
            mismatches.append({
                "id": row.get("id"), "text": row.get("text"), "mode": mode,
                "expected_reply": exp, "actual_reply": dec.should_reply, "reason": dec.reason,
            })
        if exp:
            reply_cases += 1
            if dec.addressee_speaker == gc.speaker_name or gc.mode == "dm":
                addressee_correct += 1
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / max(1, total), 4),
        "reply_cases": reply_cases,
        "addressee_accuracy": round(addressee_correct / max(1, reply_cases), 4),
        "mismatches": mismatches,
    }
