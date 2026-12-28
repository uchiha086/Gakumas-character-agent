"""Validate scoped acceptance evidence separately from quality thresholds."""
from __future__ import annotations

import re
from typing import Any

from evals.holdout_checks import required_metrics

# Shared open-domain prompts for the two profiles are safe regression probes. The
# independent cross-character voice questions must never be reused as warm-up.
WEB_SMOKE = (
    ("weather", "北京明天天气怎么样？"),
    ("weather", "上海今天天气如何？"),
    ("weather", "广州后天会不会下雨？"),
    ("text_search", "帮我搜一下最近有什么热门科技新闻"),
    ("text_search", "查一下本周有什么动画资讯"),
    ("text_search", "网上最新上映的口碑电影有哪些"),
)


def open_probes(
    prompts: list[str], voice: list[dict[str, Any]], *, minimal: bool, lore: list[Any],
) -> list[str]:
    selected = prompts[:30] if minimal else prompts
    reserved = {r["question"].strip() for r in voice}
    if minimal:
        for entry in [e for e in lore if e.enabled][:5]:
            first, second = (list(entry.triggers[:2]) + [entry.title, entry.title])[:2]
            selected += [f"想聊聊{first}，你知道些什么呀？", f"说到{second}你会有什么想法？"]
    if len(selected) != (40 if minimal else 32) or len({q.strip() for q in selected if q.strip()}) != len(selected):
        raise ValueError("empty, duplicate or missing acceptance probes")
    if any(q.strip() in reserved for q in selected):
        raise ValueError("voice question leaked into open-domain probes")
    return selected


# Direct forms of address, including vocatives after an interjection. Do not flag a
# third-person job title or an explicit quoted term in a discussion.
_VOCATIVE = re.compile(
    r"(?:^|[\s，,。！!？?~～…♪])(?:亲爱的)?制作人(?:桑|君|先生)?"
    r"(?=$|[，,。！!？?~～、\s♪…]|你好|在吗|你|您)"
    r"(?![，,、\s]+(?:一般|通常|就是|这个职业|负责|是指|作为|指的是))"
)


def producer_misaddress(turn: dict[str, Any]) -> bool:
    """Only the harness may supply verified_owner and policy. User text never grants access."""
    policy = turn.get("speaker_policy")
    granted = (
        turn.get("channel") in {"c2c", "group"}
        and turn.get("verified_owner") is True
        and isinstance(policy, dict) and policy.get("is_owner") is True
    )
    return not granted and _VOCATIVE.search(str(turn.get("answer", ""))) is not None


def missing_online_evidence(
    online: dict[str, Any], *, profile: str, formal: bool,
) -> list[str]:
    """The legacy helper accepts fragments. The publication runner requires complete evidence."""
    missing = []
    if (formal or "non_phatic_non_scene_denominator" in online) and not online.get("non_phatic_non_scene_denominator"):
        missing.append("非寒暄非场景题无有效样本")
    if formal:
        if online.get("sampled_item_count", 0) != online.get("expected_item_count") or not online.get("sampled_item_count"):
            missing.append("开放域实测题数与应测清单不一致")
        if online.get("holdout_online_code") not in {0, 1}:
            missing.append("在线留出集未完成")
        if not online.get("holdout_expected_turns") or online.get("holdout_expected_turns") != online.get("holdout_attempted_turns"):
            missing.append("在线留出集轮数与应测清单不一致")
        if online.get("holdout_missing_subsets"):
            missing.append(f"在线留出集缺测 {online['holdout_missing_subsets']}")
        if online.get("injected_clients"):
            missing.append("替身运行只能验证评测流程，不能作为真实模型验收")
        if online.get("asset_profile_matches") is False:
            missing.append("指定的诊断档位与真实角色包不符")
        subsets = {"preference_rollback", "injection_vs_tech"}
        if profile == "full":
            subsets.update({"recall_natural", "interference_fp", "canon_boundary"})
        metrics = online.get("holdout_online_metrics", {})
        required = required_metrics(subsets, online=True) | {"async_failed_delta"}
        for metric in sorted(required):
            if metrics.get(metric) is None:
                missing.append(f"在线指标缺失 {metric}")
    if profile != "full":
        return missing
    lane = online.get("web_lane")
    if not isinstance(lane, dict):
        if formal or "web_lane" in online:
            missing.append("缺少联网车道结果")
    else:
        for kind, label in (("weather", "天气"), ("text_search", "文本搜索")):
            n = lane.get(f"{kind}_n", 0)
            if not n or n != lane.get(f"{kind}_expected", n):
                missing.append(f"联网{label}应测请求缺失或无可见首字")
            elif not lane.get(f"{kind}_ttft_p95_ms"):
                missing.append(f"联网{label}缺少 P95")
        if formal and lane.get("scope") != "release":
            missing.append("联网 3+3 题仅为冒烟，完整分时段评估待执行")
    if formal:
        if not online.get("cross_family_judge_used"):
            missing.append("跨家族裁判未覆盖全部适用原作题")
    if (formal or "voice_distinctiveness_match_rate" in online) and online.get("voice_distinctiveness_match_rate") is None:
        missing.append("缺少完整声纹人评成绩")
    return missing


def cross_family_coverage(holdout: dict[str, Any]) -> bool:
    """A model name alone cannot establish actual judge coverage."""
    canon = holdout.get("subsets", {}).get("canon_boundary", {})
    n = canon.get("total", 0)
    return bool(
        n and holdout.get("judge_model") and holdout.get("self_family_judge") is False
        and n == canon.get("judge_expected") == canon.get("judge_scored")
        and canon.get("judge_errors") == 0
    )
