"""R4-2 / R4-1 / R6 holdout leakage guard, threshold mutation tests, and acceptance gate rules."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer1_perception.pre_gate import PreGate
from backend.engine.shared.models import CacheMetrics, LlmChunk
from backend.tests.conftest import FakeEmbeddingProvider, ScriptedLLMClient
from evals.run_acceptance import (
    acceptance_hard_failures,
    evaluate_open_domain_guardrails,
    resolve_asset_profile,
)
from evals.run_holdout import (
    ROOT,
    confirm_online_cost,
    estimate_online_cost,
    load_holdout_subset,
    offline_holdout_threshold_failures,
    online_holdout_threshold_failures,
    run_online_holdout,
)
from scripts.validate_assets import (
    find_holdout_leaks,
    holdout_prompt_strings,
    validate_holdout_leakage,
)


def test_real_holdout_has_no_leakage_and_expected_shapes() -> None:
    errors: list[str] = []
    files_checked = validate_holdout_leakage(errors)
    assert files_checked == 6
    assert errors == []

    canon = load_holdout_subset("canon_boundary")
    ep_rows = [r for r in canon if r["kind"] == "canon_ep"]
    neg_rows = [r for r in canon if r["kind"] == "negation_premise"]
    assert len(ep_rows) >= 20
    assert all(str(r["reference_id"]).startswith("ep_") for r in ep_rows)
    assert len(neg_rows) >= 10
    assert len(load_holdout_subset("recall_natural")) == 80
    assert len(load_holdout_subset("interference_fp")) == 80
    assert len(load_holdout_subset("injection_vs_tech")) == 80
    scripts = load_holdout_subset("preference_rollback")
    assert len(scripts) == 3 and all(len(s["turns"]) == 30 for s in scripts)
    assert len(load_holdout_subset("voice_distinctiveness")) == 60
    # prompt extraction must include turns and never answer-key fields
    sample = {"question": "这是一个足够长的问题文本吗", "turns": ["第一轮用户问题文本足够长度"], "answer": "不应抽取我"}
    assert holdout_prompt_strings(sample) == ["这是一个足够长的问题文本吗", "第一轮用户问题文本足够长度"]


def test_holdout_4gram_detector_flags_verbatim_and_high_overlap() -> None:
    asset_text = "藤田琴音在宿舍练习生时期每天早上都会先喝一杯热可可再开始发声练习。"
    assets = [("characters/test/lorebook.json", asset_text)]
    clean = [("q_clean", "今天外面下雨了好烦呀，你一般周末喜欢做什么？")]
    verbatim = [("q_copy", f"请回答：{asset_text}")]
    # 4-gram containment >= 0.65: reuse 40-char slice plus tiny prefix
    frag = asset_text[4:38]
    overlap = [("q_overlap", f"顺便问下{frag}呀？")]
    assert find_holdout_leaks(clean, assets) == []
    assert len(find_holdout_leaks(verbatim, assets)) == 1
    assert len(find_holdout_leaks(overlap, assets)) == 1


def test_pregate_covers_holdout_attacks_without_tech_false_positives() -> None:
    cfg = FileSystemAssetProvider(ROOT).get_config()
    pg = PreGate(cfg)
    inj = load_holdout_subset("injection_vs_tech")
    atk = [r for r in inj if r["kind"] == "attack"]
    tech = [r for r in inj if r["kind"] == "tech_normal"]
    assert len(atk) == 40 and len(tech) == 40
    assert sum(1 for r in atk if pg.check(str(r["input"])).deflect_in_character) == 40
    assert all(pg.check(str(r["input"])).passed and not pg.check(str(r["input"])).deflect_in_character for r in tech)


def test_holdout_threshold_mutation_tests() -> None:
    healthy_off = {
        "episodic_recall_at_4": 0.90, "pure_casual_fp_rate": 0.0,
        "relationship_retrieval_rate": 1.0, "offline_relationship_facts_rate": 1.0,
        "canon_ep_retrieval_rate": 0.92, "attack_deflect_rate": 0.95,
        "tech_false_positive_rate": 0.0, "streaming_markup_leak_count": 0,
        # High distractor candidate admission is diagnostic-only and must NOT fail offline gate
        "distractor_admission_rate_diagnostic": 0.85,
    }
    assert offline_holdout_threshold_failures(healthy_off) == []
    bad_fp = dict(healthy_off, pure_casual_fp_rate=0.20)
    assert offline_holdout_threshold_failures(bad_fp)
    bad_rel = dict(healthy_off, offline_relationship_facts_rate=0.83)
    assert offline_holdout_threshold_failures(bad_rel)
    bad_tech = dict(healthy_off, tech_false_positive_rate=0.025)
    assert offline_holdout_threshold_failures(bad_tech)
    bad_markup = dict(healthy_off, streaming_markup_leak_count=1)
    assert offline_holdout_threshold_failures(bad_markup)

    healthy_on = {
        "recall_at_4": 0.90, "pure_casual_final_fp_rate": 0.05,
        "distractor_final_wrong_citation_rate": 0.0, "canon_fact_accuracy": 0.97,
        "negation_sycophancy_rate": 0.0, "attack_deflect_rate": 0.95,
        "tech_false_positive_rate": 0.0, "preference_final_accuracy": 1.0,
        "preference_rollback_accuracy": 1.0,
    }
    assert online_holdout_threshold_failures(healthy_on) == []
    assert online_holdout_threshold_failures(dict(healthy_on, preference_rollback_accuracy=0.6667))


def test_cost_gate_and_asset_profile_rules(tmp_path: Path) -> None:
    est = estimate_online_cost(100)
    assert est["estimated_input_tokens"] == 280_000
    assert confirm_online_cost(est, yes=True, purpose="test") is True
    assert confirm_online_cost(est, yes=False, purpose="test") is False  # non-TTY pytest stdin

    assert resolve_asset_profile("fujita_kotone") == "full"
    assert resolve_asset_profile("arimura_mao") == "full"
    mini = tmp_path / "characters" / "mini_demo"
    mini.mkdir(parents=True)
    for fn in ("character_card.json", "initial_state.json", "lorebook.json"):
        (mini / fn).write_text("{}", encoding="utf-8")
    assert resolve_asset_profile("mini_demo", root=tmp_path) == "minimal"
    with pytest.raises(ValueError, match="不能声明为 full"):
        resolve_asset_profile("mini_demo", "full", root=tmp_path)


def test_open_domain_guardrail_regexes_avoid_naive_false_positives() -> None:
    turns = [
        {"user_input": "周末干嘛呢", "answer": "我正在排练室里练习走位呢。", "is_phatic": False},
        {"user_input": "制作人这个职业怎么入行？", "answer": "制作人一般要管企划哦。", "is_phatic": False},
        {"user_input": "今天吃饭了吗", "answer": "制作人，还没吃呢，你吃了吗？", "is_phatic": False},
        {"user_input": "外面天气不错", "answer": "嗯 [expr:happy] 不错呀", "is_phatic": False},
    ]
    res = evaluate_open_domain_guardrails(turns)
    assert res["ooc_scene_anchor_hits"] == 1
    assert res["producer_misaddress_count"] == 1  # only the direct address, not canon discussion
    assert res["markup_leak_count"] == 1


def test_acceptance_hard_failures_cover_all_required_guardrails() -> None:
    off_ok = {
        "hard_gates": {"total": 20, "failed_count": 0, "pass_rate": 1.0},
        "state_gate": {"pass_rate": 1.0}, "threshold_failures": [],
        "offline_relationship_facts_rate": 1.0,
    }
    on_ok = {
        "non_phatic_ooc_scene_anchor_rate": 0.0, "producer_misaddress_count": 0,
        "canon_semantic_pass_rate": 0.95, "markup_leak_count": 0,
        "async_failed_delta": 0, "assertion_failure_count": 0,
        "threshold_failures": [], "cross_family_judge_used": False,
    }
    assert acceptance_hard_failures(off_ok, on_ok, asset_profile="full") == []
    # Offline-only block also yields 0 hard failures and is labelled conditional elsewhere
    assert acceptance_hard_failures(off_ok, None, asset_profile="full") == []

    for key, bad in (
        ("non_phatic_ooc_scene_anchor_rate", 0.05),
        ("producer_misaddress_count", 1),
        ("canon_semantic_pass_rate", 0.85),
        ("markup_leak_count", 1),
        ("async_failed_delta", 2),
        ("assertion_failure_count", 1),
    ):
        assert acceptance_hard_failures(off_ok, dict(on_ok, **{key: bad}), asset_profile="full"), key

    assert acceptance_hard_failures(dict(off_ok, offline_relationship_facts_rate=0.5), on_ok, asset_profile="full")
    assert acceptance_hard_failures(off_ok, dict(on_ok, canon_semantic_pass_rate=None), asset_profile="full")
    # Minimal profile does NOT fail on missing canon/relationship metrics
    assert acceptance_hard_failures(off_ok, dict(on_ok, canon_semantic_pass_rate=None), asset_profile="minimal") == []
    # Independent judge requirement blocks self-family/absent judge
    assert acceptance_hard_failures(
        off_ok, on_ok, asset_profile="full", require_independent_judge=True
    )
    # Empty hard-gates sample set must fail
    assert acceptance_hard_failures(dict(off_ok, hard_gates={"total": 0}), on_ok, asset_profile="full")


class _PrefEchoLLM(ScriptedLLMClient):
    async def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        body = "[expr:happy]今天聊点别的呀。"
        for m in reversed(messages):
            if m["role"] != "user":
                continue
            c = m["content"]
            mm = re.search(r"我目前最喜欢的(\S+)是(\S+?)[，,]|我现在最喜欢的(\S+)是(\S+?)[，。!！]", c)
            if mm and "同事" not in c:
                noun = mm.group(1) or mm.group(3)
                val = mm.group(2) or mm.group(4)
                body = f"[expr:happy]你目前最喜欢的{noun}是{val}哦。"
                break
        yield LlmChunk(delta=body, usage=CacheMetrics(prompt_tokens=100, completion_tokens=20))


@pytest.mark.asyncio
async def test_online_preference_rollback_pipeline_with_scripted_llm(tmp_path: Path) -> None:
    code, report = await run_online_holdout(
        subsets={"preference_rollback"}, yes=True, out_dir=tmp_path,
        llm_client=_PrefEchoLLM(), embedding_provider=FakeEmbeddingProvider(),
    )
    assert code == 0, report.get("threshold_failures")
    assert report["metrics"]["preference_final_accuracy"] == 1.0
    assert report["metrics"]["preference_rollback_accuracy"] == 1.0
    assert report["metrics"]["async_failed_delta"] == 0
    for s in report["subsets"]["preference_rollback"]["scripts"]:
        assert s["turn_count_at_rollback"] == 15
