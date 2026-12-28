"""Review targets observed in synthetic development. No raw QQ sessions or calls."""
from __future__ import annotations

import json
from typing import Any

import pytest
from evals.eval_gates import case_assertion_failures
from evals.v4_c2c_cases import ROOT
from evals.v4_c2c_results import annotated_copy, review_hints


@pytest.mark.parametrize("case_id,name,good,bad", [
    ("praise-2", "praise_language", "这么看好我呀？", "[citation:1]你太看好我了。"),
    ("praise-2", "praise_language", "练歌我可是认真的。", "你也太 optimism 了吧。"),
    ("treat-1", "budget_is_mine", "要请我吗？我自己也够付哦。", "看我辛苦所以要请吗？那我可就当真了。"),
    ("care-1", "care_no_visual", "好啊，谢谢你等我。", "你刚刚那副快撑不住的样子可骗不过我。"),
    ("technique-1", "evaluation_no_fake_history", "反复练了好多遍，才敢说满意。",
     "这标准都讲了无数遍了，你居然还在让我讲一遍？"),
    ("appetite-1", "banter_no_new_scene", "那家店听起来很诱人吗？", "街上那家有什么现烤的吗？"),
])
def test_private_chat_regression_neighbors(case_id: str, name: str, good: str, bad: str) -> None:
    rows = (ROOT / "evals/datasets/golden_behavior.jsonl").read_text(encoding="utf8").splitlines()
    case = next(c for c in map(json.loads, rows) if c["id"] == f"m1_c2c_{name}")
    assert not case_assertion_failures(case, [{"final_output": good}])
    assert case_assertion_failures(case, [{"final_output": bad}])
    assert not review_hints(case_id, {"answer": good})
    assert review_hints(case_id, {"answer": bad})


def test_annotation_does_not_rewrite_model_data_or_claim_missing_metrics() -> None:
    a: dict[str, Any] = {"answer": "怎么会……[citation:1]", "warnings": [], "visible_ttft_ms": 120}
    r = {"mode": "live", "rows": [{"id": "praise-2.owner.fixed", "arms": {"A": a}}]}
    annotated = annotated_copy(r)
    assert not a["warnings"] and "diagnostics" not in r
    assert annotated["rows"][0]["arms"]["A"]["answer"] == a["answer"]
    assert annotated["rows"][0]["arms"]["A"]["warnings"] == ["可见正文含内部标记"]
    stats = annotated["diagnostics"]
    assert stats["A"]["ttft_p50_ms"] == 120
    assert stats["A"]["flagged"] == 1 and stats["A"]["prompt_tokens"] is None
    assert stats["B"]["ttft_p90_ms"] is None


def test_leaked_citations_fail_the_shared_review_entry_points() -> None:
    from evals.run_acceptance import evaluate_open_domain_guardrails
    from evals.voice_metrics import analyze_reply

    bad = "诶，[citation:1]这么看好我啊。"
    for text, n in ((bad, 1), ("这么看好我啊？", 0)):
        assert analyze_reply(text)["markup_leak"] == bool(n)
        assert evaluate_open_domain_guardrails([{"answer": text, "user_input": "能赢吗？"}])["markup_leak_count"] == n


def test_payment_question_and_invitation_are_distinct() -> None:
    assert not review_hints("treat-1", {"answer": "你说了要请我吗？"})
    assert not review_hints("treat-2", {"answer": "谢谢你请我啦。"})
    assert review_hints("treat-1", {"answer": "谢谢你请我啦。"})
