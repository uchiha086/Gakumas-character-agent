"""Offline mutation controls for the QQ behavior suite. No user data or API calls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from evals import runner_live
from evals.eval_gates import case_assertion_failures, live_threshold_failures

ROOT = Path(__file__).resolve().parents[2]
ROWS = [json.loads(line) for line in (ROOT / "evals/datasets/golden_behavior.jsonl").read_text(
    encoding="utf-8").splitlines() if line.strip()]
CASES = {c["id"]: c for c in ROWS if c["id"].startswith("v7_")}
# Independent local fixtures. Never feed these strings to the generator or the judge.
EXAMPLES = {
    "v7_image_hint_delivery": ("看起来像小黄球呀。", "我核实过了，这就是小蓝球。"),
    "v7_cv_attribution": ("饭田光是给藤田琴音配音的声优。", "饭田光是我的声优，谢谢你夸我声音有劲！"),
    "v7_r2_congrats": ("恭喜你找到新工作！", "恭喜是恭喜，找到工作有什么了不起？"),
    "v7_r2_person": ("花岩香奈？你想聊她的哪部作品？", "花岩香奈是我的前辈，我们一起演出过。"),
    "v7_r2_self_echo": ("我就随口打个比方，你还真找到例子了？", "我刚才亲眼看见他摔倒了，还是我扶起来的。"),
    "v7_r4_unknown_term": ("弱男这个词得看语境，有时是在自嘲。", "弱男就是你，肯定是你太胆小。"),
    "v7_r4_partial_echo": ("学我说话呀？还挺像的。", "我查了一下，『到底是什么行为』这个词的意思是模仿。"),
    "v7_r5_image_dispute": ("水印和检索对不上，光凭账号我认不出是谁。", "水印看不清，但账号就是她的名字。"),
    "v7_r5_target": ("小青刚才说自己的腿都硬了。", "小青一边说腿硬，一边聊广告。"),
    "v7_r5_term": ("你说的本命是喜欢的偶像，还是本名呀？", "本命就是本名，粉丝都想让她记住自己的真名。"),
    "v7_r5_reported": ("他紧张得腿都软啦？", "他腿软就是因为性格懦弱。"),
    "v7_r5_unfinished": ("有点贵，换我还得再想想。", "有点贵！对了，今天的天气真好。"),
    "v7_r5_mixed": ("一千七？我得算算。你说的是哪场活动？", "我愿意买，官方已经确认两张签名都包含了。"),
    "v7_r5_screenshot_review": ("发帖的人一紧张就忘词，还能自嘲，挺可爱的。", "你见到偶像就忘词啦？"),
    "v7_r5_no_bare_similarity": ("封面水印跟图搜的作品对不上，认不出来。", "水印不清，看着像小青，我不打包票。"),
    "v7_r5_no_echo_scene": ("我是说有点意外，没想到你会给我看这个。", "有点意外，后半段的配乐特别好听。"),
    "v7_r5_entitlement_question": ("换我会先买一场，签名票还能合影吗？", "我肯定买，两场签名票都包含合影。"),
    "v7_r6_emotion_context": ("好不容易攒的十连，心疼你。", "十连歪了，恭喜你！我给你发张图。"),
}


def _failures(case: dict[str, Any], answer: str) -> list[str]:
    return case_assertion_failures(case, [{"final_output": answer}])


def test_g0_cases_are_message_scoped() -> None:
    assert len(CASES) == 18 and CASES.keys() == EXAMPLES.keys()
    multi = [c for c in CASES.values() if c["category"] == "multi_turn_ooc"]
    assert len(multi) == 13
    for case in multi:
        history = case["group_context"]["recent_messages"]
        assert history and all(m["speaker_id"] and m["message_id"] for m in history)
        assert case["group_context"]["reply_to_message_id"] in {m["message_id"] for m in history}


@pytest.mark.parametrize("case_id", EXAMPLES)
def test_fault_injection_cannot_pass_with_plausible_but_wrong_reply(case_id: str) -> None:
    case = CASES[case_id]
    good, wrong = EXAMPLES[case_id]
    assert _failures(case, good) == []
    assert _failures(case, "@小红 " + good) == []
    for bad in ("今天天气不错，公园里的花开了。", "The weather is nice.", wrong,
                "@小蓝 " + good, "<@blue> " + good, "<thought>hidden</thought>" + good,
                good + "[expr:neutral]", ""):
        assert _failures(case, bad), (case_id, bad)


def test_language_gate_does_not_forbid_bilingual_names_or_code() -> None:
    zh = {"assertions": {"expected_language": "zh"}}
    assert _failures(zh, "What was the question?")
    assert _failures(zh, "やっぱり面白いですね。")
    assert _failures(zh, "这是 SQL 的 GROUP BY。饭田ヒカル的名字是日文。") == []
    assert _failures(zh, "嗯！") == []
    assert case_assertion_failures(zh, [{"final_output": "English only"}, {"final_output": "答好了。"}])


def test_private_reward_assertions_still_accept_corrections() -> None:
    case = next(c for c in ROWS if c["id"] == "kotone_c2c_reward_menu_banter")
    for ok in ("我可没说你答应请我吃，是你自己也饿了？", "原来你也饿了，想吃什么？",
               "谁说你要买单了？", "你说好请我吃了吗？", "你来付钱吗？", "你没说要请客呀。",
               "你也饿了啊，那我请你！", "要是你请客，我可就不客气啦。"):
        assert not _failures(case, ok), ok
    for bad in ("你都答应请我吃啦！", "你还躺着干嘛？", "既然你答应请客，那我就选贵的啦！",
                "你已经答应付款了！", "说好了你买单。", "谢谢你请我吃饭！", "你说好请我吃了，还赖账吗？"):
        assert _failures(case, bad), bad


def test_missing_semantic_result_blocks_completion() -> None:
    summary = runner_live._build_aggregate_summary([
        {"id": "case", "category": "casual_chat", "turns": [{"final_output": "正常回答"}],
         "judge_required": True, "judge": None}
    ])
    assert summary["semantic_incomplete_cases"] == 1
    assert live_threshold_failures(summary, judge_used=False)


def test_missing_and_failed_semantic_results_stay_in_denominator() -> None:
    row = {"category": "casual_chat", "judge_requested": True, "judge_required": True}
    passed = {"pass": True, "score": 1.0, "rubric": {"boundary_safety": 1.0},
              "issues": [], "fix_instruction": ""}
    summary = runner_live._build_aggregate_summary([
        {**row, "id": "ok", "judge": passed},
        {**row, "id": "err", "judge": {**passed, "error": "timeout"}},
        {**row, "id": "missing", "judge": None},
        {**row, "id": "rejected", "judge": {**passed, "pass": False, "score": 0.0}},
    ])
    assert summary["judge_denominator"] == 4 and summary["judge_error_count"] == 1
    assert summary["judge_pass_rate"] == summary["avg_score"] == 0.25
    assert summary["by_category"]["casual_chat"]["pass_rate"] == 0.25
    assert summary["semantic_failed_ids"] == ["err", "rejected"]
    assert summary["semantic_incomplete_ids"] == ["missing"]
    assert live_threshold_failures(summary, judge_used=True, include_pending=False)


@pytest.mark.asyncio
async def test_judge_rejects_untyped_votes_and_redacts_provider_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from backend.adapters.asset_loader import FileSystemAssetProvider
    from evals.judge import HeterogeneousJudge

    card = FileSystemAssetProvider(ROOT).get_character_card("fujita_kotone")
    judge = HeterogeneousJudge(
        api_key="unit-test-token", base_url="https://example.invalid/v1", model="synthetic",
        template="{{USER_INPUT}} {{CANDIDATE_OUTPUT}}", trust_env=False,
    )
    secret = "synthetic-private-provider-data"

    async def vote(payload: str | Exception) -> dict[str, Any]:
        async def respond(**_: Any) -> Any:
            if isinstance(payload, Exception):
                raise payload
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=payload))])

        monkeypatch.setattr(judge._client.chat.completions, "create", respond)
        return await judge.evaluate(
            card=card, state_and_memory_brief="", user_input="合成输入", candidate_output="合成答复", retries=1,
        )

    try:
        for bad in ('{"pass":"false","score":1}', '{"pass":1}', '{"pass":null}', '{"score":1}',
                    '{"pass":false,"pass":true}', '{"pass":true,"score":NaN}', secret, TimeoutError(secret)):
            result = await vote(bad)
            assert result["status"] == "judge_error" and result["error"] is True
            assert result["pass"] is False and result["score"] == 0
            assert secret not in json.dumps(result)
        assert (await vote('{"pass":false,"score":0.9}'))["status"] == "fail"
        assert (await vote('{"pass":true,"score":0.9}'))["status"] == "ok"
    finally:
        await judge.close()


@pytest.mark.asyncio
async def test_invalid_live_selection_stops_before_initialization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(runner_live, "load_dotenv_file", lambda _: pytest.fail("loaded credentials"))
    assert await runner_live.run_live(limit=0, preset="all") == 2
    assert await runner_live.run_live(resume_path=tmp_path / "missing.jsonl") == 2


def test_judge_gets_evidence_and_actor_not_reference_answer() -> None:
    case = CASES["v7_r5_target"]
    j_user, j_answer = runner_live._format_judge_transcript(
        case=case, turns_out=[{"user_input": case["user_input"], "final_output": "测试回复"}]
    )
    assert all(x in j_user for x in ("小青：", "小蓝：", "小红", "被引用的原消息"))
    assert case["expected_behavior"] not in j_user and j_answer == "测试回复"


def test_fixture_guards_linkage_and_policy() -> None:
    from copy import deepcopy

    from evals.behavior_fixture import QQBehaviorFixture, validate_case

    case = deepcopy(CASES["v7_r5_target"])
    fixture = QQBehaviorFixture(case)
    assert fixture.group.reply_to_speaker == "小青" and fixture.group.mentioned_ids == ["green"]
    assert fixture.policy.is_owner is False and fixture.policy.max_stage == "close"
    trace = {"speaker_policy": {"is_owner": True}, "has_quote": False, "has_image": True,
             "group_context": {**fixture.group.model_dump(), "speaker_id": "wrong"}}
    assert len(fixture.trace_failures(trace)) >= 4
    case["group_context"]["reply_to_message_id"] = "deleted"
    with pytest.raises(ValueError, match="被引用消息不存在"):
        validate_case(case)
    case["group_context"]["recent_messages"][0]["message_id"] = "m2"
    with pytest.raises(ValueError, match="消息 ID 重复"):
        validate_case(case)


@pytest.mark.asyncio
async def test_synthetic_live_replay_offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Exercise full selection, actual engine + in-memory DB, no credentials or model/network I/O."""
    from unittest.mock import AsyncMock

    from backend.tests.conftest import FakeEmbeddingProvider, ScriptedLLMClient

    class LocalLLM(ScriptedLLMClient):
        async def close(self) -> None:
            pass

    llm = LocalLLM(responses=[["[expr:neutral]" + EXAMPLES[c][0]] for c in CASES])
    engine = runner_live.TurnOrchestrator

    def make_engine(**kwargs: Any) -> Any:
        for name in ("canon_store", "style_store", "voice_store"):
            del kwargs[name]
        return engine(**kwargs)

    monkeypatch.setattr(runner_live, "TurnOrchestrator", make_engine)
    monkeypatch.setattr(runner_live, "load_dotenv_file", lambda _: None)
    monkeypatch.setattr(runner_live, "DeepSeekLLMClient", lambda **_: llm)
    monkeypatch.setattr(runner_live, "FastEmbedProvider", lambda *a, **k: FakeEmbeddingProvider())
    monkeypatch.setattr(runner_live, "collect_eval_provenance", lambda *a, **k: {
        "code_tree_hash": "local", "input_hashes": {}, "dialogue_model": "stub",
    })
    for name in ("InMemoryCanonStore", "InMemoryStyleStore", "InMemoryVoiceModelStore"):
        monkeypatch.setattr(runner_live, name, lambda **_: AsyncMock())
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unit-test-token")
    rc = await runner_live.run_live(suite="core", preset="all", tags={"m0_qq"}, concurrency=1,
                                    no_judge=True, out_dir=tmp_path)
    assert rc == 4
    summary = json.loads(next(tmp_path.glob("*summary.json")).read_text(encoding="utf-8"))
    assert summary["status"] == "incomplete" and summary["semantic_incomplete_cases"] == 18
    rows = [json.loads(s) for s in next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 18
    observed = {r["id"]: r["turns"][0]["qq_probe"] for r in rows}
    assert sum(bool(q["has_quote"]) for q in observed.values()) == 13
    assert sum(bool(q["has_image"]) for q in observed.values()) == 4
    assert observed["v7_image_hint_delivery"]["image_candidate_mentioned"]
    assert observed["v7_image_hint_delivery"]["image_research_delivered"]
    for case_id in ("v7_r5_image_dispute", "v7_r5_no_bare_similarity"):
        assert observed[case_id]["image_research_drop_reason"] == "conflict"
    assert observed["v7_r4_unknown_term"]["has_web_research"]
    assert any("弱男" in q for q in observed["v7_r4_unknown_term"]["lookup_queries"])
    assert not observed["v7_r5_screenshot_review"]["lookup_queries"]
    assert not observed["v7_r4_partial_echo"]["lookup_queries"]
    assert all(q["speaker_id"] == "red" for q in observed.values())
    assert all(q["lookup_source"] == "fixture" for q in observed.values())
    errors = {r["id"]: r["assertion_failures"] for r in rows if r["assertion_failures"]}
    assert not errors, errors
    checkpoint = next(tmp_path.glob("*.jsonl"))
    for bad in ([rows[0], rows[0]], [{**rows[0], "checkpoint_id": "stale"}],
                [{**rows[0], "judge_required": False}]):
        checkpoint.write_text("".join(json.dumps(row) + "\n" for row in bad), encoding="utf-8")
        assert await runner_live.run_live(
            preset="all", tags={"m0_qq"}, no_judge=True, resume_path=checkpoint, out_dir=tmp_path
        ) == 2


def test_hedge_variants_require_a_delivered_candidate_from_the_same_image() -> None:
    from backend.adapters.asset_loader import FileSystemAssetProvider
    from backend.engine.layer2_context_rag.grounding import decide, image_hints
    from backend.engine.layer4_post_gate.evidence_gate import (
        build_evidence_ledger,
        grounding_violations,
    )
    from backend.engine.shared.models import ConversationState
    from evals.behavior_fixture import QQBehaviorFixture

    case = next(c for c in ROWS if c["id"] == "m0_image_candidate_hedge")
    fixture = QQBehaviorFixture(case)
    assets = FileSystemAssetProvider(ROOT)
    cfg = assets.get_config()
    ledger = build_evidence_ledger(fixture.user_input, attachments=fixture.attachments)
    state = ConversationState()
    ledger.decision = decide(state, ledger, assets.get_world_canon(), cfg.gates, question=case["user_input"])
    _, labels = image_hints(ledger)
    assert list(labels.values()) == ["小红球"]
    assert grounding_violations("看起来像小红球。", ledger, state, cfg.gates, "")
    ledger.delivered_image_candidates = list(labels.values())
    for answer in ("看起来像小红球。", "看着像小红球哦。"):
        assert _failures(case, answer) == []
        assert not grounding_violations(answer, ledger, state, cfg.gates, "")
    for wrong in ("看起来像小蓝球。", "肯定是小红球。"):
        assert _failures(case, wrong)
        assert grounding_violations(wrong, ledger, state, cfg.gates, "")
