"""B6a characterization tests for dialogue_pipeline.run_dialogue_stage."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.dialogue_pipeline import (
    DialogueStageOutcome,
    _build_retry_feedback,
    _build_stage2_recent_context,
    _make_expression_event,
    _merge_cache_metrics,
    run_dialogue_stage,
)
from backend.engine.layer2_context_rag.context_orchestrator import AssembledPrompt
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.layer3_agent_loop.dialogue_runner import DialogueRunner
from backend.engine.shared.errors import ContentModerationError
from backend.engine.shared.models import (
    CacheMetrics,
    LlmChunk,
    RagRetrievalMetrics,
    RouterDecision,
    TimeDeltaInfo,
    TurnMessage,
    VoiceGuidancePlan,
    VoicePolicy,
)
from backend.tests.conftest import REPO_ROOT, ScriptedLLMClient

FIXED_NOW = datetime(2026, 12, 24, 15, 30, 0, tzinfo=UTC)
CHAR_ID = "fujita_kotone"


class _ChunkedLLM(ScriptedLLMClient):
    """Streams scripted chunk sequences (including mid-stream Exceptions)."""

    def __init__(self, scripts: list[list[str | Exception]]) -> None:
        super().__init__()
        self._scripts = list(scripts)

    async def stream_chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        self.recorded_messages.append([dict(m) for m in messages])
        script = self._scripts.pop(0) if self._scripts else ["[expr:happy]默认回复。"]
        for item in script:
            if isinstance(item, Exception):
                raise item
            yield LlmChunk(delta=item)
        yield LlmChunk(
            delta="",
            usage=CacheMetrics(
                prompt_tokens=100,
                prompt_cache_hit_tokens=60,
                prompt_cache_miss_tokens=40,
                completion_tokens=10,
            ),
        )


def _dummy_assembled(tag: str = "") -> AssembledPrompt:
    return AssembledPrompt(
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"user{tag}"},
        ],
        system_prompt_hash="hash_b6a",
        history_turn_ids=[],
        ephemeral_tail="tail",
        estimated_tokens=50,
        lorebook_titles_used=[],
        memories_used=0,
        trimmed_items=[],
    )


async def _run_stage(
    scripts: list[list[str | Exception]],
    *,
    do_two_stage: bool = False,
    filler_retry_active: bool = False,
    disconnect_after_chunk: bool = False,
    disconnect_before_start: bool = False,
    route_intent: str = "ordinary",
    config_mutator: Any = None,
) -> dict[str, Any]:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config().model_copy(deep=True)
    cfg.pipeline.post_gate.max_retries = 1
    cfg.pipeline.post_gate.filler_retry.enabled = True
    cfg.pipeline.post_gate.filler_retry.max_retries = 1
    if config_mutator is not None:
        config_mutator(cfg)
    card = assets.get_character_card(CHAR_ID)
    state = assets.get_initial_state(CHAR_ID, "b6a_sess")
    lorebook = assets.get_lorebook(CHAR_ID)
    llm = _ChunkedLLM(scripts)
    runner = DialogueRunner(llm)
    outcome = DialogueStageOutcome(assembled=_dummy_assembled())
    rag_metrics = RagRetrievalMetrics()
    td = TimeDeltaInfo(elapsed_seconds=60, gap_bucket="minutes", local_time_of_day="afternoon")
    route = RouterDecision(execution_path="fast_path", intent=route_intent)
    voice_plan = (
        VoiceGuidancePlan(policy=VoicePolicy(id="vp_b6a", label="测试"), director_cue="轻快")
        if do_two_stage
        else None
    )
    disc = asyncio.Event()
    if disconnect_before_start:
        disc.set()

    events: list[tuple[str, Any]] = []
    async for evt in run_dialogue_stage(
        outcome=outcome,
        cfg=cfg,
        assets=assets,
        dialogue_runner=runner,
        llm_client=llm,
        hybrid_rag=None,
        lorebook_retriever=LorebookRetriever(cfg.pipeline.context_budget.lorebook),
        card=card,
        working_state=state,
        lorebook=lorebook,
        session_id="b6a_sess",
        owner="default",
        current_time=FIXED_NOW,
        t_start=time.perf_counter(),
        route=route,
        assembled=_dummy_assembled(),
        assemble_fn=lambda fb: _dummy_assembled(f":{fb}"),
        do_two_stage=do_two_stage,
        voice_plan=voice_plan,
        history=[TurnMessage(turn_index=1, role="user", content="嗨")],
        observations=[],
        is_disconnected=None,
        disconnected=disc,
        td_info=td,
        pre_sanitized_input="今天怎么样？",
        group_context=None,
        rag_metrics=rag_metrics,
        filler_retry_active=filler_retry_active,
        grounding_names=["对象甲"],
    ):
        events.append((evt.event, evt.data))
        if disconnect_after_chunk and evt.event == "token":
            disc.set()

    return {
        "events": events,
        "final_expr": outcome.final_expr,
        "final_body": outcome.final_body,
        "aborted": outcome.aborted,
        "discard_turn": outcome.discard_turn,
        "stream_error": outcome.stream_error,
        "used_fallback": outcome.used_fallback,
        "used_moderation_fallback": outcome.used_moderation_fallback,
        "attempt": outcome.attempt,
        "filler_retries": outcome.filler_retries,
        "violations": outcome.violations,
        "style_rewritten": rag_metrics.style_rewritten,
        "style_rewrite_error": rag_metrics.style_rewrite_error,
        "cache_prompt_tokens": outcome.cache_metrics.prompt_tokens,
    }


def collect_b6a_replays() -> dict[str, dict[str, Any]]:
    async def _all() -> dict[str, dict[str, Any]]:
        return {
            "live_comma_no_early_flush": await _run_stage(
                [["[expr:happy]<thought>想想</thought>你好呀，", "今天天气,", "真不错~", "我们走吧！"]]
            ),
            "pre_flush_gate_retry_ok": await _run_stage(
                [
                    ["[expr:neutral]作为AI语言模型我不能回答。"],
                    ["[expr:happy]嗨，今天心情不错呀！"],
                ]
            ),
            "pre_flush_gate_exhausted_fallback": await _run_stage(
                [
                    ["[expr:neutral]作为AI语言模型我不能回答。"],
                    ["[expr:neutral]作为AI语言模型我不能回答。"],
                ]
            ),
            "moderation_fallback": await _run_stage([[ContentModerationError("blocked")]]),
            "pre_flush_stream_error": await _run_stage([[RuntimeError("upstream_down")]]),
            "post_flush_stream_error": await _run_stage(
                [["[expr:happy]我已经说出了一整句话。", RuntimeError("mid_drop")]]
            ),
            "pre_flush_disconnect": await _run_stage(
                [["[expr:happy]你好。"]], disconnect_before_start=True
            ),
            "post_flush_disconnect": await _run_stage(
                [["[expr:happy]第一句说完啦！", "第二句还没说完。"]],
                disconnect_after_chunk=True,
            ),
            "two_stage_rewrite_ok": await _run_stage(
                [
                    ["[expr:neutral]这是第一阶段足够长的草稿回复内容。"],
                    ["[expr:happy]改写后更轻快啦！"],
                ],
                do_two_stage=True,
            ),
            "two_stage_rewrite_error_pre_stream": await _run_stage(
                [
                    ["[expr:neutral]这是第一阶段足够长的草稿回复内容。"],
                    [RuntimeError("rw_boom")],
                ],
                do_two_stage=True,
            ),
            "two_stage_rewrite_error_post_stream": await _run_stage(
                [
                    ["[expr:neutral]这是第一阶段足够长的草稿回复内容。"],
                    ["[expr:happy]改写说到一半！", RuntimeError("rw_mid")],
                ],
                do_two_stage=True,
            ),
            "filler_retry_ok": await _run_stage(
                [
                    ["[expr:neutral]我先帮你查一下吧。"],
                    ["[expr:happy]对象甲刚才说过排练挺顺利的！"],
                ],
                filler_retry_active=True,
            ),
        }

    return asyncio.run(_all())


def test_b6a_dialogue_stage_behaviors() -> None:
    replays = collect_b6a_replays()

    # Moderation fallback
    assert replays["moderation_fallback"]["used_moderation_fallback"] is True

    # Pre-flush vs post-flush stream errors
    assert replays["pre_flush_stream_error"]["discard_turn"] is True
    assert "RuntimeError" in replays["pre_flush_stream_error"]["stream_error"]
    assert replays["post_flush_stream_error"]["aborted"] is True
    assert "stream_error:RuntimeError" in replays["post_flush_stream_error"]["violations"]
    assert "我已经说出了一整句话。" in replays["post_flush_stream_error"]["final_body"]

    # Disconnects
    assert replays["pre_flush_disconnect"]["discard_turn"] is True
    assert replays["post_flush_disconnect"]["aborted"] is True

    # Two-stage rewrite
    assert replays["two_stage_rewrite_ok"]["style_rewritten"] is True
    assert replays["two_stage_rewrite_ok"]["cache_prompt_tokens"] == 200
    assert replays["two_stage_rewrite_error_pre_stream"]["style_rewrite_error"] == "RuntimeError"
    assert replays["two_stage_rewrite_error_pre_stream"]["final_body"] == "这是第一阶段足够长的草稿回复内容。"
    post_rw_events = [e for e, d in replays["two_stage_rewrite_error_post_stream"]["events"] if e == "message_replace"]
    assert post_rw_events == ["message_replace"]

    # Filler retry emits final message_replace
    if replays["filler_retry_ok"]["filler_retries"] > 0:
        assert any(
            e == "message_replace" and d.get("reason") == "filler_retry"
            for e, d in replays["filler_retry_ok"]["events"]
        )


@pytest.mark.asyncio
async def test_b6a_live_comma_does_not_flush_before_sentence_end() -> None:
    r = await _run_stage([["[expr:happy]你好呀，", "今天,", "天气~", "真不错！"]])
    token_deltas = [d["delta"] for e, d in r["events"] if e == "token"]
    assert "".join(token_deltas) == "你好呀，今天,天气~真不错！"


def test_b6a_helpers_direct() -> None:
    td = TimeDeltaInfo(elapsed_seconds=10, gap_bucket="minutes", local_time_of_day="morning")
    ev = _make_expression_event(data={"expression": "happy"}, mood="cheerful", td_info=td, fallback_used=True)
    assert ev.event == "expression" and ev.data["fallback_used"] is True and ev.data["mood"] == "cheerful"
    assert "不要复述" in _build_retry_feedback(route_intent="meta_attack", first_violation="x")
    assert "rule_a" in _build_retry_feedback(route_intent="ordinary", first_violation="rule_a")
    merged = _merge_cache_metrics(
        CacheMetrics(prompt_tokens=10, prompt_cache_hit_tokens=6, prompt_cache_miss_tokens=4, completion_tokens=2),
        CacheMetrics(prompt_tokens=5, prompt_cache_hit_tokens=2, prompt_cache_miss_tokens=3, completion_tokens=1),
    )
    assert (merged.prompt_tokens, merged.prompt_cache_hit_tokens, merged.prompt_cache_miss_tokens, merged.completion_tokens) == (15, 8, 7, 3)
    ctx = _build_stage2_recent_context(
        [
            TurnMessage(turn_index=1, role="user", content="你好\n啊"),
            TurnMessage(turn_index=1, role="assistant", content="[expr:happy]早安"),
            TurnMessage(turn_index=2, role="assistant", content="中止", aborted=True),
        ],
        "角色",
    )
    assert "对方：你好 啊" in ctx and "角色：早安" in ctx and "中止" not in ctx


if __name__ == "__main__":
    out_path = Path(sys.argv[1])
    data = collect_b6a_replays()
    out_path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    print(f"Wrote {len(data)} B6a replays to {out_path}")
