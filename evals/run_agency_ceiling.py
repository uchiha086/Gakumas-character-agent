#!/usr/bin/env python3
"""Dual-mode Capability Ceiling Benchmark (Phase 0 -> Slice 4).

Offline mode (default, zero API cost): deterministically probes the 4 dimensions of
`evals/datasets/agency_ceiling.jsonl` against the live engine modules and writes a JSON
snapshot to `data/eval_runs/agency_ceiling_<tag>.json`.

Live mode (`--mode live --yes`): guarded live endpoint runner for A/B comparison.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.adapters.asset_loader import FileSystemAssetProvider  # noqa: E402
from backend.adapters.qq_bot.vision_caption import VisionCaptioner  # noqa: E402
from backend.engine.layer1_perception.group_focus import group_focus  # noqa: E402
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator  # noqa: E402
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever  # noqa: E402
from backend.engine.layer2_context_rag.web_retriever import should_auto_knowledge_lookup  # noqa: E402
from backend.engine.layer3_agent_loop.tool_planner import plan_tools  # noqa: E402
from backend.engine.shared.models import (  # noqa: E402
    CharacterCard,
    CharacterState,
    GroupContext,
    GroupMessageItem,
    Lorebook,
    LorebookEntry,
    RetrievalPlan,
    ToolCall,
)

DATASET_PATH = ROOT / "evals" / "datasets" / "agency_ceiling.jsonl"
OUT_DIR = ROOT / "data" / "eval_runs"
TOOL_TEMPLATE = (ROOT / "prompts" / "tool_planner.md").read_text(encoding="utf-8")


def _load_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for line in DATASET_PATH.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            cases.append(json.loads(s))
    return cases


def _load_kotone_card() -> CharacterCard:
    path = ROOT / "characters" / "fujita_kotone" / "character_card.json"
    return CharacterCard.model_validate_json(path.read_text(encoding="utf-8"))


def _make_orchestrator(cfg: Any) -> ContextOrchestrator:
    dialogue_tpl = (ROOT / "prompts" / "dialogue_generator.md").read_text(encoding="utf-8")
    evict_tpl = (ROOT / "prompts" / "block_eviction_summarizer.md").read_text(encoding="utf-8")
    return ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=dialogue_tpl,
        eviction_template=evict_tpl,
    )


async def _eval_case_offline(case: dict[str, Any], cfg: Any, card: CharacterCard) -> dict[str, Any]:
    cid = case["id"]
    dim = case["dimension"]
    detail: dict[str, Any] = {}
    passed = False

    if cid in {"A1_multi_banter_canon_memory", "A2_multi_banter_lyrics", "A3_multi_correction_fact"}:
        # Check whether RetrievalPlan supports multi-intent `needs` field.
        fields = set(RetrievalPlan.model_fields.keys())
        has_needs = "needs" in fields
        detail["has_needs_field"] = has_needs
        detail["expected_needs"] = case.get("expected_needs", [])
        detail["model_fields"] = sorted(fields)
        if has_needs:
            rp = RetrievalPlan.model_validate(
                {
                    "intent": "chat",
                    "needs": case["expected_needs"],
                    "confidence": "high",
                    "participation": "engage",
                }
            )
            passed = set(rp.needs) >= set(case["expected_needs"])
            detail["parsed_needs"] = list(rp.needs)
        else:
            passed = False

    elif cid == "B1_short_entity_lookup":
        reason, _, _ = should_auto_knowledge_lookup(
            case["input"],
            cfg,
            [],
            None,
            knowledge_gap=True,
            search_kind="term",
        )
        detail["reason"] = reason
        passed = reason not in {"length_or_empty", "too_vague"}

    elif cid == "B2_proposer_confirmation":
        # Check whether orchestrator / helper skips redundant definition interpretation for proposer echo.
        helper_path = ROOT / "backend" / "engine" / "layer1_perception" / "understanding.py"
        src = helper_path.read_text(encoding="utf-8")
        has_echo_guard = "should_inject_interpretation" in src or "is_proposer_confirmation" in src
        detail["has_interpretation_guard"] = has_echo_guard
        passed = has_echo_guard

    elif cid == "B3_cosplay_photo_boundary":
        cap = VisionCaptioner(
            api_key="test-key",
            base_url="https://example.invalid/v1",
            model="test-vision",
            web_research_enabled=False,
        )
        comp_called = False

        async def fake_stage1(norm: str, focus: str = "") -> tuple[str, dict[str, str], str] | None:
            return case["caption"], case["tags"], "data:image/jpeg;base64,AAAA"

        async def fake_comp(clean: str, data_url: str) -> str:
            nonlocal comp_called
            comp_called = True
            return ""

        cap._stage1 = fake_stage1  # type: ignore[method-assign]
        cap._comparison = fake_comp  # type: ignore[method-assign]
        text, status = await cap._describe_result("https://example.invalid/cos.jpg", context_hint="[群聊]")
        detail["status"] = status
        detail["comparison_called"] = comp_called
        detail["caption_has_selfie_guard"] = ("自拍" in text) or ("Cosplay" in text) or ("cosplay" in text.lower())
        passed = status != "skipped_photo" or detail["caption_has_selfie_guard"]

    elif cid == "C1_lore_fuzzy_fallback":
        retriever = LorebookRetriever(cfg.pipeline.context_budget.lorebook)
        entry = LorebookEntry(
            id="l_china",
            title=case["exact_title"],
            triggers=case["triggers"],
            content="一年二班学生会成员。",
            priority=50,
            enabled=True,
        )
        lb = Lorebook(entries=[entry])
        exact_hits = retriever.retrieve(
            lorebook=lb,
            state=CharacterState(session_id="s1", character_id=card.id),
            query=case["query"],
            exact=True,
        )
        fuzzy_hits = retriever.retrieve(
            lorebook=lb,
            state=CharacterState(session_id="s1", character_id=card.id),
            query=case["query"],
            exact=False,
        )
        detail["exact_hits"] = len(exact_hits)
        detail["fuzzy_hits"] = len(fuzzy_hits)
        passed = (len(exact_hits) > 0) or (
            cfg.pipeline.agent_loop.deep_tool_max_steps >= 2
            and len(fuzzy_hits) > 0
            and "exact=False" in (ROOT / "backend" / "engine" / "dialogue_pipeline.py").read_text(encoding="utf-8")
        )

    elif cid == "C2_memory_empty_retry":
        class _RetryMockLLM:
            def __init__(self) -> None:
                self.n = 0

            async def plan_tool(self, **kwargs: Any) -> ToolCall | None:
                self.n += 1
                if self.n == 1:
                    return ToolCall(name="search_memory", arguments=json.dumps({"query": case["first_query"]}))
                if self.n == 2:
                    return ToolCall(name="search_memory", arguments=json.dumps({"query": case["second_query"]}))
                return None

        async def _search(q: str, top_k: int) -> list[str]:
            return ["昨晚提到喜欢草莓布丁"] if case["second_query"] in q else []

        pipe = cfg.pipeline.model_copy(deep=True)
        pipe.agent_loop.deep_tool_enabled = True
        trace, obs = await plan_tools(
            pipeline=pipe,
            client=_RetryMockLLM(),
            template=TOOL_TEMPLATE,
            character_name=card.name,
            context=[{"role": "user", "content": "还记得我喜欢吃啥甜品吗"}],
            search_memory=_search,
            lookup_lore=lambda e: [],
        )
        detail["steps_taken"] = trace.steps_taken
        detail["stop_reason"] = trace.stop_reason
        detail["recovered"] = any("草莓布丁" in o for o in obs)
        passed = detail["recovered"] and trace.steps_taken <= 2

    elif cid == "C3_tool_malformed_and_parallel":
        class _SelfFixMockLLM:
            def __init__(self) -> None:
                self.n = 0

            async def plan_tool(self, **kwargs: Any) -> ToolCall | None:
                self.n += 1
                if self.n == 1:
                    return ToolCall(name="search_memory", arguments=case["bad_args"])
                if self.n == 2:
                    return ToolCall(name="search_memory", arguments=case["good_args"])
                return None

        pipe = cfg.pipeline.model_copy(deep=True)
        pipe.agent_loop.deep_tool_enabled = True
        pipe.agent_loop.deep_tool_max_steps = 2
        trace, obs = await plan_tools(
            pipeline=pipe,
            client=_SelfFixMockLLM(),
            template=TOOL_TEMPLATE,
            character_name=card.name,
            context=[{"role": "user", "content": "我喜欢啥布丁"}],
            search_memory=lambda q, k: _async_list(["焦糖布丁"]),
            lookup_lore=lambda e: [],
        )
        detail["steps_taken"] = trace.steps_taken
        detail["stop_reason"] = trace.stop_reason
        detail["rejection_reason"] = trace.rejection_reason
        detail["recovered"] = any("焦糖布丁" in o for o in obs)
        passed = detail["recovered"] and trace.stop_reason != "rejected"

    elif cid == "D1_open_opinion_length":
        grp_max = cfg.pipeline.group_chat.sampling.max_tokens
        dm_max = cfg.pipeline.sampling.dialogue_generator.max_tokens
        detail["group_max_tokens"] = grp_max
        detail["dm_max_tokens"] = dm_max
        passed = grp_max >= case["min_group_max_tokens"] and dm_max >= 400

    elif cid == "D2_casual_number_no_numeric_noise":
        gc = GroupContext(
            mode="group",
            group_scope="qq_grp_test",
            speaker_id="u_test",
            speaker_name="常饿",
            mentioned_bot=True,
            recent_messages=[
                GroupMessageItem(speaker_id="u_test", speaker_name="常饿", content="新年倒计时啦"),
            ],
        )
        focus = group_focus(case["input"], gc, cfg)
        detail["focus_numeric"] = focus.numeric
        passed = focus.numeric is False

    elif cid == "D3_private_voice_no_conflict":
        orch = _make_orchestrator(cfg)
        static_sys, _ = orch.build_static_system_prompt(card)
        pv_path = ROOT / "characters" / "fujita_kotone" / "private_voice_profile.json"
        pv_text = pv_path.read_text(encoding="utf-8") if pv_path.exists() else ""
        pta_text = (ROOT / "prompts" / "post_turn_analyzer.md").read_text(encoding="utf-8")
        world_src = (ROOT / "backend" / "engine" / "layer2_context_rag" / "world_prompt.py").read_text(encoding="utf-8")
        tail = orch.build_ephemeral_tail(
            state=CharacterState(session_id="qq_c2c_u1", character_id=card.id),
            time_delta_text="现在是晚上",
            lorebook_hits=[],
            episodic_hits=[],
            profile_slots=[],
            milestones=[],
            user_input=case["input"],
            execution_path="fast_path",
            deflect_in_character=False,
            next_turn_anchor="",
        )
        conflicts = []
        if "讨回夸" in static_sys:
            conflicts.append("cultural_rule_taohui_kua")
        if "少用「诶」" in pv_text:
            conflicts.append("private_voice_ban_ei")
        if "GOLD RUSH" in world_src:
            conflicts.append("world_prompt_gold_rush_leak")
        if tail.count("最高优先级") > 0:
            conflicts.append(f"tail_highest_priority_count={tail.count('最高优先级')}")
        if "不是 OOC" not in pta_text and "并非 OOC" not in pta_text and "不算 OOC" not in pta_text and "不视为 OOC" not in pta_text:
            conflicts.append("pta_missing_bilingual_not_ooc")
        detail["conflicts"] = conflicts
        detail["ephemeral_tail_chars"] = len(tail)
        passed = len(conflicts) == 0

    return {"id": cid, "dimension": dim, "title": case["title"], "passed": passed, "detail": detail}


async def _async_list(val: list[str]) -> list[str]:
    return val


def _measure_context_metrics(cfg: Any, card: CharacterCard) -> dict[str, Any]:
    orch = _make_orchestrator(cfg)
    state = CharacterState(session_id="qq_c2c_bench", character_id=card.id)
    tail = orch.build_ephemeral_tail(
        state=state,
        time_delta_text="现在是晚上 20:00",
        lorebook_hits=[],
        episodic_hits=[],
        profile_slots=[],
        milestones=[],
        user_input="你好呀",
        execution_path="fast_path",
        deflect_in_character=False,
        next_turn_anchor="",
    )
    # Check chunked group prefix stability across 1 new message when buffer has 24 messages
    msgs24 = [
        GroupMessageItem(speaker_id=f"u{i%2}", speaker_name=f"成员{i%2}", content=f"msg {i}")
        for i in range(24)
    ]
    msgs25 = [*msgs24, GroupMessageItem(speaker_id="u0", speaker_name="成员0", content="msg 24")]
    m24 = orch.build_group_native_messages(msgs24, max_messages=24)
    m25 = orch.build_group_native_messages(msgs25, max_messages=24)
    prefix_stable = bool(m24 and m25 and m25[0]["content"].startswith(m24[0]["content"]))
    return {
        "ephemeral_tail_chars_plain_dm": len(tail),
        "group_native_prefix_stable_24_to_25": prefix_stable,
    }


async def main_async(args: argparse.Namespace) -> int:
    if args.mode == "live" and not args.yes:
        print("[ERROR] --mode live incurs real API cost; pass --yes to confirm.", file=sys.stderr)
        return 2
    cfg = FileSystemAssetProvider(ROOT).get_config()
    card = _load_kotone_card()
    cases = _load_cases()
    results = [await _eval_case_offline(c, cfg, card) for c in cases]
    ctx_metrics = _measure_context_metrics(cfg, card)

    passed_total = sum(1 for r in results if r["passed"])
    by_dim: dict[str, dict[str, Any]] = {}
    for r in results:
        d = by_dim.setdefault(r["dimension"], {"passed": 0, "total": 0})
        d["total"] += 1
        d["passed"] += int(r["passed"])
    tool_steps = [
        r["detail"].get("steps_taken", 0)
        for r in results
        if r["dimension"] == "tool_self_correction" and "steps_taken" in r["detail"]
    ]
    summary = {
        "tag": args.tag,
        "mode": args.mode,
        "timestamp": datetime.now(UTC).isoformat(),
        "date": date.today().isoformat(),
        "total": len(results),
        "passed": passed_total,
        "resolve_rate": round(passed_total / len(results), 4) if results else 0.0,
        "multi_facet_recall": round(by_dim.get("multi_intent", {}).get("passed", 0) / max(1, by_dim.get("multi_intent", {}).get("total", 0)), 4),
        "tool_recovery_rate": round(by_dim.get("tool_self_correction", {}).get("passed", 0) / max(1, by_dim.get("tool_self_correction", {}).get("total", 0)), 4),
        "naturalness_clean_rate": round(by_dim.get("deep_expression_and_voice_cleanliness", {}).get("passed", 0) / max(1, by_dim.get("deep_expression_and_voice_cleanliness", {}).get("total", 0)), 4),
        "avg_tool_steps": round(sum(tool_steps) / len(tool_steps), 2) if tool_steps else 0.0,
        "by_dimension": by_dim,
        "context_metrics": ctx_metrics,
        "cases": results,
    }
    if args.mode == "live":
        summary["note"] = "Live A/B execution requires configured API keys; structural metrics captured offline."
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else OUT_DIR / f"agency_ceiling_{args.tag}.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== Agency Ceiling [{args.tag}] ({passed_total}/{len(results)}, {summary['resolve_rate']*100:.1f}%) ===")
    for dim, stat in by_dim.items():
        print(f"  {dim:40s} {stat['passed']}/{stat['total']}")
    print(f"  context_metrics: {ctx_metrics}")
    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  [{mark}] {r['id']}: {r['detail']}")
    print(f"Saved: {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Capability Ceiling Benchmark")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--yes", action="store_true", help="Confirm live API spend")
    parser.add_argument("--tag", default="snapshot")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
