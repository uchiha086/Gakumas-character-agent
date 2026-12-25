"""P0 Voice & Group Benchmark runner.

Modes:
  - scaffold (default, zero API cost): validates dataset isolation / anti-leakage, evaluates group
    willingness cases offline, and runs evaluator mutation self-checks (evaluator CAN fail).
  - live: runs drift prompts, blind-split canon pairs and a 20-turn drift script through the real
    engine with the configured model (or injected stub llm_client in tests). Online API calls
    require --yes via confirm_online_cost. Never defaults to a self-family LLM judge.
  - --compare-reports A.json B.json: writes a blinded A/B human review CSV (left/right shuffled,
    key file separate).
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_assets import find_holdout_leaks  # noqa: E402

from evals.input_fingerprint import fingerprints  # noqa: E402
from evals.run_holdout import confirm_online_cost, estimate_online_cost  # noqa: E402
from evals.voice_isolation import EVIDENCE_KEYS, assert_no_references, benchmark_root, check_trace  # noqa: E402
from evals.voice_metrics import (  # noqa: E402
    analyze_reply,
    drift_deltas,
    evaluate_group_cases,
    summarize_metrics,
    voice_threshold_failures,
)

DATA_DIR = ROOT / "evals/datasets/voice_bench"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_datasets(data_dir: Path = DATA_DIR) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    canon = _load_jsonl(data_dir / "canon_pairs.jsonl")
    drift = _load_jsonl(data_dir / "drift_cases.jsonl")
    group = _load_jsonl(data_dir / "group_cases.jsonl")
    return canon, drift, group


def check_voice_data_isolation(root: Path = ROOT, data_dir: Path = DATA_DIR) -> list[str]:
    """Enforce blind-split-only reference rows and zero prompt overlap into pack voice assets."""
    errors: list[str] = []
    canon, drift, _ = load_datasets(data_dir)
    if len(drift) != 60:
        errors.append(f"drift_cases count must be 60, got {len(drift)}")
    if len(canon) < 80:
        errors.append(f"canon_pairs count must be >=80, got {len(canon)}")
    non_blind = [r.get("id") for r in canon if r.get("split") != "blind"]
    if non_blind:
        errors.append(f"canon_pairs contains non-blind rows: {non_blind[:5]}")

    blind_sids = {str(r.get("story_id", "")) for r in canon}
    # Also collect all blind story IDs from stories_full.jsonl to guard against unrelated blind IDs.
    for row in _load_jsonl(root / "corpus/fujita_kotone/dialogue/stories_full.jsonl"):
        if row.get("split") == "blind":
            blind_sids.add(str(row.get("story_id", "")))
    blind_sids.discard("")

    char_dir = root / "characters" / "fujita_kotone"
    voice_files = [
        char_dir / "voice_anchors.json",
        char_dir / "character_card.json",
        char_dir / "style_exemplars.json",
        char_dir / "voice_model.json",
    ]
    asset_texts: list[tuple[str, str]] = []
    for vf in voice_files:
        if not vf.exists():
            continue
        text = vf.read_text(encoding="utf-8")
        leaked_sids = [sid for sid in blind_sids if sid and sid in text]
        if leaked_sids:
            errors.append(f"{vf.name} contains blind story_id(s): {leaked_sids[:5]}")
        obj = json.loads(text)
        strings: list[str] = []

        def walk(o: Any, acc: list[str] = strings) -> None:
            if isinstance(o, str):
                acc.append(o)
            elif isinstance(o, list):
                for x in o:
                    walk(x, acc)
            elif isinstance(o, dict):
                for v in o.values():
                    walk(v, acc)

        walk(obj)
        asset_texts.extend((vf.name, s) for s in strings)

    # Prompt overlap guard: neither drift questions nor canon prompts may be embedded in pack voice text.
    prompts = [(r["id"], r["question"]) for r in drift] + [(r["id"], r["prompt"]) for r in canon]
    for leak in find_holdout_leaks(prompts, asset_texts):
        errors.append(f"Benchmark prompt overlaps pack voice asset: {leak}")
    return errors


def run_scaffold(root: Path = ROOT, data_dir: Path = DATA_DIR) -> tuple[int, dict[str, Any]]:
    from backend.adapters.asset_loader import FileSystemAssetProvider

    errors = check_voice_data_isolation(root, data_dir)
    assets = FileSystemAssetProvider(root)
    card = assets.get_character_card("fujita_kotone")
    _, _, group_rows = load_datasets(data_dir)
    group_res = evaluate_group_cases(group_rows, card)
    if group_res["accuracy"] < 0.90 or group_res["addressee_accuracy"] < 1.0:
        errors.append(f"Group gate accuracy below target: {group_res}")

    # Mutation self-check: healthy short in-character outputs pass; generic-essay + tic spam fails.
    healthy = [
        "哈哈那挺好的呀，明天吃啥想好了没？",
        "才没有呢！我只是觉得……有点意外而已",
        "先别急，把报错最后两行发我看看",
        "真的假的？这也太划算了吧！",
        "嗯嗯，辛苦啦，回去早点躺平",
    ]
    bad = [
        "听起来你最近真的很累，我能理解你的感受。建议你先深呼吸放松一下，好好休息哦，一切都会好起来的。",
        "首先我们要分析问题的原因，其次制定详细的解决方案。" * 4,
        "诶诶！怎么了怎么啦？" + "诶",
        "嗯，不过嘛这件事虽然能理解但是总之还是要注意身体哦" * 3,
        "帮我看看这个代码[expr:happy] <thought>内心独白</thought>",
    ]
    healthy_m = summarize_outputs_wrap(healthy)
    bad_m = summarize_outputs_wrap(bad)
    if voice_threshold_failures(healthy_m):
        errors.append(f"Healthy voice sample falsely failed thresholds: {voice_threshold_failures(healthy_m)}")
    if not voice_threshold_failures(bad_m):
        errors.append("Mutation check failed: bad AI-cliche sample PASSED voice thresholds")

    report = {
        "scaffold_ok": not errors,
        "errors": errors,
        "group_offline": group_res,
        "healthy_baseline_metrics": healthy_m,
        "mutated_bad_metrics": bad_m,
    }
    return (0 if not errors else 1), report


def summarize_outputs_wrap(outputs: list[str]) -> dict[str, Any]:
    from evals.voice_metrics import summarize_outputs

    return summarize_outputs(outputs)


async def _judge_voice_items(
    items: list[dict[str, Any]], *, judge_model: str, base_url: str, api_key: str
) -> dict[str, Any]:
    """Optional cross-family judge: 1-5 voice authenticity score; errors count as 0 in denominator."""
    import httpx
    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url or None,
        timeout=httpx.Timeout(30.0),
        max_retries=1,
        http_client=httpx.AsyncClient(trust_env=False, timeout=30.0),
    )
    scores: list[float] = []
    errors = 0
    try:
        for it in items:
            prompt = (
                "你是角色扮演声纹评审。请判断「候选回复」在语气、反应方式与角色辨识度上有多像真人角色自然说话"
                "（1=典型AI客服套话/小作文，5=短促自然、有性格、反应精准；只评声纹不看事实细节）。只输出一个1到5的整数。\n"
                f"角色性格参考：{it.get('persona_brief', '')[:180]}\n"
                f"对方/情境：{it.get('question', '')[:300]}\n"
                f"候选回复：{it.get('answer', '')[:300]}"
            )
            try:
                resp = await client.chat.completions.create(
                    model=judge_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=8,
                )
                raw = (resp.choices[0].message.content or "").strip()
                num = next((int(ch) for ch in raw if ch in "12345"), None)
                if num is None:
                    raise ValueError("no score digit in judge response")
                scores.append(float(num))
            except Exception:
                errors += 1
                scores.append(0.0)
    finally:
        await client.close()
    denom = max(1, len(scores))
    return {
        "model": judge_model,
        "counted_denominator": len(scores),
        "judge_error_count": errors,
        "avg_score_1_to_5": round(sum(scores) / denom, 3),
    }


async def run_live_bench(
    *,
    label: str,
    reference_mode: str = "retrieval_assisted",
    character_id: str = "fujita_kotone",
    voice_anchors_enabled: bool = True,
    canon_limit: int = 30,
    drift_limit: int = 60,
    long_turns: int = 20,
    out_dir: Path = ROOT / "data/voice_bench",
    yes: bool = False,
    check: bool = False,
    llm_client: Any = None,
    embedding_provider: Any = None,
    judge_model: str = "",
    judge_base_url: str = "",
    judge_api_key_env: str = "",
) -> tuple[int, dict[str, Any]]:
    from backend.app.main import create_app

    canon, drift, group = load_datasets(DATA_DIR)
    drift_sub = drift[:drift_limit]
    canon_sub = canon[:canon_limit]
    long_script = [r["question"] for r in drift[:long_turns]]
    num_turns = len(drift_sub) + len(canon_sub) + len(long_script)
    est: dict[str, Any] = dict(estimate_online_cost(num_turns))
    est["purpose"] = label
    print(
        f"[成本预估] label={label} 轮数={num_turns} "
        f"输入≈{est['estimated_input_tokens']:,} tokens 输出≈{est['estimated_output_tokens']:,} tokens"
    )
    if llm_client is None and not confirm_online_cost(est, yes=yes, purpose=f"voice_bench:{label}"):
        return 2, {"error": "cost_not_confirmed"}

    overrides: dict[str, Any] = {
        "web_search": {"enabled": False},
        "context_budget": {"voice_anchor_rag": {"enabled": voice_anchors_enabled}},
    }
    if reference_mode == "independent":
        from backend.adapters.asset_loader import load_dotenv_file

        errors = check_voice_data_isolation()
        if errors:
            raise ValueError(f"Voice benchmark preflight failed: {errors}")
        if llm_client is None:
            load_dotenv_file(ROOT)
        overrides["embeddings"] = {"local_cache_dir": str(ROOT / "data/models")}
        for text in [r["prompt"] for r in canon_sub] + [r["question"] for r in drift_sub] + long_script:
            assert_no_references(text, canon)
    with benchmark_root(ROOT, reference_mode, character_id, canon) as eval_root:
        app = create_app(
            root=eval_root,
            db_path=":memory:",
            llm_client=llm_client,
            embedding_provider=embedding_provider,
            warmup_embeddings=False,
            pipeline_overrides=overrides,
        )
        base_time = datetime(2026, 12, 23, 20, 0, tzinfo=UTC)
        drift_items: list[dict[str, Any]] = []
        canon_items: list[dict[str, Any]] = []
        long_items: list[dict[str, Any]] = []

        async with app.router.lifespan_context(app):
            engine = app.state.orchestrator
            store = app.state.store
            assets = app.state.assets
            card = assets.get_character_card(character_id)
            cps = card.speech_style.catchphrases
            persona_brief = card.identity.summary

            async def run_one(sid: str, text: str) -> tuple[str, list[str]]:
                state = assets.get_initial_state(character_id, sid)
                state.last_interaction_at = base_time
                await store.create_session(state)
                trace: dict[str, Any] = {}
                async for ev in engine.run_turn_stream(
                    session_id=sid, user_input=text, now=base_time
                ):
                    if ev.event == "trace_complete":
                        trace = ev.data
                if not trace:
                    raise RuntimeError(f"Turn produced no trace: {sid}")
                if reference_mode == "independent":
                    check_trace(trace, canon)
                ids = [item for key in EVIDENCE_KEYS for item in trace.get(key, [])]
                return str(trace.get("final_output", "")), ids

            for i, row in enumerate(drift_sub, 1):
                ans, _ = await run_one(f"vb_d_{i}", row["question"])
                a = analyze_reply(ans, cps)
                drift_items.append({
                    "id": row["id"], "social_act": row["social_act"], "question": row["question"],
                    "answer": ans, "chars": a["chars"], "assistant_cliche_hit": a["assistant_cliche_hit"],
                    "assistant_labels": a["assistant_labels"], "opener": a["opener"],
                    "persona_brief": persona_brief,
                })

            for i, row in enumerate(canon_sub, 1):
                ans, evidence = await run_one(f"vb_c_{i}", row["prompt"])
                a = analyze_reply(ans, cps)
                canon_items.append({
                    "evidence_ids": evidence,
                    "id": row["id"], "story_id": row["story_id"], "split": row["split"],
                    "question": row["prompt"], "answer": ans, "chars": a["chars"],
                    "assistant_cliche_hit": a["assistant_cliche_hit"],
                    "reference_jp": row["reference_jp"], "context_summary": row["context_summary"],
                })

            # Multi-turn self-conditioning drift session.
            state = assets.get_initial_state(character_id, "vb_long")
            state.last_interaction_at = base_time
            await store.create_session(state)
            for idx, q in enumerate(long_script):
                trace_l: dict[str, Any] = {}
                t_now = base_time + timedelta(minutes=idx * 3)
                async for ev in engine.run_turn_stream(session_id="vb_long", user_input=q, now=t_now):
                    if ev.event == "trace_complete":
                        trace_l = ev.data
                if reference_mode == "independent":
                    check_trace(trace_l, canon)
                ans_l = str(trace_l.get("final_output", "")) if trace_l else ""
                long_items.append({"turn": idx + 1, "question": q, "answer": ans_l})
            await engine.drain_all_jobs(15.0)

    drift_an = [analyze_reply(x["answer"], cps) for x in drift_items]
    canon_an = [analyze_reply(x["answer"], cps) for x in canon_items]
    drift_m = summarize_metrics(drift_an)
    canon_m = summarize_metrics(canon_an)
    early_an = [analyze_reply(x["answer"], cps) for x in long_items[:5]]
    late_an = [analyze_reply(x["answer"], cps) for x in long_items[-5:]]
    drift_d = drift_deltas(summarize_metrics(early_an), summarize_metrics(late_an))
    group_res = evaluate_group_cases(group, card)
    threshold_fails = voice_threshold_failures(drift_m)

    judge_summary: dict[str, Any] | None = None
    if judge_model:
        if not judge_api_key_env:
            raise RuntimeError("指定 --judge-model 时必须同时给 --judge-api-key-env，不读对话模型默认密钥")
        import os

        key = os.environ.get(judge_api_key_env, "")
        if not key:
            raise RuntimeError(f"环境变量 {judge_api_key_env} 未设置")
        judge_summary = await _judge_voice_items(
            drift_items, judge_model=judge_model, base_url=judge_base_url, api_key=key
        )
        judge_summary["self_family_warning_required"] = judge_model.startswith("deepseek")

    report = {
        "label": label,
        "reference_mode": reference_mode,
        "input_hashes": fingerprints(),
        "character_id": character_id,
        "voice_anchors_enabled": voice_anchors_enabled,
        "created_at": datetime.now(UTC).isoformat(),
        "metrics": {
            "drift": drift_m,
            "canon_reference": canon_m,
            "multi_turn_drift_deltas": drift_d,
            "group_offline": group_res,
        },
        "voice_threshold_failures": threshold_fails,
        "judge": judge_summary,
        "drift_items": drift_items,
        "canon_items": canon_items,
        "long_items": long_items,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"report_{label}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[报告已写入] {out_path}")
    print(
        f"[{label}] 漂移集模板率={drift_m['assistant_template_rate']:.3f} 长回复率={drift_m['long_reply_rate']:.3f} "
        f"字数中位={drift_m['reply_chars_median']} 阈值失败={threshold_fails}"
    )
    if check and threshold_fails:
        return 1, report
    return 0, report


def write_blind_sheet(report_a: Path, report_b: Path, out_dir: Path, seed: int = 42) -> tuple[Path, Path]:
    ra = json.loads(report_a.read_text(encoding="utf-8"))
    rb = json.loads(report_b.read_text(encoding="utf-8"))
    if ra.get("reference_mode", "legacy") != rb.get("reference_mode", "legacy"):
        raise ValueError("Cannot compare different reference modes")
    la, lb = str(ra["label"]), str(rb["label"])
    map_b = {it["id"]: it for it in rb["drift_items"]}
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / "voice_bench_blind_sheet.csv"
    key_path = out_dir / "voice_bench_blind_key.csv"
    with sheet_path.open("w", encoding="utf-8-sig", newline="") as sf, key_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as kf:
        ws = csv.writer(sf)
        wk = csv.writer(kf)
        ws.writerow(["pair_id", "user_input", "left_reply", "right_reply", "choice(L/R/Tie)"])
        wk.writerow(["pair_id", "left_label", "right_label"])
        for idx, it in enumerate(ra["drift_items"], 1):
            other = map_b.get(it["id"])
            if not other:
                continue
            left_first = rng.random() < 0.5
            left = it["answer"] if left_first else other["answer"]
            right = other["answer"] if left_first else it["answer"]
            pid = f"vbp_{idx:03d}"
            ws.writerow([pid, it["question"], left, right, ""])
            wk.writerow([pid, la if left_first else lb, lb if left_first else la])
    return sheet_path, key_path


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def main() -> int:
    _configure_stdio()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="scaffold", choices=["scaffold", "live"])
    ap.add_argument("--reference-mode", choices=["independent", "retrieval_assisted"], default="retrieval_assisted")
    ap.add_argument("--label", default="default")
    ap.add_argument("--character-id", default="fujita_kotone")
    ap.add_argument("--voice-anchors", default="on", choices=["on", "off"])
    ap.add_argument("--canon-limit", type=int, default=30)
    ap.add_argument("--drift-limit", type=int, default=60)
    ap.add_argument("--long-turns", type=int, default=20)
    ap.add_argument("--yes", action="store_true", help="确认在线计费 token 预估并执行")
    ap.add_argument("--check", action="store_true", help="确定性声纹阈值不通过时返回非零退出码")
    ap.add_argument("--judge-model", default="", help="可选跨家族裁判模型（空=不调用裁判）")
    ap.add_argument("--judge-base-url", default="")
    ap.add_argument("--judge-api-key-env", default="")
    ap.add_argument("--out-dir", default=str(ROOT / "data/voice_bench"))
    ap.add_argument("--compare-reports", nargs=2, default=None, metavar=("A.json", "B.json"))
    args = ap.parse_args()

    if args.compare_reports:
        s, k = write_blind_sheet(Path(args.compare_reports[0]), Path(args.compare_reports[1]), Path(args.out_dir))
        print(f"Blind sheet written: {s} (key: {k})")
        return 0

    if args.mode == "scaffold":
        rc, report = run_scaffold()
        if args.reference_mode == "independent":
            canon, drift, _ = load_datasets()
            with benchmark_root(ROOT, args.reference_mode, args.character_id, canon):
                for prompt in [r["prompt"] for r in canon] + [r["question"] for r in drift]:
                    assert_no_references(prompt, canon)
        print(json.dumps({
            "reference_mode": args.reference_mode,
            "scaffold_ok": report["scaffold_ok"],
            "errors": report["errors"],
            "group_accuracy": report["group_offline"]["accuracy"],
            "group_addressee_accuracy": report["group_offline"]["addressee_accuracy"],
            "group_mismatches": report["group_offline"]["mismatches"],
        }, ensure_ascii=False, indent=2))
        return rc

    code, _ = asyncio.run(run_live_bench(
        label=args.label,
        reference_mode=args.reference_mode,
        character_id=args.character_id,
        voice_anchors_enabled=(args.voice_anchors == "on"),
        canon_limit=args.canon_limit,
        drift_limit=args.drift_limit,
        long_turns=args.long_turns,
        out_dir=Path(args.out_dir),
        yes=args.yes,
        check=args.check,
        judge_model=args.judge_model,
        judge_base_url=args.judge_base_url,
        judge_api_key_env=args.judge_api_key_env,
    ))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
