"""R2 / G1 4-arm voice route decision experiment (A0 / A1 / A2 single-stage vs B1 Stage-2 rewriter).

Usage:
  # 1) Live generation of all 4 arms + blind rating sheets (no judge call by default)
  python -m evals.voice_route_ab --live

  # 2) Optional auxiliary judge (watermarked self_family_judge=true for deepseek family)
  python -m evals.voice_route_ab --judge-only --judge-model deepseek-chat

  # 3) Score filled human blind sheets -> G1 decision & docs/VOICE_ROUTE_DECISION.md
  python -m evals.voice_route_ab --score-only
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import random
import re
import statistics
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "evals/datasets/voice_ab_holdout.json"
DEFAULT_OUT_DIR = ROOT / "data" / "voice_route_ab"

# Pre-committed G1 decision thresholds (do NOT tune after seeing results).
G1_WIN_RATE_THRESHOLD = 0.45
G1_B1_WIN_RATE_THRESHOLD = 0.65
G1_OOC_MAX_DELTA = 0.02
G1_TTFT_P50_ADVANTAGE_MS = 250.0
G1_PROMPT_TOKEN_REDUCTION_RATIO = 0.15

_EXPR_PREFIX_RE = re.compile(r"^\[expr:[^\]]*\]\s*")


def clean_reply(text: str) -> str:
    s = text.strip()
    while True:
        m = _EXPR_PREFIX_RE.match(s)
        if not m:
            return s
        s = s[m.end() :].strip()


def load_dataset(path: Path = DATASET_PATH) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    items = data["items"]
    cats: dict[str, int] = {}
    for it in items:
        cats[it["category"]] = cats.get(it["category"], 0) + 1
    assert len(items) == 40, f"expected 40 items, got {len(items)}"
    assert len(cats) == 8 and all(v == 5 for v in cats.values()), f"bad category counts: {cats}"
    assert len({it["id"] for it in items}) == 40
    assert len({it["input"] for it in items}) == 40
    return data


def arm_specs() -> dict[str, dict[str, Any]]:
    return {
        "A0": {
            "mode": "single",
            "enable_style_rewrite": False,
            "overrides": {
                "context_budget": {
                    "style_exemplar_rag": {"enabled": False},
                    "voice_guidance": {"enabled": False, "style_rewrite_enabled": False},
                }
            },
        },
        "A1": {
            "mode": "single",
            "enable_style_rewrite": False,
            "overrides": {
                "context_budget": {
                    "style_exemplar_rag": {"enabled": True, "top_k": 2},
                    "voice_guidance": {"enabled": False, "style_rewrite_enabled": False},
                }
            },
        },
        "A2": {
            "mode": "single",
            "enable_style_rewrite": False,
            "overrides": {
                "context_budget": {
                    "style_exemplar_rag": {"enabled": False},
                    "voice_guidance": {
                        "enabled": True,
                        "style_rewrite_enabled": False,
                        "render_demo_pairs": False,
                        "render_fingerprint": False,
                        "director_cue_max_chars": 80,
                    },
                }
            },
        },
        "B1": {
            "mode": "two_stage",
            "enable_style_rewrite": True,
            "overrides": {
                "context_budget": {
                    "style_exemplar_rag": {"enabled": True, "top_k": 3},
                    "voice_guidance": {
                        "enabled": True,
                        "style_rewrite_enabled": True,
                        "render_demo_pairs": True,
                        "render_fingerprint": True,
                        "director_cue_max_chars": 0,
                    },
                }
            },
        },
    }


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = max(0, math.ceil(q * len(s)) - 1)
    return float(s[idx])


async def run_arm_live(
    arm: str,
    items: list[dict[str, Any]],
    *,
    repeats: int = 1,
    cid: str = "fujita_kotone",
) -> list[dict[str, Any]]:
    from backend.app.main import create_app

    spec = arm_specs()[arm]
    app = create_app(
        db_path=":memory:",
        enable_style_rewrite=spec["enable_style_rewrite"],
        pipeline_overrides=spec["overrides"],
    )
    engine, assets, store = app.state.orchestrator, app.state.assets, app.state.store
    rows: list[dict[str, Any]] = []
    base_now = datetime.now(UTC) - timedelta(minutes=5)
    sids: list[str] = []
    async with app.router.lifespan_context(app):
        for rep in range(repeats):
            for i, item in enumerate(items, 1):
                sid = f"{arm}_r{rep}_q{i}"
                sids.append(sid)
                st = assets.get_initial_state(cid, sid)
                st.last_interaction_at = base_now
                await store.create_session(st)
                start = time.perf_counter()
                ttft_ms: int | None = None
                trace: dict[str, Any] | None = None
                async for event in engine.run_turn_stream(session_id=sid, user_input=item["input"], now=base_now):
                    if event.event == "bubble_chunk" and ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - start) * 1000)
                    if event.event == "trace_complete":
                        trace = event.data
                    if event.event == "error":
                        trace = {"error": event.data}
                if trace is None or "final_output" not in trace:
                    raise RuntimeError(f"missing trace for {arm}:{item['id']}: {trace}")
                rows.append({
                    "arm": arm,
                    "repeat": rep,
                    "item_id": item["id"],
                    "category": item["category"],
                    "input": item["input"],
                    "answer": clean_reply(trace["final_output"]),
                    "visible_ttft_ms": ttft_ms,
                    "internal_visible_ttft_ms": trace["latency_ms"]["visible_ttft_ms"],
                    "total_turn_ms": round((time.perf_counter() - start) * 1000),
                    "prompt_tokens": trace["cache_metrics"].get("prompt_tokens", 0),
                    "cache_hit_tokens": trace["cache_metrics"].get("prompt_cache_hit_tokens", 0),
                    "style_rewritten": trace["rag_retrieval"].get("style_rewritten", False),
                    "search_status": trace.get("search_status", "not_requested"),
                    "ttft_breakdown": trace["latency_ms"].get("ttft_breakdown", {}),
                })
                if i % 5 == 0 or i == len(items):
                    print(f"[{arm}] r{rep} {i}/{len(items)} ttft={ttft_ms}ms", flush=True)
        await asyncio.gather(
            *(engine.async_queue.drain_session(sid, timeout=60) for sid in sids),
            return_exceptions=True,
        )
    return rows


def summarize_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ttfts = [float(r["visible_ttft_ms"]) for r in rows if r.get("visible_ttft_ms") is not None]
    toks = [float(r["prompt_tokens"]) for r in rows]
    n = len(rows)
    return {
        "n": n,
        "ttft_p50_ms": round(statistics.median(ttfts), 1) if ttfts else 0.0,
        "ttft_p95_ms": percentile(ttfts, 0.95),
        "mean_prompt_tokens": round(statistics.mean(toks), 1) if toks else 0.0,
        "style_rewritten_share": round(sum(bool(r["style_rewritten"]) for r in rows) / n, 4) if n else 0.0,
    }


def build_blind_sheets(
    rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Write 3 pairwise sheets (A0/A1/A2 vs B1), 40 base pairs + 15 hidden re-rate pairs each."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_arm_item = {(r["arm"], r["item_id"]): r for r in rows if r.get("repeat", 0) == 0}
    key: dict[str, Any] = {"seed": seed, "sheets": {}}
    fieldnames = [
        "pair_id", "category", "question", "left_reply", "right_reply",
        "choice", "left_ooc", "right_ooc",
    ]
    for offset, single_arm in enumerate(("A0", "A1", "A2")):
        rng = random.Random(seed + offset * 97)
        base_entries: list[dict[str, Any]] = []
        for idx in range(1, 41):
            items_sorted = sorted({k[1] for k in by_arm_item if k[0] == single_arm})
            qid = items_sorted[idx - 1]
            s_row = by_arm_item[(single_arm, qid)]
            b_row = by_arm_item[("B1", qid)]
            swap = rng.random() < 0.5
            left_arm, right_arm = (b_row, s_row) if swap else (s_row, b_row)
            base_entries.append({
                "pair_id": f"{single_arm}_{idx:03d}",
                "category": s_row["category"],
                "question": s_row["input"],
                "left_reply": left_arm["answer"],
                "right_reply": right_arm["answer"],
                "_left_arm": left_arm["arm"],
                "_right_arm": right_arm["arm"],
                "_base_id": f"{single_arm}_{idx:03d}",
                "_dup_of": "",
            })
        chosen = rng.sample(base_entries, 15)
        all_rows = list(base_entries)
        for j, src in enumerate(chosen, 1):
            dup = dict(src)
            dup["pair_id"] = f"{single_arm}_R{j:02d}"
            dup["_dup_of"] = src["pair_id"]
            all_rows.append(dup)
        rng.shuffle(all_rows)
        sheet_path = out_dir / f"sheet_{single_arm}_vs_B1.csv"
        with sheet_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in all_rows:
                out_row = {k: r.get(k, "") for k in fieldnames}
                out_row.update({"choice": "", "left_ooc": 0, "right_ooc": 0})
                writer.writerow(out_row)
        key["sheets"][single_arm] = {
            "sheet_csv": str(sheet_path.resolve()),
            "rows": {
                r["pair_id"]: {
                    "left_arm": r["_left_arm"],
                    "right_arm": r["_right_arm"],
                    "dup_of": r["_dup_of"],
                }
                for r in all_rows
            },
        }
    (out_dir / "blind_key.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return key


def score_sheet(
    sheet_csv: Path,
    sheet_key: dict[str, Any],
    *,
    single_arm: str,
) -> dict[str, Any]:
    with sheet_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    base_rows = [r for r in rows if not sheet_key["rows"][r["pair_id"]]["dup_of"]]
    missing = [r["pair_id"] for r in base_rows if r.get("choice", "").strip().upper() not in ("L", "R", "T")]
    if missing:
        raise ValueError(f"{sheet_csv.name} has {len(missing)} unrated pairs (e.g. {missing[:3]})")

    win = tie = loss = 0
    ooc_single = ooc_b1 = 0
    for r in base_rows:
        info = sheet_key["rows"][r["pair_id"]]
        choice = r["choice"].strip().upper()
        # choice: L=left better, R=right better, T=tie
        if choice == "T":
            tie += 1
        elif (choice == "L" and info["left_arm"] == single_arm) or (
            choice == "R" and info["right_arm"] == single_arm
        ):
            win += 1
        else:
            loss += 1
        for col in ("left_ooc", "right_ooc"):
            arm = info[col.replace("_ooc", "_arm")]
            is_ooc = str(r.get(col, "0")).strip() in ("1", "true", "TRUE", "是")
            if is_ooc and arm == single_arm:
                ooc_single += 1
            elif is_ooc and arm == "B1":
                ooc_b1 += 1
    n = len(base_rows)
    self_consistency: float | None = None
    by_base: dict[str, list[str]] = {}
    for r in rows:
        base_id = sheet_key["rows"][r["pair_id"]]["dup_of"] or r["pair_id"]
        by_base.setdefault(base_id, []).append(r.get("choice", "").strip().upper())
    re_rate_pairs = [v for v in by_base.values() if len(v) == 2 and all(v)]
    if re_rate_pairs:
        self_consistency = sum(1 for a, b in re_rate_pairs if a == b) / len(re_rate_pairs)
    return {
        "n": n,
        "win": win,
        "tie": tie,
        "loss": loss,
        "win_rate_with_half_tie": round((win + 0.5 * tie) / n, 4),
        "ooc_rate": round(ooc_single / n, 4),
        "b1_ooc_rate": round(ooc_b1 / n, 4),
        "self_consistency": round(self_consistency, 4) if self_consistency is not None else None,
    }


def decide_g1(
    scores_by_arm: dict[str, dict[str, Any]],
    summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Apply pre-committed G1 rules. Single-stage locks only if ALL conditions hold."""
    b1 = summaries["B1"]
    candidates: list[dict[str, Any]] = []
    for arm in ("A0", "A1", "A2"):
        sc = scores_by_arm[arm]
        su = summaries[arm]
        consistency_ok = True if sc.get("self_consistency") is None else sc["self_consistency"] >= 0.70
        c1 = sc["win_rate_with_half_tie"] >= G1_WIN_RATE_THRESHOLD
        c2 = sc["ooc_rate"] <= sc["b1_ooc_rate"] + G1_OOC_MAX_DELTA
        ttft_gain = b1["ttft_p50_ms"] - su["ttft_p50_ms"]
        tok_ratio = 1.0 - (su["mean_prompt_tokens"] / b1["mean_prompt_tokens"] if b1["mean_prompt_tokens"] else 1.0)
        c3 = ttft_gain >= G1_TTFT_P50_ADVANTAGE_MS and tok_ratio >= G1_PROMPT_TOKEN_REDUCTION_RATIO
        candidates.append({
            "arm": arm,
            "win_rate": sc["win_rate_with_half_tie"],
            "ttft_gain_ms": round(ttft_gain, 1),
            "token_reduction_ratio": round(tok_ratio, 4),
            "conditions": {"human_win_ge_45": c1, "ooc_ok": c2, "latency_and_tokens_ok": c3,
                           "self_consistency_ge_70": consistency_ok},
            "passes_all": bool(c1 and c2 and c3 and consistency_ok),
        })
    passing = [c for c in candidates if c["passes_all"]]
    chosen = max(passing, key=lambda c: c["win_rate"]) if passing else None
    b1_strong = all(
        sc["win_rate_with_half_tie"] <= (1.0 - G1_B1_WIN_RATE_THRESHOLD)
        for sc in scores_by_arm.values()
    )
    decision = (
        f"LOCK_SINGLE_STAGE ({chosen['arm']})" if chosen
        else ("KEEP_B1_NON_DEFAULT_ONLY" if b1_strong else "NO_CLEAR_WINNER_SINGLE_STAGE_DEFAULT")
    )
    return {"decision": decision, "chosen_single_stage_arm": chosen["arm"] if chosen else None,
            "candidates": candidates, "b1": b1, "summaries": summaries}


async def run_live_all(out_dir: Path, repeats: int, parallel_arms: bool) -> dict[str, Any]:
    ds = load_dataset()
    specs = arm_specs()
    arms = list(specs)

    async def _one(arm: str) -> list[dict[str, Any]]:
        return await run_arm_live(arm, ds["items"], repeats=repeats, cid=ds["character_id"])

    if parallel_arms:
        results = await asyncio.gather(*(_one(a) for a in arms))
        all_rows = [r for batch in results for r in batch]
    else:
        all_rows = []
        for a in arms:
            all_rows.extend(await _one(a))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gen_rows.json").write_text(
        json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summaries = {
        arm: summarize_arm([r for r in all_rows if r["arm"] == arm]) for arm in arms
    }
    meta = {
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": str(DATASET_PATH.relative_to(ROOT)),
        "repeats": repeats,
        "summaries": summaries,
        "judge": "none (human blind preference is primary per G1)",
    }
    (out_dir / "gen_metrics.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    build_blind_sheets(all_rows, out_dir)
    return meta


async def run_judge_only(out_dir: Path, judge_model: str, base_url: str, api_key_env: str) -> dict[str, Any]:
    import os

    import httpx
    from backend.adapters.asset_loader import load_dotenv_file
    from openai import AsyncOpenAI

    load_dotenv_file(ROOT)
    api_key = os.environ.get(api_key_env, "")
    if not api_key:
        raise RuntimeError(f"judge api key env {api_key_env} not set")
    rows = json.loads((out_dir / "gen_rows.json").read_text(encoding="utf-8"))
    is_self_family = judge_model.lower().startswith("deepseek")
    http_client = httpx.AsyncClient(trust_env=False)
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, http_client=http_client, timeout=120)
    by_pair = {(r["arm"], r["item_id"]): r for r in rows if r.get("repeat", 0) == 0}
    out: dict[str, Any] = {
        "judge_model": judge_model,
        "self_family_judge": is_self_family,
        "note": "辅助参考，绝不作为 G1 独立通过依据" if is_self_family else "跨家族参考（G1 仍以人类盲评为主）",
        "pairs": [],
    }
    sem = asyncio.Semaphore(4)

    async def score_pair(arm: str, qid: str) -> dict[str, Any]:
        s = by_pair[(arm, qid)]
        b = by_pair[("B1", qid)]
        prompt = (
            "你是二次元角色语气评审。比较两段角色回复谁更贴合「嘴硬心软、短促口语、有反差但不OOC」的风格。"
            '只输出 JSON：{"winner":"A"|"B"|"tie","ooc_a":0|1,"ooc_b":0|1}。忽略标签差异。\n'
            f"场景：{s['input']}\n回复A：{s['answer']}\n回复B：{b['answer']}"
        )
        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model=judge_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    response_format={"type": "json_object"},
                )
                obj = json.loads(resp.choices[0].message.content or "{}")
            except Exception as exc:
                obj = {"winner": "error", "error": str(exc)}
        return {"single_arm": arm, "item_id": qid, **obj}

    try:
        tasks = [score_pair(a, r["item_id"]) for a in ("A0", "A1", "A2") for r in rows if r["arm"] == a and r.get("repeat", 0) == 0]
        out["pairs"] = await asyncio.gather(*tasks)
    finally:
        await client.close()
        await http_client.aclose()
    (out_dir / "judge_aux.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def score_and_write_decision(out_dir: Path, doc_path: Path) -> dict[str, Any]:
    key = json.loads((out_dir / "blind_key.json").read_text(encoding="utf-8"))
    meta = json.loads((out_dir / "gen_metrics.json").read_text(encoding="utf-8"))
    scores = {}
    for arm in ("A0", "A1", "A2"):
        sinfo = key["sheets"][arm]
        scores[arm] = score_sheet(Path(sinfo["sheet_csv"]), sinfo, single_arm=arm)
    decision = decide_g1(scores, meta["summaries"])
    out = {"generated_at": datetime.now(UTC).isoformat(), "human_scores": scores, **decision}
    (out_dir / "g1_decision.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# VOICE_ROUTE_DECISION — G1 语气路线裁决报告",
        "",
        f"- 生成时间：{out['generated_at']}",
        "- 数据集：`evals/datasets/voice_ab_holdout.json`（40 题 × 8 类，独立新题）",
        "- 人类匿名盲评（主判据）：每臂对比 B1 共 40 对，L/R 随机互换，附 15 对隐藏复评。",
        "- 辅助 LLM 裁判：未作为通过依据（未提供跨家族裁判凭据时不引用同族裁判分）。",
        f"- **G1 裁决结果**：**{out['decision']}**",
        "",
        "## 预写死阈值与实得指标",
        "",
        "| 单阶段臂 | 人类胜率(胜+0.5平) | OOC 率 vs B1 OOC 率 | TTFT P50 优势(ms) | 提示 token 降幅 | 自一致率 | 是否全达标 |",
        "|---|---:|---|---:|---:|---:|---|",
    ]
    for c in decision["candidates"]:
        sc = scores[c["arm"]]
        su = decision["summaries"][c["arm"]]
        sc_txt = f"{sc['self_consistency']}" if sc["self_consistency"] is not None else "未含复评(需确认)"
        lines.append(
            f"| {c['arm']} | {c['win_rate']:.1%}（要求 ≥45%） | {sc['ooc_rate']:.1%} vs {sc['b1_ooc_rate']:.1%} "
            f"| {c['ttft_gain_ms']}（要求 ≥250ms） | {c['token_reduction_ratio']:.1%}（要求 ≥15%） | {sc_txt} | {c['passes_all']} |"
        )
    lines += [
        "",
        "## 各臂原始生成指标",
        "",
        "| 臂 | 样本数 | 可见 TTFT P50 (ms) | P95 (ms) | 平均提示 tokens | 二阶段改写占比 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, su in decision["summaries"].items():
        lines.append(
            f"| {arm} | {su['n']} | {su['ttft_p50_ms']} | {su['ttft_p95_ms']} | {su['mean_prompt_tokens']} | {su['style_rewritten_share']} |"
        )
    lines += [
        "",
        "## 原始数据与密钥路径",
        f"- 生成原始行：`{out_dir}/gen_rows.json`",
        f"- 汇总指标：`{out_dir}/gen_metrics.json`",
        f"- 盲评结果与密钥：`{out_dir}/g1_decision.json`",
        "- 模型随机性说明：每题采样存在随机波动，胜率差异小于 ±5pp 时不视为显著差距。",
    ]
    doc_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="G1 4-arm voice route experiment.")
    parser.add_argument("--live", action="store_true", help="Run 4-arm live generation and build blind sheets.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--sequential-arms", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--judge-only", action="store_true")
    parser.add_argument("--judge-model", default="deepseek-chat")
    parser.add_argument("--judge-base-url", default="https://api.deepseek.com")
    parser.add_argument("--judge-api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--decision-doc", type=Path, default=ROOT / "docs" / "VOICE_ROUTE_DECISION.md")
    args = parser.parse_args()

    if args.live:
        meta = asyncio.run(run_live_all(args.out_dir, args.repeats, not args.sequential_arms))
        print(json.dumps(meta["summaries"], ensure_ascii=False, indent=2))
        print("\n盲评表已生成（共 3 张，每张 55 行含 15 隐藏复评对；评前请勿打开 blind_key.json）：")
        for arm in ("A0", "A1", "A2"):
            print(f"  - {args.out_dir / f'sheet_{arm}_vs_B1.csv'}")
        print("填写规则：choice 填 L（左好）/ R（右好）/ T（平），出现明显 OOC 或病句在 left_ooc / right_ooc 填 1。")
        print("评完后运行：python -m evals.voice_route_ab --score-only")
        return 0
    if args.judge_only:
        out = asyncio.run(run_judge_only(args.out_dir, args.judge_model, args.judge_base_url, args.judge_api_key_env))
        print(json.dumps({k: out[k] for k in ("judge_model", "self_family_judge", "note")}, ensure_ascii=False))
        return 0
    if args.score_only:
        out = score_and_write_decision(args.out_dir, args.decision_doc)
        print(out["decision"])
        print(f"Decision doc written: {args.decision_doc}")
        return 0

    ds = load_dataset()
    print(f"Dataset OK: {len(ds['items'])} items, 8 categories x 5. Pass --live to generate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
