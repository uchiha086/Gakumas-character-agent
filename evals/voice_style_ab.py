"""Paired voice A/B: new single-stage voice guidance vs Option B Stage-2 rewriter.

Measures three independent judge dimensions (consistency / human_likeness / attractiveness)
with position-swap debiasing, plus deterministic opener-repeat and length-alignment metrics.

Run (direct connection recommended if local proxy env is broken):
    python evals/voice_style_ab.py --live --limit 24
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import time
from collections import Counter
from datetime import UTC
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUITE = ROOT / "evals/datasets/v3_chat.json"
JUDGE_TEMPLATE_PATH = ROOT / "prompts/voice_style_judge.md"
_EXPR_PREFIX_RE = re.compile(r"^\[expr:[^\]]*\]\s*")
_DIMS = ("consistency", "human_likeness", "attractiveness")


_INTERJECTION_CHARS = frozenset("嗯诶哦啊唉呜呃哼唔")


def _strip_expr(text: str) -> str:
    s = text.strip()
    while True:
        m = _EXPR_PREFIX_RE.match(s)
        if not m:
            return s
        s = s[m.end():].strip()


def opener_metrics(answers: list[str]) -> dict[str, float]:
    """Opener = first 2 characters of visible text; plus interjection & consecutive-repeat rates."""
    clean = [_strip_expr(a) for a in answers if _strip_expr(a)]
    openers = [c[:2] for c in clean]
    n = len(openers)
    if n == 0:
        return {
            "n": 0.0, "distinct1_opener_ratio": 0.0, "top1_opener_share": 0.0,
            "interjection_lead_share": 0.0, "consecutive_repeat_share": 0.0,
        }
    counts: dict[str, int] = {}
    for o in openers:
        counts[o] = counts.get(o, 0) + 1
    inter_n = sum(1 for c in clean if c[0] in _INTERJECTION_CHARS)
    pairs = max(1, n - 1)
    consec = sum(1 for a, b in zip(clean, clean[1:], strict=False) if a[:1] == b[:1]) if n > 1 else 0
    return {
        "n": float(n),
        "distinct1_opener_ratio": len(counts) / n,
        "top1_opener_share": max(counts.values()) / n,
        "interjection_lead_share": inter_n / n,
        "consecutive_repeat_share": consec / pairs,
    }


def length_alignment(answers: list[str], target_median: float) -> dict[str, float]:
    lens = [len(_strip_expr(a)) for a in answers if _strip_expr(a)]
    if not lens:
        return {"median_len": 0.0, "len_ratio_to_canon": 0.0}
    med = float(statistics.median(lens))
    return {
        "median_len": med,
        "len_ratio_to_canon": med / target_median if target_median > 0 else 0.0,
    }


def _parse_json_obj(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            text = m.group(0)
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("judge JSON must be object")
    return obj


def _clamp01(v: Any) -> float:
    try:
        return max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        return 0.0


async def _judge_once(
    client: AsyncOpenAI, model: str, prompt: str, sem: asyncio.Semaphore
) -> dict[str, dict[str, float]]:
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    response_format={"type": "json_object"},
                    timeout=120,
                )
                obj = _parse_json_obj(resp.choices[0].message.content or "{}")
                out: dict[str, dict[str, float]] = {}
                for key in ("first", "second"):
                    block = obj.get(key)
                    if isinstance(block, dict):
                        out[key] = {d: _clamp01(block.get(d)) for d in _DIMS}
                if len(out) == 2:
                    return out
            except Exception as exc:
                if attempt == 2:
                    raise RuntimeError(f"judge call failed: {type(exc).__name__}") from exc
            await asyncio.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


async def _run_arm(
    suite: dict[str, Any], label: str, enable_rewrite: bool, questions: list[str],
    shared_session: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    from datetime import datetime, timedelta

    from backend.app.main import create_app

    app = create_app(db_path=":memory:", enable_style_rewrite=enable_rewrite)
    t_begin = time.perf_counter()
    engine, assets, store = app.state.orchestrator, app.state.assets, app.state.store
    cid = suite["character_id"]
    rows: list[dict[str, Any]] = []
    base_now = datetime.now(UTC)
    sids: list[str] = []
    async with app.router.lifespan_context(app):
        if shared_session:
            sid = f"{label}_shared"
            sids.append(sid)
            st = assets.get_initial_state(cid, sid)
            st.last_interaction_at = base_now - timedelta(minutes=5)
            await store.create_session(st)
        for i, text in enumerate(questions, 1):
            if shared_session:
                sid = sids[0]
            else:
                sid = f"{label}_q{i}"
                sids.append(sid)
                state = assets.get_initial_state(cid, sid)
                state.last_interaction_at = base_now
                await store.create_session(state)
            turn_now = base_now + timedelta(minutes=i) if shared_session else base_now
            start = time.perf_counter()
            trace = None
            async for event in engine.run_turn_stream(session_id=sid, user_input=text, now=turn_now):
                if event.event == "trace_complete":
                    trace = event.data
            if not trace:
                raise RuntimeError(f"missing trace {label}:{i}")
            if shared_session:
                await engine.async_queue.drain_session(sid, timeout=60)
            rows.append({
                "label": label, "i": i, "q": text, "answer": trace["final_output"],
                "latency_ms": round((time.perf_counter() - start) * 1000),
                "rewritten": trace["rag_retrieval"].get("style_rewritten", False),
                "path": trace["execution_path"], "search": trace["search_status"],
            })
            print(f"[{label}] {i}/{len(questions)} done ({rows[-1]['latency_ms']}ms)", flush=True)
        # Drain async post-turn analyzers concurrently at arm end (fresh session per question)
        await asyncio.gather(
            *(engine.async_queue.drain_session(sid, timeout=60) for sid in sids),
            return_exceptions=True,
        )
    return rows, time.perf_counter() - t_begin


async def run_live(
    limit: int, judge_model: str, out_json: Path, out_md: Path,
    shared_session: bool = False, only_single: bool = False,
) -> None:
    from backend.adapters.asset_loader import load_dotenv_file

    # Bypass broken local proxy envs for all httpx clients in this process
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        os.environ.pop(k, None)
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"
    load_dotenv_file(ROOT)

    suite: dict[str, Any] = json.loads(DEFAULT_SUITE.read_text(encoding="utf-8"))
    cid = suite["character_id"]
    questions = [str(q) for q in suite["open"][:limit]]

    t0 = time.perf_counter()
    rows_a, dur_a = await _run_arm(suite, "A_single", False, questions, shared_session=shared_session)
    if only_single:
        pack_voice = json.loads((ROOT / "characters" / cid / "voice_model.json").read_text(encoding="utf-8"))
        target_median = float(pack_voice.get("voice_fingerprint", {}).get("char_length_median", 0) or 0)
        summary: dict[str, Any] = {
            "mode": "only_single", "shared_session": shared_session, "n": len(questions),
            "duration_s": round(time.perf_counter() - t0, 1),
            "opener_metrics": opener_metrics([r["answer"] for r in rows_a]),
            "length_alignment": length_alignment([r["answer"] for r in rows_a], target_median),
            "mean_turn_latency_ms": round(statistics.mean(r["latency_ms"] for r in rows_a)),
            "top_openers": dict(Counter(_strip_expr(r["answer"])[:2] for r in rows_a).most_common(8)),
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"summary": summary, "rows": rows_a}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return
    rows_b, dur_b = await _run_arm(suite, "B_option_b", True, questions, shared_session=shared_session)

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    base_url = os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
    http_client = httpx.AsyncClient(trust_env=False, timeout=120)
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, http_client=http_client)
    sem = asyncio.Semaphore(4)
    template = JUDGE_TEMPLATE_PATH.read_text(encoding="utf-8")

    card = json.loads((ROOT / "characters" / cid / "character_card.json").read_text(encoding="utf-8"))
    pack_voice = json.loads((ROOT / "characters" / cid / "voice_model.json").read_text(encoding="utf-8"))
    pack_style = json.loads((ROOT / "characters" / cid / "style_exemplars.json").read_text(encoding="utf-8"))
    ss = card.get("speech_style", {})
    voice_brief = (
        f"语气：{ss.get('tone', '')}；自称：{ss.get('first_person_pronoun', '')}；"
        f"长度：{ss.get('response_length_guideline', '')}；"
        f"声纹句长中位：{pack_voice.get('voice_fingerprint', {}).get('char_length_median', 0)} 字"
    )
    style_examples = "\n".join(
        f"- {e['zh_exemplar']}" for e in pack_style.get("exemplars", [])[:6]
    )
    cname = card.get("name", cid)

    async def judge_pair(i: int, ra: dict[str, Any], rb: dict[str, Any]) -> dict[str, Any]:
        base = (
            template.replace("{{CHARACTER_NAME}}", cname)
            .replace("{{VOICE_BRIEF}}", voice_brief)
            .replace("{{STYLE_EXAMPLES}}", style_examples)
            .replace("{{USER_INPUT}}", ra["q"])
        )
        # Pass 1: first=A, second=B; Pass 2: first=B, second=A (position-swap debias)
        p_ab = (
            base.replace("{{ANSWER_1}}", ra["answer"]).replace("{{ANSWER_2}}", rb["answer"])
        )
        p_ba = (
            base.replace("{{ANSWER_1}}", rb["answer"]).replace("{{ANSWER_2}}", ra["answer"])
        )
        r1, r2 = await asyncio.gather(
            _judge_once(client, judge_model, p_ab, sem),
            _judge_once(client, judge_model, p_ba, sem),
        )
        a_scores = {d: (r1["first"][d] + r2["second"][d]) / 2 for d in _DIMS}
        b_scores = {d: (r1["second"][d] + r2["first"][d]) / 2 for d in _DIMS}
        sa, sb = sum(a_scores.values()), sum(b_scores.values())
        outcome = "A" if sa - sb > 0.05 else ("B" if sb - sa > 0.05 else "tie")
        return {"i": i, "q": ra["q"], "A": a_scores, "B": b_scores, "outcome": outcome, "answer_A": ra["answer"], "answer_B": rb["answer"]}

    try:
        judged = await asyncio.gather(*(judge_pair(i, ra, rb) for i, (ra, rb) in enumerate(zip(rows_a, rows_b, strict=True), 1)))
    finally:
        await http_client.aclose()

    target_median = float(pack_voice.get("voice_fingerprint", {}).get("char_length_median", 0) or 0)
    mean_dims = {
        arm: {d: round(statistics.mean(j[arm][d] for j in judged), 4) for d in _DIMS}
        for arm in ("A", "B")
    }
    mean_total = {arm: round(sum(mean_dims[arm].values()), 4) for arm in ("A", "B")}
    wins = {k: sum(1 for j in judged if j["outcome"] == k) for k in ("A", "B", "tie")}
    summary = {
        "n": len(questions),
        "judge_model": judge_model,
        "duration_s": round(time.perf_counter() - t0, 1),
        "arm_durations_s": {"A_single": round(dur_a, 1), "B_option_b": round(dur_b, 1)},
        "mean_dims": mean_dims,
        "mean_total_3d": mean_total,
        "pair_outcomes_A_win_B_win_tie": wins,
        "opener_metrics": {
            "A_single": opener_metrics([r["answer"] for r in rows_a]),
            "B_option_b": opener_metrics([r["answer"] for r in rows_b]),
        },
        "length_alignment": {
            "A_single": length_alignment([r["answer"] for r in rows_a], target_median),
            "B_option_b": length_alignment([r["answer"] for r in rows_b], target_median),
        },
        "mean_turn_latency_ms": {
            "A_single": round(statistics.mean(r["latency_ms"] for r in rows_a)),
            "B_option_b": round(statistics.mean(r["latency_ms"] for r in rows_b)),
        },
        "rewritten_count_B": sum(1 for r in rows_b if r["rewritten"]),
        "character_target_median": target_median,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"summary": summary, "judged": judged}, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# 语气风格 A/B 评测报告（单阶段新语气 vs 修好的 Option B）",
        "",
        f"- 样本：{summary['n']} 题（独立会话成对）｜裁判模型：`{judge_model}`｜每对 AB + BA 位置交换两次评审取均值",
        f"- 总耗时：{summary['duration_s']}s（A 运行 {dur_a:.0f}s / B 运行 {dur_b:.0f}s）",
        f"- 成对胜负（A=新单阶段 / B=Option B）：A 胜 {wins['A']} / B 胜 {wins['B']} / 平 {wins['tie']}",
        f"- B 实际执行二阶段重写的轮数：{summary['rewritten_count_B']}",
        "",
        "| 指标 | A 新单阶段 | B Option B |",
        "| :--- | ---: | ---: |",
        f"| 一致性 | {mean_dims['A']['consistency']} | {mean_dims['B']['consistency']} |",
        f"| 像人度 | {mean_dims['A']['human_likeness']} | {mean_dims['B']['human_likeness']} |",
        f"| 吸引力 | {mean_dims['A']['attractiveness']} | {mean_dims['B']['attractiveness']} |",
        f"| 三维总分均值 | {mean_total['A']} | {mean_total['B']} |",
        f"| 首二字起手去重率（越高越不重样） | {summary['opener_metrics']['A_single']['distinct1_opener_ratio']:.3f} | {summary['opener_metrics']['B_option_b']['distinct1_opener_ratio']:.3f} |",
        f"| 最常见起手占比（越低越不口癖） | {summary['opener_metrics']['A_single']['top1_opener_share']:.3f} | {summary['opener_metrics']['B_option_b']['top1_opener_share']:.3f} |",
        f"| 句长中位（原作目标 {target_median:.0f}） | {summary['length_alignment']['A_single']['median_len']:.1f} | {summary['length_alignment']['B_option_b']['median_len']:.1f} |",
        f"| 平均单轮延迟 ms | {summary['mean_turn_latency_ms']['A_single']} | {summary['mean_turn_latency_ms']['B_option_b']} |",
        "",
        "## 逐题结果",
    ]
    for j in judged:
        md.append(f"{j['i']}. [{j['outcome']}] {j['q']}\n   - A：{j['answer_A']}\n   - B：{j['answer_B']}")
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--judge-model", default="deepseek-chat")
    parser.add_argument("--out-json", type=Path, default=ROOT / "data/voice_style_ab_result.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "data/voice_style_ab_report.md")
    parser.add_argument("--shared-session", action="store_true")
    parser.add_argument("--only-single", action="store_true")
    args = parser.parse_args()
    if not args.live:
        # Offline dry validation of metric helpers
        print("voice_style_ab dry check OK", opener_metrics(["诶呀今天", "嗯好", "诶呀不对"]))
    else:
        asyncio.run(run_live(args.limit, args.judge_model, args.out_json, args.out_md, args.shared_session, args.only_single))
