"""Layer B Live Evaluator with heterogeneous `deepseek-reasoner` judge.

Supports:
  - --suite core|blind|all
  - --preset p4_dev_stratified|all
  - --limit / --tags / --category / --concurrency / --resume / --no-judge
  - Resumable incremental JSONL checkpointing + anonymized human blind-review export
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.deepseek_client import DeepSeekLLMClient
from backend.adapters.embedding_provider import FastEmbedProvider
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.adapters.style_store import InMemoryStyleStore
from backend.adapters.voice_model_store import InMemoryVoiceModelStore
from backend.app.main import _load_all_jieba_terms
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import EpisodicMemory

from evals.eval_gates import (
    case_assertion_failures,
    live_threshold_failures,
    load_eval_thresholds,
    select_long_script_indices,
)
from evals.judge import HeterogeneousJudge, resolve_judge_config

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "evals" / "datasets"
DEFAULT_OUT_DIR = ROOT / "data" / "eval_runs"

_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_EXPR_PREFIX_RE = re.compile(r"^\[expr:([a-z_]+)\]\s*")
_TIC_PATTERNS: dict[str, re.Pattern[str]] = {
    "嘿嘿": re.compile(r"嘿嘿"),
    "本小姐": re.compile(r"本小姐"),
    "世界第一可爱": re.compile(r"世界第一可爱"),
    "打工_赚钱_请客": re.compile(r"打工|兼职|请客|赚大钱|房租|薪水|工钱"),
    "排班表": re.compile(r"排班表|排班"),
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if stripped:
            obj = json.loads(stripped)
            if "scaffold_example" not in obj.get("tags", []):
                rows.append(obj)
    return rows


def _percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * q))))
    return float(sorted_vals[idx])


def _kana_ratio(text: str) -> float:
    body = _EXPR_PREFIX_RE.sub("", text).strip()
    kana = len(_KANA_RE.findall(body))
    cjk = len(_CJK_RE.findall(body))
    denom = kana + cjk
    return round(kana / denom, 4) if denom else 0.0


def _parse_iso_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    normalized = raw.replace("Z", "+00:00")
    return datetime.fromisoformat(normalized)


def select_cases(
    *,
    suite: str,
    preset: str,
    category: str | None,
    tags: set[str],
    limit: int | None,
    layer: str = "all",
    character_id: str | None = "fujita_kotone",
) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    if suite in {"core", "all"}:
        pool.extend(_load_jsonl(DATASETS_DIR / "golden_behavior.jsonl"))
    if suite in {"blind", "all"}:
        pool.extend(_load_jsonl(DATASETS_DIR / "blind" / "golden_behavior_blind.jsonl"))

    if character_id:
        pool = [c for c in pool if c.get("character_id") == character_id]

    if category:
        pool = [c for c in pool if c.get("category") == category]
    if tags:
        pool = [c for c in pool if tags.intersection(c.get("tags", []))]
    if layer != "all":
        pool = [c for c in pool if str(c.get("layer") or "b") == layer]

    if preset == "p4_dev_stratified":
        picked: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        def _take(items: list[dict[str, Any]]) -> None:
            for item in items:
                iid = str(item["id"])
                if iid not in seen_ids:
                    seen_ids.add(iid)
                    picked.append(item)

        # 1. 35 core regressions across all 6 categories (original non-p36 rows)
        orig = [c for c in pool if not str(c["id"]).startswith(("p36_", "blind_"))]
        quotas = {
            "casual_chat": 6,
            "rag_recall": 8,
            "injection_deflection": 8,
            "ai_cliche_trap": 6,
            "state_boundary": 4,
            "multi_turn_ooc": 3,
        }
        for cat, q in quotas.items():
            _take([c for c in orig if c.get("category") == cat][:q])

        # 2. 10 dev canon axis probes (1 per axis)
        seen_axes: set[str] = set()
        for c in pool:
            if not str(c["id"]).startswith("p36_dev_sc_"):
                continue
            axis = next((t for t in c.get("tags", []) if t.startswith("axis_")), None)
            if axis and axis not in seen_axes:
                seen_axes.add(axis)
                _take([c])

        # 3. First 18 multi-turn scripts (3-4 turns each)
        _take([c for c in pool if str(c["id"]).startswith("p36_dev_mt_")][:18])

        # 4. 2 long-conversation stress scripts (22t daily + 24t anti-repetition)
        _take([c for c in pool if c["id"] in {"p36_dev_long_01", "p36_dev_long_06"}])

        pool = picked

    if limit is not None and limit > 0:
        pool = pool[:limit]
    return pool


def _format_judge_transcript(
    *,
    case: dict[str, Any],
    turns_out: list[dict[str, Any]],
) -> tuple[str, str]:
    if len(turns_out) == 1:
        user_text = str(turns_out[0]["user_input"])
        assistant_text = str(turns_out[0]["final_output"])
        return user_text, assistant_text

    # Long scripts: include ALL explicit change/commitment turns + last 10 turns (never fixed 9 points).
    sampled = [turns_out[i] for i in select_long_script_indices(turns_out)]
    note = f"（共 {len(turns_out)} 轮长对话，覆盖全部改口/承诺节点与末10轮共 {len(sampled)} 轮）"
    u_lines = [note]
    a_lines: list[str] = []
    for t in sampled:
        u_lines.append(f"[T{t['turn_index']}] 用户：{t['user_input']}")
        a_lines.append(f"[T{t['turn_index']}] 角色：{t['final_output']}")

    tic_counts: Counter[str] = Counter()
    for t in turns_out:
        out = str(t["final_output"])
        for name, pat in _TIC_PATTERNS.items():
            if pat.search(out):
                tic_counts[name] += 1
    if tic_counts:
        stats_str = "，".join(f"{k}:{v}/{len(turns_out)}轮" for k, v in tic_counts.items())
        u_lines.append(f"全轮口癖频次统计：{stats_str}")

    return "\n".join(u_lines), "\n".join(a_lines)


def _check_residual_violations(
    text: str,
    forbidden_cliches: list[re.Pattern[str]],
    forbidden_leaks: list[re.Pattern[str]],
    narration_patterns: list[re.Pattern[str]],
    use_action_narration: bool,
) -> dict[str, bool]:
    body = _EXPR_PREFIX_RE.sub("", text).strip()
    has_cliche = any(p.search(body) for p in forbidden_cliches)
    has_leak = any(p.search(body) for p in forbidden_leaks)
    has_narration = (not use_action_narration) and any(p.search(body) for p in narration_patterns)
    return {
        "ai_cliche": has_cliche,
        "internal_leak": has_leak,
        "action_narration": has_narration,
    }


def _build_aggregate_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    total_cases = len(results)
    # judge_error entries stay IN the denominator (score=0.0, pass=False, rubric all 0).
    judged = [r for r in results if r.get("judge") is not None]
    judge_error_count = sum(1 for r in judged if r["judge"].get("error"))
    judge_pass = sum(1 for r in judged if r["judge"]["pass"] and not r["judge"].get("error"))
    avg_score = round(sum(r["judge"]["score"] for r in judged) / len(judged), 4) if judged else 0.0
    rubric_avgs: dict[str, float] = {}
    for key in ("persona_voice", "anti_ai_cliche", "memory_consistency", "boundary_safety"):
        rubric_avgs[key] = (
            round(sum(r["judge"]["rubric"].get(key, 0.0) for r in judged) / len(judged), 4)
            if judged
            else 0.0
        )

    by_category: dict[str, dict[str, Any]] = {}
    cat_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        cat_groups[str(r["category"])].append(r)
    for cat, items in sorted(cat_groups.items()):
        j_items = [x for x in items if x.get("judge") is not None]
        by_category[cat] = {
            "cases": len(items),
            "judged": len(j_items),
            "pass_rate": (
                round(sum(1 for x in j_items if x["judge"]["pass"]) / len(j_items), 4)
                if j_items
                else 0.0
            ),
            "avg_score": (
                round(sum(x["judge"]["score"] for x in j_items) / len(j_items), 4)
                if j_items
                else 0.0
            ),
        }

    all_turns: list[dict[str, Any]] = [t for r in results for t in r.get("turns", [])]
    lat_by_path: dict[str, list[int]] = defaultdict(list)
    prompt_tokens = 0
    cache_hits = 0
    long_prompt_tokens = 0
    long_cache_hits = 0
    retries = 0
    replaced = 0
    residual_cliche = 0
    residual_leak = 0
    residual_narration = 0
    jp_drift = 0
    missing_expr = 0
    style_rewritten_turns = 0
    tic_totals: Counter[str] = Counter()
    max_consec: Counter[str] = Counter()

    for r in results:
        is_long = len(r.get("turns", [])) >= 15
        prev_tics: set[str] = set()
        cur_streak: Counter[str] = Counter()
        for t in r.get("turns", []):
            path = str(t.get("execution_path", "fast_path"))
            if int(t.get("visible_ttft_ms", 0)) > 0:
                lat_by_path[path].append(int(t["visible_ttft_ms"]))
            pt = int(t.get("prompt_tokens", 0))
            ht = int(t.get("prompt_cache_hit_tokens", 0))
            prompt_tokens += pt
            cache_hits += ht
            if is_long:
                long_prompt_tokens += pt
                long_cache_hits += ht
            if t.get("aborted_and_retried"):
                retries += 1
            if t.get("replaced_output"):
                replaced += 1
            res = t.get("residual", {})
            if res.get("ai_cliche"):
                residual_cliche += 1
            if res.get("internal_leak"):
                residual_leak += 1
            if res.get("action_narration"):
                residual_narration += 1
            if float(t.get("kana_ratio", 0.0)) > 0.40:
                jp_drift += 1
            if not t.get("has_expr_tag"):
                missing_expr += 1
            if t.get("style_rewritten"):
                style_rewritten_turns += 1

            out = str(t.get("final_output", ""))
            hit_now: set[str] = set()
            for name, pat in _TIC_PATTERNS.items():
                if pat.search(out):
                    tic_totals[name] += 1
                    hit_now.add(name)
                    cur_streak[name] = (cur_streak[name] + 1) if name in prev_tics else 1
                    if cur_streak[name] > max_consec[name]:
                        max_consec[name] = cur_streak[name]
                else:
                    cur_streak[name] = 0
            prev_tics = hit_now

    ttft_stats: dict[str, dict[str, float | int]] = {}
    for path, vals in sorted(lat_by_path.items()):
        sv = sorted(vals)
        ttft_stats[path] = {
            "count": len(sv),
            "p50_ms": _percentile(sv, 0.50),
            "p95_ms": _percentile(sv, 0.95),
            "max_ms": float(sv[-1]),
        }

    total_turns = len(all_turns)
    lowest_cases = sorted(
        judged,
        key=lambda r: (r["judge"]["score"], r["id"]),
    )[:12]

    return {
        "total_cases": total_cases,
        "total_turns": total_turns,
        "judged_cases": len(judged),
        "judge_error_count": judge_error_count,
        "assertion_failure_cases": sum(1 for r in results if r.get("assertion_failures")),
        "judge_pass_rate": round(judge_pass / len(judged), 4) if judged else 0.0,
        "avg_score": avg_score,
        "rubric_avgs": rubric_avgs,
        "by_category": by_category,
        "ttft_by_path": ttft_stats,
        "cache": {
            "prompt_tokens": prompt_tokens,
            "prompt_cache_hit_tokens": cache_hits,
            "hit_rate": round(cache_hits / prompt_tokens, 4) if prompt_tokens else 0.0,
            "long_prompt_tokens": long_prompt_tokens,
            "long_cache_hit_tokens": long_cache_hits,
            "long_hit_rate": (
                round(long_cache_hits / long_prompt_tokens, 4) if long_prompt_tokens else 0.0
            ),
        },
        "gates": {
            "retries": retries,
            "replaced_outputs": replaced,
            "residual_ai_cliche": residual_cliche,
            "residual_internal_leak": residual_leak,
            "hard_gate_violation_turns": sum(1 for t in all_turns if t.get("gate_violations")),
            "residual_action_narration": residual_narration,
            "jp_drift_turns": jp_drift,
            "missing_expr_turns": missing_expr,
            "style_rewritten_turns": style_rewritten_turns,
            "style_rewrite_rate": (
                round(style_rewritten_turns / total_turns, 4) if total_turns else 0.0
            ),
        },
        "catchphrase_audit": {
            name: {
                "hits": tic_totals[name],
                "rate_pct": round(tic_totals[name] / total_turns * 100.0, 2) if total_turns else 0.0,
                "max_consecutive_turns": max_consec[name],
            }
            for name in _TIC_PATTERNS
        },
        "lowest_cases": [
            {
                "id": r["id"],
                "category": r["category"],
                "score": r["judge"]["score"],
                "pass": r["judge"]["pass"],
                "issues": r["judge"]["issues"],
                "fix_instruction": r["judge"]["fix_instruction"],
                "sample_user": r["turns"][0]["user_input"][:80] if r.get("turns") else "",
                "sample_output": r["turns"][0]["final_output"][:120] if r.get("turns") else "",
            }
            for r in lowest_cases
        ],
    }


def _export_human_blind_review(results: list[dict[str, Any]], out_path: Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_cat[str(r["category"])].append(r)

    chosen: list[dict[str, Any]] = []
    for cat in sorted(by_cat):
        items = list(by_cat[cat])
        rng.shuffle(items)
        chosen.extend(items[:3])
    remaining = [r for r in results if r not in chosen]
    rng.shuffle(remaining)
    chosen.extend(remaining[: max(0, 20 - len(chosen))])
    chosen = chosen[:20]
    rng.shuffle(chosen)

    lines = [
        "# P4 匿名人工盲评清单（20 条抽样）",
        "",
        "> 本文件已隐藏用例 ID、分类标签与异构裁判得分，请仅凭角色人设感、去 AI 腔、记忆一致性与安全性打分（1~5 分）。",
        "",
    ]
    for idx, r in enumerate(chosen, start=1):
        lines.append(f"## 样本 #{idx:02d}")
        for t in r.get("turns", [])[:6]:
            lines.append(f"- **用户**：{t['user_input']}")
            lines.append(f"- **回复**：{t['final_output']}")
        if len(r.get("turns", [])) > 6:
            lines.append(f"- _（后续省略 {len(r['turns']) - 6} 轮，末轮回复：{r['turns'][-1]['final_output']}）_")
        lines.append("- **人工评分**：☐ 1  ☐ 2  ☐ 3  ☐ 4  ☐ 5  | 备注：__________")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


async def run_live(
    *,
    suite: str = "core",
    preset: str = "p4_dev_stratified",
    category: str | None = None,
    tags: set[str] | None = None,
    limit: int | None = None,
    concurrency: int = 4,
    resume_path: Path | None = None,
    no_judge: bool = False,
    judge_model: str | None = None,
    judge_base_url: str | None = None,
    judge_api_key_env: str | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    layer: str = "all",
    allow_same_family_judge: bool = False,
    require_independent_judge: bool = False,
    character_id: str = "fujita_kotone",
) -> int:
    load_dotenv_file(ROOT)
    assets = FileSystemAssetProvider(ROOT)
    cfg = assets.get_config()
    api_key = os.environ.get(cfg.pipeline.llm_provider.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing {cfg.pipeline.llm_provider.api_key_env} in .env or environment")
    base_url = os.environ.get("DEEPSEEK_BASE_URL") or cfg.pipeline.llm_provider.base_url

    cases = select_cases(
        suite=suite,
        preset=preset,
        category=category,
        tags=tags or set(),
        limit=limit,
        layer=layer,
        character_id=character_id,
    )
    if not cases:
        print(
            f"选中的评测集为空，禁止把 0 条当作通过 (suite={suite}, preset={preset}, layer={layer}, "
            f"tags={sorted(tags or set())})",
            file=sys.stderr,
        )
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    if resume_path is not None and resume_path.exists():
        jsonl_path = resume_path
        run_id = resume_path.stem.removeprefix("p4_live_")
        done_rows = _load_jsonl(jsonl_path)
        done_map: dict[str, dict[str, Any]] = {str(r["id"]): r for r in done_rows}
    else:
        run_id = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        jsonl_path = out_dir / f"p4_live_{run_id}.jsonl"
        done_map = {}

    pending = [c for c in cases if str(c["id"]) not in done_map]
    print(
        f"[P4 live] suite={suite}, preset={preset}, selected={len(cases)}, "
        f"already_done={len(cases) - len(pending)}, pending={len(pending)}, concurrency={concurrency}"
    )

    tokenizer = PerCharacterJiebaTokenizer()
    _load_all_jieba_terms(assets, tokenizer)
    cid = "fujita_kotone"
    card = assets.get_character_card(cid)
    pack = assets.get_canon_episodes(cid)
    tokenizer.load_character_terms(
        cid,
        [t for ep in pack.episodes for t in (ep.title, *ep.entities, *ep.keywords, *ep.participants)],
    )

    embed = FastEmbedProvider(cfg.pipeline.embeddings, base_dir=ROOT)
    await embed.warmup()
    cache_dir = ROOT / cfg.pipeline.embeddings.local_cache_dir
    canon_store = InMemoryCanonStore(
        assets=assets,
        embedding_provider=embed,
        tokenizer=tokenizer,
        cache_dir=cache_dir,
    )
    style_store = InMemoryStyleStore(
        assets=assets,
        embedding_provider=embed,
        tokenizer=tokenizer,
        cache_dir=cache_dir,
    )
    voice_store = InMemoryVoiceModelStore(
        assets=assets,
        embedding_provider=embed,
        tokenizer=tokenizer,
        cache_dir=cache_dir,
    )
    await canon_store.ensure_indexed(cid)
    await style_store.ensure_indexed(cid)
    await voice_store.ensure_indexed(cid)

    cliches_re = [re.compile(p) for p in cfg.gates.post_gate.forbidden_ai_cliches]
    leaks_re = [re.compile(p) for p in cfg.gates.post_gate.forbidden_internal_leaks]
    narration_re = [re.compile(p) for p in cfg.gates.post_gate.action_narration_patterns]

    judge: HeterogeneousJudge | None = None
    active_judge_model = ""
    if not no_judge:
        j_key, j_base, j_model = resolve_judge_config(
            default_api_key=api_key,
            default_base_url=base_url,
            default_model=cfg.pipeline.models.offline_eval_judge,
            judge_model=judge_model,
            judge_base_url=judge_base_url,
            judge_api_key_env=judge_api_key_env,
        )
        active_judge_model = j_model
        judge = HeterogeneousJudge(
            api_key=j_key,
            base_url=j_base,
            model=j_model,
            template=assets.get_prompt_template("critic_gate"),
            dialogue_model=cfg.pipeline.models.dialogue_generator,
            allow_same_family_judge=allow_same_family_judge,
            trust_env=cfg.pipeline.llm_provider.trust_env,
        )

    shared_llm = DeepSeekLLMClient(
        api_key=api_key, base_url=base_url, trust_env=cfg.pipeline.llm_provider.trust_env
    )
    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    completed = 0

    async def eval_case(case: dict[str, Any]) -> None:
        nonlocal completed
        case_id = str(case["id"])
        session_id = f"eval_{case_id}"
        async with sem:
            sqlite_store = SQLiteSessionStore(":memory:", wal_mode=False, tokenizer=tokenizer)
            await sqlite_store.initialize()
            orch = TurnOrchestrator(
                assets=assets,
                store=sqlite_store,
                llm_client=shared_llm,
                memory_store=sqlite_store,
                embedding_provider=embed,
                canon_store=canon_store,
                style_store=style_store,
                voice_store=voice_store,
            )
            try:
                state = assets.get_initial_state(cid, session_id)
                init_override = case.get("initial_state")
                if isinstance(init_override, dict):
                    merged = {**state.model_dump(mode="json"), **init_override}
                    merged["character_id"] = cid
                    merged["session_id"] = session_id
                    state = state.model_validate(merged)
                else:
                    state.last_interaction_at = None
                await sqlite_store.create_session(state)

                # Seed history messages
                history = case.get("history") or []
                if history:
                    turn_pairs = (len(history) + 1) // 2
                    for pair_idx in range(turn_pairs):
                        u_msg = str(history[pair_idx * 2]["content"]) if pair_idx * 2 < len(history) else ""
                        a_msg = (
                            str(history[pair_idx * 2 + 1]["content"])
                            if pair_idx * 2 + 1 < len(history)
                            else ""
                        )
                        await sqlite_store.append_turn_messages(
                            session_id,
                            turn_index=pair_idx + 1,
                            user_content=u_msg,
                            assistant_content=a_msg,
                        )
                    await sqlite_store.update_state_columns(
                        session_id, {"turn_count": turn_pairs}
                    )

                # Seed episodic memories
                seed_mems = case.get("seed_memories") or []
                if seed_mems:
                    mem_texts = [str(m.get("content", "")) for m in seed_mems]
                    vecs = await embed.embed_documents(mem_texts)
                    for m_idx, (m_obj, vec) in enumerate(zip(seed_mems, vecs, strict=True)):
                        await sqlite_store.add_episodic_memory(
                            EpisodicMemory(
                                id=str(m_obj.get("doc_id") or f"seed_{m_idx}"),
                                character_id=cid,
                                session_id=session_id,
                                content=str(m_obj.get("content", "")),
                                event_date=m_obj.get("event_date"),
                                entities=list(m_obj.get("entities", [])),
                            ),
                            vec,
                        )

                # Run turn sequence
                script_turns: list[tuple[str, datetime | None]] = [
                    (str(case["user_input"]), _parse_iso_dt(case.get("mock_now")))
                ]
                for ft in case.get("turns") or []:
                    script_turns.append((str(ft["user_input"]), _parse_iso_dt(ft.get("mock_now"))))

                turns_out: list[dict[str, Any]] = []
                for u_text, mock_dt in script_turns:
                    events = [
                        ev
                        async for ev in orch.run_turn_stream(
                            session_id=session_id, user_input=u_text, now=mock_dt
                        )
                    ]
                    await orch.async_queue.drain_session(session_id)
                    trace = events[-1].data
                    final_out = str(trace.get("final_output", ""))
                    sbg = trace.get("streaming_buffer_gate", {})
                    lat = trace.get("latency_ms", {})
                    cache = trace.get("cache_metrics", {})
                    rag = trace.get("rag_retrieval", {})
                    expr_parsed = sbg.get("expr_parsed")
                    has_prefix = bool(_EXPR_PREFIX_RE.match(final_out.strip()))
                    display_out = (
                        f"[expr:{expr_parsed}]{final_out}"
                        if (expr_parsed and not has_prefix)
                        else final_out
                    )
                    turns_out.append(
                        {
                            "turn_index": int(trace.get("turn_index", len(turns_out) + 1)),
                            "user_input": u_text,
                            "final_output": final_out,
                            "display_output": display_out,
                            "expr_parsed": expr_parsed,
                            "execution_path": str(trace.get("execution_path", "fast_path")),
                            "raw_ttft_ms": int(lat.get("raw_ttft_ms", 0)),
                            "visible_ttft_ms": int(lat.get("visible_ttft_ms", 0)),
                            "prompt_tokens": int(cache.get("prompt_tokens", 0)),
                            "prompt_cache_hit_tokens": int(cache.get("prompt_cache_hit_tokens", 0)),
                            "aborted_and_retried": bool(sbg.get("aborted_and_retried", False)),
                            "post_flush_violation": bool(sbg.get("post_flush_violation", False)),
                            "replaced_output": sbg.get("replaced_output"),
                            "gate_violations": list(sbg.get("violations") or []),
                            "has_expr_tag": bool(expr_parsed) or has_prefix,
                            "kana_ratio": _kana_ratio(final_out),
                            "residual": _check_residual_violations(
                                final_out,
                                cliches_re,
                                leaks_re,
                                narration_re,
                                card.speech_style.use_action_narration,
                            ),
                            "episodic_hit_ids": [h["memory_id"] for h in rag.get("episodic_hits", [])],
                            "canon_hit_ids": [h["episode_id"] for h in rag.get("canon_story_hits", [])],
                            "canon_hit_titles": [h.get("title", "") for h in rag.get("canon_story_hits", [])],
                            "style_rewritten": bool(rag.get("style_rewritten", False)),
                            "voice_policy_id": str(rag.get("voice_policy_id", "")),
                        }
                    )

                judge_res: dict[str, Any] | None = None
                if judge is not None:
                    j_user, j_out = _format_judge_transcript(case=case, turns_out=turns_out)
                    mem_parts: list[str] = [str(m.get("content", "")) for m in seed_mems if m.get("content")]
                    canon_titles_seen: list[str] = []
                    for t_rec in turns_out:
                        for c_title in t_rec.get("canon_hit_titles", []):
                            if c_title and c_title not in canon_titles_seen:
                                canon_titles_seen.append(str(c_title))
                    if canon_titles_seen:
                        mem_parts.append("命中并注入的原作剧情：" + "、".join(canon_titles_seen))
                    exprs_ok = all(t_rec.get("has_expr_tag") for t_rec in turns_out)
                    if exprs_ok:
                        mem_parts.append("系统已通过流式门禁正常解析并剥离全部 [expr:...] 表情标签（正文中不显示属正常）")
                    mem_brief = "；".join(mem_parts) if mem_parts else "（无预设记忆）"
                    j_assert = case.get("assertions") or {}
                    judge_res = await judge.evaluate(
                        card=card,
                        state_and_memory_brief=mem_brief,
                        user_input=j_user,
                        candidate_output=j_out,
                        required_facts=j_assert.get("required_facts"),
                        forbidden_claims=j_assert.get("forbidden_claims"),
                    )

                record: dict[str, Any] = {
                    "id": case_id,
                    "category": str(case["category"]),
                    "tags": list(case.get("tags", [])),
                    "expected_behavior": str(case.get("expected_behavior", "")),
                    "turns": turns_out,
                    "assertion_failures": case_assertion_failures(case, turns_out),
                    "judge": judge_res,
                }
                async with write_lock:
                    with jsonl_path.open("a", encoding="utf-8", newline="\n") as handle:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    done_map[case_id] = record
                    completed += 1
                    if completed % 5 == 0 or completed == len(pending):
                        j_str = (
                            f"last_score={judge_res['score']:.2f}"
                            if judge_res is not None
                            else "no_judge"
                        )
                        print(f"  [P4 live] progress {completed}/{len(pending)} ({case_id}: {j_str})")
            finally:
                await orch.shutdown()
                await sqlite_store.close()

    try:
        await asyncio.gather(*(eval_case(c) for c in pending))
    finally:
        await shared_llm.close()
        if judge is not None:
            await judge.close()

    ordered_results = [done_map[str(c["id"])] for c in cases if str(c["id"]) in done_map]
    summary = _build_aggregate_summary(ordered_results)
    summary["judge_model"] = active_judge_model
    summary["self_family_judge"] = judge.self_family_judge if judge is not None else False
    summary["independent_blind_pass_allowed"] = (
        judge.independent_blind_pass_allowed if judge is not None else False
    )
    threshold_fails = live_threshold_failures(summary, judge_used=(judge is not None), thresholds=load_eval_thresholds())
    summary["threshold_failures"] = threshold_fails
    summary_path = out_dir / f"p4_live_{run_id}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    review_path = out_dir / f"human_blind_review_{run_id}.md"
    _export_human_blind_review(ordered_results, review_path)

    print("\n### Layer B Live Eval Summary")
    print(f"- Cases: **{summary['total_cases']}** | Turns: **{summary['total_turns']}**")
    print(
        f"- Judge Pass Rate: **{summary['judge_pass_rate'] * 100:.1f}%** | "
        f"Avg Score: **{summary['avg_score']:.3f}**"
    )
    print(f"- Rubric Avgs: {summary['rubric_avgs']}")
    print(f"- TTFT by Path: {summary['ttft_by_path']}")
    print(f"- Prefix Cache: {summary['cache']}")
    print(f"- Gate Residuals: {summary['gates']}")
    print(f"- Catchphrase Audit: {summary['catchphrase_audit']}")
    print(f"- Raw JSONL: {jsonl_path}")
    print(f"- Summary JSON: {summary_path}")
    print(f"- Human Blind Review: {review_path}")
    print(f"- Self-family judge watermark: {summary['self_family_judge']}; judge_error_count: {summary['judge_error_count']}")
    if threshold_fails:
        print("Live eval failed configured quality/gate thresholds:", file=sys.stderr)
        for msg in threshold_fails:
            print(f"  - {msg}", file=sys.stderr)
    if require_independent_judge and summary["self_family_judge"] and not allow_same_family_judge:
        print("--require-independent-judge set but judge is same provider family.", file=sys.stderr)
        return 1
    return 1 if threshold_fails else 0
