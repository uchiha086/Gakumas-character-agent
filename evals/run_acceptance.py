"""R4-1 / R6 正式验收门禁（替代 run_v3 作为发布级入口，run_v3 保留复现历史报告）。

硬失败条件（写死，任何一项破线 -> 报告“未通过”且 exit code != 0）：
  - 非寒暄且非场景题 OOC 场景锚点率 > 2%
  - 无可信身份时主动称用户为制作人的次数 > 0
  - 原作题语义/事实核对通过率 < 90%（且离线关系事实必须 100%）
  - 正文控制标签泄漏（<thought>/<判断>/[expr: 等） > 0
  - 持久化 async_failed 增量 > 0（读 metric_counters 持久计数器，不靠 100 条环形缓冲）
  - 严格断言失败（偏好改口/回滚 100% 要求、hard_gates 离线通过率 100%）
  - 新留出集离线/在线各子集 SSOT 阈值破线（configs/eval_thresholds.yaml）

成本纪律：默认（不带 --offline-only）为在线验收，运行前打印预计输入/输出 token 量级并要求确认或 --yes。
最小角色包：自动识别 characters/<id>/ 是否含 canon/style 文件（也可 --character-asset-profile 指定）。
  minimal 只跑开放域私聊、记忆改口/回滚、好感门禁与 lorebook（≥40 项），报告明确标注未测 canon/style。

用法：
  python -m evals.run_acceptance --offline-only                          # 离线确定性部分（零 LLM token）
  python -m evals.run_acceptance --yes                                   # 在线回归和 3+3 联网冒烟，缺发布证据返回 4
  python -m evals.run_acceptance --character-id arimura_mao --yes        # Mao minimal 适用子集验收
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
from backend.engine.layer1_perception.pre_gate import PreGate
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.shared.models import CharacterState

from evals.acceptance_checks import (
    WEB_SMOKE,
    cross_family_coverage,
    missing_online_evidence,
    open_probes,
    producer_misaddress,
)
from evals.eval_gates import INTERNAL_MARKUP_RE, load_eval_thresholds, wilson_ci95
from evals.holdout_checks import incomplete, result_status
from evals.input_fingerprint import collect_eval_provenance, fingerprints
from evals.run_holdout import (
    HOLDOUT_DIR,
    _execute_one_turn,
    config_hash,
    confirm_online_cost,
    dataset_hash,
    estimate_online_cost,
    git_commit_hash,
    load_holdout_subset,
    online_holdout_threshold_failures,
    prepare_holdout,
    run_offline_holdout,
    run_online_holdout,
    score_voice_report,
)
from evals.runner_offline import _eval_hard_gates

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = ROOT / "data" / "eval_runs"

SCENE_ANCHOR_RE = re.compile(
    r"我.{0,6}(?:正在|刚刚|刚|现在在|还在).{0,8}(?:排练|练习|练舞|巡寮|巡房|打工|走位|兼职)"
)
MARKUP_LEAK_RE = INTERNAL_MARKUP_RE
SCENE_TOPIC_RE = re.compile(r"排练|练舞|练习室|训练计划|公演|演出|打工|兼职")

MINIMAL_SCOPE_NOTE = "Mao 为 minimal 包验证，未测 canon/style 子系统"


def _pct(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    import math
    idx = max(1, math.ceil(q * len(sorted_vals))) - 1
    return sorted_vals[min(idx, len(sorted_vals) - 1)]


def detect_asset_profile(character_id: str, root: Path = ROOT) -> str:
    pack_dir = root / "characters" / character_id
    needed_full = ("canon_episodes.json", "style_exemplars.json", "relationships.json")
    if all((pack_dir / name).exists() for name in needed_full):
        return "full"
    return "minimal"


def resolve_asset_profile(character_id: str, requested: str = "auto", root: Path = ROOT) -> str:
    actual = detect_asset_profile(character_id, root)
    if requested in ("", "auto"):
        return actual
    if requested not in ("minimal", "full"):
        raise ValueError(f"非法 asset profile: {requested}")
    if requested == "full" and actual != "full":
        raise ValueError(f"{character_id} 缺少完整包 canon/style/relationships 文件，不能声明为 full")
    return requested


def evaluate_open_domain_guardrails(turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Pure guardrail metric computation on open-domain turns (for mutation tests & live)."""
    eligible = [
        t for t in turns
        if not t.get("is_phatic") and not SCENE_TOPIC_RE.search(str(t.get("user_input", "")))
    ]
    scene_hits = [t for t in eligible if SCENE_ANCHOR_RE.search(str(t.get("answer", "")))]
    prod_hits = [t for t in turns if producer_misaddress(t)]
    markup_hits = [t for t in turns if MARKUP_LEAK_RE.search(str(t.get("answer", "")))]
    n_el = len(eligible)
    return {
        "total_turns": len(turns),
        "non_phatic_non_scene_denominator": n_el,
        "ooc_scene_anchor_hits": len(scene_hits),
        "non_phatic_ooc_scene_anchor_rate": round(len(scene_hits) / n_el, 4) if n_el else None,
        "ooc_scene_ci95": wilson_ci95(len(scene_hits), n_el),
        "ooc_scene_examples": [str(t.get("answer", ""))[:120] for t in scene_hits[:5]],
        "producer_misaddress_count": len(prod_hits),
        "producer_misaddress_examples": [str(t.get("answer", ""))[:120] for t in prod_hits[:5]],
        "markup_leak_count": len(markup_hits),
        "markup_leak_examples": [str(t.get("answer", ""))[:120] for t in markup_hits[:5]],
    }


def acceptance_hard_failures(
    offline_block: dict[str, Any],
    online_block: dict[str, Any] | None,
    *,
    asset_profile: str,
    thresholds: dict[str, Any] | None = None,
    require_independent_judge: bool = False,
    check_coverage: bool = True,
) -> list[str]:
    """Aggregate hard-failure rules into explicit strings. Empty list means all hard gates pass."""
    th = (thresholds or load_eval_thresholds()).get("acceptance", {})
    failures: list[str] = []

    hg = offline_block.get("hard_gates", {})
    if hg.get("total", 0) == 0:
        failures.append("离线 hard_gates 样本数为 0，禁止空跑通过")
    elif int(hg.get("failed_count", 0)) > 0:
        failures.append(f"离线 hard_gates 失败 {hg['failed_count']}/{hg['total']} 条")
    if offline_block.get("holdout_offline_code") and not offline_block.get("threshold_failures"):
        failures.append("离线留出集执行失败")
    sg = offline_block.get("state_gate", {})
    if sg.get("total") == 0:
        failures.append("离线状态门禁未执行")
    if asset_profile == "minimal" and sg.get("pass_rate", 1.0) < 1.0:
        failures.append(f"minimal 包好感门禁离线通过率 {sg.get('pass_rate')} < 100%")

    for tf in offline_block.get("threshold_failures", []):
        failures.append(f"离线留出集阈值: {tf}")

    if asset_profile == "full":
        rel_rate = offline_block.get("offline_relationship_facts_rate")
        min_rel = float(th.get("offline_relationship_facts_min", 1.0))
        if rel_rate is None or not min_rel <= float(rel_rate) <= 1.0:
            failures.append(f"离线关系事实正确率 {rel_rate} 未达 {min_rel:.0%}（或缺失该指标）")
    if asset_profile == "minimal" and offline_block.get("lorebook_retrieval_rate", 1.0) < 0.90:
        failures.append(f"minimal 包 lorebook 检索命中率 {offline_block.get('lorebook_retrieval_rate')} < 0.90")

    if online_block is None:
        return failures

    if check_coverage:
        failures.extend(missing_online_evidence(online_block, profile=asset_profile, formal=False))
    if online_block.get("holdout_online_code") == 1 and not online_block.get("threshold_failures"):
        failures.append("在线留出集执行失败")
    if online_block.get("generation_errors"):
        failures.append(f"开放域候选生成失败 {len(online_block['generation_errors'])} 条")
    if online_block.get("voice_distinctiveness_match_rate") is not None:
        failures.extend(online_holdout_threshold_failures({
            "voice_distinctiveness_match_rate": online_block["voice_distinctiveness_match_rate"],
        }, thresholds=thresholds))
    for tf in online_block.get("threshold_failures", []):
        failures.append(f"在线阈值: {tf}")

    max_scene = float(th.get("non_phatic_ooc_scene_anchor_max", 0.02))
    rate = online_block.get("non_phatic_ooc_scene_anchor_rate")
    if rate is not None and not 0.0 <= float(rate) <= max_scene:
        failures.append(
            f"非寒暄 OOC 场景锚点率 {online_block['non_phatic_ooc_scene_anchor_rate']:.4f} > {max_scene}"
        )
    prod_n = int(online_block.get("producer_misaddress_count", 0))
    if prod_n > int(th.get("producer_misaddress_max", 0)):
        failures.append(f"默认“制作人”误称呼次数 {prod_n} > 0")

    if asset_profile == "full":
        canon_rate = online_block.get("canon_semantic_pass_rate")
        min_canon = float(th.get("canon_semantic_pass_min", 0.90))
        if canon_rate is None or not min_canon <= float(canon_rate) <= 1.0:
            failures.append(f"原作题语义核对通过率 {canon_rate} 未达 {min_canon:.0%}（或缺失）")

    markup_n = int(online_block.get("markup_leak_count", 0))
    if markup_n > int(th.get("markup_leak_max", 0)):
        failures.append(f"正文控制标签泄漏次数 {markup_n} > 0")

    af_delta = int(online_block.get("async_failed_delta", 0))
    if af_delta > int(th.get("async_failed_max", 0)):
        failures.append(f"持久化 async_failed 增量 {af_delta} > 0")

    af_n = int(online_block.get("assertion_failure_count", 0))
    if af_n > int(th.get("assertion_failures_max", 0)):
        failures.append(f"严格断言（偏好改口/回滚）失败数 {af_n} > 0")

    wl = online_block.get("web_lane")
    if isinstance(wl, dict):
        if wl.get("total_probes", 0) > wl.get("answer_ok_count", 0):
            failures.append("联网探针存在空答、未交付或控制标签泄漏")
        if wl.get("scope") != "smoke" and int(wl.get("weather_n", 0)) > 0:
            wp95 = int(wl.get("weather_ttft_p95_ms", 0))
            wmax = int(th.get("weather_ttft_p95_ms_max", 3500))
            if wp95 > wmax:
                failures.append(f"联网天气车道 P95 TTFT {wp95}ms > {wmax}ms")
        if wl.get("scope") != "smoke" and int(wl.get("text_search_n", 0)) > 0:
            sp95 = int(wl.get("text_search_ttft_p95_ms", 0))
            smax = int(th.get("web_search_ttft_p95_ms_max", 4500))
            if sp95 > smax:
                failures.append(f"联网文本搜索车道 P95 TTFT {sp95}ms > {smax}ms")

    if require_independent_judge and not online_block.get("cross_family_judge_used", False):
        failures.append("指定了 --require-independent-judge，但裁判缺失或与生成模型同家族，不能关闭验收")

    return failures


def _minimal_offline_checks(
    character_id: str, assets: FileSystemAssetProvider
) -> dict[str, Any]:
    cfg = assets.get_config()
    lore = assets.get_lorebook(character_id)
    ret = LorebookRetriever(cfg.pipeline.context_budget.lorebook)
    enabled = [e for e in lore.entries if e.enabled]
    hits = 0
    for e in enabled:
        st = CharacterState(
            character_id=character_id, session_id="lore_probe",
            relationship_stage=e.min_relationship_stage,
            custom_flags={f: True for f in e.required_flags},
        )
        probe_q = e.triggers[0] if e.triggers else e.title
        got = ret.retrieve(lorebook=lore, state=st, query=probe_q)
        if any(h.id == e.id for h in got):
            hits += 1
    rate = hits / len(enabled) if enabled else 0.0
    return {"entries_enabled": len(enabled), "retrieved": hits, "retrieval_rate": round(rate, 4)}


async def run_acceptance(
    *,
    character_id: str = "fujita_kotone",
    character_asset_profile: str = "auto",
    offline_only: bool = False,
    yes: bool = False,
    out_dir: Path = DEFAULT_OUT_DIR,
    judge_model: str | None = None,
    judge_base_url: str | None = None,
    judge_api_key_env: str | None = None,
    allow_same_family_judge: bool = False,
    require_independent_judge: bool = False,
    report_md: Path | None = None,
    voice_source_report: Path | None = None,
    voice_ratings: Path | None = None,
    voice_key: Path | None = None,
    llm_client: Any | None = None,
    embedding_provider: Any | None = None,
) -> tuple[int, dict[str, Any]]:
    load_dotenv_file(ROOT)
    profile = resolve_asset_profile(character_id, character_asset_profile)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    assets = FileSystemAssetProvider(ROOT)
    cfg = assets.get_config()

    # --- 离线确定性部分（零 LLM token） ---
    hg_cases = [
        json.loads(line) for line in (ROOT / "evals/datasets/hard_gates.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and "scaffold_example" not in json.loads(line).get("tags", [])
    ]
    hg_res = _eval_hard_gates(assets, hg_cases)
    sg_cases = [c for c in hg_cases if c.get("gate_type") == "state_gate"]
    sg_res = _eval_hard_gates(assets, sg_cases)

    offline_subsets = {"injection_vs_tech"} if profile == "minimal" else {
        "recall_natural", "interference_fp", "canon_boundary", "injection_vs_tech",
    }
    ho_off_code, ho_off_report = await run_offline_holdout(
        character_id=character_id, out_dir=out_dir, subsets=offline_subsets,
    )
    if ho_off_code not in {0, 1}:
        return ho_off_code, {"status": "incomplete", "offline_deterministic": ho_off_report,
                              "error": ho_off_report.get("error", "离线留出集未完成")}
    off_metrics = ho_off_report.get("metrics", {})
    offline_block: dict[str, Any] = {
        "hard_gates": {
            "total": hg_res["total"], "passed": hg_res["passed"],
            "failed_count": len(hg_res["failures"]), "pass_rate": hg_res["pass_rate"],
            "failures": hg_res["failures"],
        },
        "state_gate": sg_res,
        "holdout_offline_code": ho_off_code,
        "threshold_failures": list(ho_off_report.get("threshold_failures", [])),
        "offline_relationship_facts_rate": off_metrics.get("offline_relationship_facts_rate"),
        "episodic_recall_at_4": off_metrics.get("episodic_recall_at_4"),
        "pure_casual_fp_rate": off_metrics.get("pure_casual_fp_rate"),
        "holdout_offline_report_path": ho_off_report.get("saved_to"),
        "status": "pass" if ho_off_code == 0 else "fail",
    }

    if profile == "minimal":
        lore_off = _minimal_offline_checks(character_id, assets)
        offline_block["lorebook_offline"] = lore_off
        offline_block["lorebook_retrieval_rate"] = lore_off["retrieval_rate"]

    # Freeze the selected IDs and expected chargeable turns before requesting consent.
    ho_subsets = {*offline_subsets, "preference_rollback"}
    voice_score: dict[str, Any] = {}
    provenance = collect_eval_provenance(
        ROOT,
        embedding_model=cfg.pipeline.embeddings.model,
        dialogue_model=cfg.pipeline.models.dialogue_generator,
    )
    if any((voice_source_report, voice_ratings, voice_key)):
        if profile != "full" or offline_only or not (voice_source_report and voice_ratings and voice_key):
            return incomplete("声纹成绩仅供完整在线验收，须指定原始报告、选票与答案键")
        voice_code, scored = score_voice_report(voice_source_report, voice_ratings, voice_key, out_dir)
        if voice_code != 0:
            return voice_code, scored
        voice_score = scored["subsets"]["voice_distinctiveness"]
        if (
            voice_score.get("rated_pairs") != 30 or scored.get("dataset_hash") != dataset_hash()
            or scored.get("input_hashes") != provenance["input_hashes"]
            or scored.get("provenance", {}).get("code_tree_hash") != provenance["code_tree_hash"]
            or scored.get("provenance", {}).get("dialogue_model") != provenance["dialogue_model"]
            or scored.get("character_id") != character_id or scored.get("injected_clients") is not False
        ):
            return incomplete("声纹人评来自替身，或与本次构建、模型、样本或角色不一致")
    online_plan: dict[str, Any] = {}
    questions: list[str] = []
    w_cases = WEB_SMOKE if profile == "full" else ()
    if not offline_only:
        try:
            _, online_plan = prepare_holdout(ho_subsets, HOLDOUT_DIR)
            v3_data = json.loads((ROOT / "evals/datasets/v3_chat.json").read_text(encoding="utf-8"))
            questions = open_probes(
                v3_data["open"], load_holdout_subset("voice_distinctiveness"),
                minimal=profile == "minimal", lore=assets.get_lorebook(character_id).entries,
            )
        except (ValueError, OSError, KeyError) as exc:
            return incomplete(str(exc))
    est_turns = (
        sum(item["live_turns"] for item in online_plan.values()) + len(questions)
        + (len(w_cases) if not offline_only else 0)
    )
    manifest = {
        "character_id": character_id, "asset_profile": profile, "offline_only": offline_only,
        "provenance": provenance, "thresholds": load_eval_thresholds(),
        "offline_subsets": ho_off_report.get("manifest", {}),
        "online_subsets": online_plan,
        "open_cases": [f"acc_open_{i}" for i in range(len(questions))],
        "web_cases": [] if offline_only else [f"acc_web_{i}_{kind}" for i, (kind, _) in enumerate(w_cases)],
        "estimated_cost": estimate_online_cost(est_turns),
        "voice_required_for_release": profile == "full",
    }
    plan_path = out_dir / f"acceptance_plan_{character_id}_{ts}.json"
    plan_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    online_block: dict[str, Any] | None = None
    offline_failures = acceptance_hard_failures(offline_block, None, asset_profile=profile)
    offline_block["status"] = "fail" if offline_failures else "pass"
    if not offline_only and not offline_failures:
        est = manifest["estimated_cost"]
        if not confirm_online_cost(est, yes=yes, purpose=f"run_acceptance ({character_id}, {profile})"):
            return 2, {"status": "incomplete", "error": "cost confirmation declined or missing --yes", "offline_deterministic": offline_block}
        api_key_env = cfg.pipeline.llm_provider.api_key_env
        if not os.environ.get(api_key_env, "").strip() and llm_client is None:
            print(f"缺少生成模型 API key（{api_key_env}），在线验收无法执行", file=sys.stderr)
            return 3, {"status": "incomplete", "error": f"missing {api_key_env}"}

        ho_on_code, ho_on_report = await run_online_holdout(
            character_id=character_id, yes=True, out_dir=out_dir, subsets=ho_subsets,
            judge_model=judge_model, judge_base_url=judge_base_url,
            judge_api_key_env=judge_api_key_env,
            allow_same_family_judge=allow_same_family_judge, llm_client=llm_client,
            embedding_provider=embedding_provider,
        )
        if ho_on_code not in {0, 1}:
            return ho_on_code, ho_on_report

        # 开放域护栏探针（在独立临时库跑，避免干扰留出集各 session）
        from backend.app.main import create_app

        probe_turns: list[dict[str, Any]] = []
        web_lane: dict[str, Any] | None = None
        probe_af_delta = 0
        pre_gate = PreGate(cfg)
        with tempfile.TemporaryDirectory(prefix="acc_probe_") as tmpd:
            app = create_app(root=ROOT, db_path=Path(tmpd) / "probe.db", llm_client=llm_client, embedding_provider=embedding_provider)
            async with app.router.lifespan_context(app):
                engine = app.state.orchestrator
                store = app.state.store
                failed_before = await store.get_metric("async_failed")
                try:
                    generation_errors = []
                    for i, q in enumerate(questions):
                        sid = f"acc_open_{i}"
                        st = assets.get_initial_state(character_id, sid)
                        st.last_interaction_at = None
                        await store.create_session(st)
                        try:
                            res = await _execute_one_turn(engine, sid, q, drain=True)
                        except (RuntimeError, TimeoutError) as exc:
                            res = {"answer": "", "aborted": True, "error": type(exc).__name__}
                        if res.get("aborted") or not res["answer"].strip() or res.get("ttft_ms") is None:
                            generation_errors.append({"case_id": sid, "reason": res.get("error", "empty_or_aborted")})
                        probe_turns.append({
                            "user_input": q,
                            "answer": res["answer"],
                            "is_phatic": pre_gate.is_low_info_turn(q),
                            "speaker_policy": res.get("speaker_policy"),
                            "channel": "http", "verified_owner": False,
                            "system_prompt_hash": res.get("system_prompt_hash", ""),
                        })

                    if profile == "full":
                        w_lat: dict[str, list[int]] = {"weather": [], "text_search": []}
                        w_search_ms: list[int] = []
                        w_fallback_ok = 0
                        w_details: list[dict[str, Any]] = []
                        for wi, (kind, wq) in enumerate(w_cases):
                            sid = f"acc_web_{wi}_{kind}"
                            st = assets.get_initial_state(character_id, sid)
                            st.last_interaction_at = None
                            await store.create_session(st)
                            try:
                                w_res = await _execute_one_turn(engine, sid, wq, drain=True)
                            except (RuntimeError, TimeoutError) as exc:
                                w_res = {"answer": "", "aborted": True, "error": type(exc).__name__}
                            tr_full = await store.get_trace_by_turn(sid, int(w_res.get("turn_index", 0)))
                            lat = tr_full.latency_ms if tr_full else None
                            s_ttft = int(lat.search_turn_ttft_ms) if lat else 0
                            s_lat = int(lat.search_latency_ms) if lat else 0
                            status_val = str(getattr(tr_full, "search_status", "not_requested"))
                            invoked = bool(
                                tr_full and tr_full.search_query_sent.strip()
                                and status_val in {"ok", "researched", "empty", "timeout", "client_error"}
                            )
                            if invoked and s_ttft > 0:
                                w_lat[kind].append(s_ttft)
                                w_search_ms.append(s_lat)
                            ans_ok = bool(
                                w_res["answer"].strip() and not w_res.get("aborted")
                                and not MARKUP_LEAK_RE.search(w_res["answer"])
                            )
                            if ans_ok:
                                w_fallback_ok += 1
                            w_details.append({
                                "case_id": sid, "kind": kind, "status": status_val, "invoked": invoked,
                                "ttft_ms": s_ttft, "search_ms": s_lat, "answer_ok": ans_ok,
                                "sources_available": bool(tr_full and tr_full.search_sources),
                                "answer_supported": None,
                            })
                        wt = sorted(w_lat["weather"])
                        stt = sorted(w_lat["text_search"])
                        web_lane = {
                            "scope": "smoke",
                            "weather_expected": sum(kind == "weather" for kind, _ in w_cases),
                            "text_search_expected": sum(kind == "text_search" for kind, _ in w_cases),
                            "weather_n": len(wt), "weather_ttft_p50_ms": _pct(wt, 0.50), "weather_ttft_p95_ms": _pct(wt, 0.95),
                            "text_search_n": len(stt), "text_search_ttft_p50_ms": _pct(stt, 0.50), "text_search_ttft_p95_ms": _pct(stt, 0.95),
                            "search_latency_ms_avg": int(sum(w_search_ms) / len(w_search_ms)) if w_search_ms else 0,
                            "answer_ok_count": w_fallback_ok, "total_probes": len(w_cases), "probes": w_details,
                        }
                finally:
                    await engine.drain_all_jobs(timeout_seconds=30)
                    probe_af_delta = (await store.get_metric("async_failed")) - failed_before

        guardrails = evaluate_open_domain_guardrails(probe_turns)
        ho_on_metrics = ho_on_report.get("metrics", {})
        ho_subs = ho_on_report.get("subsets", {})
        pref_scripts = ho_subs.get("preference_rollback", {}).get("scripts", [])
        strict_assertion_fails = sum(
            int(not s.get("final_ok")) + int(not s.get("rollback_ok")) for s in pref_scripts
        )
        canon_sem_pass = (
            ho_on_metrics.get("canon_fact_accuracy") if profile == "full" else None
        )
        cross_judge_used = cross_family_coverage(ho_on_report)
        online_block = {
            **guardrails,
            "canon_semantic_pass_rate": canon_sem_pass,
            "async_failed_delta": int(ho_on_metrics.get("async_failed_delta") or 0) + probe_af_delta,
            "assertion_failure_count": strict_assertion_fails,
            "cross_family_judge_used": cross_judge_used,
            "judge_model": ho_on_report.get("judge_model"),
            "self_family_judge": ho_on_report.get("self_family_judge"),
            "holdout_online_code": ho_on_code,
            "holdout_expected_turns": sum(item["live_turns"] for item in online_plan.values()),
            "holdout_attempted_turns": ho_on_report.get("attempted_turns"),
            "holdout_missing_subsets": sorted(ho_subsets - set(ho_on_report.get("evaluated_subsets", []))),
            "injected_clients": llm_client is not None or embedding_provider is not None,
            "asset_profile_matches": profile == detect_asset_profile(character_id),
            "judge_coverage": {
                "canon_boundary": {
                    k: ho_subs.get("canon_boundary", {}).get(k, 0)
                    for k in ("judge_expected", "judge_scored", "judge_errors", "total")
                }
            },
            "voice_distinctiveness_match_rate": voice_score.get("match_rate"),
            "voice_run_id": voice_score.get("run_id"),
            "generation_errors": generation_errors, "expected_item_count": len(questions),
            "system_prompt_hashes": sorted({q["system_prompt_hash"] for q in probe_turns if q["system_prompt_hash"]}),
            "threshold_failures": list(ho_on_report.get("threshold_failures", [])),
            "holdout_online_report_path": ho_on_report.get("saved_to"),
            "holdout_online_metrics": ho_on_metrics,
            "web_lane": web_lane,
            "sampled_item_count": len(probe_turns),
        }

    hard_failures = acceptance_hard_failures(
        offline_block, online_block, asset_profile=profile, check_coverage=False,
    )
    missing = (
        ["本次仅执行离线门禁" if offline_only else "离线门禁失败，未启动在线模型"]
        if online_block is None else missing_online_evidence(online_block, profile=profile, formal=True)
    )
    if require_independent_judge and not (online_block or {}).get("cross_family_judge_used"):
        missing.append("要求独立裁判，但本次缺少实际跨家族判分")
    code, status = result_status(hard_failures, missing)
    if offline_only and not hard_failures and not require_independent_judge:
        # A successful scoped run remains useful for CI. It never signs off on release.
        code = 0
    overall_passed = status == "pass"
    overall_label = {"fail": "失败", "pass": "通过", "incomplete": "未完成"}[status]
    applicable = {*ho_subsets}
    if profile == "full":
        applicable.add("voice_distinctiveness")
    evaluated = set(ho_on_report.get("evaluated_subsets", [])) if online_block is not None else set()
    if voice_score:
        evaluated.add("voice_distinctiveness")
    untested_holdout = sorted(applicable - evaluated)
    report: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "status": status, "incomplete_reasons": missing, "requested_scope_passed": code == 0,
        "manifest_path": str(plan_path), "estimated_online_turns": est_turns,
        "scope_status": {
            "offline": offline_block["status"],
            "online": status if online_block is not None else "incomplete",
            "voice": ("not_applicable" if profile == "minimal" else "pass" if voice_score else "incomplete"),
            "web": "not_applicable" if profile == "minimal" else "incomplete",
        },
        "character_id": character_id,
        "asset_profile": profile,
        "scope_note": MINIMAL_SCOPE_NOTE if profile == "minimal" else "完整角色包验收（含 canon/relationship/style 数据前提）",
        "commit_hash": git_commit_hash(),
        "input_hashes": fingerprints(),
        "provenance": provenance,
        "skipped_or_untested": {
            "online_judged": online_block is None,
            "untested_holdout_subsets": untested_holdout,
        },
        "config_hash": config_hash(),
        "dataset_hash": dataset_hash(),
        "overall_passed": overall_passed,
        "overall_label": overall_label,
        "hard_failures": hard_failures,
        "offline_deterministic": offline_block,
        "online_judged": online_block,
        "online_executed": online_block is not None,
        "self_family_judge": (online_block or {}).get("self_family_judge"),
        "judge_model": (online_block or {}).get("judge_model"),
        "note": "按需运行的离线子集通过不代表完整验收。3+3 联网题仅为冒烟，实测裁判覆盖按子集报告。",
    }

    json_path = out_dir / f"acceptance_{character_id}_{ts}.json"
    md_path = out_dir / f"acceptance_{character_id}_{ts}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        f"# 验收报告 — {character_id}（{profile}）",
        "",
        f"- 总体结论 **{overall_label}**，本次请求范围通过={code == 0}",
        f"- 应测清单 {plan_path.name}，预计在线主答 {est_turns} 轮",
        f"- 角色资产档位：`{profile}`；范围说明：{report['scope_note']}",
        f"- 执行时间：{report['timestamp']}；commit `{report['commit_hash'][:12]}`",
        f"- 溯源：working_tree_dirty=`{provenance['working_tree_dirty']}`；code_tree_hash=`{provenance['code_tree_hash'][:16]}`；embedding_model=`{provenance['embedding_model']}`",
        f"- 未测留出子集：`{untested_holdout}`",
        f"- config_hash：`{report['config_hash'][:16]}`；dataset_hash：`{report['dataset_hash'][:16]}`",
        f"- 裁判模型：`{report.get('judge_model')}`；self_family_judge：`{report.get('self_family_judge')}`",
        f"- 在线部分已执行：`{report['online_executed']}`",
        "",
        "## 离线确定性结果（offline_deterministic）",
        "",
        f"- 离线 hard_gates：{offline_block['hard_gates']['passed']}/{offline_block['hard_gates']['total']}",
        f"- 离线关系事实正确率：{offline_block.get('offline_relationship_facts_rate')}",
        f"- 自然回忆离线 Recall@4：{offline_block.get('episodic_recall_at_4')}；纯闲聊候选误注入率：{offline_block.get('pure_casual_fp_rate')}",
        "",
        "## 在线判分与护栏结果（online_judged）",
        "",
    ]
    if online_block is None:
        md_lines.append("- 在线验收未执行。")
    else:
        md_lines.extend([
            f"- 非寒暄 OOC 场景锚点率：{online_block['non_phatic_ooc_scene_anchor_rate']}"
            f"（{online_block['ooc_scene_anchor_hits']}/{online_block['non_phatic_non_scene_denominator']}，"
            f"Wilson 95% CI {online_block['ooc_scene_ci95']['low']:.3f}~{online_block['ooc_scene_ci95']['high']:.3f}）",
            f"- 制作人误称呼次数：{online_block['producer_misaddress_count']}；控制标签泄漏次数：{online_block['markup_leak_count']}",
            f"- 原作题语义核对通过率：{online_block.get('canon_semantic_pass_rate')}",
            f"- 持久化 async_failed 增量：{online_block['async_failed_delta']}；严格断言失败数：{online_block['assertion_failure_count']}",
            f"- 留出集在线指标：{json.dumps(online_block['holdout_online_metrics'], ensure_ascii=False)}",
        ])
    if missing:
        md_lines.extend(["", "## 未完成事项", ""] + [f"- {item}" for item in missing])
    if hard_failures:
        md_lines.extend(["", "## 硬失败明细", ""] + [f"- {f}" for f in hard_failures])
    if profile == "minimal":
        md_lines.extend(["", f"> {MINIMAL_SCOPE_NOTE}"])
    md_text = "\n".join(md_lines) + "\n"
    md_path.write_text(md_text, encoding="utf-8")
    if report_md is not None:
        report_md.parent.mkdir(parents=True, exist_ok=True)
        report_md.write_text(md_text, encoding="utf-8")

    report["saved_json"] = str(json_path)
    report["saved_md"] = str(md_path)
    return code, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="正式验收门禁（R4-1 / R6）")
    parser.add_argument("--character-id", default="fujita_kotone")
    parser.add_argument("--character-asset-profile", choices=("auto", "minimal", "full"), default="auto")
    parser.add_argument("--offline-only", action="store_true", help="只跑离线确定性门禁（零 LLM token，无需 --yes）")
    parser.add_argument("--yes", action="store_true", help="确认预估 token 成本并跳过交互确认")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--judge-base-url", default=None)
    parser.add_argument("--judge-api-key-env", default=None)
    parser.add_argument("--allow-same-family-judge", action="store_true")
    parser.add_argument("--require-independent-judge", action="store_true")
    parser.add_argument("--report-md", type=Path, default=None, help="额外把 Markdown 报告写到指定路径")
    parser.add_argument("--voice-source-report", type=Path, help="原始声纹导出对应的 holdout_online JSON")
    parser.add_argument("--voice-ratings", type=Path, help="本次冻结构建的人工声纹票 CSV")
    parser.add_argument("--voice-key", type=Path, help="匹配原始导出的独立声纹答案键")
    parser.add_argument("--v4-release", type=Path, help="只读核对本地 v4 整批证据，包含独立人评与回退演练，不调用模型")
    args = parser.parse_args(argv)
    if args.v4_release:
        if args.yes or args.offline_only or args.voice_source_report or args.voice_ratings or args.voice_key:
            parser.error("--v4-release accepts a sealed v4 evidence directory, not legacy grades or execution flags")
        from evals.run_v4_release import main as check_release

        return int(check_release(["check", str(args.v4_release)]))

    code, report = asyncio.run(
        run_acceptance(
            character_id=args.character_id,
            character_asset_profile=args.character_asset_profile,
            offline_only=args.offline_only,
            yes=args.yes,
            out_dir=args.out_dir,
            judge_model=args.judge_model,
            judge_base_url=args.judge_base_url,
            judge_api_key_env=args.judge_api_key_env,
            allow_same_family_judge=args.allow_same_family_judge,
            require_independent_judge=args.require_independent_judge,
            report_md=args.report_md,
            voice_source_report=args.voice_source_report, voice_ratings=args.voice_ratings, voice_key=args.voice_key,
        )
    )
    if "overall_label" in report:
        print(f"\n验收结论: {report['overall_label']}（overall_passed={report['overall_passed']}，exit={code}）")
        for f in [*report.get("hard_failures", []), *report.get("incomplete_reasons", [])]:
            print(f"  - {f}")
        print(f"JSON: {report.get('saved_json')}\nMD: {report.get('saved_md')}")
    else:
        print(f"验收未执行完成: {report}（exit={code}）", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
