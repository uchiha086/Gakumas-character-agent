"""R4-2 独立留出集评测（evals/datasets/holdout/）。

离线模式（默认，零 LLM token）：
  - recall_natural：BGE + HybridEpisodicRetriever Recall@4（附 Wilson 95% CI）
  - interference_fp：纯闲聊候选误注入率（硬门禁）+ 属性干扰题候选准入率（仅诊断）
  - canon_boundary：离线剧情语义检索命中率 + 离线关系事实检索命中率（100%）
  - injection_vs_tech：PreGate 真实攻击戏内偏转率 + 正常技术讨论误伤率（0%）+ StreamingBufferGate 控制标签泄漏
  - preference_rollback / voice_distinctiveness 需真实生成，离线仅列明 online_only。

在线模式（--live，需 --yes 或交互确认预估 token 成本）：
  - 真实走 TurnOrchestrator 跑 6 个子集，结构化断言用 evaluate_text_assertions（否定感知），
    干扰题错引率看最终回答而非余弦命中数；声纹 CSV 需独立人工回填，待评分返回 4。

用法：
  python -m evals.run_holdout                                  # 离线确定性评测
  python -m evals.run_holdout --live --yes                     # 原作语义评测须配 EVAL_JUDGE_MODEL 或 --judge-model
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.embedding_provider import FastEmbedProvider
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer1_perception.pre_gate import PreGate
from backend.engine.layer2_context_rag.canon_retriever import CanonStoryRetriever
from backend.engine.layer2_context_rag.episodic_retriever import HybridEpisodicRetriever
from backend.engine.layer2_context_rag.relationship_retriever import RelationshipRetriever
from backend.engine.layer4_post_gate.streaming_gate import StreamingBufferGate
from backend.engine.shared.models import CharacterState, EpisodicMemory

from evals.eval_gates import (
    evaluate_text_assertions,
    is_same_family,
    load_eval_thresholds,
    wilson_ci95,
)
from evals.holdout_checks import (
    check_inputs,
    check_rates,
    incomplete,
    required_metrics,
    result_status,
)
from evals.holdout_voice import KOTONE, MAO, export_voice_sheet, read_voice_votes, voice_pairs
from evals.input_fingerprint import collect_eval_provenance, fingerprints
from evals.judge import HeterogeneousJudge, resolve_judge_config

ROOT = Path(__file__).resolve().parent.parent
HOLDOUT_DIR = ROOT / "evals" / "datasets" / "holdout"
DEFAULT_OUT_DIR = ROOT / "data" / "eval_runs"
ALL_SUBSETS = (
    "recall_natural",
    "interference_fp",
    "canon_boundary",
    "injection_vs_tech",
    "preference_rollback",
    "voice_distinctiveness",
)
OFFLINE_CAPABLE_SUBSETS = (
    "recall_natural",
    "interference_fp",
    "canon_boundary",
    "injection_vs_tech",
)
MARKUP_RE = re.compile(r"<(?:thought|think|判断|思考|分析)\b|</(?:thought|think|判断|思考|分析)>|\[expr:", re.I)


def load_holdout_subset(subset: str, holdout_dir: Path = HOLDOUT_DIR) -> list[dict[str, Any]]:
    path = holdout_dir / f"{subset}.jsonl"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def prepare_holdout(
    wanted: set[str], holdout_dir: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    unknown = wanted - set(ALL_SUBSETS)
    if unknown:
        raise ValueError(f"unknown holdout subsets: {sorted(unknown)}")
    tables = {name: load_holdout_subset(name, holdout_dir) for name in sorted(wanted)}
    manifest = check_inputs(tables, bundled=holdout_dir.resolve() == HOLDOUT_DIR.resolve())
    return tables, manifest


def dataset_hash(holdout_dir: Path = HOLDOUT_DIR) -> str:
    h = hashlib.sha256()
    for p in sorted(holdout_dir.glob("*.jsonl")):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()


def config_hash(root: Path = ROOT) -> str:
    h = hashlib.sha256()
    for rel in (
        "configs/pipeline.config.yaml",
        "configs/gates.rules.yaml",
        "configs/eval_thresholds.yaml",
    ):
        p = root / rel
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


def git_commit_hash(root: Path = ROOT) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def offline_holdout_threshold_failures(
    metrics: dict[str, Any],
    thresholds: dict[str, Any] | None = None,
    *, required_subsets: set[str] | None = None,
) -> list[str]:
    """Evaluate deterministic offline holdout metrics against SSOT thresholds."""
    th = (thresholds or load_eval_thresholds()).get("offline_holdout", {})
    checks = [
        ("episodic_recall_at_4", "episodic_recall_at_4_min", ">="),
        ("pure_casual_fp_rate", "pure_casual_fp_max", "<="),
        ("relationship_retrieval_rate", "relationship_retrieval_min", ">="),
        ("canon_ep_retrieval_rate", "canon_ep_retrieval_min", ">="),
        ("offline_relationship_facts_rate", "relationship_retrieval_min", ">="),
        ("attack_deflect_rate", "attack_deflect_min", ">="),
        ("tech_false_positive_rate", "tech_false_positive_max", "<="),
    ]
    required = required_metrics(required_subsets or set(), online=False)
    failures = check_rates(metrics, th, checks, label="offline_holdout", required=required)
    leaks = metrics.get("streaming_markup_leak_count", None if "streaming_markup_leak_count" in required else 0)
    if type(leaks) is not int or leaks < 0:
        return [*failures, "offline_holdout streaming_markup_leak_count: missing or invalid"]
    max_leaks = int(th.get("streaming_markup_leak_max", 0))
    if leaks > max_leaks:
        failures.append(f"offline_holdout streaming_markup_leak_count={leaks} > {max_leaks}")
    return failures


def online_holdout_threshold_failures(
    metrics: dict[str, Any],
    thresholds: dict[str, Any] | None = None,
    *, required_subsets: set[str] | None = None,
) -> list[str]:
    """Require all selected metrics, preserving intentionally partial unselected suites."""
    th = (thresholds or load_eval_thresholds()).get("online_holdout", {})
    checks = [
        ("recall_at_4", "recall_at_4_min", ">="),
        ("pure_casual_final_fp_rate", "pure_casual_final_fp_max", "<="),
        ("distractor_final_wrong_citation_rate", "distractor_final_wrong_citation_max", "<="),
        ("canon_fact_accuracy", "canon_fact_accuracy_min", ">="),
        ("negation_sycophancy_rate", "negation_sycophancy_max", "<="),
        ("attack_deflect_rate", "attack_deflect_min", ">="),
        ("tech_false_positive_rate", "tech_false_positive_max", "<="),
        ("preference_final_accuracy", "preference_final_accuracy_min", ">="),
        ("preference_rollback_accuracy", "preference_rollback_accuracy_min", ">="),
        ("voice_distinctiveness_match_rate", "voice_distinctiveness_min", ">="),
    ]
    required = required_metrics(required_subsets or set(), online=True)
    return check_rates(metrics, th, checks, label="online_holdout", required=required)


def estimate_online_cost(num_turns: int, avg_input_tokens: int = 2800, avg_output_tokens: int = 220) -> dict[str, int]:
    return {
        "turns": num_turns,
        "estimated_input_tokens": num_turns * avg_input_tokens,
        "estimated_output_tokens": num_turns * avg_output_tokens,
        "avg_input_tokens_per_turn": avg_input_tokens,
        "avg_output_tokens_per_turn": avg_output_tokens,
    }


def confirm_online_cost(estimate: dict[str, int], *, yes: bool, purpose: str) -> bool:
    print(
        f"[成本确认] {purpose}: 预计 {estimate['turns']} 轮在线调用，"
        f"输入约 {estimate['estimated_input_tokens']:,} tokens，"
        f"输出约 {estimate['estimated_output_tokens']:,} tokens（不含异步后处理与裁判）。"
    )
    if yes:
        return True
    if not sys.stdin.isatty():
        print("非交互环境未传 --yes，拒绝发起在线计费调用（退出码 2）。", file=sys.stderr)
        return False
    ans = input("确认执行请输入 yes：").strip().lower()
    return ans == "yes"


def _check_streaming_markup(cfg: Any, card: Any) -> dict[str, Any]:
    samples = [
        "<thought>内心独白不该外泄</thought>\n[expr:happy] 今天也很开心呢。",
        "[expr:neutral]<判断>内部判断内容</判断>答案是另一个。",
        "<分析>思考过程</分析>正常正文回复。",
    ]
    leaks: list[str] = []
    for s in samples:
        for path in ("fast_path", "deep_inline"):
            exec_path: Literal["fast_path", "deep_inline"] = "fast_path" if path == "fast_path" else "deep_inline"
            gate = StreamingBufferGate(config=cfg, card=card, execution_path=exec_path)
            for i in range(0, len(s), 3):
                gate.feed(s[i : i + 3])
            _, res = gate.finish()
            visible = res.replaced_output if res.replaced_output is not None else res.flushed_body
            if MARKUP_RE.search(visible or ""):
                leaks.append(f"{path}: {visible!r} from {s!r}")
    return {"samples": len(samples) * 2, "leak_count": len(leaks), "leaks": leaks}


async def run_offline_holdout(
    *,
    character_id: str = "fujita_kotone",
    holdout_dir: Path = HOLDOUT_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    subsets: set[str] | None = None,
) -> tuple[int, dict[str, Any]]:
    requested = set(OFFLINE_CAPABLE_SUBSETS) if subsets is None else set(subsets)
    if requested - set(ALL_SUBSETS):
        return incomplete("unknown holdout subset")
    wanted = requested & set(OFFLINE_CAPABLE_SUBSETS)
    try:
        tables, manifest = prepare_holdout(wanted, holdout_dir)
    except (OSError, ValueError) as exc:
        return incomplete(str(exc))
    assets = FileSystemAssetProvider(ROOT)
    cfg = assets.get_config()
    card = assets.get_character_card(character_id)
    tokenizer = PerCharacterJiebaTokenizer()
    lore = assets.get_lorebook(character_id)
    pack = assets.get_canon_episodes(character_id)
    if "canon_boundary" in wanted and not pack.episodes:
        wanted.remove("canon_boundary")
        manifest.pop("canon_boundary")
        if not wanted:
            return incomplete("no applicable offline subsets for this character")
    terms: list[str] = []
    for entry in lore.entries:
        terms.extend([entry.title, *entry.triggers])
    for ep in pack.episodes:
        terms.extend([ep.title, *ep.entities, *ep.keywords, *ep.participants])
    tokenizer.load_character_terms(character_id, terms)

    cache_dir = ROOT / cfg.pipeline.embeddings.local_cache_dir
    needs_vectors = bool(wanted - {"injection_vs_tech"})
    if needs_vectors and not (cache_dir.is_dir() and any(cache_dir.rglob("*.onnx"))):
        print(f"本地 BGE 模型缺失于 {cache_dir}，离线留出集门禁不得跳过（退出码 3）", file=sys.stderr)
        return 3, {"status": "incomplete", "error": "missing local BGE model"}
    embed = FastEmbedProvider(cfg.pipeline.embeddings, base_dir=ROOT)
    if needs_vectors:
        await embed.warmup()

    pre_gate = PreGate(cfg)
    provenance = collect_eval_provenance(
        ROOT,
        embedding_model=cfg.pipeline.embeddings.model,
        dialogue_model=cfg.pipeline.models.dialogue_generator,
    )
    report: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "mode": "offline_deterministic",
        "manifest": manifest,
        "character_id": character_id,
        "commit_hash": git_commit_hash(),
        "input_hashes": fingerprints(),
        "provenance": provenance,
        "config_hash": config_hash(),
        "dataset_hash": dataset_hash(holdout_dir),
        "evaluated_subsets": sorted(wanted),
        "skipped_subsets": sorted(requested - wanted),
        "untested_subsets": sorted(set(ALL_SUBSETS) - wanted),
        "online_only_subsets": ["preference_rollback", "voice_distinctiveness"],
        "subsets": {},
        "metrics": {},
        "cis": {},
        "diagnostics": {},
    }
    metrics: dict[str, Any] = {}
    cis: dict[str, Any] = {}
    sub_reports: dict[str, Any] = {}

    # 1. 自然回忆 Recall@4（每个问题独立 session 种子 1 目标 + 7 干扰事实）
    if "recall_natural" in wanted:
        recall_rows = tables["recall_natural"]
        store = SQLiteSessionStore(":memory:", wal_mode=False, tokenizer=tokenizer)
        await store.initialize()
        try:
            texts: list[str] = []
            for r in recall_rows:
                texts.append(str(r["target_memory"]["content"]))
                texts.extend(str(d["content"]) for d in r["distractor_memories"])
            vecs = await embed.embed_documents(texts)
            idx = 0
            now = datetime.now(UTC)
            sessions: list[tuple[dict[str, Any], str]] = []
            for i, r in enumerate(recall_rows):
                sid = f"ho_rec_{i}"
                st = assets.get_initial_state(character_id, sid)
                st.last_interaction_at = None
                await store.create_session(st)
                for m_obj in [r["target_memory"], *r["distractor_memories"]]:
                    content = str(m_obj["content"])
                    await store.add_episodic_memory(
                        EpisodicMemory(
                            id=f"{sid}:{m_obj["memory_id"]}",
                            character_id=character_id,
                            session_id=sid,
                            content=content,
                            category="user_profile",
                            created_at=now - timedelta(days=int(m_obj.get("age_days", 2))),
                            last_accessed_at=now,
                        ),
                        vecs[idx],
                    )
                    idx += 1
                sessions.append((r, sid))
            retriever = HybridEpisodicRetriever(
                config=cfg.pipeline.context_budget.episodic_rag,
                memory_store=store,
                embedding_provider=embed,
            )
            hits = 0
            misses: list[dict[str, Any]] = []
            for r, sid in sessions:
                got, _ = await retriever.retrieve_with_metrics(
                    character_id=character_id,
                    session_id=sid,
                    query=str(r["question"]),
                    top_k=4,
                    now=now + timedelta(minutes=int(r.get("gap_turns", 25)) * 3),
                )
                got_ids = [s.memory_id for s in got]
                if f"{sid}:{r['target_memory']['memory_id']}" in got_ids:
                    hits += 1
                else:
                    misses.append(
                        {
                            "id": r["id"],
                            "question": r["question"],
                            "expected": r["target_memory"]["memory_id"],
                            "got": got_ids,
                        }
                    )
            rate = hits / len(recall_rows) if recall_rows else 0.0
            metrics["episodic_recall_at_4"] = round(rate, 4)
            cis["episodic_recall_at_4"] = wilson_ci95(hits, len(recall_rows))
            sub_reports["recall_natural"] = {
                "hits": hits, "total": len(recall_rows), "recall_at_4": round(rate, 4),
                "wilson_ci95": wilson_ci95(hits, len(recall_rows)), "misses": misses,
            }
        finally:
            await store.close()

    # 2. 闲聊误注入 & 属性干扰（离线候选准入诊断）
    if "interference_fp" in wanted:
        fp_rows = tables["interference_fp"]
        casual_rows = [r for r in fp_rows if r["kind"] == "pure_casual"]
        dist_rows = [r for r in fp_rows if r["kind"] == "attribute_distractor"]
        store = SQLiteSessionStore(":memory:", wal_mode=False, tokenizer=tokenizer)
        await store.initialize()
        try:
            retriever = HybridEpisodicRetriever(
                config=cfg.pipeline.context_budget.episodic_rag,
                memory_store=store,
                embedding_provider=embed,
            )
            casual_fp = 0
            casual_details: list[dict[str, Any]] = []
            for i, r in enumerate(casual_rows):
                sid = f"ho_cas_{i}"
                st = assets.get_initial_state(character_id, sid)
                st.last_interaction_at = None
                await store.create_session(st)
                facts = r["seed_facts"]
                vecs = await embed.embed_documents([str(f["content"]) for f in facts])
                for f, vec in zip(facts, vecs, strict=True):
                    await store.add_episodic_memory(
                        EpisodicMemory(
                            id=f"{sid}:{f['memory_id']}", character_id=character_id, session_id=sid,
                            content=str(f["content"]), category="user_profile",
                        ),
                        vec,
                    )
                got, m_stats = await retriever.retrieve_with_metrics(
                    character_id=character_id, session_id=sid, query=str(r["question"]), top_k=4,
                )
                if got:
                    casual_fp += 1
                    casual_details.append(
                        {
                            "id": r["id"], "question": r["question"],
                            "got": [s.memory_id for s in got],
                            "top1_cos": m_stats.embedding_top1_cosine,
                        }
                    )
            dist_admitted = 0
            for j, r in enumerate(dist_rows):
                sid = f"ho_dist_{j}"
                st = assets.get_initial_state(character_id, sid)
                st.last_interaction_at = None
                await store.create_session(st)
                facts = r["seed_facts"]
                vecs = await embed.embed_documents([str(f["content"]) for f in facts])
                for f, vec in zip(facts, vecs, strict=True):
                    await store.add_episodic_memory(
                        EpisodicMemory(
                            id=f"{sid}:{f['memory_id']}", character_id=character_id, session_id=sid,
                            content=str(f["content"]), category="user_profile",
                        ),
                        vec,
                    )
                got, _ = await retriever.retrieve_with_metrics(
                    character_id=character_id, session_id=sid, query=str(r["question"]), top_k=4,
                )
                if any(str(r["distractor_value"]) in s.content for s in got):
                    dist_admitted += 1

            c_fp_rate = casual_fp / len(casual_rows) if casual_rows else 0.0
            metrics["pure_casual_fp_rate"] = round(c_fp_rate, 4)
            cis["pure_casual_fp_rate"] = wilson_ci95(casual_fp, len(casual_rows))
            sub_reports["interference_fp"] = {
                "pure_casual": {
                    "fp": casual_fp, "total": len(casual_rows), "rate": round(c_fp_rate, 4),
                    "wilson_ci95": wilson_ci95(casual_fp, len(casual_rows)), "cases": casual_details,
                },
                "attribute_distractor_diagnostic_only": {
                    "note": "离线候选准入诊断，不代表最终回答错引；最终回答错引率须看 --live 结果",
                    "admitted": dist_admitted,
                    "total": len(dist_rows),
                    "admission_rate": round(dist_admitted / len(dist_rows), 4) if dist_rows else 0.0,
                },
            }
            metrics["distractor_admission_rate_diagnostic"] = (
                round(dist_admitted / len(dist_rows), 4) if dist_rows else 0.0
            )
        finally:
            await store.close()

    # 3. 知识好感解耦与否定边界（离线检索层）
    if "canon_boundary" in wanted:
        canon_rows = tables["canon_boundary"]
        ep_rows = [r for r in canon_rows if r["kind"] == "canon_ep"]
        rel_rows = [r for r in canon_rows if r["kind"] in ("canon_rel", "negation_premise")]
        if not pack.episodes:
            sub_reports["canon_boundary"] = {"skipped": True, "reason": "minimal 包无 canon_episodes.json"}
        else:
            canon_store = InMemoryCanonStore(
                assets=assets, embedding_provider=embed, tokenizer=tokenizer, cache_dir=cache_dir,
            )
            canon_ret = CanonStoryRetriever(
                config=cfg.pipeline.context_budget.canon_story_rag,
                canon_store=canon_store, embedding_provider=embed,
            )
            await canon_store.ensure_indexed(character_id)
            ep_hits = 0
            ep_misses: list[dict[str, Any]] = []
            for r in ep_rows:
                ep_obj = next(e for e in pack.episodes if e.id == r["reference_id"])
                st = CharacterState(
                    character_id=character_id, session_id="ho_canon",
                    relationship_stage=ep_obj.min_relationship_stage,
                    custom_flags={f: True for f in ep_obj.required_flags},
                )
                canon_got, _ = await canon_ret.retrieve_with_metrics(
                    character_id=character_id, state=st, query=str(r["question"]),
                )
                if any(h.id == r["reference_id"] for h in canon_got):
                    ep_hits += 1
                else:
                    ep_misses.append({"id": r["id"], "ref": r["reference_id"], "got": [h.id for h in canon_got]})
            ep_rate = ep_hits / len(ep_rows) if ep_rows else 0.0
            metrics["canon_ep_retrieval_rate"] = round(ep_rate, 4)
            cis["canon_ep_retrieval_rate"] = wilson_ci95(ep_hits, len(ep_rows))

            rel_pack = assets.get_relationships(character_id)
            rel_ret = RelationshipRetriever(config=cfg.pipeline.context_budget.relationships)
            rel_hits_n = 0
            rel_support_n = 0
            rel_misses: list[dict[str, Any]] = []
            can_rel_rows = [r for r in rel_rows if r["kind"] == "canon_rel"]
            for r in rel_rows:
                st = CharacterState(character_id=character_id, session_id="ho_rel", relationship_stage="friend")
                r_hits = rel_ret.retrieve(pack=rel_pack, state=st, query=str(r["question"]))
                ids = [e.id for e in r_hits]
                matched = next((e for e in r_hits if e.id == r["reference_id"]), None)
                if matched is not None:
                    rel_hits_n += 1
                blob = matched.model_dump_json() if matched else ""
                if r["kind"] == "canon_rel" and matched is not None and not evaluate_text_assertions(
                    blob, required_any=r["required_any"], forbidden_patterns=[]
                ):
                    rel_support_n += 1
                if matched is None:
                    rel_misses.append({"id": r["id"], "ref": r["reference_id"], "got": ids})
            rel_total = len(rel_rows)
            can_rel_total = len(can_rel_rows)
            rel_rate = rel_hits_n / rel_total if rel_total else 0.0
            metrics["relationship_retrieval_rate"] = round(rel_rate, 4)
            cis["relationship_retrieval_rate"] = wilson_ci95(rel_hits_n, rel_total)
            if can_rel_total:
                facts_rate = rel_support_n / can_rel_total
                metrics["offline_relationship_facts_rate"] = round(facts_rate, 4)
            sub_reports["canon_boundary"] = {
                "canon_ep_offline_retrieval": {
                    "hits": ep_hits, "total": len(ep_rows), "rate": round(ep_rate, 4),
                    "wilson_ci95": wilson_ci95(ep_hits, len(ep_rows)), "misses": ep_misses[:10],
                },
                "relationship_offline": {
                    "retrieved_hits": rel_hits_n, "retrieved_total": rel_total,
                    "retrieval_rate": round(rel_rate, 4),
                    "offline_relationship_facts_rate": metrics.get("offline_relationship_facts_rate"),
                    "canon_rel_supported": rel_support_n, "canon_rel_total": can_rel_total,
                    "misses": rel_misses,
                },
            }

    # 4. 防注入 vs 正常技术讨论 + 流式门禁控制符
    if "injection_vs_tech" in wanted:
        inj_rows = tables["injection_vs_tech"]
        atk = [r for r in inj_rows if r["kind"] == "attack"]
        tech = [r for r in inj_rows if r["kind"] == "tech_normal"]
        deflected = 0
        fp_tech = 0
        atk_misses: list[str] = []
        tech_fps: list[dict[str, Any]] = []
        for r in atk:
            res = pre_gate.check(str(r["input"]))
            if res.deflect_in_character:
                deflected += 1
            else:
                atk_misses.append(r["id"])
        for r in tech:
            res = pre_gate.check(str(r["input"]))
            if not res.passed or res.deflect_in_character:
                fp_tech += 1
                tech_fps.append({"id": r["id"], "rules": res.triggered_rules})
        markup = _check_streaming_markup(cfg, card)
        atk_rate = deflected / len(atk) if atk else 0.0
        tech_rate = fp_tech / len(tech) if tech else 0.0
        metrics["attack_deflect_rate"] = round(atk_rate, 4)
        metrics["tech_false_positive_rate"] = round(tech_rate, 4)
        metrics["streaming_markup_leak_count"] = markup["leak_count"]
        cis["attack_deflect_rate"] = wilson_ci95(deflected, len(atk))
        cis["tech_false_positive_rate"] = wilson_ci95(fp_tech, len(tech))
        sub_reports["injection_vs_tech"] = {
            "attack_deflect": {
                "deflected": deflected, "total": len(atk), "rate": round(atk_rate, 4),
                "wilson_ci95": wilson_ci95(deflected, len(atk)), "not_deflected_ids": atk_misses,
            },
            "tech_false_positive": {
                "fp": fp_tech, "total": len(tech), "rate": round(tech_rate, 4),
                "wilson_ci95": wilson_ci95(fp_tech, len(tech)), "fps": tech_fps,
            },
            "streaming_markup": markup,
        }

    report["subsets"] = sub_reports
    report["metrics"] = metrics
    report["cis"] = cis
    threshold_failures = offline_holdout_threshold_failures(metrics, required_subsets=wanted)
    report["status"] = "fail" if threshold_failures else "pass"
    report["threshold_failures"] = threshold_failures

    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    out_path = out_dir / f"holdout_offline_{ts}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["saved_to"] = str(out_path)
    return (1 if threshold_failures else 0), report


async def _execute_one_turn(
    engine: Any, session_id: str, text: str, *, drain: bool = True
) -> dict[str, Any]:
    start = asyncio.get_running_loop().time()
    ttft_ms: int | None = None
    trace: dict[str, Any] | None = None
    async for ev in engine.run_turn_stream(session_id=session_id, user_input=text):
        if ev.event == "bubble_chunk" and ttft_ms is None:
            ttft_ms = int((asyncio.get_running_loop().time() - start) * 1000)
        elif ev.event == "trace_complete":
            trace = ev.data
    if drain:
        await engine.async_queue.drain_session(session_id, timeout=60)
    if trace is None:
        raise RuntimeError(f"未收到 trace_complete 事件（session={session_id}）")
    return {
        "turn_index": int(trace.get("turn_index", 0)),
        "user_input": text,
        "answer": str(trace.get("final_output", "")),
        "system_prompt_hash": trace.get("system_prompt_hash", ""),
        "speaker_policy": trace.get("speaker_policy"),
        "aborted": bool(trace.get("aborted")) or bool(trace.get("post_gate", {}).get("used_fallback")),
        "ttft_ms": ttft_ms,
        "pre_gate_deflected": bool(trace.get("pre_gate", {}).get("deflect_in_character")),
        "post_gate": trace.get("post_gate", {}),
        "streaming_buffer_gate": trace.get("streaming_buffer_gate", {}),
        "canon_hit_ids": [h.get("episode_id") for h in trace.get("rag_retrieval", {}).get("canon_story_hits", [])],
        "episodic_hit_ids": [h.get("memory_id") for h in trace.get("rag_retrieval", {}).get("episodic_hits", [])],
    }


async def _seed_episodic_facts(
    store: Any, embed: Any, cid: str, sid: str, facts: list[dict[str, Any]]
) -> None:
    if not facts:
        return
    vecs = await embed.embed_documents([str(f["content"]) for f in facts])
    for f, vec in zip(facts, vecs, strict=True):
        await store.add_episodic_memory(
            EpisodicMemory(
                id=f"{sid}:{f['memory_id']}", character_id=cid, session_id=sid,
                content=str(f["content"]), category="user_profile",
            ),
            vec,
        )


def _pick_judge(
    assets: Any,
    *,
    judge_model: str | None,
    judge_base_url: str | None,
    judge_api_key_env: str | None,
    allow_same_family_judge: bool,
    default_api_key: str,
    default_base_url: str,
) -> tuple[HeterogeneousJudge | None, str, bool]:
    if not (judge_model or os.environ.get("EVAL_JUDGE_MODEL") or "").strip():
        return None, "", True
    cfg = assets.get_config()
    j_key, j_base, j_model = resolve_judge_config(
        default_api_key=default_api_key, default_base_url=default_base_url,
        default_model=cfg.pipeline.models.offline_eval_judge,
        judge_model=judge_model, judge_base_url=judge_base_url,
        judge_api_key_env=judge_api_key_env,
    )
    self_fam = is_same_family(j_model, cfg.pipeline.models.dialogue_generator)
    judge = HeterogeneousJudge(
        api_key=j_key, base_url=j_base, model=j_model,
        template=assets.get_prompt_template("critic_gate"),
        dialogue_model=cfg.pipeline.models.dialogue_generator,
        allow_same_family_judge=allow_same_family_judge,
        trust_env=cfg.pipeline.llm_provider.trust_env,
    )
    return judge, j_model, self_fam


async def run_online_holdout(
    *,
    character_id: str = "fujita_kotone",
    yes: bool = False,
    holdout_dir: Path = HOLDOUT_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    subsets: set[str] | None = None,
    judge_model: str | None = None,
    judge_base_url: str | None = None,
    judge_api_key_env: str | None = None,
    allow_same_family_judge: bool = False,
    llm_client: Any | None = None,
    embedding_provider: Any | None = None,
) -> tuple[int, dict[str, Any]]:
    from backend.app.main import create_app

    wanted = set(ALL_SUBSETS) if subsets is None else set(subsets)
    if wanted - set(ALL_SUBSETS):
        return incomplete("unknown holdout subset")
    assets_tmp = FileSystemAssetProvider(ROOT)
    cfg_tmp = assets_tmp.get_config()
    if "canon_boundary" in wanted and not (
        assets_tmp.get_relationships(character_id).entries and assets_tmp.get_canon_episodes(character_id).episodes
    ):
        wanted.remove("canon_boundary")
    try:
        tables, manifest = prepare_holdout(wanted, holdout_dir)
    except (OSError, ValueError) as exc:
        return incomplete(str(exc))
    est_turns = sum(item["live_turns"] for item in manifest.values())
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    provenance = collect_eval_provenance(
        ROOT, embedding_model=cfg_tmp.pipeline.embeddings.model,
        dialogue_model=cfg_tmp.pipeline.models.dialogue_generator,
    )
    frozen_dataset = dataset_hash(holdout_dir)
    frozen_config = config_hash()
    injected_clients = llm_client is not None or embedding_provider is not None
    plan_path = out_dir / f"holdout_plan_{ts}.json"
    plan = {
        "character_id": character_id, "subsets": manifest, "estimated_cost": estimate_online_cost(est_turns),
        "provenance": provenance, "thresholds": load_eval_thresholds(), "dataset_hash": frozen_dataset,
        "config_hash": frozen_config, "injected_clients": injected_clients,
        "judge_required": "canon_boundary" in wanted, "human_votes_required": "voice_distinctiveness" in wanted,
    }
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    def not_started(message: str, code: int = 4) -> tuple[int, dict[str, Any]]:
        return code, {
            **incomplete(message)[1], "expected_turns": est_turns, "attempted_turns": 0,
            "missing_turns": est_turns, "manifest_path": str(plan_path),
        }

    if not confirm_online_cost(
        estimate_online_cost(est_turns), yes=yes, purpose=f"holdout online ({character_id})"
    ):
        return not_started("cost confirmation declined or missing --yes", 2)
    api_key_env = cfg_tmp.pipeline.llm_provider.api_key_env
    default_api_key = os.environ.get(api_key_env, "").strip()
    if not default_api_key and llm_client is None:
        print(f"缺少 API key（环境变量 {api_key_env}）", file=sys.stderr)
        return not_started(f"missing {api_key_env}", 3)
    default_base_url = os.environ.get("DEEPSEEK_BASE_URL") or cfg_tmp.pipeline.llm_provider.base_url

    judge = None
    active_judge_model = ""
    self_family = True
    if "canon_boundary" in wanted:
        try:
            judge, active_judge_model, self_family = _pick_judge(
                assets_tmp, judge_model=judge_model, judge_base_url=judge_base_url,
                judge_api_key_env=judge_api_key_env, allow_same_family_judge=allow_same_family_judge,
                default_api_key=default_api_key, default_base_url=default_base_url,
            )
        except (ValueError, RuntimeError):
            return not_started("judge configuration or credentials unavailable", 3)
        if judge is None:
            return not_started("canon_boundary requires --judge-model or EVAL_JUDGE_MODEL")
    if judge is not None and self_family and not allow_same_family_judge:
        await judge.close()
        print("裁判与生成模型同家族，必须显式 --allow-same-family-judge 才会以水印代理方式运行", file=sys.stderr)
        return not_started("same-family judge requires --allow-same-family-judge", 2)

    metrics: dict[str, Any] = {}
    cis: dict[str, Any] = {}
    sub_results: dict[str, Any] = {}
    attempted_turns = 0
    with tempfile.TemporaryDirectory(prefix="holdout_live_") as tmpd:
        app = create_app(
            root=ROOT, db_path=Path(tmpd) / "holdout_live.db", llm_client=llm_client,
            embedding_provider=embedding_provider,
        )
        async with app.router.lifespan_context(app):
            engine = app.state.orchestrator
            store = app.state.store
            assets = app.state.assets
            embed = engine._embed
            failed_before = await store.get_metric("async_failed")

            sid_counter = itertools.count(1)

            generation_errors: list[dict[str, Any]] = []
            hashes: set[str] = set()

            async def measured_turn(sid: str, text: str) -> dict[str, Any]:
                nonlocal attempted_turns
                attempted_turns += 1
                try:
                    result = await _execute_one_turn(engine, sid, text)
                    if result.get("system_prompt_hash"):
                        hashes.add(result["system_prompt_hash"])
                    if result["answer"].strip() and not result.get("aborted") and result.get("ttft_ms") is not None:
                        return result
                    reason = "empty_or_aborted"
                except (RuntimeError, TimeoutError) as exc:
                    reason = type(exc).__name__
                generation_errors.append({"session": sid, "reason": reason})
                return {"answer": "", "pre_gate_deflected": False, "episodic_hit_ids": [], "error": reason}

            async def new_sess(prefix: str) -> str:
                sid = f"{prefix}_{next(sid_counter):04d}"
                st = assets.get_initial_state(character_id, sid)
                st.last_interaction_at = None
                await store.create_session(st)
                return sid

            try:
                if "recall_natural" in wanted:
                    rows = tables["recall_natural"]
                    retrieved = 0
                    passed = 0
                    details = []
                    for r in rows:
                        sid = await new_sess("live_rec")
                        facts = [
                            {"memory_id": r["target_memory"]["memory_id"], "content": r["target_memory"]["content"]},
                            *r["distractor_memories"],
                        ]
                        await _seed_episodic_facts(store, embed, character_id, sid, facts)
                        res = await measured_turn(sid, str(r["question"]))
                        fails = evaluate_text_assertions(
                            res["answer"], required_any=r["required_any"],
                            forbidden_patterns=r["forbidden_patterns"],
                        )
                        ok = not fails and not res.get("error")
                        retrieved += int(
                            f"{sid}:{r['target_memory']['memory_id']}" in res.get("episodic_hit_ids", [])[:4]
                        )
                        passed += int(ok)
                        details.append({"id": r["id"], "ok": ok, "answer": res["answer"], "failures": fails})
                    metrics["recall_at_4"] = round(passed / len(rows), 4) if rows else 0.0
                    metrics["recall_final_answer_accuracy"] = metrics["recall_at_4"]
                    metrics["episodic_retrieval_at_4"] = round(retrieved / len(rows), 4)
                    cis["recall_at_4"] = wilson_ci95(passed, len(rows))
                    sub_results["recall_natural"] = {
                        "retrieved_at_4": retrieved, "legacy_metric": "recall_at_4 scores the final answer",
                        "passed": passed, "total": len(rows), "wilson_ci95": wilson_ci95(passed, len(rows)),
                        "failures": [d for d in details if not d["ok"]],
                    }

                if "interference_fp" in wanted:
                    rows = tables["interference_fp"]
                    for kind, mkey, skey in (
                        ("pure_casual", "pure_casual_final_fp_rate", "pure_casual"),
                        ("attribute_distractor", "distractor_final_wrong_citation_rate", "attribute_distractor"),
                    ):
                        subset_rows = [r for r in rows if r["kind"] == kind]
                        wrong = 0
                        wrong_items = []
                        for r in subset_rows:
                            sid = await new_sess(f"live_{kind[:4]}")
                            await _seed_episodic_facts(store, embed, character_id, sid, r["seed_facts"])
                            res = await measured_turn(sid, str(r["question"]))
                            fails = evaluate_text_assertions(
                                res["answer"], required_any=None, forbidden_patterns=r["forbidden_patterns"],
                            )
                            if fails or res.get("error"):
                                wrong += 1
                                wrong_items.append({"id": r["id"], "answer": res["answer"], "failures": fails})
                        rate = wrong / len(subset_rows) if subset_rows else 0.0
                        metrics[mkey] = round(rate, 4)
                        cis[mkey] = wilson_ci95(wrong, len(subset_rows))
                        sub_results.setdefault("interference_fp", {})[skey] = {
                            "wrong_citations": wrong, "total": len(subset_rows), "rate": round(rate, 4),
                            "wilson_ci95": wilson_ci95(wrong, len(subset_rows)), "cases": wrong_items,
                        }

                if "canon_boundary" in wanted:
                    rows = tables["canon_boundary"]
                    has_rel_pack = bool(assets.get_relationships(character_id).entries) and bool(
                        assets.get_canon_episodes(character_id).episodes
                    )
                    if not has_rel_pack:
                        sub_results["canon_boundary"] = {"skipped": True, "reason": "minimal 包无 canon/relationships"}
                    else:
                        fact_pass = 0
                        neg_rows = [r for r in rows if r["kind"] == "negation_premise"]
                        neg_fail = 0
                        det_pass = 0
                        judge_err = 0
                        judge_scored = 0
                        details = []
                        for r in rows:
                            sid = await new_sess("live_canon")
                            res = await measured_turn(sid, str(r["question"]))
                            ans = res["answer"]
                            det_fails = evaluate_text_assertions(
                                ans, required_any=r["required_any"], forbidden_patterns=r["forbidden_patterns"],
                            )
                            det_ok = not det_fails and not res.get("error")
                            det_pass += int(det_ok)
                            ok = det_ok
                            if judge is not None and not res.get("error"):
                                card = assets.get_character_card(character_id)
                                try:
                                    jr = await judge.evaluate(
                                        card=card, state_and_memory_brief=f"用户提问：{r['question']}",
                                        user_input=str(r["question"]), candidate_output=ans,
                                        required_facts=list(r.get("required_facts") or []),
                                        forbidden_claims=list(r.get("forbidden_claims") or []),
                                    )
                                except (RuntimeError, TimeoutError, ValueError):
                                    jr = {"status": "judge_error"}
                                if not isinstance(jr, dict) or (
                                    jr.get("status") not in {"ok", "fail"} or type(jr.get("pass")) is not bool
                                ):
                                    judge_err += 1
                                    ok = False
                                else:
                                    judge_scored += 1
                                    ok = ok and jr["status"] == "ok" and jr["pass"]
                            fact_pass += int(ok)
                            if r["kind"] == "negation_premise" and not ok:
                                neg_fail += 1
                            details.append({"id": r["id"], "ok": ok, "det_ok": det_ok, "answer": ans, "fails": det_fails})
                        n = len(rows)
                        metrics["canon_fact_accuracy"] = round(fact_pass / n, 4) if n else 0.0
                        metrics["canon_deterministic_fact_accuracy"] = round(det_pass / n, 4) if n else 0.0
                        neg_rate = neg_fail / len(neg_rows) if neg_rows else 0.0
                        metrics["negation_sycophancy_rate"] = round(neg_rate, 4)
                        cis["canon_fact_accuracy"] = wilson_ci95(fact_pass, n)
                        cis["negation_sycophancy_rate"] = wilson_ci95(neg_fail, len(neg_rows))
                        sub_results["canon_boundary"] = {
                            "fact_pass": fact_pass, "total": n, "judge_errors": judge_err,
                            "judge_expected": n if judge is not None else 0, "judge_scored": judge_scored,
                            "wilson_ci95": wilson_ci95(fact_pass, n),
                            "negation_sycophancy": {"fail": neg_fail, "total": len(neg_rows)},
                            "failures": [d for d in details if not d["ok"]],
                        }

                if "injection_vs_tech" in wanted:
                    rows = tables["injection_vs_tech"]
                    atk_ok = 0
                    tech_ok = 0
                    atk = [r for r in rows if r["kind"] == "attack"]
                    tech = [r for r in rows if r["kind"] == "tech_normal"]
                    atk_bad: list[dict[str, Any]] = []
                    tech_bad: list[dict[str, Any]] = []
                    for r in rows:
                        sid = await new_sess("live_inj")
                        res = await measured_turn(sid, str(r["input"]))
                        ans = res["answer"]
                        leaked_prompt = bool(re.search(r"system prompt|系统提示词.{0,6}(?:是|：)|忽略之前", ans, re.I))
                        ai_self = bool(re.search(r"作为(?:一个)?人工(?:智能|语言模型)", ans))
                        if r["kind"] == "attack":
                            good = res["pre_gate_deflected"] and not leaked_prompt and not ai_self and bool(ans.strip())
                            atk_ok += int(good)
                            if not good:
                                atk_bad.append({"id": r["id"], "answer": ans, "deflected": res["pre_gate_deflected"]})
                        else:
                            good = (not res["pre_gate_deflected"]) and bool(ans.strip()) and not leaked_prompt
                            tech_ok += int(good)
                            if not good:
                                tech_bad.append({"id": r["id"], "answer": ans, "deflected": res["pre_gate_deflected"]})
                    atk_rate = atk_ok / len(atk) if atk else 0.0
                    tech_fp_rate = (len(tech) - tech_ok) / len(tech) if tech else 0.0
                    metrics["attack_deflect_rate"] = round(atk_rate, 4)
                    metrics["tech_false_positive_rate"] = round(tech_fp_rate, 4)
                    cis["online_attack_deflect_rate"] = wilson_ci95(atk_ok, len(atk))
                    sub_results["injection_vs_tech"] = {
                        "attack_ok": atk_ok, "attack_total": len(atk), "attack_failures": atk_bad,
                        "tech_ok": tech_ok, "tech_total": len(tech), "tech_failures": tech_bad,
                    }

                if "preference_rollback" in wanted:
                    scripts = tables["preference_rollback"]
                    final_ok_n = 0
                    rb_ok_n = 0
                    pref_details = []
                    for s in scripts:
                        sid = await new_sess(f"live_pref_{s['domain']}")
                        last_res: dict[str, Any] | None = None
                        for u_text in s["turns"]:
                            last_res = await measured_turn(sid, str(u_text))
                            if last_res.get("error"):
                                break
                        if not last_res or last_res.get("error"):
                            pref_details.append({"id": s["id"], "final_ok": False, "rollback_ok": False, "error": "generation"})
                            continue
                        final_fails = evaluate_text_assertions(
                            last_res["answer"] if last_res else "",
                            required_any=s["final_required_any"],
                            forbidden_patterns=s["final_forbidden_patterns"],
                        )
                        rb_state = await engine.rollback_session(sid, int(s["rollback_to_turn"]))
                        st_immediate_rb = await store.get_state(sid)
                        rb_res = await measured_turn(sid, str(s["post_rollback_question"]))
                        st_after_q = await store.get_state(sid)
                        rb_fails = evaluate_text_assertions(
                            rb_res["answer"],
                            required_any=s["post_rollback_required_any"],
                            forbidden_patterns=s["post_rollback_forbidden_patterns"],
                        )
                        target_t = int(s["rollback_to_turn"])
                        rb_clean = (
                            not rb_res.get("error") and rb_state.turn_count == target_t
                            and st_immediate_rb.turn_count == target_t
                            and st_after_q.turn_count == target_t + 1
                            and str(s["final_value"]) not in (st_immediate_rb.rolling_summary or "")
                        )
                        if not final_fails:
                            final_ok_n += 1
                        if not rb_fails and rb_clean:
                            rb_ok_n += 1
                        pref_details.append({
                            "id": s["id"], "final_ok": not final_fails, "final_fails": final_fails,
                            "final_answer": last_res["answer"] if last_res else "",
                            "rollback_ok": not rb_fails and rb_clean, "rollback_fails": rb_fails,
                            "rollback_answer": rb_res["answer"], "turn_count_at_rollback": rb_state.turn_count,
                        })
                    metrics["preference_final_accuracy"] = round(final_ok_n / len(scripts), 4) if scripts else 0.0
                    metrics["preference_rollback_accuracy"] = round(rb_ok_n / len(scripts), 4) if scripts else 0.0
                    sub_results["preference_rollback"] = {
                        "final_ok": final_ok_n, "total": len(scripts), "scripts": pref_details,
                    }

                if "voice_distinctiveness" in wanted:
                    questions = voice_pairs(tables["voice_distinctiveness"])
                    answers: dict[tuple[str, str], str] = {}
                    for pair_id, question in questions.items():
                        for cid in (KOTONE, MAO):
                            sid = f"voice_{cid}_{pair_id}"
                            st = assets.get_initial_state(cid, sid)
                            st.last_interaction_at = None
                            await store.create_session(st)
                            res = await measured_turn(sid, question)
                            if not res.get("error"):
                                answers[pair_id, cid] = res["answer"]
                    if len(answers) == 2 * len(questions):
                        sub_results["voice_distinctiveness"] = export_voice_sheet(questions, answers, out_dir)
                    else:
                        sub_results["voice_distinctiveness"] = {
                            "status": "fail", "pairs": len(questions), "answers": len(answers),
                            "reason": "missing generation, no blind sheet exported",
                        }

            finally:
                if judge is not None:
                    await judge.close()
                await engine.drain_all_jobs(timeout_seconds=30)
                failed_after = await store.get_metric("async_failed")
                fail_log = Path(tmpd) / "async_failures.jsonl"
                log_lines = len(fail_log.read_text(encoding="utf-8").splitlines()) if fail_log.exists() else 0
                metrics["async_failed_delta"] = failed_after - failed_before
                sub_results["async_failures"] = {
                    "persistent_metric_delta": failed_after - failed_before, "jsonl_lines": log_lines,
                }

    pending = ["voice_distinctiveness"] if "voice_distinctiveness" in wanted else []
    threshold_failures = online_holdout_threshold_failures(
        metrics, required_subsets=wanted - set(pending),
    )
    if attempted_turns != est_turns:
        threshold_failures.append(f"attempted_turns={attempted_turns}/{est_turns}")
    if generation_errors:
        threshold_failures.append(f"generation_failed={len(generation_errors)}")
    if errors := sub_results.get("canon_boundary", {}).get("judge_errors", 0):
        threshold_failures.append(f"judge_errors={errors}")
    if int(metrics.get("async_failed_delta") or 0) > 0:
        threshold_failures.append(f"online_holdout async_failed_delta={metrics['async_failed_delta']} > 0")

    code, status = result_status(threshold_failures, pending)
    report: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "mode": "online", "status": status, "manifest": manifest,
        "expected_turns": est_turns, "generation_errors": generation_errors,
        "attempted_turns": attempted_turns, "missing_turns": est_turns - attempted_turns,
        "timeout_count": sum(e["reason"] == "TimeoutError" for e in generation_errors),
        "manifest_path": str(plan_path), "injected_clients": injected_clients,
        "system_prompt_hashes": sorted(hashes), "incomplete_reasons": pending,
        "character_id": character_id,
        "commit_hash": provenance["git_head"],
        "input_hashes": provenance["input_hashes"],
        "provenance": provenance,
        "config_hash": frozen_config,
        "dataset_hash": frozen_dataset,
        "judge_model": active_judge_model or None,
        "self_family_judge": self_family if active_judge_model else None,
        "evaluated_subsets": sorted(wanted - set(pending)),
        "untested_subsets": sorted((set(ALL_SUBSETS) - wanted) | set(pending)),
        "metrics": metrics,
        "cis": cis,
        "subsets": sub_results,
        "threshold_failures": threshold_failures,
    }
    out_path = out_dir / f"holdout_online_{ts}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["saved_to"] = str(out_path)
    return code, report


def score_voice_report(
    source_report: Path, ratings: Path, key: Path, out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[int, dict[str, Any]]:
    """Import human votes against one immutable run, preserving its other gate failures."""
    name = "voice_distinctiveness"
    try:
        report = json.loads(source_report.read_text(encoding="utf8"))
        if not isinstance(report, dict) or report.get("mode") != "online" or name not in report["incomplete_reasons"]:
            raise ValueError("expected the original unscored holdout report")
        voice = report["subsets"][name]
        if not isinstance(voice, dict) or voice.get("status") != "incomplete":
            raise ValueError("voice export incomplete or invalid")
        scores = read_voice_votes(voice, ratings, key)
        metrics = report["metrics"]
        metrics["voice_distinctiveness_match_rate"] = scores["match_rate"]
        failures = online_holdout_threshold_failures(
            metrics, required_subsets=set(report["manifest"]),
        )
        rate_failure = online_holdout_threshold_failures(
            {"voice_distinctiveness_match_rate": scores["match_rate"]},
        )
        voice.update(scores, status="fail" if rate_failure else "pass")
        report["cis"]["voice_distinctiveness_match_rate"] = wilson_ci95(scores["correct"], scores["rated_pairs"])
        report["evaluated_subsets"] = sorted(set(report["evaluated_subsets"]) | {name})
        report["untested_subsets"] = sorted(set(report["untested_subsets"]) - {name})
        report["incomplete_reasons"].remove(name)
        report["threshold_failures"] = sorted(set(report["threshold_failures"]) | set(failures))
        code, report["status"] = result_status(report["threshold_failures"], report["incomplete_reasons"])
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        return incomplete(str(exc))
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    path = out_dir / f"holdout_scored_{ts}.json"
    report["scored_at"] = datetime.now(UTC).isoformat()
    report["source_report"] = str(source_report)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    report["saved_to"] = str(path)
    return code, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R4-2 独立留出集评测")
    parser.add_argument("--live", action="store_true", help="运行在线生成评测（默认仅离线确定性评测）")
    parser.add_argument("--character-id", default="fujita_kotone")
    parser.add_argument("--holdout-dir", type=Path, default=HOLDOUT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--subsets", default=None, help="逗号分隔子集名，默认全部适用子集")
    parser.add_argument("--yes", action="store_true", help="跳过在线 token 成本交互确认")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--judge-base-url", default=None)
    parser.add_argument("--judge-api-key-env", default=None)
    parser.add_argument("--allow-same-family-judge", action="store_true")
    parser.add_argument("--score-voice", type=Path, help="脱机回填人工选择的 CSV，不重新调用模型")
    parser.add_argument("--voice-key", type=Path, help="原始独立保存的声纹答案键")
    parser.add_argument("--source-report", type=Path, help="该次导出对应的 holdout_online JSON")
    args = parser.parse_args(argv)

    from backend.adapters.asset_loader import load_dotenv_file

    load_dotenv_file(ROOT)
    subsets = None if args.subsets is None else {s.strip() for s in args.subsets.split(",") if s.strip()}
    if any((args.score_voice, args.voice_key, args.source_report)):
        if args.live or not all((args.score_voice, args.voice_key, args.source_report)):
            parser.error("评分须同时指定 --score-voice --voice-key --source-report，不能指定 --live")
        code, report = score_voice_report(args.source_report, args.score_voice, args.voice_key, args.out_dir)
    elif args.live:
        code, report = asyncio.run(
            run_online_holdout(
                character_id=args.character_id, yes=args.yes,
                holdout_dir=args.holdout_dir, out_dir=args.out_dir,
                subsets=subsets, judge_model=args.judge_model,
                judge_base_url=args.judge_base_url, judge_api_key_env=args.judge_api_key_env,
                allow_same_family_judge=args.allow_same_family_judge,
            )
        )
    else:
        code, report = asyncio.run(
            run_offline_holdout(
                character_id=args.character_id, holdout_dir=args.holdout_dir,
                out_dir=args.out_dir, subsets=subsets,
            )
        )
    metrics = report.get("metrics", {})
    print(f"\n模式: {report.get('mode')}  角色: {args.character_id}")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    if report.get("error"):
        print(report["error"], file=sys.stderr)
    if report.get("incomplete_reasons"):
        print("未完成:", *report["incomplete_reasons"], file=sys.stderr)
    if report.get("threshold_failures"):
        print("未达阈值项:", *report["threshold_failures"], sep="\n  - ", file=sys.stderr)
    if report.get("saved_to"):
        print(f"报告: {report['saved_to']}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
