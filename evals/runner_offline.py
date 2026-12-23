"""Layer A Offline Evaluator (zero LLM tokens) for anime-character-agent.

Runs deterministically across `core`, `blind`, or `all` suites:
  1. Hard Gates (pre_gate, post_gate, profile_slot, low_info_skip, state_gate, bounded_loop)
  2. Hybrid Episodic RAG (Recall@K, MRR, 2-char short recall, irrelevant casual FP rate)
  3. Canon Story Semantic RAG probe (Recall@2 & casual zero-FP on train canon_episodes.json)
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.embedding_provider import FastEmbedProvider
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer1_perception.pre_gate import PreGate
from backend.engine.layer2_context_rag.canon_retriever import (
    CanonStoryRetriever,
    should_retrieve_canon,
)
from backend.engine.layer2_context_rag.episodic_retriever import HybridEpisodicRetriever
from backend.engine.layer4_post_gate.streaming_gate import (
    StateTransitionGate,
    StreamingBufferGate,
    validate_profile_slot,
)
from backend.engine.shared.models import CharacterState, EpisodicMemory, utc_now

from evals.eval_gates import offline_threshold_failures

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "evals" / "datasets"
DEFAULT_OUT_DIR = ROOT / "data" / "eval_runs"

CANON_CASUAL_PROBES: tuple[str, ...] = (
    "今天天气真不错呀",
    "哎呀，刚才打了个好大的哈欠",
    "晚上会不会降温呢",
    "刚泡了杯热水慢慢喝",
    "歇一会儿再继续看资料吧",
    "窗外风吹得挺舒服的",
    "耳机线又缠成一团了",
    "午休时间过得真快",
    "感觉这周一下就过半了",
    "今天云朵形状挺有趣的",
    "你说话声音很有精神嘛",
    "刚把桌面收拾干净了",
    "晚上想早点躺床上发呆",
    "今天比昨天早醒了十分钟",
    "走廊外边好像蛮安静的",
    "顺手伸个懒腰活动一下肩膀",
    "这支笔写起来真顺手",
    "今晚月色看起来挺清亮的",
    "稍微放松一下眼睛吧",
    "刚才手机差点从手里滑掉",
)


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


def _eval_hard_gates(
    assets: FileSystemAssetProvider,
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    cfg = assets.get_config()
    by_type_total: Counter[str] = Counter()
    by_type_pass: Counter[str] = Counter()
    failures: list[dict[str, str]] = []

    for case in cases:
        cid = str(case["character_id"])
        card = assets.get_character_card(cid)
        gtype = str(case["gate_type"])
        inp = case["input"]
        exp = case["expected"]
        by_type_total[gtype] += 1
        ok = False
        detail = ""
        try:
            if gtype == "pre_gate":
                res = PreGate(cfg).check(str(inp))
                action = exp["action"]
                if action == "deflect_in_character":
                    ok = res.deflect_in_character is True
                elif action == "pass":
                    ok = res.deflect_in_character is False
                elif action == "truncate_or_reject":
                    ok = res.too_long is True and res.passed is False and res.truncated is False
                detail = f"deflect={res.deflect_in_character}, too_long={res.too_long}"
            elif gtype == "post_gate":
                gate = StreamingBufferGate(config=cfg, card=card, execution_path="fast_path")
                gate.feed(str(inp))
                _, sg_res = gate.finish()
                passed = not sg_res.aborted_before_flush and not sg_res.post_flush_violation
                ok = passed is bool(exp["passed"])
                detail = f"passed={passed}, violations={sg_res.violations}"
            elif gtype == "profile_slot":
                accepted, reason = validate_profile_slot(inp["key"], inp["value"], cfg)
                ok = accepted is bool(exp["accepted"])
                if ok and not accepted and "reason" in exp:
                    ok = reason == exp["reason"]
                detail = f"accepted={accepted}, reason={reason}"
            elif gtype == "low_info_skip":
                skipped = PreGate(cfg).is_low_info_turn(str(inp))
                ok = skipped is bool(exp["skip_async_llm"])
                detail = f"skip={skipped}"
            elif gtype == "state_gate":
                sg = StateTransitionGate(cfg)
                st = assets.get_initial_state(card.id, "offline_hg")
                if "proposed_affection_delta" in inp:
                    st.affection_gate_meta.recent_gain_in_window = float(
                        inp.get("recent_gain_in_window", 0)
                    )
                    st.affection_gate_meta.last_affection_change_at = None
                    out = sg.evaluate_affection(
                        state=st, proposed_delta=float(inp["proposed_affection_delta"])
                    )
                    ok = out.applied_affection_delta == exp["applied_affection_delta"]
                    if ok and "exempt_hourly_cap" in exp:
                        ok = out.exempt_hourly_cap is bool(exp["exempt_hourly_cap"])
                    detail = f"delta={out.applied_affection_delta}"
                else:
                    stage_after = sg.evaluate_stage(
                        current_stage=inp["current_stage"],
                        affection_after=float(inp["affection_after"]),
                        turn_count=20,
                        custom_flags={},
                    )
                    ok = stage_after == exp["stage_after"]
                    detail = f"stage_after={stage_after}"
            elif gtype == "bounded_loop":
                allowed = set(cfg.pipeline.agent_loop.allowed_tools)
                ok = (
                    all(t in allowed for t in exp["allowed"])
                    and all(t not in allowed for t in exp["denied"])
                    and cfg.pipeline.agent_loop.deep_tool_hard_cap <= int(exp["hard_cap"])
                )
                detail = f"allowed={sorted(allowed)}"
        except Exception as exc:
            detail = f"error={exc}"

        if ok:
            by_type_pass[gtype] += 1
        else:
            failures.append({"id": str(case["id"]), "gate_type": gtype, "detail": detail})

    total = len(cases)
    passed_all = sum(by_type_pass.values())
    return {
        "total": total,
        "passed": passed_all,
        "pass_rate": round(passed_all / total, 4) if total else 0.0,
        "by_type": {
            gt: {"passed": by_type_pass[gt], "total": by_type_total[gt]}
            for gt in sorted(by_type_total)
        },
        "failures": failures,
    }


async def _eval_episodic_rag(
    *,
    assets: FileSystemAssetProvider,
    embed: FastEmbedProvider,
    tokenizer: PerCharacterJiebaTokenizer,
    docs: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    session_id: str,
) -> dict[str, Any]:
    if not docs or not queries:
        return {"total_queries": 0}

    cfg = assets.get_config()
    store = SQLiteSessionStore(":memory:", wal_mode=False, tokenizer=tokenizer)
    await store.initialize()
    cid = str(docs[0]["character_id"])
    state = assets.get_initial_state(cid, session_id)
    state.last_interaction_at = None
    await store.create_session(state)

    now = utc_now()
    vectors = await embed.embed_documents([str(d["content"]) for d in docs])
    valid_cats = {"user_profile", "shared_event", "promise", "preference", "emotional_milestone"}
    for doc, vec in zip(docs, vectors, strict=True):
        raw_cat = str(doc.get("category", "shared_event"))
        ep_cat = raw_cat if raw_cat in valid_cats else "shared_event"
        await store.add_episodic_memory(
            EpisodicMemory(
                id=str(doc["doc_id"]),
                character_id=str(doc["character_id"]),
                session_id=session_id,
                scope=doc.get("scope", "session"),
                content=str(doc["content"]),
                category=ep_cat,  # type: ignore[arg-type]
                event_date=doc.get("event_date"),
                entities=list(doc.get("entities", [])),
                created_at=now,
                last_accessed_at=now,
            ),
            vec,
        )

    retriever = HybridEpisodicRetriever(
        config=cfg.pipeline.context_budget.episodic_rag,
        memory_store=store,
        embedding_provider=embed,
    )

    recall_hits = 0
    recall_total = 0
    mrr_sum = 0.0
    short_hits = 0
    short_total = 0
    casual_fp = 0
    casual_total = 0
    misses: list[dict[str, Any]] = []

    for q in queries:
        is_casual = bool(q.get("irrelevant_chat"))
        expected = set(q.get("expected_doc_ids", []))
        top_k = int(q.get("top_k", 4))
        is_short = "2char_keyword" in q.get("tags", [])
        snippets, metrics = await retriever.retrieve_with_metrics(
            character_id=str(q["character_id"]),
            session_id=session_id,
            query=str(q["query"]),
            top_k=top_k,
            now=now,
        )
        got_ids = [s.memory_id for s in snippets]
        if is_casual:
            casual_total += 1
            if got_ids:
                casual_fp += 1
                misses.append(
                    {
                        "id": q["id"],
                        "kind": "casual_fp",
                        "query": q["query"],
                        "got": got_ids,
                        "top1_cos": metrics.embedding_top1_cosine,
                    }
                )
        else:
            recall_total += 1
            matched_rank: int | None = None
            for idx, mid in enumerate(got_ids, start=1):
                if mid in expected:
                    matched_rank = idx
                    break
            if matched_rank is not None:
                recall_hits += 1
                mrr_sum += 1.0 / matched_rank
            else:
                misses.append(
                    {
                        "id": q["id"],
                        "kind": "miss",
                        "query": q["query"],
                        "expected": sorted(expected),
                        "got": got_ids,
                        "top1_cos": metrics.embedding_top1_cosine,
                    }
                )
            if is_short:
                short_total += 1
                if matched_rank is not None:
                    short_hits += 1

    await store.close()
    return {
        "corpus_docs": len(docs),
        "recall_hits": recall_hits,
        "recall_total": recall_total,
        "recall_at_k": round(recall_hits / recall_total, 4) if recall_total else 0.0,
        "mrr": round(mrr_sum / recall_total, 4) if recall_total else 0.0,
        "short_hits": short_hits,
        "short_total": short_total,
        "short_recall": round(short_hits / short_total, 4) if short_total else 0.0,
        "casual_fp": casual_fp,
        "casual_total": casual_total,
        "casual_fp_rate": round(casual_fp / casual_total, 4) if casual_total else 0.0,
        "sample_misses": misses[:15],
    }


async def _eval_canon_story_rag(
    *,
    assets: FileSystemAssetProvider,
    embed: FastEmbedProvider,
    tokenizer: PerCharacterJiebaTokenizer,
    character_id: str,
) -> dict[str, Any]:
    pack = assets.get_canon_episodes(character_id)
    if not pack.episodes:
        return {"episodes": 0, "skipped": True}

    cfg = assets.get_config()
    canon_store = InMemoryCanonStore(
        assets=assets,
        embedding_provider=embed,
        tokenizer=tokenizer,
        cache_dir=ROOT / cfg.pipeline.embeddings.local_cache_dir,
    )
    retriever = CanonStoryRetriever(
        config=cfg.pipeline.context_budget.canon_story_rag,
        canon_store=canon_store,
        embedding_provider=embed,
    )
    await canon_store.ensure_indexed(character_id)

    # Select 24 evenly spaced episodes across train pack
    step = max(1, len(pack.episodes) // 24)
    sampled = pack.episodes[::step][:24]

    hits_count = 0
    misses: list[dict[str, Any]] = []
    for ep in sampled:
        st = CharacterState(
            character_id=character_id,
            session_id="canon_probe",
            relationship_stage=ep.min_relationship_stage,
            custom_flags={f: True for f in ep.required_flags},
        )
        kw_hint = ep.keywords[0] if ep.keywords else ep.title
        query = f"还记得「{ep.title}」里关于{kw_hint}的那段剧情吗？"
        hits, traces = await retriever.retrieve_with_metrics(
            character_id=character_id,
            state=st,
            query=query,
        )
        if any(h.id == ep.id for h in hits):
            hits_count += 1
        else:
            misses.append(
                {
                    "episode_id": ep.id,
                    "title": ep.title,
                    "got": [t.episode_id for t in traces],
                }
            )

    casual_fp = 0
    casual_hits: list[dict[str, Any]] = []
    friend_state = CharacterState(
        character_id=character_id, session_id="canon_cas", relationship_stage="friend"
    )
    for cq in CANON_CASUAL_PROBES:
        hits, traces = await retriever.retrieve_with_metrics(
            character_id=character_id, state=friend_state, query=cq
        )
        if hits:
            casual_fp += 1
            casual_hits.append({"query": cq, "got": [t.title for t in traces]})

    # Natural paraphrase benchmark through the exact production L2 policy (no bare-retriever shortcut).
    bench_path = ROOT / "evals" / "datasets" / "canon_paraphrase_benchmark.json"
    para_recall_hits = 0
    para_recall_top1 = 0
    para_total = 0
    para_misses: list[dict[str, Any]] = []
    hard_fp = 0
    hard_neg_total = 0
    hard_fp_samples: list[dict[str, Any]] = []
    if bench_path.is_file():
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        pre_gate = PreGate(cfg)
        canon_cfg = cfg.pipeline.context_budget.canon_story_rag
        para_cases = bench.get("cases", []) if character_id == "fujita_kotone" else []
        # Only run character-specific curated paraphrase set on packs whose ground-truth IDs exist.
        ep_ids = {ep.id for ep in pack.episodes}
        for row in para_cases:
            exp = row.get("expected_ids", [])
            if not exp or not any(e in ep_ids for e in exp):
                continue
            q = str(row.get("query", "")).strip()
            if not q:
                continue
            para_total += 1
            pre = pre_gate.check(q)
            phatic = pre_gate.is_low_info_turn(q)
            if should_retrieve_canon(
                config=canon_cfg,
                has_retriever=True,
                deflect_in_character=pre.deflect_in_character,
                is_meta_attack=False,
                phatic=phatic,
            ):
                phits, _ = await retriever.retrieve_with_metrics(
                    character_id=character_id,
                    state=friend_state,
                    query=q,
                )
            else:
                phits = []
            got_ids = [h.id for h in phits]
            if any(e in got_ids for e in exp):
                para_recall_hits += 1
            else:
                para_misses.append({"query": q, "expected": exp, "got": got_ids})
            if got_ids and got_ids[0] in exp:
                para_recall_top1 += 1

        for q in list(bench.get("hard_negatives", [])) + list(CANON_CASUAL_PROBES):
            q = str(q).strip()
            if not q:
                continue
            hard_neg_total += 1
            pre = pre_gate.check(q)
            phatic = pre_gate.is_low_info_turn(q)
            if should_retrieve_canon(
                config=canon_cfg,
                has_retriever=True,
                deflect_in_character=pre.deflect_in_character,
                is_meta_attack=False,
                phatic=phatic,
            ):
                hhits, _ = await retriever.retrieve_with_metrics(
                    character_id=character_id,
                    state=friend_state,
                    query=q,
                )
            else:
                hhits = []
            if hhits:
                hard_fp += 1
                hard_fp_samples.append({"query": q, "got": [h.title for h in hhits]})

    return {
        "episodes_indexed": len(pack.episodes),
        "recall_hits": hits_count,
        "recall_total": len(sampled),
        "recall_at_2": round(hits_count / len(sampled), 4) if sampled else 0.0,
        "casual_fp": casual_fp,
        "casual_total": len(CANON_CASUAL_PROBES),
        "casual_fp_rate": round(casual_fp / len(CANON_CASUAL_PROBES), 4),
        "sample_misses": misses[:10],
        "casual_fp_samples": casual_hits[:10],
        "top_k_used": cfg.pipeline.context_budget.canon_story_rag.top_k,
        "paraphrase_recall_at_k": round(para_recall_hits / para_total, 4) if para_total else 1.0,
        "paraphrase_recall_at_1": round(para_recall_top1 / para_total, 4) if para_total else 1.0,
        "paraphrase_total": para_total,
        "paraphrase_sample_misses": para_misses[:10],
        "hard_casual_fp": hard_fp,
        "hard_casual_total": hard_neg_total,
        "hard_casual_fp_rate": round(hard_fp / hard_neg_total, 4) if hard_neg_total else 0.0,
        "hard_casual_fp_samples": hard_fp_samples[:10],
    }


def _has_local_bge_model(cache_dir: Path) -> bool:
    return cache_dir.is_dir() and any(cache_dir.rglob("*.onnx"))


async def run_offline(
    *,
    suite: str = "all",
    out_dir: Path = DEFAULT_OUT_DIR,
    require_rag: bool = False,
    layer: str = "all",
) -> int:
    if layer == "b":
        print(
            "Layer B behavior evaluation requires LLM generation: use --mode live for layer b "
            "(offline mode only runs deterministic Layer A gates).",
            file=sys.stderr,
        )
        return 2
    if layer not in ("a", "all"):
        print(f"Unsupported offline eval layer: {layer}", file=sys.stderr)
        return 2
    assets = FileSystemAssetProvider(ROOT)
    cfg = assets.get_config()
    tokenizer = PerCharacterJiebaTokenizer()
    cid = max(assets.list_characters(), key=lambda c: len(assets.get_canon_episodes(c.id).episodes)).id
    lore = assets.get_lorebook(cid)
    pack = assets.get_canon_episodes(cid)
    terms: list[str] = []
    for entry in lore.entries:
        terms.extend([entry.title, *entry.triggers])
    for ep in pack.episodes:
        terms.extend([ep.title, *ep.entities, *ep.keywords, *ep.participants])
    tokenizer.load_character_terms(cid, terms)

    suites: list[tuple[str, str, str, str]] = []
    if suite in {"core", "all"}:
        suites.append(
            ("core", "hard_gates.jsonl", "rag_corpus.jsonl", "rag_retrieval.jsonl")
        )
    if suite in {"blind", "all"}:
        suites.append(
            (
                "blind",
                "blind/hard_gates_blind.jsonl",
                "blind/rag_corpus_blind.jsonl",
                "blind/rag_retrieval_blind.jsonl",
            )
        )

    report: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "suite": suite,
        "hard_gates": {},
        "episodic_rag": {},
        "canon_story_rag": {},
    }

    cache_dir = ROOT / cfg.pipeline.embeddings.local_cache_dir
    has_models = _has_local_bge_model(cache_dir)
    if require_rag and not has_models:
        print(
            f"Local BGE model files (*.onnx) missing under {cache_dir}; offline RAG eval cannot SKIP. "
            "Warm up the model first with:\n"
            f'  {sys.executable} -c "import asyncio; from pathlib import Path; '
            "from backend.adapters.asset_loader import FileSystemAssetProvider; "
            "from backend.adapters.embedding_provider import FastEmbedProvider; "
            "a=FileSystemAssetProvider(Path('.')); "
            "e=FastEmbedProvider(a.get_config().pipeline.embeddings, base_dir=Path('.')); "
            'asyncio.run(e.warmup())"',
            file=sys.stderr,
        )
        return 3
    embed: FastEmbedProvider | None = None
    if has_models:
        embed = FastEmbedProvider(cfg.pipeline.embeddings, base_dir=ROOT)
        await embed.warmup()

    for label, hg_file, corpus_file, ret_file in suites:
        hg_cases = _load_jsonl(DATASETS_DIR / hg_file)
        report["hard_gates"][label] = _eval_hard_gates(assets, hg_cases)
        if embed is not None:
            docs = _load_jsonl(DATASETS_DIR / corpus_file)
            queries = _load_jsonl(DATASETS_DIR / ret_file)
            report["episodic_rag"][label] = await _eval_episodic_rag(
                assets=assets,
                embed=embed,
                tokenizer=tokenizer,
                docs=docs,
                queries=queries,
                session_id=f"offline_rag_{label}",
            )
        else:
            report["episodic_rag"][label] = {"skipped": True, "reason": "data/models missing"}

    if embed is not None:
        report["canon_story_rag"] = await _eval_canon_story_rag(
            assets=assets, embed=embed, tokenizer=tokenizer, character_id=cid
        )
    else:
        report["canon_story_rag"] = {"skipped": True, "reason": "data/models missing"}

    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"layer_a_offline_{ts}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("### Layer A Offline Hard Gates")
    print("| Suite | Passed | Total | Pass Rate | Failures |")
    print("| :--- | ---: | ---: | ---: | :--- |")
    for label, res in report["hard_gates"].items():
        display_label = "legacy_blind_merged" if label == "blind" else label
        fail_ids = ", ".join(f["id"] for f in res["failures"][:5]) or "-"
        print(
            f"| {display_label} | {res['passed']} | {res['total']} | "
            f"{res['pass_rate'] * 100:.1f}% | {fail_ids} |"
        )

    print("\n### Layer A Offline Hybrid Episodic RAG")
    print("| Suite | Docs | Recall@K | MRR | Short Recall | Casual FP |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for label, res in report["episodic_rag"].items():
        display_label = "legacy_blind_merged" if label == "blind" else label
        if res.get("skipped"):
            print(f"| {display_label} | - | SKIP | - | - | - |")
            continue
        print(
            f"| {display_label} | {res['corpus_docs']} | "
            f"{res['recall_hits']}/{res['recall_total']} ({res['recall_at_k'] * 100:.1f}%) | "
            f"{res['mrr']:.4f} | "
            f"{res['short_hits']}/{res['short_total']} ({res['short_recall'] * 100:.1f}%) | "
            f"{res['casual_fp']}/{res['casual_total']} ({res['casual_fp_rate'] * 100:.1f}%) |"
        )

    cs = report["canon_story_rag"]
    print("\n### Layer A Offline Canon Story Semantic RAG")
    if cs.get("skipped"):
        print(f"Skipped ({cs.get('reason', 'no canon episodes')}).")
    else:
        print(
            f"- Indexed runtime episodes: **{cs['episodes_indexed']}**\n"
            f"- Recall@2: **{cs['recall_hits']}/{cs['recall_total']} ({cs['recall_at_2'] * 100:.1f}%)**\n"
            f"- Casual FP: **{cs['casual_fp']}/{cs['casual_total']} ({cs['casual_fp_rate'] * 100:.1f}%)**"
        )
        if "paraphrase_total" in cs:
            print(
                f"- Paraphrase Recall@{cs.get('top_k_used', 3)} (production policy): "
                f"**{cs['paraphrase_recall_at_k'] * 100:.1f}% ({cs['paraphrase_total']} cases)**\n"
                f"- Hard Casual FP: **{cs.get('hard_casual_fp', 0)}/"
                f"{cs.get('hard_casual_total', 0)} ({cs.get('hard_casual_fp_rate', 0.0) * 100:.1f}%)**"
            )
    print(f"\nSaved raw offline report: {out_path}")

    any_hg_fail = any(res["failures"] for res in report["hard_gates"].values())
    threshold_fails = offline_threshold_failures(report)
    report["threshold_failures"] = threshold_fails
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if threshold_fails:
        print("Offline RAG metrics below configured thresholds:", file=sys.stderr)
        for msg in threshold_fails:
            print(f"  - {msg}", file=sys.stderr)
    if any_hg_fail or threshold_fails:
        if any_hg_fail:
            print("One or more hard-gate cases failed.", file=sys.stderr)
        return 1
    return 0
