#!/usr/bin/env python3
"""Phase 0A Spike — BGE-small-zh-v1.5 cosine distribution + per-character jieba FTS5 + RRF probe.

Uses 30 Chinese/bilingual memories x 20 queries (10 recall + 10 casual) from spike/kotone_draft.py.
Supports --dry-run for 100% offline verification without downloading the embedding model.

Usage:
  python spike/rag_probe.py --dry-run
  python spike/rag_probe.py --save-json data/spike_rag_report.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from kotone_draft import (  # noqa: E402
    KOTONE_LORE_TERMS,
    KOTONE_RAG_MEMORIES,
    KOTONE_RAG_QUERIES,
    ROOT,
    configure_utf8_stdio,
    load_dotenv_if_present,
    load_v21_configs,
)


def _check_optional_deps() -> dict[str, bool]:
    status: dict[str, bool] = {}
    for mod in ("fastembed", "jieba", "numpy"):
        try:
            __import__(mod)
            status[mod] = True
        except Exception:
            status[mod] = False
    return status


def _build_fts_conn(memories: list[dict[str, Any]], use_jieba: bool) -> tuple[sqlite3.Connection, Any]:
    tokenizer = None
    if use_jieba:
        import jieba

        # Per-character isolated jieba.Tokenizer() instance (v2.1 invariant)
        tokenizer = jieba.Tokenizer()
        for term in KOTONE_LORE_TERMS:
            tokenizer.add_word(term)

    def seg(text: str) -> str:
        if tokenizer is not None:
            return " ".join(tok.strip() for tok in tokenizer.cut_for_search(text) if tok.strip())
        # Offline fallback when jieba is not installed yet
        return " ".join(ch for ch in text if not ch.isspace())

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE mem_fts USING fts5(doc_id UNINDEXED, body)")
    for mem in memories:
        full = f"{mem['content']} {' '.join(mem.get('entities', []))}"
        conn.execute("INSERT INTO mem_fts(doc_id, body) VALUES (?, ?)", (mem["doc_id"], seg(full)))
    return conn, seg


def _query_bm25(conn: sqlite3.Connection, seg: Any, query: str, limit: int = 10) -> list[str]:
    tokens = [tok for tok in seg(query).split() if tok.strip()]
    if not tokens:
        return []
    safe_tokens = [tok.replace('"', "") for tok in tokens if tok.replace('"', "")]
    if not safe_tokens:
        return []
    fts_query = " OR ".join(f'"{t}"' for t in safe_tokens)
    try:
        rows = conn.execute(
            "SELECT doc_id FROM mem_fts WHERE mem_fts MATCH ? ORDER BY bm25(mem_fts) LIMIT ?",
            (fts_query, limit),
        ).fetchall()
        return [r[0] for r in rows]
    except sqlite3.OperationalError:
        return []


def run_dry_run(pipeline_cfg: dict[str, Any]) -> int:
    print("=== Phase 0A RAG Probe (--dry-run, 100% offline) ===\n")
    errors: list[str] = []

    emb = pipeline_cfg["embeddings"]
    q_prefix = emb.get("query_instruction_prefix", "")
    d_prefix = emb.get("document_instruction_prefix", None)
    if not isinstance(q_prefix, str) or not q_prefix.strip():
        errors.append("embeddings.query_instruction_prefix must be non-empty")
    if d_prefix != "":
        errors.append(f"embeddings.document_instruction_prefix must be '', got {d_prefix!r}")
    print(f"[PASS] BGE prefixes ok (model={emb['model']}, query_prefix_len={len(q_prefix)}, doc_prefix='')")

    doc_ids = {m["doc_id"] for m in KOTONE_RAG_MEMORIES}
    recalls = [q for q in KOTONE_RAG_QUERIES if q["kind"] == "recall"]
    casuals = [q for q in KOTONE_RAG_QUERIES if q["kind"] == "casual"]
    for q in KOTONE_RAG_QUERIES:
        for exp in q["expected_doc_ids"]:
            if exp not in doc_ids:
                errors.append(f"Query {q['id']} references unknown doc_id '{exp}'")
    print(
        f"[PASS] Corpus integrity ok ({len(KOTONE_RAG_MEMORIES)} memories, "
        f"{len(recalls)} recall queries, {len(casuals)} casual negatives)"
    )

    deps = _check_optional_deps()
    print(f"[INFO] Optional deps readiness: {deps}")
    conn, seg = _build_fts_conn(KOTONE_RAG_MEMORIES, use_jieba=deps["jieba"])
    hits = _query_bm25(conn, seg, "花海咲季", limit=5)
    mode = "isolated jieba.Tokenizer()" if deps["jieba"] else "char-token fallback (install jieba for live)"
    print(f"[INFO] In-memory SQLite FTS5 smoke test ({mode}) -> query='花海咲季' hits={hits}")
    if "mem_03" not in hits:
        errors.append(f"FTS5 smoke test expected 'mem_03' in hits for '花海咲季', got {hits}")

    hf = os.environ.get("HF_ENDPOINT", "")
    print(f"[INFO] HF_ENDPOINT={'<unset (CN users may set https://hf-mirror.com)>' if not hf else hf}")

    if errors:
        print("\nDry-run FAILED:", file=sys.stderr)
        for e in errors:
            print(f"- {e}", file=sys.stderr)
        return 1
    print("\n[PASS] All Phase 0A RAG offline dry-run checks passed.")
    return 0


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 4)


def run_live(args: argparse.Namespace, pipeline_cfg: dict[str, Any]) -> int:
    deps = _check_optional_deps()
    missing = [k for k, ok in deps.items() if not ok]
    if missing:
        print(
            f"Missing required packages for live RAG probe: {missing}.\n"
            'Install them with: pip install -e ".[spike]"',
            file=sys.stderr,
        )
        return 2

    import numpy as np
    from fastembed import TextEmbedding

    emb_cfg = pipeline_cfg["embeddings"]
    rag_cfg = pipeline_cfg["context_budget"]["episodic_rag"]
    model_name = emb_cfg["model"]
    cache_dir = os.environ.get("EMBEDDING_CACHE_DIR") or emb_cfg.get("local_cache_dir", "./data/models")
    q_prefix = emb_cfg["query_instruction_prefix"]
    d_prefix = emb_cfg["document_instruction_prefix"]
    top_k = int(rag_cfg["top_k"])
    rrf_k = int(rag_cfg["rrf_k"])
    bm25_floor = float(rag_cfg["bm25_min_cosine_floor"])

    hf = os.environ.get("HF_ENDPOINT", "")
    print(f"=== [Live] Phase 0A RAG Probe ({model_name}) ===")
    print(f"cache_dir={cache_dir}, HF_ENDPOINT={hf or '<default>'}")

    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    def _embed_sync() -> tuple[Any, Any]:
        model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        doc_texts = [f"{d_prefix}{m['content']}" for m in KOTONE_RAG_MEMORIES]
        q_texts = [f"{q_prefix}{q['query']}" for q in KOTONE_RAG_QUERIES]
        doc_vecs = np.array(list(model.embed(doc_texts)), dtype=np.float32)
        q_vecs = np.array(list(model.embed(q_texts)), dtype=np.float32)
        doc_vecs /= np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-12
        q_vecs /= np.linalg.norm(q_vecs, axis=1, keepdims=True) + 1e-12
        return doc_vecs, q_vecs

    # Honoring v2.1 invariant: run sync ONNX inference via asyncio.to_thread()
    doc_vecs, q_vecs = asyncio.run(asyncio.to_thread(_embed_sync))
    sim_matrix = q_vecs @ doc_vecs.T

    conn, seg = _build_fts_conn(KOTONE_RAG_MEMORIES, use_jieba=True)
    doc_ids = [m["doc_id"] for m in KOTONE_RAG_MEMORIES]
    id_to_idx = {d: i for i, d in enumerate(doc_ids)}

    pos_top1: list[float] = []
    pos_expected: list[float] = []
    neg_top1: list[float] = []

    for qi, q in enumerate(KOTONE_RAG_QUERIES):
        sims = sim_matrix[qi]
        top1 = float(np.max(sims))
        if q["kind"] == "recall":
            pos_top1.append(top1)
            for exp_id in q["expected_doc_ids"]:
                pos_expected.append(float(sims[id_to_idx[exp_id]]))
        else:
            neg_top1.append(top1)

    print("\n--- Cosine Distributions ---")
    print(
        f"Recall expected-doc cosine: min={_percentile(pos_expected, 0):.4f} "
        f"P10={_percentile(pos_expected, 0.1):.4f} median={_percentile(pos_expected, 0.5):.4f} "
        f"max={_percentile(pos_expected, 1):.4f}"
    )
    print(
        f"Casual negative top-1 cosine: median={_percentile(neg_top1, 0.5):.4f} "
        f"P90={_percentile(neg_top1, 0.9):.4f} P95={_percentile(neg_top1, 0.95):.4f} "
        f"max={_percentile(neg_top1, 1):.4f}"
    )

    print(f"\n--- Threshold Sweep (Pure-Cosine-Gated RRF, bm25_floor={bm25_floor}, top_k={top_k}) ---")
    sweep: list[dict[str, Any]] = []
    for thr in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        rec_hits = 0
        rec_total = 0
        neg_fp = 0
        neg_total = 0
        for qi, q in enumerate(KOTONE_RAG_QUERIES):
            sims = sim_matrix[qi]
            vec_order = [doc_ids[i] for i in np.argsort(-sims)]
            vec_rank = {d: r + 1 for r, d in enumerate(vec_order)}
            bm25_order = _query_bm25(conn, seg, q["query"], limit=10)
            bm25_rank = {d: r + 1 for r, d in enumerate(bm25_order)}

            admitted: list[tuple[float, str]] = []
            for d in doc_ids:
                cos = float(sims[id_to_idx[d]])
                in_bm25 = d in bm25_rank
                if cos >= thr or (in_bm25 and cos >= bm25_floor):
                    rrf = 1.0 / (rrf_k + vec_rank[d])
                    if in_bm25:
                        rrf += 1.0 / (rrf_k + bm25_rank[d])
                    admitted.append((rrf, d))
            admitted.sort(reverse=True)
            picked = [d for _, d in admitted[:top_k]]

            if q["kind"] == "recall":
                rec_total += 1
                if any(exp in picked for exp in q["expected_doc_ids"]):
                    rec_hits += 1
            else:
                neg_total += 1
                if picked:
                    neg_fp += 1

        row = {
            "threshold": thr,
            "recall_at_k": round(rec_hits / max(1, rec_total), 3),
            "casual_fp_rate": round(neg_fp / max(1, neg_total), 3),
        }
        sweep.append(row)
        print(
            f"  thr={thr:.2f}: Recall@{top_k}={rec_hits}/{rec_total} ({row['recall_at_k']:.0%}) | "
            f"Casual FP={neg_fp}/{neg_total} ({row['casual_fp_rate']:.0%})"
        )

    if args.save_json:
        report = {
            "model": model_name,
            "bm25_min_cosine_floor": bm25_floor,
            "pos_expected_cosine": {
                "min": _percentile(pos_expected, 0),
                "p10": _percentile(pos_expected, 0.1),
                "median": _percentile(pos_expected, 0.5),
                "max": _percentile(pos_expected, 1),
            },
            "neg_top1_cosine": {
                "median": _percentile(neg_top1, 0.5),
                "p90": _percentile(neg_top1, 0.9),
                "p95": _percentile(neg_top1, 0.95),
                "max": _percentile(neg_top1, 1),
            },
            "sweep": sweep,
        }
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[INFO] Saved JSON report to {out_path}")
    return 0


def main() -> int:
    configure_utf8_stdio()
    load_dotenv_if_present(ROOT)
    pipeline_cfg, _ = load_v21_configs(ROOT)

    parser = argparse.ArgumentParser(description="Phase 0A RAG Spike probe (BGE + isolated jieba FTS5 + RRF).")
    parser.add_argument("--dry-run", action="store_true", help="Run offline corpus & FTS5 checks without model download.")
    parser.add_argument("--save-json", default="", help="Optional path to save live JSON results.")
    args = parser.parse_args()

    if args.dry_run:
        return run_dry_run(pipeline_cfg)
    return run_live(args, pipeline_cfg)


if __name__ == "__main__":
    raise SystemExit(main())
