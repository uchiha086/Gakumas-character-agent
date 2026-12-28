"""M1 synthetic development harness. Run python -m evals.run_v4_c2c --help."""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import tomllib
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import load_dotenv_file
from backend.adapters.deepseek_client import DeepSeekLLMClient
from backend.engine.shared.models import LlmChunk
from backend.engine.shared.protocols import LLMClientProtocol

from evals.input_fingerprint import collect_eval_provenance
from evals.v4_c2c_cases import (
    ARMS,
    AUDIENCES,
    CANDIDATE,
    CID,
    DEV,
    HISTORIES,
    M0_MANIFEST_SHA256,
    M1_BASE_CARD,
    ROOT,
    Case,
    file_digest,
    load_cases,
)
from evals.v4_c2c_panel import score_panel, write_panel
from evals.v4_c2c_replay import Replay
from evals.v4_c2c_results import annotated_copy, detect_arm, review_hints, write_public_ballots
from evals.voice_pairs import case_manifest, export_pairs, fingerprint, score_pairs

MAX_REQUESTS = 56
PILOT = {"tease-1", "appetite-1"}


def _save(path: Path, data: dict[str, Any]) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    pending.replace(path)


def _request_digest(rows: list[dict[str, Any]]) -> str:
    return fingerprint([
        (row["fixture_hash"], [row["arms"][label]["request_hash"] for label in ARMS])
        for row in rows
    ])


def _seal(report: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    report["summary"].update(
        verified_cases=len(rows),
        requests_checked=len(rows) * len(ARMS),
        budget_locked=sum(arm["budget_locked"] for row in rows for arm in row["arms"].values()),
        b_exposed=sum(row["dynamic_exposed"] for row in rows),
        c_effective=sum(row["arms"]["C"]["register"] == "owner_private" for row in rows),
    )
    report["preflight_hash"] = _request_digest(rows)


class MeteredGenerator:
    """Reserve and persist each request before dispatch, including any failed request."""

    def __init__(self, client: LLMClientProtocol, out: Path, budget: int) -> None:
        self.client = client
        self.path = out / "calls.jsonl"
        self.path.touch(exist_ok=False)
        self.budget = budget
        self.used: set[str] = set()
        self.current = ""
        self.fatal = False
        self.problem = ""

    async def stream_chat(self, **kwargs: Any) -> AsyncIterator[LlmChunk]:
        if not self.current or self.current in self.used or len(self.used) >= self.budget:
            raise RuntimeError("Refusing duplicate or over-budget generation")
        self.used.add(self.current)
        self.problem = ""
        with self.path.open("a", encoding="utf8") as stream:
            stream.write(json.dumps({"n": len(self.used), "case_arm": self.current,
                                     "at": datetime.now(UTC).isoformat()}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            async for chunk in self.client.stream_chat(**kwargs):
                yield chunk
        except Exception as exc:
            # Never serialize provider exceptions, URLs, user content or credential material.
            self.problem = type(exc).__name__
            self.fatal = getattr(exc, "status_code", 0) in (400, 401, 402, 403, 404, 429)
            raise

    async def complete_json(self, **kwargs: Any) -> str:
        raise RuntimeError("Auxiliary model calls are prohibited")

    async def complete_text(self, **kwargs: Any) -> str:
        raise RuntimeError("Auxiliary model calls are prohibited")


async def _generate(
    lab: Replay, cases: list[Case], report: dict[str, Any], out: Path, client: LLMClientProtocol,
) -> None:
    budget = len(cases) * len(ARMS)
    if not 0 < budget <= MAX_REQUESTS or len(report["rows"]) != len(cases) or report["errors"]:
        raise ValueError("Unverified or over-budget request set")
    provider = MeteredGenerator(client, out, budget)
    count = 0
    # Counterbalance first/last positions while preserving the synthetic topic pairs.
    for index, (case, row) in enumerate(zip(cases, report["rows"], strict=True)):
        order = ARMS[index % 4:] + ARMS[:index % 4]
        for label in order:
            provider.current = f"{case.id}/{label}"
            provider.problem = ""
            target = row["arms"][label]
            try:
                data = await lab.generate(case, label, provider, expected=target["request_hash"])
                target.update(data, warnings=review_hints(case.id, data))
                count += 1
            except Exception as exc:
                reason = provider.problem or lab.client.fault or type(exc).__name__
                report["errors"].append({"id": case.id, "arm": label, "reason": reason})
                row["status"] = "failed_generation"
                target["warnings"] = [reason]
            report["summary"]["live_calls"] = len(provider.used)
            report["summary"]["generated"] = count
            _save(out / "report.json", report)
            print(f"{provider.current}   {count} / {budget}  ({len(provider.used)} calls)", flush=True)
            if (provider.fatal or lab.client.fault == "request_changed_after_preflight"
                    or (report["errors"] and report["errors"][-1]["reason"] in
                        {"KeyError", "IndexError", "TypeError", "ValueError", "AttributeError"})):
                return


def blind_report(report: dict[str, Any], arm: str) -> dict[str, Any]:
    rows, summary = report["rows"], report["summary"]
    planned = len(rows) * len(ARMS)
    if (report["mode"] not in ("live", "injected") or report["status"] != "pass" or not rows
            or report["errors"] or len(rows) != summary["planned_cases"] or planned > MAX_REQUESTS
            or planned != summary["generated"] or planned != summary["live_calls"]
            or planned != summary["requests_checked"] or report["scope"] != "synthetic_dev_only"
            or report["preflight_hash"] != _request_digest(rows)):
        raise ValueError("Incomplete, failed or offline runs cannot generate ballots")
    if report["provenance"]["input_hashes"].get("cases") != file_digest(DEV):
        raise ValueError("Development set changed since generation")
    cases = {case.id: case for case in load_cases()}
    # The first complete pilot predates explicit manifests. Its source hash and every
    # individual fixture must agree with the entire, pinned development set.
    expected = {cid: case.fixture_hash for cid, case in cases.items()}
    observed = {row["id"]: row["fixture_hash"] for row in rows}
    if (len(observed) != len(rows) or observed != report.get("declared_cases", expected)
            or (report["mode"] == "live" and observed != expected)):
        raise ValueError("Case set differs from the run manifest")
    for row in rows:
        case = cases.get(row["id"])
        if (not case or case.fixture_hash != row["fixture_hash"] or case.text != row["question"]
                or list(case.history or ()) != list(row["history"] or ())
                or row["audience"] != "owner" or row["history_mode"] != "fixed" or set(row["arms"]) != set(ARMS)
                or any(not str(a.get("answer") or "").strip() for a in row["arms"].values())):
            raise ValueError("Missing or out-of-scope paired answer")
    items = []
    for row in report["rows"]:
        answer = row["arms"][arm]
        if not answer["answer"] or row["status"] != "verified":
            raise ValueError("Invalid generation")
        history = row["history"]
        question = row["question"]
        if history:
            prior_answer = history[1].partition("]")[2] or history[1]
            question = f"上文　{history[0]}\n琴音　{prior_answer}\n本轮　{question}"
        items.append({"id": row["id"], "question": question, "answer": answer["answer"],
                      "fixture_hash": row["fixture_hash"], "channel": row["audience"],
                      "dynamic_exposed": row["dynamic_exposed"]})
    return {
        "character_id": CID, "label": arm, "reference_mode": "synthetic_dev_only",
        "input_hashes": report["provenance"]["input_hashes"],
        "pair_context": {
            "model": report["provenance"]["dialogue_model"],
            "build": report["provenance"]["code_tree_hash"],
            "sampling": fingerprint([r["arms"][arm]["sampling"] for r in report["rows"]]),
            "manifest": case_manifest(items), "run": report["run_id"],
            "requests": report["preflight_hash"], "mode": report["mode"],
        },
        "drift_items": items,
    }


def _export_ballots(report: dict[str, Any], out: Path) -> None:
    a = blind_report(report, "A")
    for arm in ARMS[1:]:
        folder = out / "ballots" / f"A_vs_{arm}"
        _, key = export_pairs(a, blind_report(report, arm), folder)
        vault = out / "keys"
        vault.mkdir(exist_ok=True)
        key.replace(vault / f"A_vs_{arm}.csv")
    write_public_ballots(out)
    write_panel(report, out)


def score_sheet(report: dict[str, Any], folder: Path, sheet: Path, mode: str = "auto") -> dict[str, Any]:
    baseline = blind_report(report, "A")
    if mode == "auto":
        with sheet.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
        mode = "panel" if header[:2] == ["batch", "item"] else detect_arm(sheet, folder)
    if mode == "panel":
        return score_panel(report, folder, sheet)
    if mode not in ARMS[1:]:
        raise ValueError("Unknown ballot type")
    key = folder / "keys" / f"A_vs_{mode}.csv"
    return score_pairs(sheet, key, baseline, blind_report(report, mode))


def write_html(report: dict[str, Any], out: Path) -> None:
    from evals.v4_c2c_view import render_report

    (out / "index.html").write_text(render_report(annotated_copy(report)), encoding="utf8")


async def run(
    out: Path, *, audience: str = "owner", history: str = "fixed", selector: str = "all",
    bge: bool = False, live: bool = False, yes: bool = False,
    injected: LLMClientProtocol | None = None, html: bool = True,
) -> dict[str, Any]:
    if live and (not yes or injected is not None):
        raise ValueError("Real model access requires --live --yes and no injected client")
    cases = load_cases(audience=audience, history=history, selector="all" if selector == "pilot" else selector)
    if selector == "pilot":
        cases = [c for c in cases if c.id.split(".")[0] in PILOT]
    if (live or injected is not None) and (
        not 0 < len(cases) * len(ARMS) <= MAX_REQUESTS
        or audience != "owner" or history != "fixed"
    ):
        raise ValueError("Generation is limited to the 14 fixed synthetic C2C Owner cases")
    if live and (selector != "all" or len(cases) != MAX_REQUESTS // len(ARMS)):
        raise ValueError("The live M1 comparison requires the complete 14-case manifest. Use --pairs for offline runs.")
    if live and not bge:
        raise ValueError("Use --rag bge for paid comparisons against the local retrieval baseline")
    mode = "live" if live else "injected" if injected is not None else "offline"
    out.mkdir(parents=True, exist_ok=False)
    started = datetime.now(UTC)
    print(f"Mode {mode} | {len(cases)} fixtures | {len(cases) * 4 if live else 0} paid calls max", flush=True)
    async with Replay(bge=bge) as lab:
        cfg = lab.assets.get_config().pipeline
        inputs = collect_eval_provenance(
            embedding_model=cfg.embeddings.model if bge else None, dialogue_model=cfg.models.dialogue_generator,
        )
        inputs["input_hashes"].update({"candidate": file_digest(CANDIDATE), "cases": file_digest(DEV),
                                        "baseline": M0_MANIFEST_SHA256,
                                        "m1_base_card": lab.assets.base_card_sha256,
                                        "pipeline_config": lab.assets.pipeline_config_sha256,
                                        "gate_rules": lab.assets.gate_rules_sha256})
        inputs["config_revision"] = lab.assets.config_revision
        inputs["gate_revision"] = lab.assets.gate_revision
        inputs["m1_base_card_path"] = M1_BASE_CARD.relative_to(ROOT).as_posix()
        inputs["project_version"] = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"]["version"]
        inputs["entrypoint"] = "evals.run_v4_c2c"
        inputs["effective_config"] = fingerprint(lab.assets.get_config().model_dump(mode="json"))
        inputs["card_versions"] = {k: card.version for k, card in lab.ctx.cards.items()}
        report: dict[str, Any] = {
            "run_id": started.strftime("%Y%m%dT%H%M%S%fZ"), "mode": mode,
            "status": "incomplete", "provenance": inputs, "rag": "bge" if bge else "lexical",
            "scope": "synthetic_dev_only", "auxiliary": "fixed", "web": False,
            "declared_cases": {case.id: case.fixture_hash for case in cases},
            "summary": {"planned_cases": len(cases), "live_calls": 0, "generated": 0,
                        "paid_limit": len(cases) * len(ARMS) if live else 0},
            "examples": {k: [ex.model_dump(exclude_none=True) for ex in lab.ctx.cards[k].few_shot_examples[:6]]
                         for k in ("A", "D")},
            "rows": [], "errors": [],
        }
        _save(out / "report.json", report)
        for i, case in enumerate(cases, 1):
            try:
                report["rows"].append(await lab.compare(case))
            except Exception as exc:
                reason = str(exc) if isinstance(exc, (RuntimeError, ValueError)) else type(exc).__name__
                report["errors"].append({"id": case.id, "arm": "preflight", "reason": reason[:180]})
            if i % 14 == 0 or i == len(cases):
                print(f"Checked {i} / {len(cases)} cases. Failures {len(report['errors'])}", flush=True)
        _seal(report, report["rows"])
        _save(out / "report.json", report)
        if mode != "offline" and not report["errors"]:
            estimates = sum(arm["estimated_tokens"] for row in report["rows"] for arm in row["arms"].values())
            print(f"Estimated generator input {estimates:,} tokens. No provider retries.", flush=True)
            if live:
                load_dotenv_file(ROOT)
                provider = cfg.llm_provider
                key = os.environ.get(provider.api_key_env, "").strip()
                if not key:
                    raise ValueError(f"Missing key in {provider.api_key_env}")
                client = DeepSeekLLMClient(
                    api_key=key, base_url=os.environ.get("DEEPSEEK_BASE_URL") or provider.base_url,
                    max_retries=0, trust_env=provider.trust_env,
                )
                try:
                    await _generate(lab, cases, report, out, client)
                finally:
                    await client.close()
            elif injected is not None:
                await _generate(lab, cases, report, out, injected)
    report["status"] = "fail" if report["errors"] else "pass"
    if (mode != "offline" and report["summary"]["generated"] != len(cases) * len(ARMS)
            and not report["errors"]):
        report["status"] = "incomplete"
    _save(out / "report.json", report)
    if mode != "offline" and report["status"] == "pass":
        _export_ballots(report, out)
    if html:
        write_html(report, out)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="M1 合成私聊对照。默认断开外网，所有会话只在内存中创建。")
    parser.add_argument("--audience", choices=(*AUDIENCES, "all"), default="owner")
    parser.add_argument("--history", choices=(*HISTORIES, "all"), default="fixed")
    parser.add_argument("--pairs", default="all", help="离线可选 all、pilot（T8/T10）或半角逗号分隔的题组，如 tease,appetite")
    parser.add_argument("--rag", choices=["lexical", "bge"], default="lexical")
    parser.add_argument("--out-dir", type=Path, help="新的输出目录。拒绝覆盖已有结果")
    parser.add_argument("--live", action="store_true", help="只对固定合成制作人题调用模型，需要 --yes --rag bge")
    parser.add_argument("--yes", action="store_true", help="确认本次主模型费用，最多 56 次")
    parser.add_argument("--view-report", type=Path, help="从现有 report.json 离线重建页面")
    parser.add_argument("--score", choices=("auto", "panel", "B", "C", "D"), help="离线核验盲票。auto 识别四选或两两票")
    parser.add_argument("--source-report", type=Path)
    parser.add_argument("--sheet", type=Path)
    args = parser.parse_args()
    if (args.view_report or args.score) and args.live:
        parser.error("Offline actions cannot be combined with --live")
    try:
        if args.view_report:
            source = json.loads(args.view_report.read_text(encoding="utf8"))
            write_html(source, args.view_report.parent)
            return 0
        if args.score:
            if not args.source_report or not args.sheet:
                parser.error("Use --source-report and --sheet")
            report = json.loads(args.source_report.read_text(encoding="utf8"))
            score = score_sheet(report, args.source_report.parent, args.sheet, args.score)
            print(json.dumps(score, indent=2, ensure_ascii=False))
            return 0
        out = args.out_dir or ROOT / "data/v4_c2c" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        result = asyncio.run(run(out, audience=args.audience, history=args.history, selector=args.pairs,
                                 bge=args.rag == "bge", live=args.live, yes=args.yes))
        print(f"{out / 'index.html'}\n{result['status']}: {result['summary']}")
        return 0 if result["status"] == "pass" else 1
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(f"M1: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
