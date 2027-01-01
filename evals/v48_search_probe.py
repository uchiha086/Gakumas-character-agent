"""Public-only retrieval check. Store one response per question for paired local ranking."""
from __future__ import annotations

import argparse
import asyncio
import json
from datetime import date

from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
from backend.adapters.ds_web_api import DeepSeekWebAPI
from backend.adapters.search_factory import official_search_key
from backend.engine.layer2_context_rag.fusion_quality import merge_hits
from backend.engine.layer2_context_rag.web_facts import evaluate_web
from backend.engine.shared.models import SearchHit

from evals.run_v48_web import BASE, CAP, ROOT, TAG, Meter, save

PUBLIC = (
    "火星有几颗天然卫星", "小熊猫 大熊猫", "名古屋城最初是哪一年建造的", "日本濑户大桥通车日期",
    "濑户大桥 连接了哪两个县", "月球的直径大概多少", "日本横滨港的开港时间", "大阪通天阁现在 高度",
    "太阳系有几颗行星", "故宫最初是哪一年建造的", "南京长江大桥通车日期", "地球的直径大概多少",
    "日本神户港的开港时间", "东京塔的高度是多少米", "北京故宫的占地面积是多少", "非洲象的体重有多重",
)


async def probe(*, live: bool, yes: bool, tools: int) -> None:
    if live and (not yes or tools != CAP["tools"]):
        raise ValueError("Requires explicit authorization and the shared tool cap")
    ledger = BASE / "budget.sqlite"
    if live and not ledger.is_file():
        raise ValueError("Missing shared cumulative budget database")
    path = BASE / "runs" / "retrieval"
    path.mkdir(parents=True, exist_ok=True)
    config = FileSystemAssetProvider(ROOT).get_config()
    cfg = config.pipeline.web_search
    as_of = date(2026, 12, 30)
    meter = Meter(ledger) if live else None
    try:
        if meter:
            if meter.counts().get("tools", 0) < 9:
                raise ValueError("Budget must include the original paid attempts")
            load_dotenv_file(ROOT)
            async with meter.client("tools") as client:
                api = DeepSeekWebAPI(official_search_key(), client=client, timeout_seconds=6)
                try:
                    for i, question in enumerate(PUBLIC, 1):
                        cache = path / f"Q{i:02}.json"
                        if cache.exists():
                            continue
                        TAG.set(f"run/retrieval/test/L{i:02}/public")
                        try:
                            rows = await api.search(question, limit=cfg.fusion.candidates)
                        except Exception as exc:
                            print(i, type(exc).__name__, flush=True)
                            if meter.exhausted:
                                break
                        else:
                            save(cache, {"question": question, "pages": [
                                {"url": h.url, "title": h.title, "snippet": h.snippet} for h in rows
                            ]})
                finally:
                    await api.aclose()
        report = []
        for i, question in enumerate(PUBLIC, 1):
            cache = path / f"Q{i:02}.json"
            if not cache.exists():
                continue
            item = json.loads(cache.read_bytes())
            if item["question"] != question:
                raise ValueError("Question changed")
            hits = [SearchHit.model_validate(row) for row in item["pages"]]
            counts = {}
            fields = []
            for guided in (False, True):
                selected = merge_hits(
                    question, {"deepseek": hits}, limit=cfg.max_results, today=as_of,
                    max_snippet_chars=cfg.max_snippet_chars, trusted_domains=cfg.trusted_domains,
                    aliases=cfg.topic_terms, min_coverage=cfg.fusion.min_coverage,
                    duplicate_overlap=cfg.fusion.duplicate_overlap, guided=guided,
                )
                counts["guided" if guided else "baseline"] = len(selected)
                if guided:
                    assessment = evaluate_web(question, selected, cfg=config, today=as_of)
                    fields = [{"kind": f.name, "status": f.status} for f in assessment.fields]
            print(i, len(hits), counts["baseline"], counts["guided"], fields)
            report.append(dict(index=i, candidates=len(hits), fields=fields, **counts))
        save(path / "counts.json", report)
    finally:
        if meter:
            print("cumulative", meter.counts())
            meter.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--tools", type=int, default=0)
    args = parser.parse_args()
    asyncio.run(probe(**vars(args)))
