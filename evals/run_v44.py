"""Metered Kimi paired replay. Synthetic inputs only, no QQ transport or production sessions."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from contextvars import ContextVar
from typing import Any
from unittest.mock import patch

from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.engine.layer4_post_gate.reply_review import ReplyReview

from evals.run_v43 import CID, ROOT, Budget, LocalEmbeddings, assets_for, play, provider, save

OUT = ROOT / "data/reviews/v44"
SEAL = "e949d4ee713b0ca83dc136faf396f0d7446e4978001c1c301d6043ac116b931f"
DRAFT: ContextVar[list[str]] = ContextVar("synthetic_draft")
_finish = ReplyReview.finish


def record(review: ReplyReview, draft: str) -> str:
    # Only the visible body entering soft review, never reasoning or rejected hard-gate data.
    DRAFT.get().append(draft)
    return _finish(review, draft)


class Meter(Budget):
    caps = {"old": 80, "new": 80, "tune": 30, "check": 26, "judge": 28, "confirm": 2}


def cases() -> dict[str, list[str]]:
    raw = (ROOT / "evals/datasets/v44_dialogues.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SEAL:
        raise ValueError("Unreviewed fixture")
    return dict(json.loads(raw))


def manifest(phase: str, live: bool) -> dict[str, Any]:
    files = [p for root in ("backend/engine", "configs", "prompts", "characters/"+CID, "evals")
             for p in (ROOT/root).rglob("*") if p.is_file() and p.suffix in (".py",".md",".yaml",".json")
             and (root != "evals" or p.name in ("run_v43.py", "run_v44.py", "v44_dialogues.json"))]
    return dict(phase=phase, live=live, seal=SEAL, files={
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


async def run(phase: str, live: bool) -> None:
    folder = OUT if live else OUT / "dry"
    dest = folder / phase
    dest.mkdir(exist_ok=True, parents=True)
    budget = Meter(folder/"meter.db")
    assets = assets_for("D")
    assets.get_config().pipeline.understanding.expressive_interaction = phase != "old"
    model = provider(assets, budget) if live else None
    try:
        if phase == "judge":
            from evals.v44_ballot import judge
            await judge(dest, model, budget)
            return
        spec = cases()
        metadata = manifest(phase, live)
        if live and (dest/"manifest.json").exists() and json.loads((dest/"manifest.json").read_bytes()) != metadata:
            raise ValueError("Code changed since the first attempt")
        save(dest/"manifest.json", metadata)
        pipe = assets.get_config().pipeline
        embed = LocalEmbeddings(pipe.embeddings, base_dir=ROOT)
        await embed.warmup()
        tok = PerCharacterJiebaTokenizer()
        tok.load_character_terms(CID, [t for e in assets.get_lorebook(CID).entries for t in e.triggers])
        canon = InMemoryCanonStore(assets=assets, tokenizer=tok, embedding_provider=embed,
                                   cache_dir=ROOT / pipe.embeddings.local_cache_dir)
        semaphore = asyncio.Semaphore(3)

        async def one(name: str, script: list[str]) -> None:
            async with semaphore:
                target = dest/f"{name}_D.json"
                if live and target.exists():
                    if len(json.loads(target.read_bytes())) != len(script)-2:
                        raise RuntimeError("Incomplete series")
                    return
                drafts: list[str] = []
                DRAFT.set(drafts)
                await play(name, "D", dest, phase, assets, model, budget, embed, canon, tok,
                           script=script, before_review=drafts)

        with patch.object(ReplyReview, "finish", record):
            if phase == "confirm":
                selected = [one("dev1", spec["dev1"][:3])]
            else:
                selected = [one(k, v) for k,v in spec.items() if k.startswith(
                    "q" if phase in ("old","new") else "dev") and not (phase == "check" and k == "dev2")]
            results = await asyncio.gather(*selected, return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
    finally:
        if model:
            await model.close()
        print(budget.db.execute("SELECT phase,count(*) FROM calls GROUP BY phase").fetchall())
        budget.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=Meter.caps)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.live and (not args.yes or args.limit != 240):
        parser.error("Requires --live --yes --limit 240")
    asyncio.run(run(args.phase, args.live))
