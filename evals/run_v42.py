"""2 x 2 synthetic DM experiment. The only paid operations are recorded before dispatch."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sqlite3
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.deepseek_client import DeepSeekLLMClient
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.qq_bot.audience import speaker_policy_for_actor, verified_qq_audience
from backend.adapters.qq_bot.session_router import QQIncomingMessage, build_session_id
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import LlmChunk

from evals.v4_c2c_cases import CID, ROOT
from evals.v4_c2c_replay import LocalEmbeddings, ReplayClient

OUT = ROOT / "data/reviews/v42_1229"
SEALED = "0faa4a3c707d0c5740ffdac36cf2edc750d644fbacc0b73fa0c3d318c0c6edfe"
ARMS = {"A": (False, "base"), "B": (False, "profile"), "C": (True, "base"), "D": (True, "profile")}
CAPS = {"pre": 16, "post": 16, "final": 192, "judge": 12, "repair": 4}
Row = dict[str, Any]


def fixtures() -> dict[str, list[str]]:
    raw = (ROOT / "evals/datasets/v42_dialogues.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SEALED:
        raise ValueError("Unreviewed fixture")
    return dict(json.loads(raw))


def save(p: Path, obj: Any) -> None:
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def assets_for(arm: str) -> FileSystemAssetProvider:
    assets = FileSystemAssetProvider(ROOT)
    voice = assets.get_config().pipeline.context_budget.voice_anchor_rag
    voice.natural_bilingual, voice.private_library = ARMS[arm]  # type: ignore[assignment]
    if not assets.get_voice_anchors(CID)._profile_pairs:
        raise RuntimeError("Profile not loaded")
    return assets


class Budget:
    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS calls(tag TEXT PRIMARY KEY, phase TEXT, model TEXT, digest TEXT)")

    def charge(self, phase: str, tag: str, model: str, messages: Any) -> None:
        digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            total, used = self.db.execute(
                "SELECT count(*),coalesce(sum(phase=?),0) FROM calls", (phase,)
            ).fetchone()
            if total >= 240 or used >= CAPS[phase]:
                raise ValueError("Paid ceiling reached")
            self.db.execute("INSERT INTO calls VALUES (?,?,?,?)", (f"{phase}/{tag}", phase, model, digest))


def provider(assets: FileSystemAssetProvider) -> DeepSeekLLMClient:
    load_dotenv_file(ROOT)
    p = assets.get_config().pipeline.llm_provider
    return DeepSeekLLMClient(api_key=os.environ[p.api_key_env], max_retries=0, trust_env=p.trust_env,
                             base_url=os.getenv("DEEPSEEK_BASE_URL") or p.base_url)


class Client(ReplayClient):
    def __init__(self, model: DeepSeekLLMClient | None, budget: Budget, phase: str) -> None:
        super().__init__()
        self.upstream, self.budget, self.phase, self.tag = model, budget, phase, ""

    async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        if not self.upstream:
            return await super().understand_json(**kwargs)
        self.budget.charge(self.phase, self.tag+"/read", kwargs["model"], kwargs["messages"])
        return await self.upstream.understand_json(**kwargs)

    async def stream_chat(self, **kwargs: Any) -> AsyncIterator[LlmChunk]:
        if not self.upstream:
            yield LlmChunk(delta="[expr:happy]今天的夸奖我收下啦。")
            return
        self.budget.charge(self.phase, self.tag+"/answer", kwargs["model"], kwargs["messages"])
        async for part in self.upstream.stream_chat(**kwargs):
            yield part


async def play(name: str, arm: str, dest: Path, phase: str, assets: FileSystemAssetProvider,
               model: DeepSeekLLMClient | None, budget: Budget, embed: LocalEmbeddings, canon: InMemoryCanonStore,
               tokenizer: PerCharacterJiebaTokenizer) -> None:
    who, _, *turns = fixtures()[name]
    if phase == "repair":
        turns = turns[:1]
    owner = who == "owner"
    now = datetime(2026, 12, 29, 9, 30, tzinfo=UTC)
    event = QQIncomingMessage(channel_type="c2c", msg_id=name, content=turns[0], user_openid="fictional_"+who)
    sid = build_session_id(event, "per_user")
    proof = verified_qq_audience(event, session_id=sid, owner_lock=True, owner_match=owner)
    policy = speaker_policy_for_actor(is_owner=owner)
    client = Client(model, budget, phase)
    store = SQLiteSessionStore(":memory:", tokenizer=tokenizer)
    await store.initialize()
    engine = TurnOrchestrator(assets=assets, store=store, llm_client=client, embedding_provider=embed, canon_store=canon)
    rows = []
    try:
        state = assets.get_initial_state(CID, sid)
        state.last_interaction_at = now
        await store.create_session(state)
        for i, q in enumerate(turns, 1):
            client.tag = f"{name}/{arm}/{i}"
            tr: Row = {}
            async for ev in engine.run_turn_stream(
                session_id=sid, user_input=q, now=now+timedelta(seconds=40*i), speaker_policy=policy,
                verified_audience=proof,
            ):
                if ev.event == "trace_complete":
                    tr = ev.data
            await engine.drain_session_jobs(sid)
            if not tr or tr["aborted"] or tr["post_gate"]["used_fallback"] or not tr["final_output"].strip():
                raise RuntimeError(f"{client.tag}: invalid response")
            audit = tr["rag_retrieval"]["retrieval_status"]
            assert audit["voice"]["register"] == ("owner_private" if owner else "private_default")
            assert not tr["has_web_research"] and (not model or tr["cache_metrics"]["completion_tokens"] > 0)
            rows.append(dict(question=q, answer=tr["final_output"], model=tr["dialogue_model"], sampling=tr["sampling"],
                             system=tr["system_prompt_hash"], request=tr["request_hash"], tokens=tr["cache_metrics"],
                             reader=audit.get("understanding", {}), hits=tr["lorebook_hits"], voice=audit["voice"],
                             elapsed=tr["latency_ms"]["visible_ttft_ms"], search=tr["search_reason"]))
            save(dest / f"{name}_{arm}.json", rows)
        print("done", name, arm, flush=True)
    finally:
        await engine.shutdown()
        await store.close()


async def run(phase: str, live: bool) -> None:
    dest = OUT / (phase if live else "dry_"+phase)
    dest.mkdir(exist_ok=not live or phase == "judge", parents=True)
    budget = Budget(OUT/("meter.db" if live else "dry.db"))
    arms = {a: assets_for(a) for a in ARMS}
    base = arms["D"]
    model = provider(base) if live else None
    try:
        if phase == "judge":
            from evals.v42_ballot import judge
            await judge(dest, model, budget, base.get_config().pipeline.models.dialogue_generator)
            return
        pipe = base.get_config().pipeline
        embed = LocalEmbeddings(pipe.embeddings, base_dir=ROOT)
        await embed.warmup()
        tokenizer = PerCharacterJiebaTokenizer()
        tokenizer.load_character_terms(CID, [t for e in base.get_lorebook(CID).entries for t in e.triggers])
        canon = InMemoryCanonStore(assets=base, tokenizer=tokenizer, embedding_provider=embed,
                                   cache_dir=ROOT / pipe.embeddings.local_cache_dir)
        files = [p for root in ("backend/engine","configs","prompts","characters/"+CID,"evals")
                 for p in (ROOT/root).rglob("*") if p.is_file() and p.suffix in (".py",".md",".yaml",".json")
                 and (root!="evals" or "v42" in p.name)]
        save(dest/"manifest.json", {"live": live, "arms": ARMS, "sealed": SEALED,
            "files": {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}})
        for name in fixtures():
            if phase == "repair":
                if name not in ("q3", "q5"):
                    continue
            elif name.startswith("q") != (phase=="final"):
                continue
            labels = list(ARMS) if phase=="final" else ["D"]
            await asyncio.gather(*(play(name,a,dest,phase,arms[a],model,budget,embed,canon,tokenizer) for a in labels))
    finally:
        if model:
            await model.close()
        print(budget.db.execute("SELECT phase,count(*) FROM calls GROUP BY phase").fetchall())
        budget.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=CAPS)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.live and (not args.yes or args.limit != 240):
        parser.error("Requires --live --yes --limit 240 (shared ledger including judges)")
    asyncio.run(run(args.phase, args.live))
