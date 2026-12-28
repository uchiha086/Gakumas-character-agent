"""Synthetic multi-turn QQ private chat development test. Only main generation may go live."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import load_dotenv_file
from backend.adapters.deepseek_client import DeepSeekLLMClient
from backend.adapters.qq_bot.audience import speaker_policy_for_actor, verified_qq_audience
from backend.adapters.qq_bot.formatter import sanitize_for_qq
from backend.adapters.qq_bot.session_router import build_session_id
from backend.engine.shared.models import LlmChunk

from evals.run_v4_c2c import MeteredGenerator, _save
from evals.v4_c2c_cases import CID, ROOT, file_digest, load_cases
from evals.v4_c2c_replay import Replay, ReplayClient, _event
from evals.v4_release_inputs import current_build
from evals.v4_voice_lab import FOLLOWUPS, CurrentAssets, provenance
from evals.voice_pairs import fingerprint

EXTRA = ROOT / "evals/datasets/v4_experience.json"
Row = dict[str, Any]


def scenes() -> dict[str, dict[str, Row]]:
    base = json.loads(FOLLOWUPS.read_bytes())
    data: dict[str, dict[str, Row]] = json.loads(EXTRA.read_bytes())
    if (fingerprint(base) != "5084c93b228b1421a12405173f782fae34d7e13e1a2459e4131832e778f8cd01"
            or fingerprint(data) != "493bbbc464d772c31101c444a1f2e0c782d8af2daa17138bb2b25f19b7461f3b"):
        raise ValueError("Only reviewed synthetic fixtures can be used.")
    for name, script in base["scripts"].items():
        data["initial"][name]["turns"] = script["turns"]
    return data


def plan(recheck: list[str]) -> list[tuple[str, str, Row]]:
    sets = scenes()
    if not recheck:
        return [(scene, arm, spec) for n, (scene, spec) in enumerate(sets["initial"].items())
                for arm in (("A", "G") if n % 2 == 0 else ("G", "A"))]
    if len(recheck) != 2 or len(set(recheck)) != 2 or not set(recheck) <= sets["initial"].keys():
        raise ValueError("Select two different initial sessions for the retest.")
    return ([(s, "G2", sets["initial"][s]) for s in recheck]
            + [(scene, arm, spec) for n, (scene, spec) in enumerate(sets["fresh"].items())
               for arm in (("G2", "A") if n % 2 == 0 else ("A", "G2"))])


class PrivateClient(ReplayClient):
    lab: Replay
    owner: bool

    async def stream_chat(self, **kwargs: Any) -> AsyncIterator[LlmChunk]:
        p = self.lab.ctx.prompt
        cfg = self.lab.assets.get_config().pipeline
        note = self.lab.assets.variants["A"].speech_style.private_cue(
            cfg.context_budget.voice_anchor_rag.private_library, verified=True,
        )
        if (not p or p.exceeds_budget or p.messages != kwargs["messages"]
                or kwargs["model"] != cfg.models.dialogue_generator
                or p.voice_register != ("owner_private" if self.owner else "private_default")
                or p.ephemeral_tail.count(note) != int(self.owner)
                or any(note in m["content"] for m in p.messages[:-1])):
            raise ValueError("Unexpected request, model or audience")
        self.expected = fingerprint([p.messages, kwargs["model"], kwargs["sampling"]])
        async for chunk in super().stream_chat(**kwargs):
            yield chunk


async def conversation(
    lab: Replay, client: PrivateClient, meter: MeteredGenerator | None, scene: str, arm: str,
    spec: Row, report: Row, out: Path,
) -> None:
    case = replace(load_cases(audience=spec["audience"], history="empty")[0], id=scene, text=spec["turns"][0])
    event, _ = _event(case)
    sid = build_session_id(event, "per_user")
    state = lab.assets.get_initial_state(CID, sid)
    state.last_interaction_at = case.now - timedelta(seconds=22)
    await lab.store.create_session(state)
    policy = speaker_policy_for_actor(is_owner=case.owner, allow_long_term_memory=True)
    proof = verified_qq_audience(event, session_id=sid, owner_lock=True, owner_match=case.owner)
    client.owner = case.owner
    try:
        for idx, text in enumerate(spec["turns"], 1):
            tag = f"{scene}/{arm}/{idx}"
            if meter is not None:
                meter.current = tag
            client.calls, client.fault, client.request = 0, "", ""
            lab.ctx.arm, lab.ctx.prompt = "A", None
            trace: Row = {}
            first = None
            start = time.perf_counter()
            async for ev in lab.engine.run_turn_stream(
                session_id=sid, user_input=text, now=case.now + timedelta(seconds=22 * idx),
                speaker_policy=policy, verified_audience=proof,
            ):
                if ev.event == "bubble_chunk" and first is None:
                    first = round(1000 * (time.perf_counter() - start))
                if ev.event == "trace_complete":
                    trace = ev.data
                if ev.event == "error":
                    raise RuntimeError(f"{tag} engine failure")
            duration = round(1000 * (time.perf_counter() - start))
            await lab.engine.async_queue.drain_session(sid)
            p = lab.ctx.prompt
            if (not p or not trace or trace["aborted"] or trace["post_gate"]["used_fallback"]
                    or client.fault or client.calls != 1 or not client.request or first is None
                    or (await lab.store.get_state(sid)).turn_count != idx
                    or p.system_prompt_hash != trace["system_prompt_hash"]):
                raise RuntimeError(f"{tag} incomplete turn")
            answer = sanitize_for_qq(trace["final_output"])
            if not answer:
                raise RuntimeError("Empty visible answer")
            report["rows"].append({
                "scene": scene, "arm": arm, "audience": case.audience, "turn": idx,
                "user": text, "answer": answer if meter else None, "request_hash": client.request,
                "system_hash": p.system_prompt_hash, "history_hash": fingerprint(p.messages[1:-1]),
                "model": client.model, "sampling": client.sampling, "usage": trace["cache_metrics"],
                "anchors": p.used_voice_anchor_ids, "voice": trace["rag_retrieval"]["retrieval_status"]["voice"],
                "estimated_tokens": p.estimated_tokens, "first_ms": first, "total_ms": duration,
            })
            report["calls"] = len(meter.used) if meter else 0
            _save(out / "report.json", report)
            print(f"{tag} {len(report['rows'])}/{report['planned']} ({report['calls']} paid)", flush=True)
    finally:
        await lab.engine.async_queue.drain_session(sid)
        await lab.store.delete_session(sid)


def blind(report: Row, old: Row | None = None) -> tuple[Row, Row]:
    if any(r["mode"] != "live" or r["status"] != "complete" for r in (report, old) if r is not None):
        raise ValueError("Incomplete or offline sessions cannot be rated")
    panels: Row = {}
    key: Row = {}
    names = sorted({r["scene"] for r in report["rows"]})
    rng = secrets.SystemRandom()
    rng.shuffle(names)
    for i, scene in enumerate(names, 1):
        tag = f"P{i:02d}"
        rows = [r for r in report["rows"] if r["scene"] == scene]
        if old and scene in scenes()["initial"]:
            rows += [r for r in old["rows"] if r["scene"] == scene and r["arm"] == "G"]
        labels = sorted({r["arm"] for r in rows})
        rng.shuffle(labels)
        left, right = labels
        who = rows[0]["audience"]
        key[tag] = {"left": left, "right": right, "scene": scene, "audience": who}
        pairs = []
        for n in range(1, 9):
            side = {x["arm"]: x for x in rows if x["turn"] == n}
            if (len(rows) != 16 or not all(x["answer"] and x["audience"] == who for x in rows)
                    or any(side[left][f] != side[right][f] for f in ("model", "user", "sampling"))):
                raise ValueError("Mismatched or missing observations")
            pairs.append({"user": side[left]["user"], "left": side[left]["answer"], "right": side[right]["answer"]})
        panels[tag] = {"audience": who, "turns": pairs}
    return panels, key


def treatment_hash(assets: CurrentAssets) -> str:
    """Distinguish a policy change from repeat sampling of the same policy."""
    files = (
        "backend/engine/layer1_perception/private_voice.py",
        "backend/engine/layer2_context_rag/voice_anchor_selector.py",
        "backend/engine/layer3_agent_loop/reply_plan.py",
        "backend/engine/layer4_post_gate/reply_review.py",
        f"characters/{CID}/private_voice_anchors.json",
    )
    return fingerprint([assets.get_config().gates.private_voice, [file_digest(ROOT / p) for p in files]])


def verify_control(old: Row, meta: Row, intervention: str) -> None:
    if (old["mode"] != "live" or old["status"] != "complete" or old["calls"] != 80
            or old["scenes_hash"] != fingerprint(scenes()) or len(old["rows"]) != 80):
        raise ValueError("Requires complete initial batch on the same synthetic inputs")
    before = old["provenance"]
    frozen = ("configs/pipeline.config.yaml", f"characters/{CID}/character_card.json")
    if (before["models"] != meta["models"] or before["sampling"] != meta["sampling"]
            or any(before["files"][f] != meta["files"][f] for f in frozen)):
        raise ValueError("Baseline model, sampling, card or pipeline differs")
    # The initial archived pilot predates treatment hashes.
    if (old.get("treatment_hash") == intervention or (not old.get("treatment_hash")
            and before["files"]["configs/gates.rules.yaml"] == meta["files"]["configs/gates.rules.yaml"])):
        raise ValueError("An unchanged candidate cannot be labeled a repair")


async def run(root: Path, recheck: list[str], *, live: bool, yes: bool, limit: int) -> None:
    tasks = plan(recheck)
    requested = sum(len(spec["turns"]) for _, _, spec in tasks)
    if live and (not yes or requested != limit or requested > (64 if recheck else 80)):
        raise ValueError("Confirm the exact paid request ceiling with --yes --limit")
    old = None
    if recheck and live:
        old = json.loads((root / "initial/report.json").read_bytes())
    out = root / ("recheck" if recheck else "initial")
    assets = CurrentAssets()
    client = PrivateClient()
    cfg = assets.get_config().pipeline.llm_provider
    meta = provenance(assets, ("A", "G"), True, None)
    meta["entrypoint"] = "evals.run_v4_experience"
    intervention = treatment_hash(assets)
    if old is not None:
        verify_control(old, meta, intervention)
    out.mkdir(parents=True, exist_ok=False)
    report: Row = {
        "treatment_hash": intervention,
        "mode": "live" if live else "offline", "scope": "synthetic_private_main_generation_only",
        "status": "incomplete", "planned": requested, "calls": 0, "rows": [],
        "provenance": meta, "build": current_build(), "plan": tasks, "scenes_hash": fingerprint(scenes()),
    }
    _save(out / "report.json", report)
    provider = None
    meter = None
    try:
        async with Replay(bge=True, assets=assets, client=client) as lab:
            client.lab = lab
            if live:
                load_dotenv_file(ROOT)
                key = os.environ.get(cfg.api_key_env, "").strip()
                if not key:
                    raise ValueError("Missing configured generator credential")
                provider = DeepSeekLLMClient(
                    api_key=key, base_url=os.environ.get("DEEPSEEK_BASE_URL") or cfg.base_url,
                    max_retries=0, trust_env=cfg.trust_env,
                )
                meter = MeteredGenerator(provider, out, limit)
                client.client = meter
            for scene, arm, spec in tasks:
                assets.activate("G" if arm == "G2" else arm)
                await conversation(lab, client, meter, scene, arm, spec, report, out)
        if len(report["rows"]) != requested or (live and report["calls"] != requested):
            raise ValueError("Missing turns")
        report["status"] = "complete"
        if live:
            panels, mapping = blind(report, old)
            _save(out / "key.json", mapping)
            _save(out / "blind.json", panels)
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = (meter.problem if meter else "") or client.fault or type(exc).__name__
        report["calls"] = len(meter.used) if meter else 0
        print(f"Stopped: {report['error']} ({report['calls']} calls)", flush=True)
        raise RuntimeError("See local report") from None
    finally:
        _save(out / "report.json", report)
        if provider:
            await provider.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recheck", nargs=2, metavar="SCENE")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    asyncio.run(run(args.out, args.recheck or [], live=args.live, yes=args.yes, limit=args.limit))


if __name__ == "__main__":
    main()
