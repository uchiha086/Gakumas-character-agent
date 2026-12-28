"""Read-only QQ image follow-up replay. No QQ delivery, web or image API calls.

Run python -m evals.replay_c2c_images --help. The optional live pass sends only
redacted dialogue prompts to the configured chat provider, once per turn.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sqlite3
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.qq_bot.audience import speaker_policy_for_actor, verified_qq_audience
from backend.adapters.qq_bot.message_content import (
    ImageRef,
    ParsedQQMessage,
    attachment_evidence,
    format_model_user_input,
)
from backend.adapters.qq_bot.session_router import QQAliasStore, QQIncomingMessage, build_session_id
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer2_context_rag.web_retriever import without_image_research
from backend.engine.layer4_post_gate.evidence_gate import _legacy_attachments
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import CharacterState, ImageEvidence, LlmChunk, TurnTrace
from backend.engine.shared.protocols import LLMClientProtocol

from evals.v4_c2c_replay import LocalEmbeddings

ROOT = Path(__file__).resolve().parents[1]
_PRIVATE = re.compile(
    r"(?:https?://|//|www\.|data:image/)\S+|(?:qq_c2c_|qq_grp_)[\w-]+|"
    r"(?:<|&lt;)(?:@|faceType=)[^>&\r\n]*(?:>|&gt;)|"
    r"(?<![\w.%+-])[\w.%+-]+[@＠][\w-]+(?:\.[\w-]+)+|"
    r"(?P<logo>IDOLM@STER(?![a-z0-9_-]))|[@＠][\w.-]+|[a-f0-9]{24,}|\d{5,}",
    re.IGNORECASE,
)


def scrub(text: str) -> str:
    # Keep the franchise watermark intact. Addresses and URLs match before the logo.
    return _PRIVATE.sub(lambda match: match["logo"] or "…", text)


@dataclass
class Sample:
    history: list[tuple[int, str, str]]
    turns: list[TurnTrace]


def read_sample(
    path: Path, character: str, start: int, end: int, *, owner: Callable[[str], bool],
) -> Sample:
    """Use one SQLite read snapshot and fail closed on ambiguous or missing events."""
    if start < 1 or end < start:
        raise ValueError("Invalid turn range")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        ids = [sid for (sid,) in db.execute(
            "SELECT session_id FROM sessions WHERE character_id=? AND session_id GLOB 'qq_c2c_*'",
            (character,),
        ) if owner(sid.removeprefix("qq_c2c_"))]
        if len(ids) != 1:
            raise ValueError("Expected exactly one current owner's private session")
        sid = ids[0]
        turns = [TurnTrace.model_validate_json(raw) for (raw,) in db.execute(
            "SELECT trace_json FROM turn_traces WHERE session_id=? AND turn_index BETWEEN ? AND ? "
            "AND aborted=0 ORDER BY turn_index", (sid, start, end),
        )]
        if not turns or [t.turn_index for t in turns] != list(range(start, end + 1)):
            raise ValueError("Incomplete or duplicate turn traces")
        first = max(1, int(turns[0].state_snapshot["active_window_start_turn"]))
        messages = list(db.execute(
            "SELECT turn_index,role,content FROM messages WHERE session_id=? AND speaker_id='default' "
            "AND turn_index BETWEEN ? AND ? AND aborted=0 ORDER BY turn_index,id", (sid, first, end),
        ))
        if [(n, role) for n, role, _ in messages] != [
            (n, r) for n in range(first, end + 1) for r in ("user", "assistant")
        ]:
            raise ValueError("Missing or ambiguous message pairs")
        for t in turns:
            snap = t.state_snapshot
            if (t.session_id != sid or t.character_id != character or t.group_context or t.dry_run
                    or t.aborted or not t.speaker_policy or not t.speaker_policy.is_owner
                    or snap.get("session_id") != sid or snap.get("turn_count") != t.turn_index - 1
                    or snap.get("character_id") != character or t.turn_index < first):
                raise ValueError("Scope mismatch")
            i = 2 * (t.turn_index - first)
            if (messages[i][2] != without_image_research(t.user_input)
                    or re.sub(r"^\[expr:[^\]]+\]", "", messages[i + 1][2]) != t.final_output):
                raise ValueError("Committed messages disagree with trace")
        history = [(n, scrub(text), scrub(messages[i + 1][2]))
                   for i, (n, role, text) in enumerate(messages)
                   if n < start and role == "user"]
    return Sample(history, turns)


def rebuild(
    trace: TurnTrace, vision: dict[str, dict[str, str]] | None,
) -> tuple[str, list[ImageEvidence]]:
    """Reconstruct one attachment from saved public text or externally supplied fresh captions."""
    original = scrub(trace.user_input)
    if not trace.has_image:
        return original, []
    originals = _legacy_attachments(original)
    if len(trace.image_ids) != 1 or len(originals) != 1:
        raise ValueError("This replay requires exactly one image per image turn")
    old = originals[0]
    prefix, marker, _ = original.partition("[图片内容识别")
    question, quoted, block = prefix.partition("[被引用的原消息内容")
    if not marker or bool(quoted) != trace.has_quote:
        raise ValueError("Unavailable image or quote metadata")
    parsed = ParsedQQMessage(
        text=question.strip(), images=[ImageRef("", old.origin)],
        quote_lines=[s.removeprefix("- ") for s in block.partition("]")[2].strip().splitlines()],
    )
    if vision is not None:
        data = vision[str(trace.turn_index)]
        caption, status = scrub(data["caption"]), data["status"]
        if not isinstance(status, str) or not status or (not caption and not status.startswith("unreadable")):
            raise ValueError("Invalid supplied vision result")
    else:
        from backend.adapters.qq_bot.visual_clues import enrich_comparison

        visual, comparison = old.visual, ""
        if visual.startswith(("外观候选（非确认）", "参考图匹配不足")):
            heading, sep, visual = visual.partition("。")
            comparison = heading + sep
        comparison = enrich_comparison(ROOT, visual.strip(), comparison)
        caption = (comparison + " " + visual.strip()).strip()
        if old.research:
            caption += f"\n[联网检索参考] {old.research}[/联网检索参考]"
        statuses = trace.rag_retrieval.retrieval_status["research"]["image_statuses"]
        status = "searched" if statuses[0] == "inconclusive" else statuses[0]
    return format_model_user_input(parsed, [caption]), attachment_evidence(parsed, [caption], [status])


class PlaybackClient:
    """Freeze auxiliary analysis. Offline probes are independent of the original reply."""

    def __init__(self, live: LLMClientProtocol | None) -> None:
        self.live = live
        self.calls: set[int] = set()
        self.fault = ""
        self.original: TurnTrace
        self.summary = ""
        self.probe = ""

    async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        plan = self.original.rag_retrieval.retrieval_status.get("understanding", {})
        keys = ("intent", "confidence", "query", "participation", "knowledge_gap", "speech_act")
        return json.dumps({k: plan[k] for k in keys if k in plan}, ensure_ascii=False), {}

    async def complete_json(self, **kwargs: Any) -> str:
        return "{}"

    async def complete_text(self, **kwargs: Any) -> str:
        return self.summary or "回放结束。"

    async def stream_chat(self, **kwargs: Any) -> AsyncIterator[LlmChunk]:
        n = self.original.turn_index
        if n in self.calls or kwargs["model"] != self.original.dialogue_model:
            self.fault = "repeated request or model mismatch"
            raise RuntimeError(self.fault)
        self.calls.add(n)
        if self.live is None:
            yield LlmChunk(delta="[expr:neutral]" + self.probe)
            return
        kwargs["messages"] = [
            {"role": m["role"], "content": scrub(m["content"])} for m in kwargs["messages"]
        ]
        try:
            async for chunk in self.live.stream_chat(**kwargs):
                yield chunk
        except Exception as exc:
            self.fault = type(exc).__name__
            raise


def metrics(t: TurnTrace, *, answer: bool) -> dict[str, Any]:
    status = t.rag_retrieval.retrieval_status
    c = status["conversation"]
    return {
        "origins": c["image_origins"], "inherited": c["image_reference"],
        "source_turn": c.get("image_memory", {}).get("source_turn") if c.get("image_memory") else None,
        "identity": c["identity"], "candidates": c["candidates"], "conflicts": c["conflicts"],
        "intent": c["intent"], "image_research": t.image_research_delivered,
        "evidence_violations": t.post_gate.evidence_violations,
        "fallback": t.post_gate.used_fallback, "answer": scrub(t.final_output) if answer else None,
        "history_turn_ids": t.history_turn_ids, "register": status["voice"]["register"],
    }


def summary(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    """Measure candidate availability and provenance, never infer correct identities from a model."""
    images = [r[key] for r in rows if r["image"]]
    related = [
        (prev["turn"], r[key]) for prev, r in zip(rows, rows[1:], strict=False)
        if prev["image"] and not r["image"] and r["turn"] == prev["turn"] + 1
    ]
    return {
        "image_turns": len(images),
        "tentative_with_name": sum(int(bool(c["candidates"]) and c["identity"] == "tentative") for c in images),
        "text_after_image": len(related),
        "inherited": sum(
            c["inherited"] is True and "recent" in c["origins"]
            and type(c.get("source_turn")) is int and c["source_turn"] == previous
            for previous, c in related
        ),
        "image_gate_on_text_after_image": sum("image" in c["evidence_violations"] for _, c in related),
        "fallbacks": sum(int(r[key]["fallback"]) for r in rows),
    }


async def replay(
    sample: Sample, assets: FileSystemAssetProvider,
    *, vision: dict[str, dict[str, str]] | None = None,
    live: LLMClientProtocol | None = None, bge: bool = False,
    checkpoint: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Keep the original clock, dynamic state and summary. Feed new replies to subsequent turns."""
    turns = sample.turns
    if vision is not None and set(vision) != {str(t.turn_index) for t in turns if t.has_image}:
        raise ValueError("Supply all and only the selected image turns")
    inputs = [rebuild(t, vision) for t in turns]
    pipeline = assets.get_config().pipeline
    if any(t.dialogue_model != pipeline.models.dialogue_generator for t in turns):
        raise ValueError("Dialogue model changed")
    cid = turns[0].character_id
    tok = PerCharacterJiebaTokenizer()
    tok.load_character_terms(cid, [x for item in assets.get_lorebook(cid).entries for x in item.triggers])
    store = SQLiteSessionStore(":memory:", tokenizer=tok)
    embed = LocalEmbeddings(pipeline.embeddings, base_dir=ROOT) if bge else None
    if embed:
        await embed.warmup()
    canon = InMemoryCanonStore(assets=assets, tokenizer=tok, embedding_provider=embed,
                               cache_dir=ROOT / pipeline.embeddings.local_cache_dir if embed else None)
    client = PlaybackClient(live)
    engine = TurnOrchestrator(assets=assets, store=store, llm_client=client,
                              embedding_provider=embed, canon_store=canon)
    fixture = QQIncomingMessage(channel_type="c2c", user_openid="fixture", msg_id="replay", content="")
    sid = build_session_id(fixture, "per_user")
    proof = verified_qq_audience(fixture, session_id=sid, owner_lock=True, owner_match=True)
    policy = speaker_policy_for_actor(is_owner=True)
    rows: list[dict[str, Any]] = []

    def report() -> dict[str, Any]:
        return {
            "mode": "live_dialogue" if live else "offline_probe",
            "vision": "provided_results" if vision is not None else "archived_captions",
            "history": "chained", "understanding": "archived_plan_fields", "bge": bge,
            "model": pipeline.models.dialogue_generator, "provider_calls": len(client.calls) if live else 0,
            "selected_turns": len(turns), "completed": len(rows),
            "summary": {key: summary(rows, key) for key in ("before", "after")}, "rows": rows,
        }

    await store.initialize()
    try:
        for i, (t, (text, ims)) in enumerate(zip(turns, inputs, strict=True)):
            state = CharacterState.model_validate({**t.state_snapshot, "session_id": sid})
            if not i:
                await store.create_session(state)
                for n, question, reply in sample.history:
                    await store.append_turn_messages(
                        sid, turn_index=n, user_content=question, assistant_content=reply,
                    )
            else:
                await store.update_state_columns(sid, state.model_dump(mode="json", exclude={"expression"}))
            client.original = t
            client.summary = turns[i + 1].state_snapshot["rolling_summary"] if i + 1 < len(turns) else ""
            follow = not ims and i > 0 and turns[i - 1].has_image
            client.probe = ("刚才那张图里的角色，我还叫不上名字。" if follow
                            else "这个角色的名字，我还不太确定。")
            async for event in engine.run_turn_stream(
                session_id=sid, user_input=text, now=t.timestamp, attachments=ims,
                speaker_policy=policy, verified_audience=proof,
            ):
                if event.event == "error":
                    raise RuntimeError(client.fault or "Engine error")
            await engine.async_queue.drain_session(sid)
            current = await store.get_trace_by_turn(sid, t.turn_index)
            if (client.fault or not current or current.aborted or t.turn_index not in client.calls
                    or not current.final_output or current.has_web_research):
                raise RuntimeError(client.fault or "Incomplete replay")
            rows.append({
                "turn": t.turn_index, "time": t.timestamp.isoformat(timespec="seconds"),
                "question": text.partition("[被引用的原消息内容")[0].partition("[图片内容识别")[0].strip(),
                "image": ims[0].origin if ims else None,
                "visual": ims[0].parts.subject if ims else None,
                "comparison": ims[0].comparison if ims else None,
                "probe": None if live else client.probe,
                "before": metrics(t, answer=True), "after": metrics(current, answer=live is not None),
            })
            if checkpoint:
                checkpoint(report())
    finally:
        await engine.shutdown()
        await store.close()
    return report()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character-id", required=True)
    parser.add_argument("--start-turn", type=int, required=True)
    parser.add_argument("--end-turn", type=int, required=True)
    parser.add_argument("--vision-results", type=Path, help='JSON mapping turn to {"caption": ..., "status": ...}')
    parser.add_argument("--bge", action="store_true", help="Use locally cached BGE embeddings")
    parser.add_argument("--live", action="store_true", help="Send redacted private dialogue prompts to the configured model")
    parser.add_argument("--yes", action="store_true", help="Allow one paid dialogue request per selected turn")
    args = parser.parse_args()
    if args.live and not args.yes:
        parser.error("--live requires --yes")
    load_dotenv_file(ROOT)
    aliases = QQAliasStore(ROOT / os.getenv("QQ_ALIASES_FILE", "data/qq_aliases.json"))
    env_owners = {s.strip() for s in os.getenv("QQ_OWNER_OPENIDS", "").split(",") if s.strip()}
    sample = read_sample(
        ROOT / "data/agent.db", args.character_id, args.start_turn, args.end_turn,
        owner=lambda uid: aliases.is_owner(uid, env_owners),
    )
    assets = FileSystemAssetProvider(ROOT, pipeline_overrides={"web_search": {"enabled": False}})
    vision = json.loads(args.vision_results.read_text("utf-8-sig")) if args.vision_results else None
    if args.vision_results and not isinstance(vision, dict):
        raise ValueError("Expected a turn map")
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    label = "live_dialogue" if args.live else "offline_probe"
    out = ROOT / "data/reviews" / f"c2c_images_{label}_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(out.relative_to(ROOT), flush=True)

    def save(report: dict[str, Any]) -> None:
        pending = out.with_suffix(".tmp")
        with pending.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
        pending.replace(out)

    live = None
    if args.live:
        from backend.adapters.deepseek_client import DeepSeekLLMClient

        cfg = assets.get_config().pipeline.llm_provider
        live = DeepSeekLLMClient(api_key=os.environ[cfg.api_key_env],
                                 base_url=os.getenv("DEEPSEEK_BASE_URL") or cfg.base_url,
                                 max_retries=0, trust_env=cfg.trust_env)
    try:
        report = await replay(sample, assets, vision=vision, live=live, bge=args.bge,
                              checkpoint=save if live else None)
    finally:
        if live:
            await live.close()
    if not live:
        save(report)
    print(report["mode"], report["vision"], "turns", len(report["rows"]), "live calls", report["provider_calls"])
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as error:
        # Avoid accidentally logging private text in a validation error or provider response.
        print("Replay failed", type(error).__name__, file=sys.stderr)
        raise SystemExit(1) from None
