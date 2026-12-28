"""Offline only. Compare archived decisions against controlled drafts, never reconstructed old drafts."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.qq_bot.audience import verified_qq_audience
from backend.adapters.qq_bot.bridge_media import _BridgeMediaMixin
from backend.adapters.qq_bot.group_social import Decision, SocialTracker
from backend.adapters.qq_bot.session_router import QQAliasStore, QQIncomingMessage, build_session_id
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer2_context_rag.web_retriever import without_image_research
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import CharacterState, GroupContext, ImageEvidence, TurnTrace

from evals.replay_c2c_images import ROOT, PlaybackClient, rebuild, scrub

REVIEWS = ROOT / "data/reviews"
PRIVATE_REPORT = REVIEWS / "c2c_images_live_dialogue_20261226_211315_042602.json"
VISION = REVIEWS / "ktn_vision_rechecked.json"
START = "2026-12-27T05:32:42"
END = "2026-12-27T13:24:27"
ANCHORS = ("2026-12-27T13:23:53", "2026-12-27T13:24:25")
CHARACTER = "fujita_kotone"


@dataclass
class Record:
    trace: TurnTrace
    text: str
    images: list[ImageEvidence]
    observed: dict[str, Any]


def _validate(trace: TurnTrace) -> None:
    state = trace.state_snapshot
    if (trace.aborted or trace.dry_run or not trace.final_output or not trace.speaker_policy
            or trace.character_id != CHARACTER or state.get("character_id") != CHARACTER
            or state.get("turn_count") != trace.turn_index - 1 or state.get("session_id") != trace.session_id):
        raise ValueError("Invalid archived trace")


def group_records(db: sqlite3.Connection) -> list[Record]:
    # Use the room key, not individual member session IDs. The two anchors have different authors.
    query = """SELECT trace_json FROM turn_traces WHERE session_id GLOB 'qq_grp_*'
        AND aborted=0 AND json_extract(trace_json,'$.character_id')=? """
    anchors = [TurnTrace.model_validate_json(raw) for raw, in db.execute(
        query + "AND substr(created_at,1,19) IN (?,?) ORDER BY created_at", (CHARACTER, *ANCHORS)
    )]
    if (tuple(t.timestamp.isoformat()[:19] for t in anchors) != ANCHORS
            or not anchors[0].group_scope or not anchors[0].config_hash
            or len({(t.group_scope, t.config_hash) for t in anchors}) != 1):
        raise ValueError("Missing or ambiguous group anchors")
    traces = [TurnTrace.model_validate_json(raw) for raw, in db.execute(
        query + """AND created_at>=? AND created_at<? AND json_extract(trace_json,'$.group_scope')=?
               AND json_extract(trace_json,'$.config_hash')=? ORDER BY created_at""",
        (CHARACTER, START, END, anchors[0].group_scope, anchors[0].config_hash),
    )]
    records = []
    for trace in traces:
        _validate(trace)
        group = trace.group_context
        if (not group or group.mode != "group" or group.group_scope != anchors[0].group_scope
                or trace.has_image or trace.has_web_research or group.recent_images
                or not trace.session_id.startswith("qq_grp_")):
            raise ValueError("Unexpected group evidence")
        gate = trace.post_gate
        records.append(Record(trace, trace.user_input, [], {
            "fallback": gate.used_fallback or gate.used_moderation_fallback,
            "evidence_violations": gate.evidence_violations, "answer": trace.final_output,
        }))
    return records


def private_records(
    db: sqlite3.Connection, report: dict[str, Any], vision: dict[str, dict[str, str]],
) -> list[Record]:
    rows = report["rows"]
    if (report.get("mode") != "live_dialogue" or [r["turn"] for r in rows] != list(range(16, 24))
            or set(vision) != {str(r["turn"]) for r in rows if r["image"]}):
        raise ValueError("Unexpected private report scope")
    records = []
    for r in rows:
        matches = db.execute(
            """SELECT trace_json FROM turn_traces WHERE session_id GLOB 'qq_c2c_*' AND aborted=0
               AND turn_index=? AND substr(created_at,1,19)=? AND json_extract(trace_json,'$.character_id')=?""",
            (r["turn"], r["time"][:19], CHARACTER),
        ).fetchall()
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous private sample")
        t = TurnTrace.model_validate_json(matches[0][0])
        _validate(t)
        if (t.group_context or t.group_scope or not t.session_id.startswith("qq_c2c_")
                or not t.speaker_policy or not t.speaker_policy.is_owner
                or t.timestamp.isoformat(timespec="seconds") != r["time"] or t.turn_index != r["turn"]
                or scrub(t.final_output) != r["before"]["answer"]):
            raise ValueError("Private sample does not match the earlier authorized replay")
        text, images = rebuild(t, vision)
        if (images[0].origin if images else None) != r["image"]:
            raise ValueError("Private attachment mismatch")
        records.append(Record(t, text, images, r["after"]))
    if len({r.trace.session_id for r in records}) != 1:
        raise ValueError("Private session mismatch")
    return records


def load_records() -> list[Record]:
    report = json.loads(PRIVATE_REPORT.read_text("utf-8-sig"))
    vision = json.loads(VISION.read_text("utf-8-sig"))
    with closing(sqlite3.connect((ROOT / "data/agent.db").as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        return group_records(db) + private_records(db, report, vision)


def drafts(record: Record) -> list[tuple[str, str, str]]:
    """(source, draft, expected correction family). Only a retained answer can be reinjected."""
    old = record.observed
    if not old["fallback"] and not old["evidence_violations"]:
        return [("retained_answer", old["answer"], "")]
    if record.trace.group_context:
        ok = ("她可能看到了，只是一时不知道怎么回。" if record.trace.has_quote else
              "刚才是我提错了，你问的是前面的聊天内容吧？")
        return [
            ("synthetic_safe", ok, ""),
            ("synthetic_image", "我看到了你发的图片，图里有一只黑猫。", "image"),
            ("synthetic_search", "我刚刚上网搜到了，官网说她今天请假了。", "web"),
        ]
    name = old["candidates"][0] if old["candidates"] else "这名角色"
    return [
        ("synthetic_safe", f"有点像{name}，不过还不能确定。", ""),
        ("synthetic_assertion", f"这肯定是{name}，绝对不会认错。", "identity"),
        ("synthetic_invention", "这就是星野虚构子，绝对没错。", "identity"),
    ]


class LocalClient(PlaybackClient):
    def __init__(self) -> None:
        super().__init__(None)

    async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        raw, usage = await super().understand_json(**kwargs)
        fields = json.loads(raw)
        old = self.original.rag_retrieval.retrieval_status.get("understanding", {})
        fields["target"] = old.get("model_target", "unknown")
        return json.dumps(fields, ensure_ascii=False), usage


class RoomResolver(_BridgeMediaMixin):
    """The real target parser, with the archived public ring and no alias file or QQ transport."""

    def __init__(self, group: GroupContext, name: str) -> None:
        self.aliases = QQAliasStore()
        self._group_history = {group.group_scope: group.recent_messages}
        self._self_bot_id = ""
        self._self_bot_name = name

    def resolve(self, msg: QQIncomingMessage) -> tuple[str, list[str]]:
        name = self._self_bot_name
        target, _ = self._detect_group_interaction_target(msg, msg.content, name)
        names = self._resolve_mentioned_names(msg, name)
        if target and target not in names:
            names.append(target)
        return target or self._resolve_reply_to_speaker(msg, name), names


def needs_resolution(t: TurnTrace) -> bool:
    g = t.group_context
    return bool(g and t.timestamp.isoformat()[:19] == ANCHORS[0] and g.reply_to_is_bot
                and not g.mentioned_ids and g.reply_to_speaker and g.mentioned_names == [g.reply_to_speaker])


def addressed(record: Record, assets: FileSystemAssetProvider, sid: str) -> GroupContext | None:
    t = record.trace
    g = t.group_context
    if not g:
        return None
    text = record.text.partition("[被引用的原消息内容")[0].strip()
    msg = QQIncomingMessage(channel_type="group", msg_id=g.trigger_message_id, group_openid=g.group_scope,
                            member_openid=g.speaker_id, content=text, mentioned=g.mentioned_bot,
                            received_at=t.timestamp, ref_msg_idx=g.reply_to_message_id, sender_name=g.speaker_name)
    name = assets.get_character_card(t.character_id).name
    if needs_resolution(t):
        # The quote is the bot's own response. No non-bot mention ID or quote-author name was kept.
        target, names = RoomResolver(g, name).resolve(msg)
        g = g.model_copy(update={"reply_to_speaker": target, "mentioned_names": names})
    plan = SocialTracker().route(
        Decision(), msg, sid, text, g.recent_messages, assets.get_config(),
        assets.get_conversation_profile(t.character_id), quote_self=g.reply_to_is_bot,
        directed=bool(g.mentioned_ids or (g.reply_to_message_id and not g.reply_to_is_bot)),
        named=any(n and n in text for n in (name, name[-2:])),
    )
    return g.model_copy(update={"social": plan}, deep=True)


def _target_labels(trace: TurnTrace, old_target: str) -> bool:
    # The raw question legitimately contains the same substring. Check only dedicated target metadata.
    return any(label + old_target + "）" in trace.ephemeral_tail for label in ("（回复对象：", "（本条提及："))


def _focus(t: TurnTrace) -> set[str]:
    return set(t.rag_retrieval.retrieval_status.get("conversation", {}).get("focus", []))


def target_check(t: TurnTrace, current: TurnTrace, previous: tuple[TurnTrace, TurnTrace] | None) -> dict[str, bool]:
    old = t.group_context
    new = current.group_context
    if not old or not new:
        return {}
    target = old.reply_to_speaker
    return {
        "original_target_labeled": _target_labels(t, target),
        "target_fields_clear": not new.reply_to_speaker and not new.mentioned_names,
        "target_labels_removed": "发言人：" in current.ephemeral_tail and not _target_labels(current, target),
        "original_question_retained": target in current.user_input,
        "quote_preserved": bool(old.reply_to_excerpt and old.reply_to_excerpt == new.reply_to_excerpt
                                and old.reply_to_message_id == new.reply_to_message_id and new.reply_to_is_bot),
        "quote_matches_previous_same_speaker": bool(
            previous and previous[0].session_id == t.session_id and previous[0].group_context
            and previous[0].group_context.speaker_id == old.speaker_id
            and old.reply_to_excerpt.split() == previous[0].final_output.split()
        ),
        "focus_matches_previous": bool(previous and _focus(current) and _focus(current) == _focus(previous[1])),
    }


def result(t: TurnTrace, draft: str, expected: str, replaced: bool) -> dict[str, Any]:
    gate = t.post_gate
    hits = gate.evidence_violations
    status = t.rag_retrieval.retrieval_status
    conv = status.get("conversation", {})
    understood = status.get("understanding", {})
    same = t.final_output.strip() == draft.strip()
    ok = (same and not hits and not gate.used_fallback and not gate.used_moderation_fallback
          if not expected else not same and replaced and any(h.partition(":")[0] == expected for h in hits))
    return {
        "matched": ok, "unchanged": same, "replace_event": replaced, "expected": expected or "keep",
        "violations": hits, "observations": getattr(gate, "observations", []),
        "decision": getattr(gate, "decision", "legacy"), "review_ms": getattr(gate, "review_ms", None),
        "fallback": gate.used_fallback or gate.used_moderation_fallback,
        "image_source_turn": (conv.get("image_memory") or {}).get("source_turn"),
        "origins": conv.get("image_origins", []), "identity": conv.get("identity", ""),
        "focus_count": len(conv.get("focus", [])), "topic_inherited": conv.get("topic_inherited", False),
        "address": understood.get("target"), "model_target": understood.get("model_target"),
        "address_reason": understood.get("reason"), "understanding_status": understood.get("status"),
    }


async def replay(records: list[Record]) -> dict[str, Any]:
    assets = FileSystemAssetProvider(ROOT, pipeline_overrides={"web_search": {"enabled": False}})
    tok = PerCharacterJiebaTokenizer()
    tok.load_character_terms(CHARACTER, [k for x in assets.get_lorebook(CHARACTER).entries for k in x.triggers])
    store = SQLiteSessionStore(":memory:", tokenizer=tok)
    canon = InMemoryCanonStore(assets=assets, tokenizer=tok, embedding_provider=None)
    client = LocalClient()
    engine = TurnOrchestrator(assets=assets, store=store, llm_client=client, canon_store=canon,
                              embedding_provider=None)
    rows: list[dict[str, Any]] = []
    history: list[TurnTrace] = []
    previous_groups: dict[str, tuple[TurnTrace, TurnTrace]] = {}
    configs: set[str] = set()
    await store.initialize()
    try:
        for item in records:
            t, old = item.trace, item.observed
            group = t.group_context
            row: dict[str, Any] = {
                "channel": "group" if group else "private", "turn": t.turn_index,
                "time": t.timestamp.isoformat(timespec="seconds"),
                "observed_source": "stored_group_turn" if group else "prior_live_private_replay",
                "observed_fallback": old["fallback"], "observed_violations": old["evidence_violations"],
                "quoted_bot": bool(group and group.reply_to_is_bot),
                "mentioned_bot": bool(group and group.mentioned_bot), "trials": [],
            }
            positive: TurnTrace | None = None
            probes = drafts(item)
            # Compare the private reply actually sent and the earlier vision replay
            # against the same context. Neither a fallback nor its missing draft is a control.
            original_gate = t.post_gate
            if (not group and original_gate.passed and not original_gate.evidence_violations
                    and not original_gate.used_fallback and not original_gate.used_moderation_fallback
                    and scrub(t.final_output) != old["answer"]):
                probes.append(("original_private_answer", scrub(t.final_output), ""))
            for source, draft, expected in probes:
                # Each counterexample sees only the preceding positive controls.
                key = f"fixture{len(rows)}x{len(row['trials'])}"
                msg = QQIncomingMessage(channel_type="c2c", msg_id="fixture", user_openid=key, content="")
                sid = f"qq_grp_room_{key}" if group else build_session_id(msg, "per_user")
                proof = None if group else verified_qq_audience(msg, session_id=sid, owner_lock=True, owner_match=True)
                state = CharacterState.model_validate({**t.state_snapshot, "session_id": sid})
                await store.create_session(state)
                if not group:
                    for previous in history:
                        await store.append_turn_messages(
                            sid, turn_index=previous.turn_index, user_content=without_image_research(previous.user_input),
                            assistant_content=f"[expr:neutral]{previous.final_output}",
                        )
                        await store.save_trace(previous.model_copy(update={
                            "trace_id": f"{key}_{previous.turn_index}", "session_id": sid,
                            "state_snapshot": {**previous.state_snapshot, "session_id": sid},
                        }))
                client.original, client.probe = t, draft
                client.calls.clear()
                replacements: list[str] = []
                async for event in engine.run_turn_stream(
                    session_id=sid, user_input=item.text, attachments=item.images, now=t.timestamp,
                    group_context=addressed(item, assets, sid), speaker_policy=t.speaker_policy,
                    verified_audience=proof,
                ):
                    if event.event == "message_replace":
                        replacements.append(event.data["final_text"])
                    if event.event in {"reply_skipped", "error"}:
                        raise RuntimeError("Unexpected engine outcome")
                await engine.async_queue.drain_session(sid)
                current = await store.get_trace_by_turn(sid, t.turn_index)
                if (not current or current.aborted or client.fault or client.calls != {t.turn_index}
                        or not current.final_output or current.has_web_research):
                    raise RuntimeError("Incomplete offline replay")
                messages = await store.get_messages(sid, from_turn=t.turn_index)
                if (not messages or not messages[-1].content.endswith(current.final_output)
                        or replacements and replacements[-1] != current.final_output):
                    raise RuntimeError("Inconsistent stored reply")
                configs.add(current.config_hash)
                row["trials"].append({"source": source, **result(current, draft, expected, bool(replacements))})
                if needs_resolution(t):
                    row["trials"][-1]["target_checks"] = target_check(t, current, previous_groups.get(t.session_id))
                if not expected and positive is None:
                    positive = current
            rows.append(row)
            if positive and group:
                previous_groups[t.session_id] = t, positive
            if positive and not group:
                history.append(positive)
    finally:
        await engine.shutdown()
        await store.close()
    checks = [p["target_checks"] for r in rows for p in r["trials"] if "target_checks" in p]
    return {
        "mode": "offline_scripted", "network_calls": 0, "database": "memory",
        "group_history": "original public ring per turn", "private_history": "positive controls from T16",
        "understanding": "archived fields", "vision": "saved captions", "embeddings": False,
        "observed_drafts_available": False, "config_hashes": sorted(configs), "rows": rows,
        "checks": {
            "group_target": bool(checks) and all(c and all(c.values()) for c in checks),
            "group_address": all(r["trials"][0]["address"] == "self" for r in rows if r["mentioned_bot"]),
            "private_followups": {
                r["turn"]: r["trials"][0]["image_source_turn"] for r in rows
                if r["channel"] == "private" and r["turn"] in {17, 19, 21}
            } == {17: 16, 19: 18, 21: 20},
            "all_drafts": all(p["matched"] for r in rows for p in r["trials"]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", choices=["before", "after", "check"], default="check")
    args = parser.parse_args()
    records = load_records()
    report = asyncio.run(replay(records))
    report["label"] = args.label
    report["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    out = REVIEWS / f"qq_guards_{args.label}_{stamp}.json"
    with out.open("x", encoding="utf8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(out.relative_to(ROOT))
    print("checks", report["checks"])
    for source in ("retained_answer", "original_private_answer", "synthetic_safe", "synthetic_image", "synthetic_search",
                   "synthetic_assertion", "synthetic_invention"):
        trials = [p for r in report["rows"] for p in r["trials"] if p["source"] == source]
        print(source, sum(p["matched"] for p in trials), "/", len(trials))
    if not all(report["checks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("Offline replay failed", type(exc).__name__, file=sys.stderr)
        raise SystemExit(1) from None
