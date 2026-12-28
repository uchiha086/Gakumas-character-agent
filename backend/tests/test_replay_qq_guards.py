"""Synthetic records only. No external transport, alias file, recorded chats or report fixtures."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.engine.shared.models import GroupContext, GroupMessageItem, TurnTrace
from backend.tests.test_replay_c2c_images import event
from evals.replay_qq_guards import (
    ANCHORS,
    ROOT,
    Record,
    RoomResolver,
    addressed,
    drafts,
    group_records,
    private_records,
    replay,
    target_check,
)


def synthetic(stamp: str, actor: str = "member", *, room: str = "test", config: str = "test") -> TurnTrace:
    t = event(2)
    t.timestamp = datetime.fromisoformat(stamp + "+08:00")
    t.session_id = f"qq_grp_{room}_{actor}"
    t.state_snapshot["session_id"] = t.session_id
    t.group_scope = room
    t.config_hash = config
    t.has_quote = True
    t.user_input = "找半天还没聊上啊。"
    t.ephemeral_tail = "发言人：甲（回复对象：半天还没）（本条提及：半天还没）"
    t.group_context = GroupContext(
        mode="group", group_scope=room, speaker_id=actor, speaker_name="甲",
        mentioned_bot=True, trigger_message_id="new", reply_to_message_id="old",
        reply_to_is_bot=True, reply_to_excerpt="之前的回复", reply_to_speaker="半天还没",
        mentioned_names=["半天还没"], recent_messages=[
            GroupMessageItem(speaker_name="小青", speaker_id="peer", content="今天聊什么？"),
        ],
    )
    return t


def test_anchor_selection_spans_authors_but_not_other_config_or_room() -> None:
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE turn_traces (session_id, aborted, trace_json, created_at)")

        def insert(t: TurnTrace) -> None:
            db.execute("INSERT INTO turn_traces VALUES(?,0,?,?)",
                       (t.session_id, t.model_dump_json(), t.timestamp.isoformat()))

        insert(synthetic(ANCHORS[0]))
        insert(synthetic(ANCHORS[1], "member2"))
        insert(synthetic("2026-12-27T13:24:24", room="elsewhere"))
        insert(synthetic("2026-12-27T13:24:23", config="other"))
        insert(synthetic("2026-12-27T05:30:00"))
        insert(synthetic("2026-12-27T13:24:30"))
        assert [r.trace.session_id for r in group_records(db)] == ["qq_grp_test_member", "qq_grp_test_member2"]
        insert(synthetic(ANCHORS[1], "member3"))
        with pytest.raises(ValueError, match="ambiguous"):
            group_records(db)
        with pytest.raises(ValueError, match="private report scope"):
            private_records(db, {"mode": "live_dialogue", "rows": []}, {})


def test_confirmed_peer_kept_and_missing_alias_not_fabricated() -> None:
    t = synthetic(ANCHORS[0])
    g = t.group_context
    assert g
    resolver = RoomResolver(g, "小红")
    msg = QQIncomingMessage(channel_type="group", member_openid="member", group_openid="test",
                            content="你和小青聊两句", msg_id="mock")
    assert resolver.resolve(msg) == ("小青", ["小青"])
    assert resolver.resolve(msg.model_copy(update={"group_openid": "other"})) == ("", [])
    assets = FileSystemAssetProvider(ROOT)
    item = Record(t, t.user_input, [], {})
    clean = addressed(item, assets, t.session_id)
    assert clean and not clean.mentioned_names and not clean.reply_to_speaker
    assert clean.reply_to_excerpt == g.reply_to_excerpt and g.mentioned_names == ["半天还没"]
    g.mentioned_ids = ["peer"]
    g.mentioned_names, g.reply_to_speaker = ["小青"], "小青"
    known = addressed(item, assets, t.session_id)
    assert known and known.mentioned_names == ["小青"] and known.reply_to_speaker == "小青"


def test_target_checks_require_the_right_quote_and_focus() -> None:
    t, previous = synthetic(ANCHORS[0]), synthetic("2026-12-27T13:23:00")
    previous.final_output = "之前的回复"
    previous.rag_retrieval.retrieval_status["conversation"]["focus"] = ["example"]
    new = t.model_copy(deep=True)
    new.rag_retrieval.retrieval_status["conversation"]["focus"] = ["example"]
    assert new.group_context
    new.group_context.mentioned_names = []
    new.group_context.reply_to_speaker = ""
    new.ephemeral_tail = "发言人：甲\n" + t.user_input
    assert all(target_check(t, new, (previous, previous)).values())
    previous.final_output = "另一人的回复"
    new.rag_retrieval.retrieval_status["conversation"]["focus"] = ["different"]
    checks = target_check(t, new, (previous, previous))
    assert not checks["focus_matches_previous"] and not checks["quote_matches_previous_same_speaker"]


@pytest.mark.asyncio
async def test_safe_and_unsupported_drafts_are_separate_and_never_export_archived_text() -> None:
    t = synthetic(ANCHORS[0])
    item = Record(t, t.user_input, [], {"fallback": True, "evidence_violations": ["image"],
                                      "answer": "已被替换的最终答复"})
    assert all(draft != item.observed["answer"] for _, draft, _ in drafts(item))
    report = await replay([item])
    probes = report["rows"][0]["trials"]
    assert [p["source"] for p in probes] == ["synthetic_safe", "synthetic_image", "synthetic_search"]
    assert all(p["matched"] and p["target_checks"]["target_fields_clear"] for p in probes)
    assert not report["network_calls"] and report["database"] == "memory"
    for text in (t.session_id, t.user_input, item.observed["answer"]):
        assert text not in json.dumps(report, ensure_ascii=False)
