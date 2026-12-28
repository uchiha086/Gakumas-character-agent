"""Offline checks for the public QQ social replay and its temporal isolation."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from evals.replay_qq_social import DAY, cases, originals, replay, visible


@pytest.mark.asyncio
async def test_social_fixtures_and_fake_archive(tmp_path: Path) -> None:
    # Populate a minimal archive from the public cases rather than depend on a production db.
    base = [case for case in cases() if case.at]
    db = tmp_path / "history.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("create table turn_traces(session_id text, aborted int, trace_json text)")
        for case in reversed(base):
            history = []
            for age, author, body in case.history:
                ts = datetime.fromisoformat(f"{DAY}T{case.at}+08:00") - timedelta(seconds=age)
                history.append(dict(
                    speaker_id=author, speaker_name=author, is_bot=author in {"peer", "self"},
                    authored_by_self=author == "self", timestamp=ts.isoformat(),
                    message_id=f"before-{age}", content=body,
                ))
            quote = history[case.quote] if case.quote is not None else {}
            trace = dict(
                timestamp=f"{DAY}T{case.at}+08:00", user_input=case.text, final_output="DO_NOT_USE",
                group_context=dict(
                    group_scope="test", speaker_id="a", mentioned_bot=case.at_me,
                    recent_messages=history, trigger_message_id=case.id,
                    reply_to_excerpt=quote.get("content", ""),
                    reply_to_is_bot=quote.get("authored_by_self", False),
                ),
                rag_retrieval={"retrieval_status": {"understanding": {
                    "intent": case.plan, "confidence": "medium",
                }}},
            )
            conn.execute("insert into turn_traces values ('qq_grp_mock',0,?)", (json.dumps(trace),))
        variants: list[dict[str, object]] = [
            {}, {"group_scope": "other"}, {"trigger_message_id": "sim_sample"},
            {"mode": "dm"}, {"simulated": True}, {"trigger_message_id": "ROBOT1.test-0"},
        ]
        for n, change in enumerate(variants):
            extra = dict(
                timestamp=f"{DAY}T05:00:0{n}+08:00", user_input="补充样本不能写入报告",
                group_context={
                    "mode": "group", "group_scope": "test", "speaker_id": "a",
                    "mentioned_bot": True, "trigger_message_id": f"ROBOT1.test-{n}",
                    "recent_messages": [], **change,
                },
            )
            conn.execute("insert into turn_traces values ('qq_grp_mock',0,?)", (json.dumps(extra),))
        conn.commit()

    before = db.read_bytes()
    report = await replay(db)
    assert db.read_bytes() == before
    assert len(report["fixtures"]) == 32 and len(report["historical"]) == 8
    assert [r["case"] for r in report["historical"]] == [c.id for c in base]
    assert sum(r["at_me"] for r in report["historical"]) == 7
    assert report["historical_actions"] == {"text": 5, "picture": 2, "skip": 1}
    observation, = report["supplemental"]
    assert observation["at"] == "05:00:00" and observation["simulated"]
    assert observation["action"] == "text" and "failed" not in observation
    assert "补充样本不能写入报告" not in str(report) and "ROBOT1." not in str(report)
    assert report["historical"][0]["note_key"] == "welcome"
    by_id = {r["case"]: r for r in report["fixtures"]}
    assert by_id["04c"]["note_key"] == "welcome"
    assert by_id["04d"]["preferred"][:2] == [1, 0]
    assert all(by_id[k]["rolls"] == [0.9999] for k in ("04c", "04d", "07d"))
    assert not by_id["07d"]["priority_passed"]
    sequence, = report["sticker_counterfactual"]
    assert (sequence["first"], sequence["action"], sequence["detail"]) == (
        "picture", "feedback", "speaker_cooldown"
    )
    assert sequence["gap_seconds"] == 15
    assert not report["failed"], [r for v in ("fixtures", "historical") for r in report[v] if r["failed"]]
    assert "DO_NOT_USE" not in str(report)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("update turn_traces set session_id='qq_c2c_mock' where rowid=1")
        conn.commit()
    with pytest.raises(ValueError, match="Incomplete"):
        originals(db, base)


def test_visible_same_day_and_no_lookahead() -> None:
    def event(time: str, key: str, actor: str = "person") -> dict[str, str]:
        return dict(
            timestamp=time, speaker_id=actor, speaker_name=actor, message_id=key, content="x"
        )

    first = event("2026-12-26T16:00:00+00:00", "shared")
    events = [
        event("2026-12-26T15:59:59+00:00", "yesterday"),
        first, first, event("2026-12-26T16:00:01+00:00", "shared", "bot"),
        event("2026-12-26T16:00:02+00:00", ""),
        event("2026-12-26T16:00:03+00:00", "trigger"),
        event("2026-12-26T16:00:04+00:00", "equal"),
        event("2026-12-26T16:00:05+00:00", "future"),
    ]
    result = visible(dict(
        at=datetime.fromisoformat(f"{DAY}T00:00:04+08:00"),
        group={"trigger_message_id": "trigger", "recent_messages": events},
    ))
    assert [(m.speaker_id, m.message_id) for m in result] == [
        ("person", "shared"), ("bot", "shared")
    ]
