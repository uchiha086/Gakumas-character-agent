"""Isolated QQ everyday replay. No live DB, model, API or QQ account required."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any
from unittest.mock import patch

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from evals.replay_qq_everyday import DAY, align, prior_window, replay, screen_untraced
from evals.replay_qq_social import LOCAL, ROOT, visible


@pytest.fixture(scope="module")
def by_case() -> dict[str, Any]:
    with patch("evals.replay_qq_everyday.HTTPConnection", side_effect=AssertionError):
        report = asyncio.run(replay())
    assert report["simulated"] and not report["historical"]
    assert report["observed"] == {"source": "not_requested"}
    assert report["retrospective"] is None and not report["aligned_assumptions"]
    assert report["control_counts"] == {
        "total": 32, "nominated": 22, "new_simulated_sends": 6, "lost_simulated_sends": 0,
    }
    pairs = {pair["case"]: pair for pair in report["controls"]}
    assert len(pairs) == len(report["controls"]) == 32
    return pairs


def test_fixed_model_and_draw_across_arms(by_case: dict[str, Any]) -> None:
    for label, key in {
        "legacy": "wish_list", "no_invite": "wish_list", "late_sampling": "wish_list",
        "preference": "pick_side", "expense": "small_grievance", "surprise": "play_along",
    }.items():
        pair = by_case[label]
        before, after = pair["off"], pair["on"]
        assert pair["fixed_reader"]["participation"] == "silent"
        assert not before["simulated_sends"] and not before["generation_calls"]
        assert not before["everyday_hint"] and before["route"] != "everyday"
        assert after["target"] == "room" and after["priority"] and after["motive"] == key
        assert after["route"] == "everyday" and after["everyday_hint"]
        assert after["verdict"] == "organic:everyday_react" and after["mode"] == "react"
        assert after["reader_calls"] == after["generation_calls"] == 1
        assert after["simulated_sends"] == ["text"]
    assert by_case["legacy"]["off"]["reader_calls"] == 1
    assert by_case["legacy"]["off"]["mode"] == "silent"
    assert by_case["late_sampling"]["off"]["reader_calls"] == 0
    assert by_case["late_sampling"]["fixed_roll"] == 0.9999


def test_nomination_needs_valid_evidence(by_case: dict[str, Any]) -> None:
    for label in (
        "empty_hold", "directed", "sensitive", "closed", "repeat", "no_value", "uncertain",
        "other", "low", "needs_facts", "unclear_target", "no_vote", "clarifying",
        "linked", "invalid_link", "timeout",
    ):
        arm = by_case[label]["on"]
        assert arm["route"] == "everyday" and arm["reader_calls"] == 1
        assert arm["mode"] == "silent" and not arm["generation_calls"] and not arm["simulated_sends"]
        assert not by_case[label]["off"]["simulated_sends"]
    assert by_case["timeout"]["on"]["understanding"] == "timeout"
    assert by_case["invalid_link"]["on"]["understanding"] == "invalid"
    assert by_case["linked"]["on"]["understanding"] == "ok"


def test_existing_routes_and_wrong_speaker(by_case: dict[str, Any]) -> None:
    for arm in ("off", "on"):
        for label in ("busy_floor", "quote_other", "bot_author", "other_question", "another_member",
                      "background_statement", "punctuation"):
            decision = by_case[label][arm]
            assert not decision["priority"] and not decision["everyday_hint"]
            assert not decision["simulated_sends"] and not decision["generation_calls"]
        assert by_case["other_question"][arm]["route"] == "other_bot_question"
        assert by_case["quote_other"][arm]["route"] == "directed_elsewhere"
        for label, route in (("mentioned", "mentioned"), ("public_invite", "opportunity"), ("resume", "continuation")):
            decision = by_case[label][arm]
            assert decision["route"] == route and not decision["everyday_hint"]
            assert decision["simulated_sends"] == ["text"]


def test_console_scope_time_and_audit_are_separate() -> None:
    record = dict(
        timestamp=f"{DAY}T05:26:52+00:00", group_openid="room", channel_type="group",
        msg_id="ROBOT1.example", reply_sent=False, reply_segments_count=0, kind="reply",
        trace_id="", user_input="something private\nattachment",
    )
    rejected = [
        {**record, **variant} for variant in (
            {"channel_type": "c2c"}, {"group_openid": "elsewhere"}, {"simulated": True},
            {"timestamp": "2026-12-26T13:26:52+08:00"}, {"trace_id": "generated"},
            {"reply_sent": True}, {"reply_segments_count": 1}, {"msg_id": "ROBOT1.wrong"},
        )
    ]
    audit = dict(at=f"{DAY}T13:26:51+08:00", status="skipped", selected=True,
                 generated=False, detail="not-for-report", simulated=False)
    decisions = [audit, {**audit, "at": f"{DAY}T13:26:53+08:00"}, {**audit, "simulated": True}]
    snapshot = {"records": rejected, "extra": {"v60": {"recent_decisions": decisions}}}
    assert align(snapshot, "room", "ROBOT1.example") == ({"source": "not_retained"}, "")
    rejected.append(record)
    summary, text = align(snapshot, "room", "ROBOT1.example")
    assert summary["matched_archived_event"] and text == "something private"
    assert summary["time_match_only"] == {"status": "skipped", "selected": True, "generated": False}
    assert "private" not in repr(summary) and "ROBOT1." not in repr(summary)
    decisions.append(audit)
    assert "time_match_only" not in align(snapshot, "room", "ROBOT1.example")[0]
    rejected.append(record)
    assert not align(snapshot, "room", "ROBOT1.example")[1]


def test_retrospective_uses_only_first_surviving_prefix() -> None:
    def row(second: int, name: str, **changes: Any) -> dict[str, Any]:
        return {
            "timestamp": f"{DAY}T13:26:{second}+08:00", "speaker_id": "a", "speaker_name": "a",
            "content": name, "message_id": f"ROBOT1.{name}", **changes,
        }

    proposal = row(51, "match")
    earlier = row(49, "prior")
    history = [row(52, "future"), proposal, earlier, earlier, row(48, "old", source="backfill")]
    archived: dict[str, Any] = dict(
        at=datetime(2026, 12, 27, 13, 35, tzinfo=LOCAL),
        group={"trigger_message_id": "archived", "recent_messages": history},
    )
    later = dict(archived, at=datetime(2026, 12, 27, 13, 40, tzinfo=LOCAL),
                 group={**archived["group"], "recent_messages": history + [row(48, "backfilled")]})
    prefix = prior_window([later, archived])
    assert prefix and prefix["text"] == "match" and "future" not in repr(prefix)
    assert [m.content for m in visible(prefix)] == ["prior"]
    history.append(row(51, "ambiguous"))
    assert prior_window([archived]) is None


def test_screen_once_per_live_human_message_and_ignore_later_context() -> None:
    assets = FileSystemAssetProvider(ROOT)
    line = dict(speaker_id="a", speaker_name="private", content="好想吃烤红薯",
                message_id="ROBOT1.x", timestamp=f"{DAY}T09:00:00+08:00")
    question = dict(line, speaker_id="p", message_id="ROBOT1.q", content="吃什么？",
                    timestamp=f"{DAY}T09:00:02+08:00")
    history = [
        line, question, dict(line, message_id="ROBOT1.bot", is_bot=True),
        dict(line, message_id="ROBOT1.backfill", source="backfill"),
        dict(line, message_id="ROBOT1.old", timestamp="2026-12-26T23:59:59+08:00"),
        dict(line, message_id="ROBOT1.traced"), dict(line, message_id="mock"),
    ]
    row = dict(at=datetime(2026, 12, 27, 9, 1, tzinfo=LOCAL),
               group={"trigger_message_id": "ROBOT1.traced", "recent_messages": history})
    assert screen_untraced([row, row], assets) == {
        "screened": 2, "within_length": 2, "nominated": 1, "motives": {"wish_list": 1},
    }
    history[1] = dict(question, timestamp=f"{DAY}T08:59:58+08:00")
    assert screen_untraced([row], assets)["nominated"] == 0
