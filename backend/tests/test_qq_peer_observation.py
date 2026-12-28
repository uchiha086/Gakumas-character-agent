"""Synthetic public windows only. Peer identity needs independent evidence."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from evals.qq_peer_observation import peer_observation
from evals.replay_qq_social import DAY


def sample() -> dict[str, Any]:
    def line(second: int, content: str, *, peer: bool = True, bot: bool = True) -> dict[str, Any]:
        return {
            "speaker_id": "peer-key" if peer else "human-key",
            "speaker_name": "external" if peer else "member",
            "timestamp": f"{DAY}T04:15:{second:02}+08:00", "is_bot": bot and peer,
            "message_id": f"line-{second}", "content": content,
        }

    history = [
        line(10, "first-line", bot=False), line(14, "second-line"), line(19, "cited-line"),
        line(20, "a reply （引用：[@alias] cited-line）", peer=False), line(21, "other-line"),
    ]
    return {
        "at": datetime.fromisoformat(f"{DAY}T04:16:03+08:00").astimezone(UTC),
        "group": {
            "mode": "group", "group_scope": "mock", "trigger_message_id": "ROBOT1.anchor",
            "mentioned_ids": ["peer-key"], "mentioned_names": ["external"],
            "reply_to_speaker": "external", "reply_to_excerpt": "cited-line",
            "recent_messages": history,
        },
    }


def test_peer_count_preserves_unflagged_bubbles_and_adjacent_interruption() -> None:
    row = sample()
    later = {**row, "at": row["at"].replace(second=7)}
    result = peer_observation([later, row])
    assert result == {
        "available": True, "messages": 4, "bot_flagged": 3, "groups": 3,
        "group_times": ["04:15:10", "04:15:19", "04:15:21"],
        "quoted_contexts": [
            {"quoted_at": "04:15:19", "input_at": "04:15:20", "next_group_at": "04:15:21"},
        ],
    }


def test_peer_requires_unique_verified_public_quote() -> None:
    row = sample()
    missing = {"available": False}
    assert peer_observation([]) == missing
    assert peer_observation([{}, row, row]) == missing
    assert peer_observation([{**row, "simulated": True}]) == missing
    for changes in (
        {"mode": "dm"}, {"simulated": True}, {"reply_to_is_bot": True},
        {"mentioned_names": ["other"]}, {"mentioned_ids": ["other"]},
        {"reply_to_excerpt": "not-in-room"}, {"reply_to_excerpt": "first-line"},
    ):
        assert peer_observation([{**row, "group": {**row["group"], **changes}}]) == missing


def test_other_rooms_and_future_quotes_never_count() -> None:
    row = sample()
    outside = sample()
    outside["at"] = outside["at"].replace(second=9)
    outside["group"]["group_scope"] = "another-room"
    other = outside["group"]["recent_messages"][0]
    other["message_id"] = "another"
    assert peer_observation([row, outside]) == peer_observation([row])
    row["group"]["recent_messages"][2]["timestamp"] = f"{DAY}T04:16:04+08:00"
    assert not peer_observation([row])["available"]
