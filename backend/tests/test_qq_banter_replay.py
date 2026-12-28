"""Synthetic QQ snapshots and offline banter probes. No user DB or live transport."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import patch

import pytest
from backend.engine.shared.config import UnderstandingConfig
from evals.replay_qq_banter import CUTOFF, estimate_quota, replay_rows, samples


def item(at: datetime, key: str, text: str, **changes: Any) -> dict[str, Any]:
    return {
        "speaker_id": "private-actor", "speaker_name": "private-name", "message_id": "ROBOT1." + key,
        "timestamp": at.isoformat(), "content": text, **changes,
    }


def snapshot(at: datetime, key: str, *history: dict[str, Any]) -> dict[str, Any]:
    return {
        "at": at, "group": {
            "mode": "group", "group_scope": "private-room", "trigger_message_id": "ROBOT1." + key,
            "recent_messages": list(history),
        },
    }


def test_snapshot_boundaries_and_single_first_strict_prefix() -> None:
    t = CUTOFF - timedelta(minutes=3)
    earlier = item(t - timedelta(seconds=1), "before", "前情", is_bot=True)
    hidden = item(t - timedelta(seconds=2), "unknown", "后面才可见", is_bot=True)
    trigger = item(t, "original", "第一次出现")
    simultaneous = item(t, "at", "同一时刻", is_bot=True)
    suffix = item(t + timedelta(seconds=1), "after", "下一句", is_bot=True)
    frozen = snapshot(CUTOFF - timedelta(seconds=7), "archived", *[
        simultaneous, earlier, earlier, trigger, suffix,
        item(t, "backfill", "数据库回填", source="backfill"), item(t, "archived", "已有单独记录"),
        item(t - timedelta(days=1), "yesterday", "其他日期"), item(CUTOFF, "future", "未来消息"),
        item(t, "empty", "  "), item(t, "bot", "另一机器人", is_bot=True),
    ])
    later = snapshot(CUTOFF, "later", hidden, {**trigger, "content": "后来修订"})
    result = samples([later, frozen])
    assert len(result) == 1
    only, = result.values()
    assert only.at == t and only.item.content == "第一次出现"
    assert [row.content for row in only.prior] == ["前情"]


def test_estimated_limits_use_delivery_times_and_sliding_boundaries() -> None:
    opt = UnderstandingConfig(
        cooldown_seconds=45, quota_window=600, quota_limit=3, social_candidate_limit=3, everyday_candidate_limit=2,
    )
    start = CUTOFF - timedelta(minutes=10)
    times = [start + timedelta(seconds=s) for s in (600, 25, 0, 45, 90)]
    assert estimate_quota(times, opt) == {
        "allowed": 3, "blocked": [
            {"at": "13:25:25", "reason": "cooldown"},
            {"at": "13:26:30", "reason": "everyday_cap"},
        ],
    }
    opt.quota_limit = 1
    assert estimate_quota(times, opt)["blocked"][0]["reason"] == "quota"
    opt.quota_limit, opt.social_candidate_limit = 3, 1
    assert estimate_quota(times, opt)["blocked"][0]["reason"] == "cooldown"
    assert estimate_quota(times, opt)["blocked"][1]["reason"] == "priority_cap"


@pytest.mark.asyncio
async def test_with_fixed_reader_quiet_remains_quiet_and_no_future_bot_label_leaks() -> None:
    t = CUTOFF - timedelta(minutes=2)
    remark = item(t, "one", "还有75%")
    peer = item(t + timedelta(seconds=4), "other", "稍后才发现是机器人", is_bot=True)
    quote = item(t + timedelta(seconds=60), "quote", "还有75%", reply_to_message_id="private-reference")
    next_day_part = item(CUTOFF, "second", "来个刚出炉的菠萝包", speaker_id="another-person")
    rows = [
        snapshot(CUTOFF - timedelta(seconds=7), "first", remark, peer, quote),
        snapshot(CUTOFF + timedelta(seconds=10), "second-snapshot", remark, next_day_part),
    ]
    with patch("evals.replay_qq_everyday.HTTPConnection", side_effect=AssertionError):
        result = await replay_rows(rows)
    assert result["simulated"]
    assert result["flags"] == {
        "off": {"group_banter_enabled": False, "group_everyday_enabled": True},
        "on": {"group_banter_enabled": True, "group_everyday_enabled": True},
    }
    original, full = result["original"], result["today"]
    assert original["last_trigger"] == "13:34:53" and original["snapshots"] == 1
    assert original["as_labelled"]["n"] == 2 and full["as_labelled"]["n"] == 3
    assert original["also_labelled_bot"] == 2 and full["excluding_possible_bots"]["n"] == 1
    assert original["as_labelled"]["off"]["local"] == 0
    assert original["as_labelled"]["on"]["priority"] == 1
    assert full["excluding_possible_bots"]["off"]["priority"] == 1
    assert full["as_labelled"]["on"]["priority"] == 2
    assert len(result["hits"]) == 2
    first, second = result["hits"]
    expected = ["local", "priority", "read_both", "react_sent", "uncertain_silent"]
    assert first["original"] and first["at"] == "13:33:00" and not first["off"]["flags"]
    assert first["on"]["flags"] == expected
    assert not second["original"] and second["on"] == second["off"]
    assert second["off"] == {"motive": "wish_list", "flags": expected}
    report = json.dumps(result, ensure_ascii=False)
    for secret in ("private-", "ROBOT1.", "another-person", "还有75%", "菠萝包", "稍后才发现"):
        assert secret not in report


@pytest.mark.asyncio
async def test_reject_foreign_days_rooms_and_simulation() -> None:
    for alternative in ("other", "", "simulated", "wrong-day"):
        t = CUTOFF - timedelta(seconds=1)
        other = snapshot(t + timedelta(days=int(alternative == "wrong-day")), "b")
        if alternative == "simulated":
            other["group"]["simulated"] = True
        elif alternative != "wrong-day":
            other["group"]["group_scope"] = alternative
        with pytest.raises(ValueError, match="one live QQ group"):
            await replay_rows([snapshot(t, "a"), other])
