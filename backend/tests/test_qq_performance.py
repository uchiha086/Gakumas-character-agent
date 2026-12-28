"""Bounded, privacy-aware QQ operations reporting and independent quota windows."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from backend.adapters.qq_bot.group_social import Decision, SocialTracker
from backend.adapters.qq_bot.participation import Participation
from backend.adapters.qq_bot.performance import PerformanceBook
from backend.adapters.qq_bot.telemetry import QQInvocationRecord, QQTelemetryHub
from backend.adapters.usage_meter import collect_usage, record_usage, usage_purpose
from backend.engine.shared.config import UnderstandingConfig
from backend.tests.test_qq_sticker_bridge import chat as chat
from backend.tests.test_qq_sticker_private import private, run


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [True, False])
async def test_image_and_everyday_priority_share_room_cap_not_delivery(chat: Any, reverse: bool) -> None:
    b, _, _ = chat
    cfg = b.assets.get_config()
    opt = cfg.pipeline.understanding
    social, sends = SocialTracker(), Participation()
    order = [reverse, reverse, not reverse, not reverse]
    assert [
        social.priority_available("group", cfg, image=is_photo, everyday=not is_photo)
        for is_photo in order
    ] == [True, True, True, False]
    assert social.priority_available("elsewhere", cfg, image=True)
    assert not sends.blocked("group", opt)
    sends.delivered("group")
    assert sends.blocked("group", opt) and sends.last_decision == "cooldown"
    assert not sends.blocked("elsewhere", opt)


@pytest.mark.asyncio
async def test_usage_is_per_task_and_estimate_excludes_unknown_spend() -> None:
    book, opt = PerformanceBook(8), UnderstandingConfig()
    assert book.snapshot(opt)["partial_cost"] is None

    async def one(status: str, stage: str, count: int) -> Decision:
        audit = Decision()
        with collect_usage(audit.metrics.usage), usage_purpose(stage):
            await asyncio.sleep(0)
            record_usage("analysis_json", {"prompt_tokens": count, "completion_tokens": 50}, "script")
        audit.mark(status, "test")
        book.finish(audit, "c2c", opt)
        book.finish(audit, "c2c", opt)
        return audit

    a, b = await asyncio.gather(one("sent", "sticker_picker", 100), one("unknown", "dialogue", 200))
    assert list(a.metrics.usage) == ["sticker_picker/script"]
    assert list(b.metrics.usage) == ["dialogue/script"]
    snap = book.snapshot(opt)
    assert snap["usage_rows"] == snap["n"] == 2
    assert snap["partial_cost"] == approx_cost(300, 100, opt)
    assert snap["per_confirmed"] == snap["partial_cost"]
    assert snap["noncomplete_cost"] == approx_cost(200, 50, opt)
    assert snap["outcomes"] == {"confirmed": 1, "unknown": 1}
    assert "first_ack" not in snap["timings"]


def approx_cost(prompt: int, completion: int, opt: UnderstandingConfig) -> float:
    return round((opt.flash_rates[0] * prompt + opt.flash_rates[2] * completion) / 1e6, 6)


def test_timing_nearest_rank_and_simulated_samples() -> None:
    book, opt = PerformanceBook(25), UnderstandingConfig()
    for sample in range(1, 22):
        audit = Decision(simulated=sample == 21)
        audit.metrics.ms["first_ack"] = sample
        audit.mark("sent", "delivered")
        book.finish(audit, "group", opt)
    snap = book.snapshot(opt)
    assert snap["timings"]["first_ack"] == {"p50": 10, "p90": 18, "p95": 19, "n": 20}


def _sensitive() -> QQInvocationRecord:
    return QQInvocationRecord(
        event_id=1, channel_type="c2c", session_id="s", msg_id="i",
        user_input="private", raw_content="private", raw_mentions=[{"name": "private"}],
        reply_preview="private", error="TimeoutError: private",
    )


@pytest.mark.asyncio
async def test_diagnostic_default_and_automatic_expiry_for_snapshot_and_sse() -> None:
    hub = QQTelemetryHub()
    q = hub.subscribe()
    hub.record(_sensitive())
    assert "private" not in str(hub.get_snapshot())
    assert "private" not in str(q.get_nowait())
    assert hub.get_stats().avg_visible_ttft_ms == 0
    timed = QQTelemetryHub(diagnostic_body_hours=0.000005)
    q = timed.subscribe()
    timed.record(_sensitive())
    assert "private" in str(timed.get_snapshot())
    await asyncio.sleep(0.06)
    assert "private" not in str(timed.get_snapshot())
    assert q.get_nowait() == {"type": "diagnostic_expired"}


@pytest.mark.asyncio
async def test_media_delivery_reports_each_stage_without_body(chat: Any) -> None:
    b, _, _ = chat
    await run(b, private("发个笑的表情包"))
    perf = b.get_extra_info()["v60"]["performance"]
    assert perf["n"] == 1 and perf["outcomes"] == {"confirmed": 1}
    assert {"admission", "queue", "sticker_picker", "media_upload", "media_send", "media_ack"} <= set(perf["timings"])
    assert perf["stages"]["attempted"] == 1
    assert "alice" not in str(perf) and "发个笑的表情包" not in str(perf)
    assert b.sessions._slots == {}
