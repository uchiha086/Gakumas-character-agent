"""Virtual time replay of room opportunities. No model, SDK or QQ network."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import PropertyMock, patch

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.field_review import image_seconds, supplement
from backend.adapters.qq_bot.group_social import Decision, SocialTracker
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.engine.shared.models import GroupMessageItem, GroupSocial

ROOT = Path(__file__).resolve().parents[1]
# Six of each shape. Label is set before replay, not inferred from the decision.
ZERO = datetime(2026, 12, 31, tzinfo=UTC)
LABELS = {
    "clean": True,
    "detail": True,
    "focus": True,
    "wait": True,
    "slow": True,
    "new_topic": False,
    "quoted": False,
    "mention": False,
    "bot": False,
    "evicted": False,
}


def replay(arm: str) -> dict[str, Any]:
    cfg = FileSystemAssetProvider(ROOT).get_config()
    opt = cfg.pipeline.understanding
    opt.image_strategy = arm  # type: ignore[assignment]
    counts: Counter[str] = Counter()
    times = []
    causes: Counter[str] = Counter()
    for seed in range(10):
        rng = random.Random(4900 + seed)
        for key, wanted in LABELS.items():
            for i in range(6):
                msg = QQIncomingMessage(
                    channel_type="group",
                    msg_id="1",
                    content="",
                    group_openid="room",
                    member_openid="a",
                    received_at=ZERO,
                )
                tracker = SocialTracker()
                audit = Decision(
                    key="src",
                    start=0,
                    social=GroupSocial(target="room", reason="image_share", priority=True),
                )
                src = GroupMessageItem(
                    event_key="src",
                    message_id="1",
                    speaker_id="a",
                    speaker_name="甲",
                    content="[图片]",
                )
                rows = [src]
                lag = rng.uniform(0, 0.5) + (11 if key == "wait" and i == 5 else 0)
                vision = rng.uniform(3, 8) + (5 if key == "slow" else 0)
                ack = lag + vision + rng.uniform(3, 7)
                after = rng.uniform(0.6, 5)
                counts["events"] += 1
                counts["wanted"] += int(wanted)
                window = image_seconds(opt, lag)
                counts["vision"] += int(window is None or window > 0)
                if key in {"detail", "focus", "new_topic", "quoted", "mention", "bot"}:
                    peer = GroupMessageItem(
                        speaker_id="a" if key in {"detail", "focus", "new_topic"} else "b",
                        event_key="next",
                        speaker_name="乙",
                        addressed_self=key == "mention",
                        reply_to_message_id="1" if key == "quoted" else "",
                        authored_by_self=key == "bot",
                        content={
                            "detail": "看左边",
                            "focus": "注意看右上角",
                            "new_topic": "今天吃什么",
                        }.get(key, "收到"),
                    )
                    rows.append(peer)
                    if lag < after < lag + vision and supplement(rows, "src", "a", cfg, after):
                        audit.supplement_key = "next"
                        counts["merged"] += 1
                if key == "evicted":
                    rows.clear()
                if window is not None and vision >= window:
                    causes["deadline"] += 1
                    continue
                with (
                    patch("backend.adapters.qq_bot.group_social.time.monotonic", return_value=ack),
                    patch("backend.adapters.qq_bot.group_social.datetime") as clock,
                ):
                    clock.now.return_value = ZERO + timedelta(seconds=ack)
                    valid = tracker.still_open(msg, audit, rows, cfg)
                if valid:
                    counts["hit" if wanted else "interrupt"] += 1
                    times.append(ack)
                else:
                    causes[audit.loss] += 1
    return dict(
        counts=counts,
        loss=causes,
        p95=round(sorted(times)[(95 * len(times) - 1) // 100], 3),
        rate=round(counts["hit"] / counts["wanted"], 4),
    )


def audit_field() -> dict[str, Any]:
    raw = json.loads((ROOT / "docs/V49_FIELD_SUMMARY.json").read_bytes())
    day = raw["2026-12-31"]
    count = sum(day["decisions"].values())
    assert count == 163 and day["decisions"]["repeat"] == 1
    pictures = day["image_candidates"]
    assert len(pictures) == 6 and pictures[1]["stages_ms"]["first_ack"] == 10828
    assert day["pictures"]["engine_s"]["median"] == 5.7
    from backend.adapters.qq_bot.performance import PerformanceBook

    cfg = FileSystemAssetProvider(ROOT).get_config()
    opt = cfg.pipeline.understanding
    book = PerformanceBook(limit=200)
    for i, entry in enumerate(pictures):
        stamp = entry["end_ms"] / 1000
        event = Decision(key=f"fixture-{i}", start=0)
        event.mark("sent" if entry["outcome"] == "delivered" else "skipped", entry["outcome"])
        event.metrics.started = 0
        event.metrics.ms.update(entry["stages_ms"], vision=entry["vision_ms"])
        with patch("backend.adapters.qq_bot.performance.time.monotonic", return_value=stamp):
            book.finish(event, "group", opt)
            book.finish(event, "group", opt)
    assert len(book.rows) == 6
    assert [row["ms"]["end"] for row in book.rows] == [p["end_ms"] for p in pictures]
    assert [row["event"] for row in book.rows if "first_ack" in row["ms"]] == ["fixture-1"]
    return dict(events=count, timeline=pictures)


async def stickers() -> dict[str, Any]:
    """Read the local prior window in read-only mode, never return its text."""
    from evals import run_v46_stickers as bench

    data = ROOT / "data"
    rows, _ = bench.sample(
        data,
        datetime(2026, 12, 30, tzinfo=bench.LOCAL),
        datetime(2026, 12, 31, 1, tzinfo=bench.LOCAL),
        False,
    )
    summary: dict[str, Any] = {"n": len(rows)}
    for percent in (60, 65):
        service = bench.offline(FileSystemAssetProvider(ROOT), data)
        controls = service.controls.model_copy(
            update={"append_probability": percent / 100, "strong_probability": 0.90}
        )
        with patch.object(
            bench.StickerService, "controls", new_callable=PropertyMock, return_value=controls
        ):
            summary[str(percent)] = await bench.evaluate(rows, service, 64)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stickers", action="store_true", help="Also replay local receipt-confirmed rows"
    )
    args = parser.parse_args()
    result = {arm: replay(arm) for arm in "ABC"}
    print(json.dumps(result))
    result["field"] = audit_field()
    out = ROOT / "data/reviews/v49"
    out.mkdir(exist_ok=True, parents=True)
    if args.stickers:
        (out / "stickers.json").write_text(json.dumps(asyncio.run(stickers()), indent=2), "utf8")
    (out / "replay.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf8")
