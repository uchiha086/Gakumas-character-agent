"""Offline regression tests for topic continuity and evidence routing."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer1_perception.understanding import interpret, select_topic
from backend.engine.shared.models import GroupContext, GroupMessageItem

assets = FileSystemAssetProvider(Path(__file__).resolve().parents[2])
cfg = assets.get_config()
now = datetime.now(UTC)


def group(*texts: str) -> GroupContext:
    return GroupContext(
        mode="group",
        speaker_id="a",
        speaker_name="甲",
        mentioned_bot=True,
        recent_messages=[
            GroupMessageItem(
                speaker_id="a" if i == 0 else "b",
                speaker_name="甲" if i == 0 else "乙",
                content=t,
                timestamp=now.isoformat(),
            )
            for i, t in enumerate(texts)
        ],
    )


def test_implicit_topic_survives_noise() -> None:
    g = group("五条悟和宿傩哪个强", *(["今天吃鸡"] * 27))
    ctx = select_topic("最后谁赢了", g, now, cfg)
    assert ctx.inherited and "宿傩" in ctx.topic
    assert 0 in ctx.preferred
    assert not select_topic("说点别的吧", g, now, cfg).inherited


@pytest.mark.asyncio
async def test_timeout_uses_local_context_and_preserves_original() -> None:
    class Slow:
        async def complete_json(self, **kwargs: Any) -> str:
            await asyncio.sleep(3)
            return "{}"

    short = cfg.model_copy(deep=True)
    short.pipeline.understanding.timeout_seconds = 0.01
    g = group("你冬hif赢了吗", "肯德基")
    ctx = select_topic("你再想想", g, now, short)
    result = await interpret(Slow(), "琴音", "你再想想", ctx, short)
    assert result.status == "timeout" and "冬" in result.topic
    assert g.recent_messages[0].content == "你冬hif赢了吗"
