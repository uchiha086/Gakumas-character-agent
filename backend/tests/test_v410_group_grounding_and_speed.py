"""Regression tests for v4.10 group grounding, correction, speed, lyrics/weather routing, and parallel stickers."""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, date, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.sticker_service import PreparedSticker, StickerService
from backend.engine.layer1_perception.understanding import _INSTRUCTIONS, bypass_short_chat
from backend.engine.layer1_perception.work_dialogue import resolve_work
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.web_retriever import build_search_query
from backend.engine.layer3_agent_loop.reply_plan import plan_reply
from backend.engine.shared.models import (
    ConversationProfile,
    ConversationState,
    GroupContext,
    GroupMessageItem,
    TimeDeltaInfo,
    TopicContext,
)
from backend.tests.conftest import REPO_ROOT


def _ctx() -> ContextOrchestrator:
    assets = FileSystemAssetProvider(REPO_ROOT)
    return ContextOrchestrator(
        budget_config=assets.get_config().pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )


def test_inline_mention_renders_nickname_and_peer_bot_is_tagged() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    card = assets.get_character_card("fujita_kotone")
    state = assets.get_initial_state(card.id, "qq_grp_v410")
    ctx = _ctx()
    raw_input = "不是我，是<@6FBFE66D2136E1EA8CD993453D076B44>"
    gc = GroupContext(
        mode="group",
        speaker_id="owner",
        speaker_name="人間の惡",
        mentioned_names=["秋至"],
        mentioned_ids=["6FBFE66D2136E1EA8CD993453D076B44"],
        mentioned_map={"6FBFE66D2136E1EA8CD993453D076B44": "秋至"},
        recent_messages=[
            GroupMessageItem(
                speaker_id="bot_lilja",
                speaker_name="葛城リーリヤ",
                is_bot=True,
                content="那个……我的朋友，就是清夏呀。",
            ),
            GroupMessageItem(
                speaker_id="u_sion",
                speaker_name="Sion",
                is_bot=False,
                content="我也有个朋友",
            ),
        ],
    )
    out = ctx.assemble(
        card=card,
        state=state,
        history=[],
        user_input=raw_input,
        time_delta=TimeDeltaInfo(elapsed_seconds=0),
        time_delta_text="凌晨",
        execution_path="fast_path",
        lorebook_hits=[],
        episodic_hits=[],
        deflect_in_character=False,
        next_turn_anchor="",
        group_context=gc,
        native_group_history=True,
        now=datetime(2027, 1, 2, 1, 34, tzinfo=UTC),
    )
    user_msg = out.ephemeral_tail.split("<user_message>")[1].split("</user_message>")[0]
    assert "@秋至" in user_msg
    assert "6FBFE66D2136E1EA8CD993453D076B44" not in user_msg
    assert raw_input == "不是我，是<@6FBFE66D2136E1EA8CD993453D076B44>"

    joined_hist = "\n".join(m["content"] for m in out.messages if m["role"] == "user")
    assert "【同群机器人·葛城リーリヤ】" in joined_hist
    assert "【Sion】" in joined_hist
    assert "【同群机器人·Sion】" not in joined_hist

    # Non-native group history also distinguishes peer bots.
    out_log = ctx.assemble(
        card=card,
        state=state,
        history=[],
        user_input=raw_input,
        time_delta=TimeDeltaInfo(elapsed_seconds=0),
        time_delta_text="凌晨",
        execution_path="fast_path",
        lorebook_hits=[],
        episodic_hits=[],
        deflect_in_character=False,
        next_turn_anchor="",
        group_context=gc,
        native_group_history=False,
        now=datetime(2027, 1, 2, 1, 34, tzinfo=UTC),
    )
    assert "同群机器人·葛城リーリヤ" in out_log.ephemeral_tail


def test_colloquial_correction_triggers_recheck_cue() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    for text in ("急啥 又不是给你做", "不是说你啦", "你想多了", "没说你"):
        assert re.search(cfg.gates.conversation_correction, text), text
    plan = plan_reply(
        "急啥 又不是给你做",
        ConversationState(correction=True),
        ConversationProfile(character_id="fujita_kotone"),
        None,
        cfg.pipeline.conversation,
        cfg.gates,
    )
    assert plan.mode == "recheck"
    assert any("痛快改口" in cue for cue in plan.cues)


def test_lyrics_continuation_not_routed_to_weather_and_prompt_cleaned() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    book = assets.get_lorebook("fujita_kotone")
    assert "只请求唱两句、聊唱法或风格是互动，不要求联网" not in _INSTRUCTIONS
    assert 'search_kind="lyrics"' in _INSTRUCTIONS

    q = "窗外的天气下一句是什么"
    work = resolve_work(q, None, TopicContext(), book, cfg)
    assert not any("看不到窗外" in cue for cue in work.cues)
    built = build_search_query(q, cfg.pipeline.web_search, date(2026, 12, 30), cfg)
    assert "天气 2026-" not in built

    # Real weather queries still resolve with date.
    real_weather = build_search_query("南京明天天气怎么样", cfg.pipeline.web_search, date(2026, 12, 30), cfg)
    assert "南京 天气 2026-12-31" == real_weather


def test_short_chat_bypass_direct_group_and_config_defaults() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    assert cfg.pipeline.understanding.short_chat_bypass is True
    assert cfg.pipeline.group_chat.sampling.max_tokens == 280
    assert cfg.pipeline.group_chat.sampling.frequency_penalty == 0.25
    assert cfg.pipeline.group_chat.sampling.presence_penalty == 0.15
    assert cfg.pipeline.stickers.sticker_hourly == 6

    ctx = TopicContext()
    assert bypass_short_chat("好开心", ctx, cfg, group=True, quoted=False, image=False, direct_group=True)
    assert not bypass_short_chat("好开心", ctx, cfg, group=True, quoted=False, image=False, direct_group=False)
    assert not bypass_short_chat("好开心", ctx, cfg, group=True, quoted=True, image=False, direct_group=True)
    assert not bypass_short_chat("好开心", ctx, cfg, group=True, quoted=False, image=True, direct_group=True)


@pytest.mark.asyncio
async def test_parallel_after_text_cancels_cleanly_without_upload() -> None:
    from backend.adapters.qq_bot.sticker_parallel import finish_prepared_after_text

    service = StickerService.__new__(StickerService)
    picture_mock = AsyncMock(return_value="sent")
    service.quotas = SimpleNamespace(pending={"room"})  # type: ignore[assignment]
    service._transport = SimpleNamespace(picture=picture_mock)  # type: ignore[attr-defined]
    service.bridge = SimpleNamespace(delivery=SimpleNamespace())  # type: ignore[assignment]
    item = SimpleNamespace(
        msg=SimpleNamespace(msg_id="m1", group_openid="g1", channel_type="group", actor_openid="u1", simulated=False),
        audit=SimpleNamespace(media=""),
    )
    cancelled = asyncio.Event()
    prep = PreparedSticker(
        sticker=SimpleNamespace(id="s1", tag="happy", digest="d1"),  # type: ignore[arg-type]
        tag="happy",
        data=b"PNG",
        reserved_room="room",
    )
    task: asyncio.Task[PreparedSticker | None] = asyncio.create_task(asyncio.sleep(0, result=prep))
    await task  # resolved before text delivery finishes with sent=0
    service.scope = lambda _msg: "room"  # type: ignore[assignment]
    await finish_prepared_after_text(service, item, "fujita_kotone", 0, cancelled, task)  # type: ignore[arg-type]
    assert "room" not in service.quotas.pending
    picture_mock.assert_not_awaited()
