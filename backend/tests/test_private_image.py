"""C2C image references are bounded to the same committed, uninterrupted exchange."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.message_content import (
    ImageRef,
    ParsedQQMessage,
    format_model_user_input,
)
from backend.engine.layer1_perception.private_image import (
    resolve_private_image,
    strip_image_vocative,
)
from backend.engine.shared.models import (
    GroupContext,
    ImageEvidence,
    SpeakerPolicy,
    TurnMessage,
    TurnTrace,
)
from backend.tests.conftest import REPO_ROOT

NOW = datetime(2026, 12, 26, tzinfo=UTC)
CFG = FileSystemAssetProvider(REPO_ROOT).get_config()
SID = "private-test"
VISUAL = "穿蓝色外套的玩偶。"
MATCH = "外观候选（非确认）：测试角色。"


def make_trace(index=16, text="看看", *, image=True, **changes) -> TurnTrace:
    trace = TurnTrace(
        trace_id=f"t{index}",
        session_id=SID,
        character_id="test",
        turn_index=index,
        user_input=text,
        final_output="回答",
        timestamp=NOW - timedelta(seconds=1),
        has_image=image,
        image_ids=["img_1"] if image else [],
        speaker_policy=SpeakerPolicy(),
    )
    if image:
        trace.rag_retrieval.retrieval_status["conversation"] = {
            "image_origins": ["current"],
            "image_memory": {"source_turn": index, "visual": VISUAL, "comparison": MATCH},
        }
    return trace.model_copy(update=changes)


async def resolve(*rows: TurnTrace, question="宝宝这个是谁", history=None, now=NOW, audit=None):
    traces = {r.turn_index: r for r in rows}
    store = AsyncMock()
    store.get_trace_by_turn.side_effect = lambda sid, n: traces.get(n)
    if history is None:
        history = [
            TurnMessage(role="user", turn_index=t.turn_index, content=t.user_input) for t in rows
        ]
    return await resolve_private_image(store, SID, rows[-1].turn_index, question, history, now, CFG, audit=audit)


@pytest.mark.asyncio
async def test_reference_reason_distinguishes_stale_unreadable_and_absent_images() -> None:
    for row, expected in (
        (make_trace(timestamp=NOW - timedelta(seconds=CFG.pipeline.understanding.topic_ttl + 1)), "expired"),
        (make_trace(image_ids=["img_unreadable"]), "unavailable"),
        (make_trace(image_ids=["img_1", "img_2"]), "multiple"),
        (make_trace(image=False), ""),
    ):
        audit: dict[str, str] = {}
        assert await resolve(row, audit=audit) is None
        assert audit.get("reference", "") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question",
    ["宝宝这个是谁", "饱饱这是谁", "宝贝， 这是谁呀？", "她呢", "刚才那张里的是谁", "再仔细看看"],
)
async def test_private_references(question: str) -> None:
    assert await resolve(make_trace(), question=question) == ImageEvidence(
        origin="recent",
        reference_id="turn:16",
        visual=VISUAL,
        comparison=MATCH,
    )


def test_vocative_is_only_removed_for_image_queries() -> None:
    assert strip_image_vocative("宝宝，这个是谁", CFG.gates) == "这个是谁"
    for text in ("宝宝", "宝宝今天吃什么", "你叫我宝宝", "宝宝你喜欢我吗"):
        assert strip_image_vocative(text, CFG.gates) == text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "你是谁",
        "今天天气如何",
        "她后来怎么了",
        "换个话题，这是谁",
        "这个多少钱的预算合适",
        "第一张是谁",
        "上一张和这张谁好看",
        "[被引用的原消息内容]这个是谁",
    ],
)
async def test_ambiguous_or_new_topic_does_not_query_store(text: str) -> None:
    store = AsyncMock()
    history = [TurnMessage(role="user", turn_index=16, content="图片")]
    assert await resolve_private_image(store, SID, 16, text, history, NOW, CFG) is None
    store.get_trace_by_turn.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"session_id": "other"},
        {"dry_run": True},
        {"aborted": True},
        {"has_quote": True},
        {"timestamp": NOW + timedelta(seconds=1)},
        {"group_context": GroupContext(mode="group")},
        {"group_scope": "room"},
        {"image_ids": []},
        {"image_ids": ["img_1", "img_2"]},
        {"image_ids": ["img_unreadable_x"]},
        {"has_image": False},
    ],
)
async def test_invalid_last_image_never_falls_back_to_an_older_one(changes) -> None:
    assert await resolve(make_trace(), make_trace(17, **changes)) is None


@pytest.mark.asyncio
async def test_single_structured_quoted_attachment_is_available_without_research_or_author() -> (
    None
):
    original = make_trace(has_quote=True)
    conv = original.rag_retrieval.retrieval_status["conversation"]
    conv["image_origins"] = ["quote"]
    conv["image_memory"].update(
        visual=f"主体外观：{VISUAL}\n发布者：@somebody",
        research="猜测身份",
        url="https://example.org/",
    )
    ref = await resolve(original)
    assert ref and ref.visual == VISUAL and not ref.research and ref.comparison == MATCH


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad", ["", "暂时未能识别", "https://example.org/", "[联网检索参考]人物名称", None]
)
async def test_incomplete_or_nonvisual_memory_is_not_reused(bad) -> None:
    original = make_trace()
    original.rag_retrieval.retrieval_status["conversation"]["image_memory"]["visual"] = bad
    assert await resolve(original) is None


@pytest.mark.asyncio
async def test_repeat_does_not_extend_original_lifetime_or_resurrect_removed_turn() -> None:
    original = make_trace()
    follow = make_trace(17, "这个是谁", image=False, timestamp=NOW)
    follow.rag_retrieval.retrieval_status["conversation"] = {
        "image_origins": ["recent"],
        "image_memory": {"source_turn": 16, "visual": "不能把上一轮的反馈当视觉事实"},
    }
    ref = await resolve(original, follow, question="她呢")
    assert ref and ref.reference_id == "turn:16" and ref.visual == VISUAL
    later = NOW + timedelta(seconds=CFG.pipeline.understanding.topic_ttl)
    assert await resolve(original, follow, now=later) is None
    assert await resolve(follow) is None
    assert await resolve(original, make_trace(18, "她呢", image=False)) is None
    assert await resolve(original, make_trace(17, "聊聊天吧", image=False)) is None
    assert await resolve(original, make_trace(17, "换个话题", image=False)) is None
    assert await resolve(original, make_trace(17, "她呢", image=False, has_quote=True)) is None
    latest = await resolve(original, make_trace(17))
    assert latest and latest.reference_id == "turn:17"


@pytest.mark.asyncio
async def test_history_scope_and_original_turn_must_match() -> None:
    original = make_trace()
    follow = make_trace(17, "她呢", image=False)
    first = TurnMessage(role="user", turn_index=16, content=original.user_input)
    last = TurnMessage(role="user", turn_index=17, content=follow.user_input)
    for bad in ({"speaker_id": "someone_else"}, {"aborted": True}):
        assert await resolve(original, follow, history=[first.model_copy(update=bad), last]) is None
    assert await resolve(original, follow, history=[last]) is None
    original.rag_retrieval.retrieval_status["conversation"]["image_memory"]["source_turn"] = 14
    assert await resolve(original) is None


@pytest.mark.asyncio
async def test_old_formatted_trace_requires_adapter_provenance_and_discards_web_hints() -> None:
    payload = format_model_user_input(
        ParsedQQMessage(images=[ImageRef("", "current")]),
        [f"{MATCH} {VISUAL}\n[联网检索参考]未经核实的检索名[/联网检索参考]"],
    )
    old = make_trace(text=payload)
    conv = old.rag_retrieval.retrieval_status["conversation"]
    del conv["image_memory"]
    assert await resolve(old) == ImageEvidence(
        origin="recent",
        reference_id="turn:16",
        visual=VISUAL,
        comparison=MATCH,
    )
    assert await resolve(make_trace(text=payload, image=False)) is None
    assert await resolve(old.model_copy(update={"speaker_policy": None})) is None
    assert await resolve(old.model_copy(update={"user_input": payload + payload})) is None
    conv["image_origins"] = ["quote"]
    assert await resolve(old) is None
