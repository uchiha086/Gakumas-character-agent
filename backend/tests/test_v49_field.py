"""Deterministic timing, scope, unsupported actions, retention and source-day guards."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timedelta
from typing import Any

import pytest
from backend.adapters.qq_bot.field_review import aggregate, init_hours, supplement
from backend.adapters.qq_bot.group_social import Decision, SocialTracker
from backend.engine.layer1_perception.room_image import image_scope
from backend.engine.layer2_context_rag.web_continuity import with_current_facets
from backend.engine.layer4_post_gate.public_dates import anchor_dates
from backend.engine.layer4_post_gate.reply_review import ReplyReview
from backend.engine.shared.models import GroupContext, GroupMessageItem
from backend.tests.test_opencode_only_resilience import CONFIG
from evals.v49_replay import audit_field, replay


@pytest.mark.parametrize("phrase", ["看左边", "注意看右上角", "看那只猫", "重点是表情"])
@pytest.mark.parametrize("kind", ["own", "peer", "quote", "mention"])
def test_addendum_ownership(phrase: str, kind: str) -> None:
    first = GroupMessageItem(speaker_name="甲", speaker_id="a", content="[图片]", event_key="1")
    second = first.model_copy(
        update=dict(
            event_key="2",
            content=phrase,
            speaker_id="b" if kind == "peer" else "a",
            reply_to_message_id="3" if kind == "quote" else "",
            addressed_self=kind == "mention",
        )
    )
    assert bool(supplement([first, second], "1", "a", CONFIG, 3)) == (kind == "own")
    assert not supplement([first, second], "1", "a", CONFIG, 7)
    assert not supplement([first, second], "different", "a", CONFIG, 1)
    group = GroupContext(mode="group", speaker_id="b", recent_messages=[first])
    assert image_scope(group, True, kind == "quote", "哈哈", CONFIG)[0] == (kind != "quote")


@pytest.mark.parametrize(
    "draft",
    [
        "存好了",
        "已收藏！",
        "收到，收下啦",
        "收进相册了",
        "已经保存",
        "给你发过去了",
        "查收吧",
        "请接好",
        "原图发给你了",
        "已经发出去了",
        "发啦",
        "这就发",
        "存着呢",
        "搞定啦",
        "安排上了",
        "给你啦",
    ],
)
def test_no_fake_receipt(draft: str) -> None:
    args: dict[str, Any] = dict(ledger=None, state=None, answer=None, focus=None, kept=[])
    review = ReplyReview(cfg=CONFIG, pending_media=True, **args)
    assert review.finish(draft) != draft
    assert review.hits == ["media:missing_receipt"]
    for request in (
        "帮我保存这张图",
        "刚才那张图再发给我",
        "你真的保存好了吗",
        "那你发回来给我看看",
    ):
        assert re.search(CONFIG.gates.media_action, request)
    for request in ("来个开心的表情包", "随便发一下表情包", "你收藏过什么东西", "我今天存了点钱"):
        assert not re.search(CONFIG.gates.media_action, request)


@pytest.mark.parametrize("start", ["2026-12-31", "2028-02-28", "2026-05-31", "2026-01-02"])
@pytest.mark.parametrize("kind", ["valid", "missing", "conflict", "expired"])
def test_midnight(start: str, kind: str) -> None:
    source = datetime.fromisoformat(start + "T23:57:00+08:00")
    instant = source + timedelta(minutes=14, days=int(kind == "expired"))
    text = "明天是活动最后一天"
    refs = [(text, source.isoformat() if kind != "missing" else "")]
    if kind == "conflict":
        refs.append((text, instant.isoformat()))
    result = anchor_dates(text, refs, instant, instant + timedelta(days=7), "Asia/Shanghai")
    if kind == "valid":
        assert result and result[0].startswith(instant.date().isoformat())
        assert result[1].hour == 0 and result[1].date() == instant.date() + timedelta(days=1)
        assert not anchor_dates(
            "活动最后一天", refs, instant, instant + timedelta(days=7), "Asia/Shanghai"
        )
    else:
        assert result is None


def test_virtual_clock_and_quota() -> None:
    assert audit_field()["events"] == 163
    a, b, c = [replay(arm) for arm in "ABC"]
    assert c == replay("C") and c["rate"] - a["rate"] >= 0.1
    for result in (b, c):
        assert result["counts"]["vision"] <= a["counts"]["vision"]
        assert not result["counts"]["interrupt"]
    tracker = SocialTracker()
    one, two = Decision(), Decision(vision_started=True)
    for audit in one, two:
        assert tracker.priority_available("r", CONFIG, image=True, audit=audit)
    assert not tracker.priority_available("r", CONFIG, image=True)
    tracker.settle_image("r", one)
    tracker.settle_image("r", one)
    tracker.settle_image("r", two)
    assert tracker.priority_available("r", CONFIG, image=True)
    assert not tracker.priority_available("r", CONFIG, image=True)


def test_hourly_retention() -> None:
    db = sqlite3.connect(":memory:")
    init_hours(db)
    audit = Decision(detail="private text", config="private key")
    audit.metrics.ms.update(first_ack=10828, vision=3672)
    aggregate(db, audit, 168, now=1)
    aggregate(db, audit, 168, now=168 * 3600)
    audit.simulated = True
    aggregate(db, audit, 168, now=168 * 3600)
    rows = db.execute("SELECT * FROM field_hours").fetchall()
    assert len(rows) == 4 and "private" not in str(rows)
    assert (168, "default", "other", "first_ack", 10, 1) in rows
    db.close()


def test_subject_boundary() -> None:
    first = GroupMessageItem(speaker_name="甲", speaker_id="a", content="278分")
    second = GroupMessageItem(speaker_name="乙", speaker_id="b", content="[图片]")
    group = GroupContext(mode="group", speaker_id="b", recent_messages=[first, second])
    _, view = image_scope(group, False, False, "不是分数，我说的是图里的颜色", CONFIG)
    assert view and view.recent_messages == [second] and len(group.recent_messages) == 2
    cfg = CONFIG.model_copy(deep=True)
    cfg.pipeline.understanding.precise_facets = True
    assert "重建" in with_current_facets("展览馆 日期", "那重建是哪年", cfg)
    assert "联票" in with_current_facets("展览馆 价格", "那联票多少钱", cfg)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prior", "ask", "must", "excluded"),
    [
        ("2024春城马拉松大众选手报名开始日期", "正式比赛也是那天吗", "2024春城马拉松", "报名"),
        ("蓝山大桥主跨长度", "那全长呢", "蓝山大桥", "主跨"),
        ("蓝山塔建成后的总高度", "那第一展望台离地多高", "第一展望台", "总高"),
        ("星河音乐厅最早建于哪年", "重建是哪年", "重建", "最早"),
    ],
)
async def test_v49_new_facet(prior: str, ask: str, must: str, excluded: str) -> None:
    from typing import cast

    from backend.engine.layer2_context_rag.web_continuity import inherit_public_question
    from backend.engine.shared.models import TurnTrace
    from backend.engine.shared.protocols import SessionStoreProtocol
    from backend.tests.test_v48_web_routes import NOW, History

    cfg = CONFIG.model_copy(deep=True)
    cfg.pipeline.understanding.precise_facets = True
    prev = TurnTrace(
        session_id="session",
        trace_id="fixture",
        turn_index=8,
        character_id="actor",
        timestamp=NOW,
        user_input="查一下" + prior,
        search_query_sent=prior,
        final_output="旧回答",
        delivery_key="confirmed",
        delivery_complete=True,
    )
    prev.rag_retrieval.retrieval_status["research"] = {
        "mode": "web_fusion",
        "attempted": True,
        "delivered": True,
    }
    store = cast(SessionStoreProtocol, History(prev))
    query = await inherit_public_question(store, "session", 8, ask, None, NOW, cfg)
    assert must in query and excluded not in query
    prev.delivery_complete = False
    assert not await inherit_public_question(store, "session", 8, ask, None, NOW, cfg)


def test_v49_restart_has_version_markers_and_no_raw_text(tmp_path: Any) -> None:
    from backend.adapters.qq_bot.delivery_ledger import DeliveryLedger

    cfg = CONFIG.model_copy(deep=True)
    path = tmp_path / "copy.db"
    for arm in "CA":
        cfg.pipeline.understanding.image_strategy = arm  # type: ignore[assignment]
        ledger = DeliveryLedger(path, 12)
        try:
            ledger.note_config(cfg)
            ledger.note_config(cfg)
            versions = ledger.versions(168)
            assert versions[0]["strategy"] == arm and versions[0]["release"] == "4.9"
            assert set(versions[0]) == {"release", "config", "stamp", "strategy"}
            assert len(versions) == (1 if arm == "C" else 2)
        finally:
            ledger.close()
