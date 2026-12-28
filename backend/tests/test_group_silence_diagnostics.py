"""Group silence diagnostics, enum sub-reasons, OK-closing guard, and console recent_decisions visibility."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, get_args
from unittest.mock import patch

import pytest
import pytest_asyncio
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.console import create_qq_console_app
from backend.adapters.qq_bot.console_ui_html import CONSOLE_HTML
from backend.adapters.qq_bot.group_social import Decision, is_group_stop
from backend.adapters.qq_bot.session_router import QQMention
from backend.app.main import create_app
from backend.engine.layer1_perception.group_address import (
    SILENCE_REASONS,
    SilenceReason,
    decide_participation,
    early_silence_reason,
)
from backend.engine.shared.models import (
    ConversationUnderstanding,
    GroupContext,
    GroupMessageItem,
    GroupSocial,
    RetrievalPlan,
)
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider
from backend.tests.test_group_address import Reader
from backend.tests.test_qq_group_image_share import Vision, photo
from backend.tests.test_qq_group_rhythm import _group_msg
from backend.tests.test_qq_sticker_bridge import Sender
from backend.tests.test_v60_pipeline import Research
from fastapi.testclient import TestClient

ASSETS = FileSystemAssetProvider(REPO_ROOT)
CFG = ASSETS.get_config()
NOW = datetime.now(UTC)


def _line(actor: str, mid: str, text: str, age: int = 2, **kwargs: Any) -> GroupMessageItem:
    return GroupMessageItem(
        speaker_id=actor, speaker_name=f"user-{actor}", message_id=mid, content=text,
        timestamp=(NOW - timedelta(seconds=age)).isoformat(), **kwargs,
    )


def _everyday_group(**updates: Any) -> GroupContext:
    return GroupContext(
        mode="group", sampled=True, speaker_id="u1", speaker_name="甲",
        social=GroupSocial(target="room", reason="everyday", priority=True, motive="reading"),
    ).model_copy(update=updates)


def _image_group(**updates: Any) -> GroupContext:
    return GroupContext(
        mode="group", sampled=True, speaker_id="u1", speaker_name="甲",
        social=GroupSocial(target="room", reason="image_share", priority=True),
    ).model_copy(update=updates)


def _called_group(**updates: Any) -> GroupContext:
    return GroupContext(
        mode="group", sampled=True, speaker_id="u1", speaker_name="甲",
        social=GroupSocial(target="self", reason="called"),
    ).model_copy(update=updates)


def _continuation_group() -> GroupContext:
    return GroupContext(
        mode="group", sampled=True, speaker_id="u1", speaker_name="甲",
        recent_messages=[
            _line("u1", "ask", "哪种颜色好看？", 8),
            _line("bot", "ans", "红的还是蓝的？", 6, source="delivered", origin_id="ask",
                  is_bot=True, event_key="ev-ans", authored_by_self=True),
            _line("u2", "aside", "下雨了", 2),
        ],
        social=GroupSocial(target="self", reason="continuation", priority=True, anchor=1),
    )


@pytest.mark.parametrize(("status", "plan_kwargs", "expected_reason", "expected_sub"), [
    ("timeout", None, "skipped:social", "understanding_failed"),
    ("invalid", None, "skipped:social", "understanding_failed"),
    ("unavailable", None, "skipped:social", "understanding_failed"),
    ("skipped", None, "skipped:social", "understanding_skipped"),
    ("ok", {"intent": "chat", "target": "room", "participation": "react", "confidence": "low"},
     "skipped:social", "low_confidence"),
    ("ok", {"intent": "chat", "target": "other", "participation": "react", "confidence": "high"},
     "skipped:other_thread", "directed_other"),
    ("ok", {"intent": "chat", "target": "room", "participation": "react", "confidence": "medium", "social_hold": "directed"},
     "skipped:other_thread", "directed_other"),
    ("ok", {"intent": "chat", "target": "unknown", "participation": "react", "confidence": "medium"},
     "skipped:social", "target_unclear"),
    ("ok", {"intent": "chat", "target": "self", "participation": "react", "confidence": "medium"},
     "skipped:social", "target_not_room"),
    ("ok", {"intent": "chat", "target": "room", "participation": "silent", "confidence": "medium", "social_hold": "repeat"},
     "skipped:social", "model_hold"),
    ("ok", {"intent": "public", "target": "room", "participation": "react", "confidence": "medium"},
     "skipped:social", "unsuitable_intent"),
    ("ok", {"intent": "chat", "target": "room", "participation": "react", "confidence": "medium", "knowledge_gap": True},
     "skipped:social", "unsuitable_intent"),
    ("ok", {"intent": "chat", "target": "room", "participation": "silent", "confidence": "medium", "social_hold": "no_invite", "links": [0]},
     "skipped:social", "unsuitable_links"),
    ("ok", {"intent": "chat", "target": "room", "participation": "silent", "confidence": "medium", "social_hold": "no_invite", "speech_act": "report"},
     "skipped:social", "unsuitable_intent"),
    ("ok", {"intent": "chat", "target": "room", "participation": "silent", "confidence": "medium", "social_hold": ""},
     "skipped:social", "model_silent"),
    ("ok", {"intent": "chat", "target": "room", "confidence": "medium", "social_hold": "no_invite"},
     "skipped:social", "missing_participation"),
])
def test_everyday_silence_subreasons_keep_reason_compatible(
    status: str, plan_kwargs: dict[str, Any] | None, expected_reason: str, expected_sub: str,
) -> None:
    understood = ConversationUnderstanding(
        status=status, plan=RetrievalPlan(**plan_kwargs) if plan_kwargs else None,
    )
    payload: dict[str, Any] = {"reason": "skipped:no_opening", "should_reply": False}
    allowed = decide_participation(
        _everyday_group(), payload, understood, True, CFG, NOW, motive="想聊聊看书的感觉。",
    )
    assert not allowed
    assert payload["reason"] == expected_reason
    assert payload["silence_reason"] == expected_sub
    assert payload["silence_reason"] in SILENCE_REASONS


@pytest.mark.parametrize(("status", "plan_kwargs", "recent", "expected_reason", "expected_sub"), [
    ("skipped", None, [], "skipped:social", "image_evidence_unusable"),
    ("timeout", None, [], "skipped:social", "understanding_failed"),
    ("ok", {"intent": "image", "target": "room", "participation": "react", "confidence": "low"},
     [], "skipped:social", "low_confidence"),
    ("ok", {"intent": "image", "target": "other", "participation": "react", "confidence": "medium"},
     [], "skipped:other_thread", "directed_other"),
    ("ok", {"intent": "image", "target": "room", "participation": "react", "confidence": "medium"},
     [_line("peer", "p1", "哈哈", 3, is_bot=True)], "skipped:other_thread", "recent_bot_turn"),
    ("ok", {"intent": "image", "target": "unknown", "participation": "react", "confidence": "medium"},
     [], "skipped:social", "target_unclear"),
    ("ok", {"intent": "image", "target": "self", "participation": "react", "confidence": "medium"},
     [], "skipped:social", "target_not_room"),
    ("ok", {"intent": "public", "target": "room", "participation": "react", "confidence": "medium"},
     [], "skipped:social", "unsuitable_intent"),
    ("ok", {"intent": "image", "target": "room", "participation": "react", "confidence": "medium", "links": [0]},
     [], "skipped:social", "unsuitable_links"),
    ("ok", {"intent": "image", "target": "room", "participation": "react", "confidence": "medium", "speech_act": "echo"},
     [], "skipped:social", "unsuitable_intent"),
    ("ok", {"intent": "image", "target": "room", "confidence": "medium", "social_hold": "no_invite"},
     [], "skipped:social", "missing_participation"),
    ("ok", {"intent": "image", "target": "room", "participation": "silent", "confidence": "medium", "social_hold": "sensitive"},
     [], "skipped:social", "model_hold"),
    ("ok", {"intent": "image", "target": "room", "participation": "silent", "confidence": "medium", "social_hold": ""},
     [], "skipped:social", "model_silent"),
])
def test_image_share_silence_subreasons_keep_reason_compatible(
    status: str,
    plan_kwargs: dict[str, Any] | None,
    recent: list[GroupMessageItem],
    expected_reason: str,
    expected_sub: str,
) -> None:
    understood = ConversationUnderstanding(
        status=status, plan=RetrievalPlan(**plan_kwargs) if plan_kwargs else None,
    )
    payload: dict[str, Any] = {"reason": "skipped:no_opening", "should_reply": False}
    allowed = decide_participation(_image_group(recent_messages=recent), payload, understood, True, CFG, NOW)
    assert not allowed
    assert payload["reason"] == expected_reason
    assert payload["silence_reason"] == expected_sub
    assert payload["silence_reason"] in SILENCE_REASONS


def test_social_and_continuation_and_early_silence_subreasons() -> None:
    # Weak third-person name mention fails closed on low confidence / model silent / unclear target.
    for kwargs, expected_reason, expected_sub in [
        ({"intent": "chat", "target": "self", "participation": "react", "confidence": "low"},
         "skipped:social", "low_confidence"),
        ({"intent": "chat", "target": "unknown", "participation": "react", "confidence": "medium"},
         "skipped:social", "target_unclear"),
        ({"intent": "chat", "target": "self", "participation": "silent", "confidence": "medium"},
         "skipped:social", "model_silent"),
        ({"intent": "chat", "target": "other", "participation": "react", "confidence": "high"},
         "skipped:other_thread", "directed_other"),
    ]:
        payload: dict[str, Any] = {"reason": "mentioned", "should_reply": True}
        ok = decide_participation(
            _called_group(), payload,
            ConversationUnderstanding(status="ok", plan=RetrievalPlan.model_validate(kwargs)),
            True, CFG, NOW,
        )
        assert not ok and payload["reason"] == expected_reason and payload["silence_reason"] == expected_sub

    # Continuation unlinked
    payload = {"reason": "skipped:no_opening", "should_reply": False}
    ok = decide_participation(
        _continuation_group(), payload,
        ConversationUnderstanding(status="ok", plan=RetrievalPlan(
            intent="followup", target="self", participation="react", confidence="high", links=[2],
        )),
        True, CFG, NOW,
    )
    assert not ok and payload["reason"] == "skipped:unlinked" and payload["silence_reason"] == "unlinked_continuation"

    # Early willingness reasons map cleanly
    assert early_silence_reason("skipped:other_thread") == "directed_other"
    assert early_silence_reason("skipped:quiet_mode") == "quiet_mode"
    assert early_silence_reason("skipped:no_opening") == "no_opening"
    assert early_silence_reason("source_revoked") == "source_revoked"


def test_is_group_stop_catches_standalone_english_ok_without_blocking_questions() -> None:
    for text in ("OK", "ok", "Ok", "OK.", "ok!", "okay", "OKAY~", "okk", "okkk", "okok", "  ok  ", "好的"):
        assert is_group_stop(text, CFG), text
    for text in ("", "ok?", "OK？", "ok，帮我查一下", "okay那明天几点", "oko", "大家觉得ok吗"):
        assert not is_group_stop(text, CFG), text


def test_decision_sanitizes_unknown_silence_reason_and_never_stores_user_text() -> None:
    assert SILENCE_REASONS == frozenset(get_args(SilenceReason))

    d_pending = Decision()
    d_pending.skip("pending")
    assert d_pending.silence_reason == "pending_candidate"
    assert d_pending.silence_reason in SILENCE_REASONS
    assert "并发候选" in d_pending.skip_summary()

    d_quota = Decision()
    d_quota.skip("quota")
    assert d_quota.silence_reason == "quota_limit"
    assert d_quota.silence_reason != d_pending.silence_reason

    d = Decision()
    d.declined({
        "reason": "skipped:social",
        "silence_reason": "user:secret_raw_text_should_never_persist",
        "understanding": "ok",
        "model_target": "unknown",
        "model_confidence": "medium",
    })
    assert d.silence_reason == "target_unclear"
    assert "secret_raw_text" not in json.dumps(d.public(), ensure_ascii=False)
    d.mark("sent", "delivered", "text")
    assert d.silence_reason == ""


@pytest_asyncio.fixture
async def live_room(tmp_path: Path) -> AsyncIterator[tuple[QQBotBridge, Reader, Vision, Sender]]:
    reader = Reader("红的还是蓝的，你挑一个？")
    vision = Vision()
    sender = Sender()
    app = create_app(
        db_path=":memory:", llm_client=reader, embedding_provider=FakeEmbeddingProvider(),
        external_research=Research(""),
    )
    async with app.router.lifespan_context(app):
        bridge = QQBotBridge(
            config=QQBotConfig(
                bindings_file="", aliases_file="", runtime_settings_file="",
                sticker_dir=str(tmp_path / "stickers"), vision_enabled=True,
                group_session_scope="per_user", random_reply_enabled=True,
            ),
            assets=app.state.assets, store=app.state.store, orchestrator=app.state.orchestrator,
            sender=sender, vision_captioner=vision, rng=lambda: 0.9999,
        )
        bridge.stickers.roll = lambda: 0.9999
        try:
            yield bridge, reader, vision, sender
        finally:
            await bridge.shutdown()


async def _send(
    bridge: QQBotBridge, mid: str, text: str, *, actor: str = "u1", mentioned: bool = False,
) -> dict[str, Any]:
    msg = _group_msg(mid, text, member_openid=actor, mentioned=mentioned)
    msg.msg_idx = "scene-" + mid
    await bridge.handle_incoming(msg)
    await bridge.drain_all()
    return bridge.social.snapshot()[-1]


@pytest.mark.asyncio
async def test_end_to_end_diagnostics_from_model_decision_to_console_snapshot(
    live_room: tuple[QQBotBridge, Reader, Vision, Sender],
) -> None:
    bridge, reader, vision, sender = live_room
    console_app = create_qq_console_app(bridge=bridge, telemetry=bridge.telemetry, mode_label="mock")
    client = TestClient(console_app)

    # 1. Low-confidence everyday aside -> skipped:social + silence_reason=low_confidence
    with patch.dict(reader.plan, target="room", participation="react", confidence="low"):
        d_low = await _send(bridge, "m_low", "突然想喝冰奶茶了")
    assert d_low["status"] == "skipped" and d_low["detail"] == "skipped:social"
    assert d_low["silence_reason"] == "low_confidence"

    # 2. Reader timeout on weak name mention -> skipped:social + silence_reason=understanding_failed
    with patch.object(reader, "understand_json", side_effect=TimeoutError):
        d_to = await _send(bridge, "m_to", "谁说琴音今天也喜欢喝奶茶？")
    assert d_to["status"] == "skipped" and d_to["detail"] == "skipped:social"
    assert d_to["silence_reason"] == "understanding_failed"

    # 3. Image after a recent question -> adapter skips as image_not_public before vision
    await bridge.handle_incoming(photo("m_img_busy"))
    await bridge.drain_all()
    d_img_busy = bridge.social.snapshot()[-1]
    assert d_img_busy["status"] == "skipped" and d_img_busy["detail"] == "image_not_public"
    assert d_img_busy["silence_reason"] == "image_not_public"

    # 4. Unusable image evidence in a clean room -> skipped:social + silence_reason=image_evidence_unusable
    img_bad = photo("m_img_bad")
    img_bad.group_openid = "g_img_diag"
    vision.caption = "看不清画面"
    await bridge.handle_incoming(img_bad)
    await bridge.drain_all()
    d_img_bad = bridge.social.snapshot()[-1]
    assert d_img_bad["status"] == "skipped" and d_img_bad["detail"] == "skipped:social"
    assert d_img_bad["silence_reason"] == "image_evidence_unusable"

    # 5. Image with unsuitable links in a clean room -> skipped:social + silence_reason=unsuitable_links
    seed = _group_msg("m_seed", "今天天气真不错", member_openid="u2", mentioned=False)
    seed.group_openid = "g_img_link"
    await bridge.handle_incoming(seed)
    await bridge.drain_all()
    img_link = photo("m_img_link")
    img_link.group_openid = "g_img_link"
    vision.caption = "画面主体：一只橘猫趴在键盘上睡觉。"
    with patch.dict(reader.plan, intent="image", target="room", participation="react", confidence="medium", links=[0]):
        await bridge.handle_incoming(img_link)
        await bridge.drain_all()
    d_img_link = bridge.social.snapshot()[-1]
    assert d_img_link["status"] == "skipped" and d_img_link["detail"] == "skipped:social"
    assert d_img_link["silence_reason"] == "unsuitable_links"

    # 6. Console snapshot exposes recent_decisions with silence_reason and zero user info / raw text
    snap = client.get("/api/qq/snapshot").json()
    recent = snap["extra"]["v60"]["recent_decisions"]
    by_event = {item["event"]: item for item in recent}
    assert by_event[d_low["event"]]["silence_reason"] == "low_confidence"
    assert by_event[d_to["event"]]["silence_reason"] == "understanding_failed"
    assert by_event[d_img_busy["event"]]["silence_reason"] == "image_not_public"
    assert by_event[d_img_bad["event"]]["silence_reason"] == "image_evidence_unusable"
    assert by_event[d_img_link["event"]]["silence_reason"] == "unsuitable_links"

    # Every non-empty silence_reason is a valid enum and no raw text / user ID leaks into recent_decisions
    for item in recent:
        assert item["silence_reason"] == "" or item["silence_reason"] in SILENCE_REASONS
    serialized = json.dumps(recent, ensure_ascii=False)
    for forbidden in ("冰奶茶", "琴音今天", "u1", "u2", "g_rhythm", "g_img_diag", "g_img_link", "小夜", "橘猫", "看不清", "天气真不错"):
        assert forbidden not in serialized

    # Feed records also carry group_decision.silence_reason and clear skip_summary
    by_mid = {rec["msg_id"]: rec for rec in snap["records"]}
    assert by_mid["m_img_bad"]["group_decision"]["silence_reason"] == "image_evidence_unusable"
    assert by_mid["m_img_bad"]["reply_preview"] == "图片内容无法作为公开接话依据"
    assert by_mid["m_img_link"]["group_decision"]["silence_reason"] == "unsuitable_links"
    assert by_mid["m_img_link"]["reply_preview"] == "历史关联不合适，保持旁听"
    assert not sender.sent


@pytest.mark.asyncio
async def test_standalone_english_ok_avoids_proactive_continuation_while_boundaries_hold(
    live_room: tuple[QQBotBridge, Reader, Vision, Sender],
) -> None:
    bridge, reader, _, sender = live_room
    # Force rng=0.0 so adjacent continuation (80%) would definitely trigger if not stopped.
    bridge._rng = lambda: 0.0

    # Real @ works and creates a recent delivered reply from self.
    first = await _send(bridge, "m1", "今天练习顺利吗？", mentioned=True)
    assert first["status"] == "sent" and first["silence_reason"] == ""
    assert len(sender.sent) == 1
    calls_after_first = len(reader.recorded_messages)

    # Standalone closing English OK / ok / okay must not continue proactively.
    for i, text in enumerate(("OK", "ok", "Ok.", "OK!", "okay", "okk")):
        d = await _send(bridge, f"ok_{i}", text, mentioned=False)
        assert d["status"] == "skipped" and d["detail"] == "end"
        assert d["silence_reason"] == "topic_closed"
    assert len(reader.recorded_messages) == calls_after_first
    assert len(sender.sent) == 1

    # Explicit @bot OK still replies!
    reader.responses.append(["[expr:happy]收到，那先这样啦！"])
    explicit = await _send(bridge, "at_ok", "OK", mentioned=True)
    assert explicit["status"] == "sent" and explicit["silence_reason"] == ""
    assert len(sender.sent) == 2

    # directed_elsewhere, other_bot, quiet boundaries remain intact with clear silence_reason.
    directed = _group_msg("dir", "你去买水吧", mentioned=False)
    directed.mentions = [QQMention(openid="peer_user", name="小风")]
    await bridge.handle_incoming(directed)
    await bridge.drain_all()
    d_dir = bridge.social.snapshot()[-1]
    assert d_dir["detail"] == "directed_elsewhere" and d_dir["silence_reason"] == "directed_other"

    bot_msg = _group_msg("bot1", "你好呀", member_openid="other_bot", mentioned=False)
    bot_msg.author_is_bot = True
    await bridge.handle_incoming(bot_msg)
    await bridge.drain_all()
    d_bot = bridge.social.snapshot()[-1]
    assert d_bot["detail"] == "bot_author" and d_bot["silence_reason"] == "other_bot"

    bridge.assets.get_config().pipeline.group_chat.mode = "quiet"
    d_quiet = await _send(bridge, "q1", "大家晚上好呀", mentioned=False)
    assert d_quiet["detail"] == "quiet" and d_quiet["silence_reason"] == "quiet_mode"
    assert len(sender.sent) == 2


def test_console_html_displays_recent_decisions_and_all_silence_reason_labels(tmp_path: Path) -> None:
    assert "recent_decisions" in CONSOLE_HTML
    assert "renderRecentDecisionsSection" in CONSOLE_HTML
    assert "recentDecisionFilter" in CONSOLE_HTML
    assert "SILENCE_REASON_LABELS" in CONSOLE_HTML
    for code in SILENCE_REASONS:
        assert f"{code}:" in CONSOLE_HTML, f"Missing JS label for silence_reason enum: {code}"

    match = re.search(r"<script>(.*)</script>", CONSOLE_HTML, flags=re.S)
    assert match is not None
    node = shutil.which("node")
    if node is not None:
        js_file = tmp_path / "console_silence_check.js"
        js_file.write_text(match.group(1), encoding="utf-8")
        proc = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Inline JS syntax error:\n{proc.stderr}"
