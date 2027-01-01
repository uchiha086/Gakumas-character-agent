"""Unit tests for social_entry author/stop guards and group_repeats helpers."""

from __future__ import annotations

from types import SimpleNamespace

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot import social_entry
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.group_social import Decision
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.engine.shared.models import GroupMessageItem
from backend.tests.conftest import REPO_ROOT


def _fake_bridge(*, bot_id: str = "bot_self", known_bots: set[str] | None = None) -> SimpleNamespace:
    assets = FileSystemAssetProvider(REPO_ROOT)
    return SimpleNamespace(
        config=QQBotConfig(reply_enabled=True, random_reply_enabled=True, bindings_file="", aliases_file=""),
        assets=assets,
        _self_bot_id=bot_id,
        _known_bot_openids=set(known_bots or ()),
        _group_history={},
        social=SimpleNamespace(current=lambda *_a, **_kw: True, still_open=lambda *_a, **_kw: True),
        ticket_current=lambda _item: True,
    )


def test_is_self_and_bot_author_detection() -> None:
    bridge = _fake_bridge(bot_id="bot_123", known_bots={"bot_peer"})
    self_msg = QQIncomingMessage(
        channel_type="group", msg_id="m1", content="hi", group_openid="g1", member_openid="bot_123"
    )
    peer_msg = QQIncomingMessage(
        channel_type="group", msg_id="m2", content="hi", group_openid="g1", member_openid="bot_peer"
    )
    human_msg = QQIncomingMessage(
        channel_type="group", msg_id="m3", content="hi", group_openid="g1", member_openid="user_1"
    )
    assert social_entry.is_self_bot_author(bridge, self_msg) is True  # type: ignore[arg-type]
    assert social_entry.is_self_bot_author(bridge, human_msg) is False  # type: ignore[arg-type]
    assert social_entry.is_bot_author(bridge, peer_msg) is True  # type: ignore[arg-type]
    assert social_entry.is_bot_author(bridge, human_msg) is False  # type: ignore[arg-type]


def test_social_current_blocks_self_and_stop_word_followups() -> None:
    bridge = _fake_bridge(bot_id="bot_123")
    human_msg = QQIncomingMessage(
        channel_type="group", msg_id="m10", content="你好", group_openid="g1", member_openid="u1"
    )
    audit = Decision(key="k10")
    audit.social = SimpleNamespace(reason="called", priority=False)  # type: ignore[assignment]
    item = SimpleNamespace(
        msg=human_msg,
        audit=audit,
        session_id="s1",
        random_trigger=False,
        prepend_attempted=False,
        clean_text="你好",
        repeat=False,
        reaction_only=False,
    )
    assert social_entry.social_current(bridge, item, "fujita_kotone") is True  # type: ignore[arg-type]

    # Same speaker explicitly asks to stop after the triggering message -> blocked.
    item.random_trigger = True
    bridge._group_history["g1"] = [
        GroupMessageItem(speaker_id="u1", speaker_name="A", content="你好", event_key="k10"),
        GroupMessageItem(speaker_id="u1", speaker_name="A", content="ok", event_key="k11"),
    ]
    assert social_entry.social_current(bridge, item, "fujita_kotone") is False  # type: ignore[arg-type]

    # When replies are globally disabled -> blocked.
    bridge.config.reply_enabled = False
    assert social_entry.social_current(bridge, item, "fujita_kotone") is False  # type: ignore[arg-type]
