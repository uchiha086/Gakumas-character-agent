"""P1 QQ group rhythm, preemption and recent-image index regressions."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.session_router import QQBindingStore, QQIncomingMessage
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.shared.models import StreamEvent
from backend.tests.conftest import REPO_ROOT


class _FakeAsyncQueue:
    def add_event_listener(self, callback: Any) -> None:
        return None

    async def drain_session(self, session_id: str, timeout: float = 0.0) -> None:
        return None


class _FakeOrchestrator:
    def __init__(self, *, delay: float = 0.0) -> None:
        self.delay = delay
        self.calls: list[dict[str, Any]] = []
        self.async_queue = _FakeAsyncQueue()

    async def run_turn_stream(self, **kwargs: Any):
        self.calls.append(kwargs)
        if self.delay:
            await asyncio.sleep(self.delay)
        disconnected = kwargs.get("disconnected")
        if disconnected is not None and disconnected.is_set():
            return
        yield StreamEvent(event="token", data={"delta": "收到"})


class _FakeCaptioner:
    def __init__(self, caption: str) -> None:
        self.caption = caption
        self.calls: list[list[tuple[str, str]]] = []

    async def describe_many(
        self, items: list[tuple[str, str]], *, max_images: int = 3, **kwargs: Any
    ) -> list[str]:
        self.calls.append(list(items))
        return [self.caption][: min(len(items), max_images)]


def _group_msg(
    msg_id: str,
    text: str,
    *,
    mentioned: bool = True,
    attachments: list[dict[str, Any]] | None = None,
    sender_name: str = "小夜",
    member_openid: str = "u1",
) -> QQIncomingMessage:
    return QQIncomingMessage(
        channel_type="group",
        msg_id=msg_id,
        content=text,
        group_openid="g_rhythm",
        member_openid=member_openid,
        sender_name=sender_name,
        mentioned=mentioned,
        attachments=attachments or [],
    )


@pytest.fixture(scope="module")
def isolated_asset_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Load one known-good pack without depending on other in-progress packs."""
    root = tmp_path_factory.mktemp("group_rhythm_assets")
    shutil.copytree(REPO_ROOT / "characters" / "arimura_mao", root / "characters" / "arimura_mao")
    for name in ("configs", "prompts", "shared_canon"):
        shutil.copytree(REPO_ROOT / name, root / name)
    return root


async def _make_bridge(
    orch: Any,
    asset_root: Path,
    *,
    random_probability: float = 0.0,
    rhythm: bool = True,
    random_enabled: bool = False,
    captioner: Any = None,
) -> tuple[QQBotBridge, NoopReplySender, SQLiteSessionStore]:
    assets = FileSystemAssetProvider(asset_root)
    char_id = assets.list_characters()[0].id
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    sender = NoopReplySender()
    cfg = QQBotConfig(
        default_character_id=char_id,
        bindings_file="",
        group_session_scope="shared_group",
        group_rhythm_enabled=rhythm,
        group_rhythm_canary_groups=["g_rhythm"],
        group_observation_window_seconds=0.05,
        group_in_flight_max_age_seconds=4.0,
        random_reply_enabled=random_enabled,
        random_reply_probability=random_probability,
        recent_image_index_enabled=True,
        vision_enabled=True,
        vision_max_images_per_turn=2,
    )
    bridge = QQBotBridge(
        config=cfg,
        assets=assets,
        store=store,
        orchestrator=orch,
        sender=sender,
        bindings=QQBindingStore(default_character_id=char_id, bindings_file=None),
        rng=lambda: 0.0,
        vision_captioner=captioner,
    )
    return bridge, sender, store


@pytest.mark.asyncio
async def test_group_rhythm_merges_same_speaker_burst(isolated_asset_root: Path) -> None:
    orch = _FakeOrchestrator()
    bridge, sender, store = await _make_bridge(
        orch, isolated_asset_root, random_probability=1.0, random_enabled=True
    )
    try:
        await bridge.handle_incoming(_group_msg("r1", "第一句", mentioned=False))
        await bridge.handle_incoming(_group_msg("r2", "第二句", mentioned=False))
        await asyncio.sleep(0.15)
        await bridge.drain_all()
        assert len(orch.calls) == 1
        sent = orch.calls[0]["user_input"]
        assert "第一句" in sent and "第二句" in sent
        assert sender.sent
    finally:
        await bridge.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_group_rhythm_at_preempts_inflight_turn(isolated_asset_root: Path) -> None:
    orch = _FakeOrchestrator(delay=0.2)
    bridge, sender, store = await _make_bridge(orch, isolated_asset_root)
    try:
        await bridge.handle_incoming(_group_msg("p1", "<@!bot> 第一问"))
        for _ in range(50):
            if "g_rhythm" in bridge._group_in_flight:
                break
            await asyncio.sleep(0.01)
        assert "g_rhythm" in bridge._group_in_flight
        await bridge.handle_incoming(_group_msg("p2", "<@!bot> 第二问"))
        await bridge.drain_all()
        sent_ids = [mid for mid, _, _ in sender.sent]
        assert "p2" in sent_ids
        assert "p1" not in sent_ids
        records = bridge.telemetry.get_snapshot()["records"]
        assert any(
            r["kind"] == "cancelled" and r["msg_id"] == "p1" and r["preempted"]
            for r in records
        )
    finally:
        await bridge.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_recent_group_image_index_caption_on_followup(isolated_asset_root: Path) -> None:
    orch = _FakeOrchestrator()
    captioner = _FakeCaptioner("图片里是星井美希的舞台照")
    bridge, _sender, store = await _make_bridge(
        orch, isolated_asset_root, captioner=captioner
    )
    try:
        await bridge.handle_incoming(
            _group_msg(
                "i1",
                "发张图",
                mentioned=False,
                attachments=[
                    {
                        "content_type": "image/png",
                        "url": "https://gchat.qpic.cn/x/1.png",
                        "size": 1234,
                    }
                ],
            )
        )
        assert captioner.calls == []
        await bridge.handle_incoming(
            _group_msg("i2", "<@!bot> 刚才那张图里是谁")
        )
        await bridge.drain_all()
        assert captioner.calls, "follow-up should caption the indexed image on demand"
        gc = orch.calls[0]["group_context"]
        assert gc is not None
        assert gc.recent_images
        assert "星井美希" in gc.recent_images[0].caption
    finally:
        await bridge.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_quoted_bot_image_survives_interleaving(isolated_asset_root: Path) -> None:
    orch = _FakeOrchestrator()
    bridge, _, store = await _make_bridge(
        orch, isolated_asset_root, captioner=_FakeCaptioner("灰绿头发的玩偶"),
    )
    try:
        for index in ("1", "2"):
            msg = _group_msg(
                "photo" + index, "此乃何物", member_openid="u" + index, mentioned=False,
                attachments=[{"content_type": "image/png", "url": f"https://gchat.qpic.cn/{index}.png"}],
            )
            msg.msg_idx = index
            await bridge.handle_incoming(msg)
            bridge._observe_group(msg, "第一张玩偶" if index == "1" else "第二张玩偶", is_bot=True)
        pick = bridge._resolve_recent_images
        hint = "提醒你一下是你同学"
        assert pick("g_rhythm", hint, speaker="u2", quote="第一张玩偶")[0].msg_id == "photo1"
        assert pick("g_rhythm", hint, reference="1")[0].msg_id == "photo1"
        assert not pick("g_rhythm", hint, speaker="u1")
        assert not pick("g_rhythm", hint, reference="missing")
        assert not pick("other", hint, reference="1")
        rendered = "[@小夜] 第一张玩偶"
        assert pick("g_rhythm", hint, quote=rendered, reference="unknown")[0].msg_id == "photo1"
        # A real QQ ID outranks copied text; an unrelated message cannot borrow an image.
        peer = _group_msg("third", "新的话题", member_openid="u3")
        peer.msg_idx = "new-topic"
        bridge._observe_group(peer, peer.content)
        assert not pick("g_rhythm", hint, quote=rendered, reference="new-topic")
        assert pick("g_rhythm", hint, quote=rendered, reference="2")[0].msg_id == "photo2"
        assert not pick("g_rhythm", hint, quote=rendered, quote_is_self=False)
        bridge._observe_group(msg, "第一张玩偶", is_bot=True, receipt="second-reply")
        assert not pick("g_rhythm", hint, quote=rendered)
        assert pick("g_rhythm", hint, reference="second-reply")[0].msg_id == "photo2"
    finally:
        await bridge.shutdown()
        await store.close()
