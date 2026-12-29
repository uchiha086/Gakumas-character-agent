"""Offline tests for Strategy B sticker label matching, auto-labeling, and console APIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from backend.adapters.qq_bot.console import create_qq_console_app
from backend.adapters.qq_bot.sticker_labeler import (
    filter_by_label_token,
    matches_label,
    resolve_label_request,
)
from backend.adapters.qq_bot.sticker_library import Sticker
from backend.tests.test_qq_group_rhythm import _group_msg
from backend.tests.test_qq_sticker_bridge import chat  # noqa: F401
from backend.tests.test_qq_stickers import sample, settings
from fastapi.testclient import TestClient


def test_matches_label_and_resolve_label_request() -> None:
    cfg = settings()
    assert matches_label("有村麻央", "麻央")
    assert matches_label("藤田琴音", "ことね")
    assert matches_label("葛城莉莉娅", "リーリヤ")
    assert not matches_label("藤田琴音", "麻央")

    candidates = [
        Sticker(id="s001", tag="嫌弃", source="local", state="approved", label="有村麻央"),
        Sticker(id="s002", tag="大笑", source="local", state="approved", label="有村麻央"),
        Sticker(id="s003", tag="期待", source="local", state="approved", label="藤田琴音"),
    ]
    assert resolve_label_request(cfg, "发个麻央的表情包", candidates) == "label:麻央"
    assert resolve_label_request(cfg, "宝宝发个有村麻央的表情包", candidates) == "label:有村麻央"
    assert resolve_label_request(cfg, "来张麻央的大笑表情包", candidates) == "label:麻央|大笑"
    assert resolve_label_request(cfg, "别发麻央的表情包", candidates) == ""
    assert resolve_label_request(cfg, "发个火星人的表情包", candidates) == ""

    assert [s.id for s in filter_by_label_token(candidates, "label:麻央")] == ["s001", "s002"]
    assert [s.id for s in filter_by_label_token(candidates, "label:麻央|大笑")] == ["s002"]
    # When requested emotion is absent for that label, fall back to other stickers of that label.
    assert [s.id for s in filter_by_label_token(candidates, "label:麻央|晚安")] == ["s001", "s002"]


def test_library_stage_retag_and_auto_label_missing(tmp_path: Path) -> None:
    from backend.adapters.qq_bot.sticker_library import StickerLibrary

    lib = StickerLibrary(tmp_path, settings().pipeline.stickers)
    s1 = lib.stage(sample("red"), source="local", character="fujita_kotone", tag="嫌弃", label="有村麻央")
    s2 = lib.stage(sample("blue"), source="local", character="fujita_kotone", tag="大笑")
    assert lib.find(s1.id).label == "有村麻央"
    assert lib.find(s2.id).label == ""

    lib.review(s1.id, "approve")
    lib.review(s2.id, "approve")
    lib.review(s2.id, "retag", label="藤田琴音")
    assert lib.find(s2.id).label == "藤田琴音"
    assert lib.find(s2.id).tag == "大笑"

    s3 = lib.stage(sample("green"), source="local", character="fujita_kotone", tag="期待")
    updated = lib.auto_label_missing(lambda item, _raw: "仓本千奈" if item.id == s3.id else "错误覆盖")
    assert updated == 1
    assert lib.find(s3.id).label == "仓本千奈"
    assert lib.find(s1.id).label == "有村麻央"
    assert lib.find(s2.id).label == "藤田琴音"


@pytest.mark.asyncio
async def test_bridge_explicit_label_request_sends_matching_sticker(chat: Any) -> None:  # noqa: F811
    bridge, sender, _ = chat
    char = bridge.config.default_character_id
    shelf = bridge.stickers.library
    mao_a = shelf.stage(sample("purple"), source="local", character=char, tag="嫌弃", label="有村麻央")
    mao_b = shelf.stage(sample("orange"), source="local", character=char, tag="大笑", label="有村麻央")
    other = shelf.stage(sample("yellow"), source="local", character=char, tag="期待", label="藤田琴音")
    for item in (mao_a, mao_b, other):
        shelf.review(item.id, "approve")

    msg = _group_msg("mao_req", "发个麻央的大笑表情包", mentioned=True)
    await bridge.handle_incoming(msg)
    await bridge.drain_all()
    assert len(sender.api.calls) == 1
    assert sender.stickers._file.await_args.args[1] == shelf.image(mao_b.id, approved=True)

    # Console endpoints support saving label & running /auto-label
    app = create_qq_console_app(bridge=bridge, telemetry=bridge.telemetry, mode_label="mock")
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as client:
        headers = {"X-QQ-Console": "stickers", "Host": "127.0.0.1"}
        r_rev = client.post(
            "/api/qq/stickers/review",
            headers=headers,
            json={"id": other.id, "action": "retag", "label": "琴音"},
        )
        assert r_rev.status_code == 200
        assert shelf.find(other.id).label == "琴音"

        r_auto = client.post("/api/qq/stickers/auto-label", headers=headers, json={})
        assert r_auto.status_code == 200
        data = r_auto.json()
        assert data["ok"] is True and data["total_labeled"] >= 3
