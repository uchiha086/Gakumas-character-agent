"""Group-wide sticker review, scoped denial and legacy catalog isolation."""

from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.qq_bot.sticker_console import register_sticker_routes
from backend.adapters.qq_bot.sticker_library import Sticker, StickerLibrary, normalize
from backend.adapters.qq_bot.sticker_policy import scope_key
from backend.engine.shared.sticker_config import StickerConfig
from backend.tests.test_qq_sticker_bridge import chat  # noqa: F401
from backend.tests.test_qq_stickers import _animation, sample
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image


def _collect(lib: StickerLibrary, room: str, char: str = "one") -> Sticker:
    return lib.stage(sample(), source="repeated", character=char, room=room, tag="")


def test_repeated_image_stays_pending_until_confirmed_for_the_character(tmp_path: Path) -> None:
    lib = StickerLibrary(tmp_path, StickerConfig())
    with pytest.raises(ValueError):
        _collect(lib, "")
    item = _collect(lib, "source-room")
    assert item.state == "pending" and not item.tag
    assert item.room == scope_key("source-room")
    assert _collect(lib, "second-room") == item
    assert item not in lib.candidates("source-room", "one")
    assert "source-room" not in (tmp_path / "catalog.json").read_text(encoding="utf8")
    with pytest.raises(ValueError):
        lib.review(item.id, "approve", tag="大笑", confirmed=True, room="source-room")
    with pytest.raises(ValueError):
        lib.review(item.id, "approve", tag="大笑")
    with pytest.raises(ValueError):
        lib.review(item.id, "approve", confirmed=True)
    lib.review(item.id, "approve", tag="大笑", confirmed=True)
    restored = StickerLibrary(tmp_path, lib.opt)
    approved = restored.find(item.id)
    assert _collect(restored, "third-room") == approved
    assert approved in restored.candidates("source-room", "one", "大笑")
    assert approved in restored.candidates("third-room", "one", "大笑")
    assert approved not in restored.candidates("third-room", "two", "大笑")
    assert approved not in restored.private_candidates("one", "大笑")
    assert _collect(restored, "source-room", "two").id != item.id
    restored.review(item.id, "disable")
    assert _collect(restored, "third-room").state == "disabled"
    assert not any(it.id == item.id for it in restored.candidates("third-room", "one"))
    with pytest.raises(ValueError):
        restored.review(item.id, "enable", room="source-room")


def test_repeated_never_upgrades_or_replaces_manual_material(tmp_path: Path) -> None:
    lib = StickerLibrary(tmp_path, StickerConfig())
    old = lib.stage(sample(), source="group", room="home", character="one", tag="大笑")
    for action in ("approve", "disable"):
        lib.review(old.id, action, room="home")
        for room in ("home", "elsewhere"):
            with pytest.raises(ValueError):
                _collect(lib, room)
        assert not any(it.digest == old.digest for it in lib.candidates("elsewhere", "one"))
    assert lib.find(old.id).state == "disabled"
    assert not any(it.source == "repeated" for it in lib.items())


def test_repeated_respects_legacy_room_rejections_and_global_rejection(tmp_path: Path) -> None:
    lib = StickerLibrary(tmp_path, StickerConfig())
    old = lib.stage(sample(), source="group", room="home", character="one", tag="大笑")
    lib.review(old.id, "reject", room="home")
    with pytest.raises(ValueError):
        _collect(lib, "home")
    item = _collect(lib, "away")
    lib.review(item.id, "approve", tag="大笑", confirmed=True)
    approved = lib.find(item.id)
    assert approved in lib.candidates("away", "one")
    assert approved not in lib.candidates("home", "one")
    rejected = _collect(lib, "away", "two")
    lib.review(rejected.id, "reject")
    with pytest.raises(ValueError):
        _collect(StickerLibrary(tmp_path, lib.opt), "other-room", "two")
    assert not (tmp_path / (rejected.id + ".png")).exists()


def test_repeated_gif_is_cleaned_once_and_can_be_reopened(tmp_path: Path) -> None:
    lib = StickerLibrary(tmp_path, StickerConfig())
    raw = _animation()
    expected = normalize(raw, lib.opt, allow_gif=True)
    item = lib.stage(raw, source="repeated", room="room", character="one", tag="")
    assert item.format == "gif" and item.digest == hashlib.sha256(expected).hexdigest()
    lib.review(item.id, "approve", tag="大笑", confirmed=True)
    clean = StickerLibrary(tmp_path, lib.opt).image(item.id, approved=True)
    assert clean == expected and b"private-message" not in clean
    with Image.open(io.BytesIO(clean)) as image:
        assert image.is_animated and image.n_frames == 3
    with pytest.raises(ValueError):
        lib.stage(raw[:-3], source="repeated", room="room", character="one", tag="")


def test_workshop_confirms_all_group_scope_and_exposes_no_room_ids(chat: Any) -> None:  # noqa: F811
    bridge, _, _ = chat
    app = FastAPI()
    register_sticker_routes(app, bridge)
    item = _collect(bridge.stickers.library, "private-room-id")
    api = "/api/qq/stickers"
    headers = {"x-qq-console": "stickers"}
    with TestClient(app, base_url="http://127.0.0.1:8088", client=("127.0.0.1", 51234)) as client:
        state = client.get(api)
        row = next(x for x in state.json()["items"] if x["id"] == item.id)
        assert row["source"] == "repeated" and row["room"] == item.room[:8]
        assert "private-room-id" not in state.text and item.room not in state.text
        assert "群聊热图" in client.get(api + "/workshop").text
        assert "所有群" in client.get(api + "/workshop.js").text
        req: dict[str, object] = {"id": item.id, "tag": "大笑", "action": "approve"}
        assert client.post(api + "/review", json=req, headers=headers).status_code == 400
        req["confirmed"] = True
        assert client.post(api + "/review", json=req).status_code == 403
        assert client.post(api + "/review", json=req, headers=headers).status_code == 200
        assert client.get(api + "/count").json() == {"pending": 0}


def test_workshop_labels_repeated_sticker_and_repeat_event(tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Need Node.js for workshop script")
    script = Path(__file__).parents[1] / "adapters" / "qq_bot" / "sticker_ui.js"
    probe = tmp_path / "repeated.mjs"
    probe.write_text(
        script.read_text(encoding="utf8")
        + """
import assert from 'node:assert/strict';
assert.equal(sources.repeated, '群聊热图');
assert.match(eventRow({time:1,mode:'repeat',channel:'group',reason:'sent'}, {}), /复读.*已发送/s);
""",
        encoding="utf8",
    )
    subprocess.run([node, str(probe)], check=True, timeout=15)
