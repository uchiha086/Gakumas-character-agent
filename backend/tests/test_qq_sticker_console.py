"""Security and moderation checks for the loopback-only sticker shelf."""

from __future__ import annotations

import io
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.qq_bot.sticker_console import register_sticker_routes
from backend.adapters.qq_bot.sticker_sources import allowed, curated
from backend.tests.test_qq_sticker_bridge import chat  # noqa: F401
from backend.tests.test_qq_sticker_transport import gif_sample
from backend.tests.test_qq_stickers import sample
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

API = "/api/qq/stickers"
HEADERS = {"x-qq-console": "stickers"}


def test_preview_requires_a_known_image_signature(
    chat: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge, _, _ = chat
    app = FastAPI()
    register_sticker_routes(app, bridge)
    data = {"gif": gif_sample(animated=False), "other": b"<svg></svg>"}
    monkeypatch.setattr(bridge.stickers.library, "image", data.__getitem__)
    with TestClient(app, base_url="http://127.0.0.1:8088", client=("127.0.0.1", 51234)) as client:
        gif = client.get(API + "/image/gif")
        assert gif.headers["content-type"] == "image/gif" and gif.content == data["gif"]
        assert client.get(API + "/image/other").status_code == 404


def test_local_gif_upload_and_preview_keep_both_frames(chat: Any) -> None:  # noqa: F811
    bridge, _, _ = chat
    app = FastAPI()
    register_sticker_routes(app, bridge)
    char = bridge.assets.list_characters()[0].id
    with TestClient(app, base_url="http://127.0.0.1:8088", client=("127.0.0.1", 51234)) as client:
        assert "GIF 动图" in client.get(API + "/workshop").text
        upload = client.post(
            API + "/upload",
            params={"character": char, "tag": "大笑"},
            headers={**HEADERS, "content-type": "application/octet-stream"},
            content=gif_sample(),
        )
        assert upload.status_code == 200 and upload.json()["state"] == "pending"
        sid = upload.json()["id"]
        items = client.get(API).json()["items"]
        assert next(item for item in items if item["id"] == sid)["format"] == "gif"
        preview = client.get(API + "/image/" + sid)
        assert preview.status_code == 200 and preview.headers["content-type"] == "image/gif"
        assert preview.headers["x-content-type-options"] == "nosniff"
        assert preview.content == bridge.stickers.library.image(sid)
        with Image.open(io.BytesIO(preview.content)) as image:
            assert image.format == "GIF" and image.n_frames == 2
            first = image.convert("RGB").getpixel((0, 0))
            image.seek(1)
            assert first != image.convert("RGB").getpixel((0, 0))


def test_control_and_group_first_access_share_one_catalog(
    chat: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.adapters.qq_bot import sticker_intake

    bridge, _, _ = chat
    factory = sticker_intake.StickerLibrary
    entered, duplicate, resume = threading.Event(), threading.Event(), threading.Event()

    def open_catalog(*args: Any) -> Any:
        if entered.is_set():
            duplicate.set()
        entered.set()
        assert resume.wait(timeout=5)
        return factory(*args)

    monkeypatch.setattr(sticker_intake, "StickerLibrary", open_catalog)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(lambda: bridge.stickers.library)
        assert entered.wait(timeout=3)
        second = pool.submit(lambda: bridge.stickers.library)
        duplicate.wait(timeout=0.1)
        resume.set()
        assert first.result() is second.result()
        assert not duplicate.is_set()


@pytest.mark.parametrize(
    "url",
    [
        "http://gchat.qpic.cn/image",
        "https://evil.example/gchat.qpic.cn",
        "https://gchat.qpic.cn.evil.example/image",
        "https://gchat.qpic.cn@127.0.0.1/",
        "https://localhost/",
        "file:///C:/test.jpg",
        "https://gchat.qpic.cn:4444/x",
        "https://i0.hdslb.com/bfs/new_dyn/../../admin",
        "https://www.bilibili.com/opus/12?foo",
    ],
)
def test_fetch_is_not_a_general_url_downloader(url: str) -> None:
    assert not (allowed(url, "qq") or allowed(url, "album") or allowed(url, "web"))


def test_pinned_album_entries_are_public_and_have_content_hashes() -> None:
    entries = curated()
    assert len(entries) >= 8 and len({entry.key for entry in entries}) == len(entries)
    assert all(
        entry.sha256 and entry.author and allowed(entry.origin, "album") for entry in entries
    )


def test_only_local_console_can_release_web_candidates(chat: Any, tmp_path: Path) -> None:  # noqa: F811
    bridge, _, _ = chat
    app = FastAPI()
    register_sticker_routes(app, bridge)
    entry = curated()[0]
    library = bridge.stickers.library
    item = library.stage(
        sample(), character=entry.character, source="web", tag="大笑", origin=entry.origin
    )
    with TestClient(app, base_url="http://127.0.0.1:8088", client=("127.0.0.1", 51234)) as client:
        assert client.get("/stickers").status_code == 200
        assert client.get(API, headers={"host": "evil.example"}).status_code == 403
        preview = client.get(API + "/image/" + item.id)
        assert (
            preview.content.startswith(b"\x89PNG")
            and preview.headers["content-type"] == "image/png"
        )
        assert client.get(API + "/image/no-such-image").status_code == 404
        assert client.get(API).json()["items"][0]["state"] == "pending"
        req = {"id": item.id, "action": "approve", "tag": "庆祝"}
        assert client.post(API + "/review", json=req).status_code == 403
        assert client.post(API + "/review", json=req, headers=HEADERS).status_code == 400
        assert (
            client.post(
                API + "/review",
                json={**req, "confirmed": True},
                headers={
                    **HEADERS,
                    "origin": "https://other.test",
                },
            ).status_code
            == 403
        )
        assert (
            client.post(
                API + "/review", json={**req, "confirmed": True}, headers=HEADERS
            ).status_code
            == 200
        )
        assert library.find(item.id).state == "approved" and library.find(item.id).tag == "庆祝"
        assert (
            client.post(
                API + "/controls", json={"solo_probability": 1.2}, headers=HEADERS
            ).status_code
            == 400
        )
        assert (
            client.post(API + "/controls", json={"enabled": False}, headers=HEADERS).status_code
            == 200
        )
        assert not library.controls().enabled
    with TestClient(
        app, base_url="http://localhost:8088", client=("192.168.2.45", 65000)
    ) as remote:
        assert remote.get(API).status_code == 403


def test_main_console_exposes_shelf_and_loads_it_only_on_demand(chat: Any) -> None:  # noqa: F811
    from backend.adapters.qq_bot.console import create_qq_console_app

    bridge, _, _ = chat
    app = create_qq_console_app(bridge=bridge, telemetry=bridge.telemetry)
    assert bridge.stickers._library is None
    with TestClient(app, base_url="http://127.0.0.1:8088", client=("127.0.0.1", 51234)) as client:
        assert 'href="/stickers"' in client.get("/").text
        assert client.get("/stickers").status_code == 200
        assert len(client.get(API).json()["items"]) == 100
        assert (
            client.post(
                API + "/review", json={"id": "missing", "action": "approve"}, headers=HEADERS
            ).status_code
            == 400
        )


def test_public_search_preserves_hash_and_cannot_reassign_known_characters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.adapters.qq_bot import sticker_sources as sources
    from backend.engine.shared.sticker_config import StickerConfig

    entry = curated()[0]

    def blocked(*args: Any) -> bytes:
        raise ValueError("not accessible")

    monkeypatch.setattr(sources, "fetch", blocked)
    hits = sources.discover(entry.origin, entry.character, StickerConfig())
    assert entry in hits and all(h.sha256 for h in hits)
    with pytest.raises(ValueError):
        sources.discover(entry.origin, "other", StickerConfig())


def test_discovered_html_accepts_only_allowed_image_elements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.adapters.qq_bot import sticker_sources as sources
    from backend.engine.shared.sticker_config import StickerConfig

    media = curated()[0].url
    html = (
        f'<img src="{media}"><img data-src="{media}"><img src="file:///sensitive">'
        '<img src="https://localhost/"><script>doSomething()</script>'
    )
    monkeypatch.setattr(sources, "fetch", lambda *a: html.encode())
    hits = sources.discover("https://www.bilibili.com/opus/12345678901234", "test", StickerConfig())
    assert [h.url for h in hits] == [media] and hits[0].tag == ""


def test_web_import_rejects_changed_image_before_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.adapters.qq_bot import sticker_sources as sources
    from backend.adapters.qq_bot.sticker_library import StickerLibrary
    from backend.engine.shared.sticker_config import StickerConfig

    monkeypatch.setattr(sources, "fetch", lambda *a: sample())
    lib = StickerLibrary(tmp_path, StickerConfig())
    with pytest.raises(ValueError, match="变化"):
        sources.stage_web(lib, curated()[0])
    assert not list(tmp_path.glob("*.png"))


def test_delete_builtin_persists_without_affecting_character_stickers(chat: Any) -> None:  # noqa: F811
    from backend.adapters.qq_bot.sticker_library import StickerLibrary

    bridge, _, _ = chat
    app = FastAPI()
    register_sticker_routes(app, bridge)
    lib = bridge.stickers.library
    originals = lib.items()
    first = originals[0]
    assert first.source == "builtin"
    keep = lib.stage(sample(), source="local", character="one", tag=first.tag)
    lib.review(keep.id, "approve")
    pending = lib.stage(sample("green"), source="local", character="one", tag=first.tag)
    with pytest.raises(ValueError):
        lib.review(first.id, "delete", room="a", character="one")
    with TestClient(app, base_url="http://127.0.0.1:8088", client=("127.0.0.1", 51234)) as client:
        req = {"id": first.id, "action": "delete"}
        assert client.post(API + "/review", json=req).status_code == 403
        lib.review(first.id, "disable")
        assert client.post(API + "/review", json=req, headers=HEADERS).status_code == 200
        assert client.get(API + "/image/" + first.id).status_code == 404
        assert len(client.get(API).json()["items"]) == len(originals) + 1
        for st in originals[1:]:
            lib.review(st.id, "delete")
        assert {x["id"] for x in client.get(API).json()["items"]} == {keep.id, pending.id}
        assert client.get(API + "/count").json() == {"pending": 1}
    restored = StickerLibrary(lib.root, lib.opt)
    assert not restored.problem
    assert restored.find(pending.id) == pending
    assert restored.image(keep.id, approved=True) == lib.image(keep.id)
    assert {item.id for item in restored.items()} == {keep.id, pending.id}
    assert [item.id for item in restored.candidates("a", "one", first.tag)] == [keep.id]
    assert restored.candidates("a", "other", first.tag) == []
    with pytest.raises(ValueError):
        restored.review(first.id, "enable")
    assert StickerLibrary(lib.root.parent / "separate", lib.opt).items() == originals
