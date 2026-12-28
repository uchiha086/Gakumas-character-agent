"""Exercise the assembled QQ console and its isolated, on-demand review surface."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.console import create_qq_console_app
from backend.tests.test_qq_sticker_bridge import chat  # noqa: F401
from backend.tests.test_qq_stickers import sample
from fastapi import FastAPI
from fastapi.testclient import TestClient

BASE = "http://127.0.0.1:8088"
API = "/api/qq/stickers"
COUNT = API + "/count"
TEMPLATE = API + "/workshop"
MODULE = TEMPLATE + ".js"
TABS = ("live", "groups", "kb", "gmem", "lab", "ops", "stickers")


class _Markup(HTMLParser):
    """Ignore markup-like strings inside scripts when inspecting the actual DOM skeleton."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.ids: Counter[str] = Counter()
        self.tags: Counter[str] = Counter()
        self.scripts: list[tuple[str, str]] = []
        self._script_type = ""
        self.feed(html)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags[tag] += 1
        fields = dict(attrs)
        if element_id := fields.get("id"):
            self.ids[element_id] += 1
        if tag == "script":
            self._script_type = fields.get("type") or "text/javascript"

    def handle_data(self, data: str) -> None:
        if self._script_type and data.strip():
            self.scripts.append((self._script_type, data))

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._script_type = ""


@pytest.fixture
def console(chat: Any) -> tuple[FastAPI, QQBotBridge]:  # noqa: F811
    bridge, _, _ = chat
    return create_qq_console_app(bridge=bridge, telemetry=bridge.telemetry), bridge


def _local(app: FastAPI) -> TestClient:
    return TestClient(app, base_url=BASE, client=("127.0.0.1", 51234))


def test_console_and_bookmark_have_one_complete_lazy_shell(
    console: tuple[FastAPI, QQBotBridge],
) -> None:
    app, bridge = console
    with _local(app) as client:
        for path in ("/", "/stickers"):
            page = client.get(path, follow_redirects=False)
            assert page.status_code == 200
            assert page.headers["content-type"].startswith("text/html")
            assert page.headers.get("x-frame-options", "").upper() == "DENY"
            assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
            assert "no-store" in page.headers["cache-control"]
            assert 'href="/stickers"' in page.text
            assert not re.search(r"__(?:MODE|DEBUG_[A-Z_]+|CONSOLE_[A-Z_]+)__", page.text)
            shell = _Markup(page.text)
            assert shell.tags["html"] == shell.tags["body"] == 1
            assert not shell.tags["iframe"]
            assert shell.ids["stickerHost"] == 1
            for tab in TABS:
                assert shell.ids["tab-" + tab] == shell.ids["tab-btn-" + tab] == 1
            assert not {key for key, count in shell.ids.items() if count > 1}
            scripts = "\n".join(code for _, code in shell.scripts)
            assert "mountWorkshop" in scripts and MODULE in scripts
            assert len(re.findall(r"\bnew\s+EventSource\s*\(", scripts)) == 1
            assert "/api/qq/stream" in scripts
            assert bridge.stickers._library is None


def test_workshop_resources_are_separate_local_uncached_and_lazy(
    console: tuple[FastAPI, QQBotBridge],
) -> None:
    app, bridge = console
    with _local(app) as client:
        template, module = client.get(TEMPLATE), client.get(MODULE)
        for res in (template, module):
            assert res.status_code == 200
            assert "no-store" in res.headers["cache-control"]
            assert res.headers["x-content-type-options"] == "nosniff"
        assert template.headers["content-type"].startswith("text/html")
        assert "javascript" in module.headers["content-type"]
        fragment = _Markup(template.text)
        assert fragment.tags["style"] and fragment.ids
        assert fragment.ids["probabilityHint"] == 1
        assert 'aria-describedby="probabilityHint"' in module.text
        assert not any(fragment.tags[t] for t in ("script", "html", "body", "iframe"))
        assert not {key for key, count in fragment.ids.items() if count > 1}
        assert re.search(r"\bexport\s+(?:async\s+)?function\s+mountWorkshop\s*\(", module.text)
        assert "new EventSource" not in module.text
        assert bridge.stickers._library is None


def test_workshop_resources_enforce_operator_before_loading_data(
    console: tuple[FastAPI, QQBotBridge],
) -> None:
    app, bridge = console
    paths = ("/stickers", COUNT, TEMPLATE, MODULE)
    with _local(app) as client:
        for path in paths:
            for headers in (
                {"host": "other.test"},
                {"origin": "https://other.test"},
                {"sec-fetch-site": "cross-site"},
            ):
                assert client.get(path, headers=headers).status_code == 403, (path, headers)
    with TestClient(app, base_url=BASE, client=("192.0.2.45", 51234)) as remote:
        for path in paths:
            assert remote.get(path).status_code == 403, path
    assert bridge.stickers._library is None


def _assert_pending(client: TestClient, expected: int) -> None:
    res = client.get(COUNT)
    assert res.status_code == 200
    assert "no-store" in res.headers["cache-control"]
    assert res.json() == {"pending": expected}
    assert type(res.json()["pending"]) is int


def test_badge_follows_review_results_without_leaking_candidates(
    console: tuple[FastAPI, QQBotBridge],
) -> None:
    app, bridge = console
    headers = {"x-qq-console": "stickers", "origin": BASE}
    with _local(app) as client:
        _assert_pending(client, 0)
        library = bridge.stickers.library
        char = bridge.assets.list_characters()[0].id
        web = library.stage(
            sample(),
            character=char,
            source="web",
            tag="嫌弃",
            origin="https://www.bilibili.com/opus/12345678901234",
        )
        group = library.stage(
            sample("green"), character=char, source="group", tag="悲伤", room="test-room"
        )
        _assert_pending(client, 2)
        action = API + "/review"
        approval = {"id": web.id, "action": "approve"}
        assert client.post(action, json=approval).status_code == 403
        assert client.post(action, json=approval, headers=headers).status_code == 400
        _assert_pending(client, 2)
        assert client.post(action, json=approval | {"confirmed": True}, headers=headers).is_success
        _assert_pending(client, 1)
        assert client.post(
            action, json={"id": web.id, "action": "disable"}, headers=headers
        ).is_success
        _assert_pending(client, 1)
        assert client.post(
            action, json={"id": group.id, "action": "reject"}, headers=headers
        ).is_success
        _assert_pending(client, 0)
        assert library.find(web.id).state == "disabled"
        assert client.get(f"{API}/image/{group.id}").status_code == 404


def test_broken_index_does_not_report_an_empty_review_queue(
    console: tuple[FastAPI, QQBotBridge], tmp_path: Path
) -> None:
    app, bridge = console
    root = Path(bridge.config.sticker_dir).resolve()
    assert root.is_relative_to(tmp_path.resolve())
    root.mkdir(exist_ok=True)
    index = root / "catalog.json"
    index.write_text("{", encoding="utf8")
    with _local(app) as client:
        response = client.get(COUNT)
        assert response.status_code == 503
        assert "pending" not in response.json()
        assert index.read_text(encoding="utf8") == "{"


def test_assembled_scripts_and_workshop_module_parse_in_node(
    console: tuple[FastAPI, QQBotBridge], tmp_path: Path
) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to check the assembled JavaScript")
    app, _ = console
    with _local(app) as client:
        scripts: set[tuple[str, str]] = set()
        for path in ("/", "/stickers"):
            page = _Markup(client.get(path).text)
            assert page.scripts
            scripts.update(page.scripts)
        module = client.get(MODULE)
        assert module.status_code == 200
        scripts.add(("module", module.text))
    for i, (kind, source) in enumerate(sorted(scripts)):
        if kind not in ("module", "text/javascript", "application/javascript"):
            continue
        suffix = "mjs" if kind == "module" else "js"
        file = tmp_path / f"script-{i}.{suffix}"
        file.write_text(source, encoding="utf8")
        checked = subprocess.run(
            [node, "--check", str(file)],
            capture_output=True,
            text=True,
            encoding="utf8",
            timeout=15,
        )
        assert checked.returncode == 0, checked.stderr


def test_dynamic_member_and_memory_labels_are_data_not_handler_source(
    console: tuple[FastAPI, QQBotBridge],
) -> None:
    """Apostrophes in aliases or record keys must round-trip without changing a handler."""
    app, _ = console
    with _local(app) as client:
        html = client.get("/").text
    handlers = re.findall(r'\bon(?:click|change)="([^"]*)"', html)
    assert any("editAlias(" in code for code in handlers)
    assert any("gmToggleItem(" in code for code in handlers)
    assert not [code for code in handlers if "'${" in code]
    assert "it.item_id.replace(/'/g" not in html


def test_workshop_log_shows_cooldowns_and_recorded_sampling_probability(tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to exercise the workshop event log")
    source = Path(__file__).parents[1] / "adapters" / "qq_bot" / "sticker_ui.js"
    probe = tmp_path / "events.mjs"
    probe.write_text(
        source.read_text(encoding="utf8")
        + """
import assert from 'node:assert/strict';
const limits = {group_cooldown: 17, speaker_cooldown: 49};
const row = (reason, extra) =>
    eventRow({time: 1, channel: 'c2c', mode: 'append', reason, ...extra}, limits);
assert.match(row('group_cooldown'), /会话冷却中.*17 秒/);
assert.match(row('speaker_cooldown'), /同一人冷却中.*49 秒/);
assert.match(row('sampled_out', {strong: true, probability: 0.25}), /强情绪.*25% 未抽中/);
assert.match(row('sampled_out', {strong: false, probability: 0}), /普通回复.*0% 未抽中/);
assert.doesNotMatch(row('sampled_out'), /%/);
assert.match(row('sent', {selector: 'model', tag: '问候'}), /问候.*模型选图/s);
assert.match(row('model_skip', {selector: 'model'}), /模型决定只回文字/);
assert.match(row('sent', {selector: 'local'}), /本地规则/);
for (const [selection_reason, detail] of [
  ['timeout', '模型超时'], ['invalid', '模型返回无效'], ['unavailable', '模型不可用'], ['error', '模型调用失败'],
]) {
  const result = row('no_cue', {selector: 'fallback', selection_reason});
  assert.ok(result.includes(detail) && result.includes('改用本地规则'));
  assert.ok(result.includes('没有匹配当前语气的表情'));
}
assert.doesNotMatch(row('sent'), /模型|本地规则|undefined/);
assert.doesNotMatch(row('sent', {selector: 'model', selection_reason: '<test>'}), /<test>/);
for (const key of ['other_target', 'media_context', 'unsafe_history', 'no_cue']) {
  assert.ok(!row(key).includes(key));
}
assert.doesNotMatch(row('context'), /间隔/);
assert.ok(row('<test>').includes('&lt;test&gt;'));
""",
        encoding="utf8",
    )
    subprocess.run([node, str(probe)], check=True, timeout=15)


def test_external_reviews_refresh_only_an_open_workshop_when_needed(tmp_path: Path) -> None:
    """Exercise the polling logic without a browser, network, or JS dependencies."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to exercise the console update logic")
    source = Path(__file__).parents[1] / "adapters" / "qq_bot" / "console_shell.js"
    js = source.read_text(encoding="utf8").strip().removesuffix("startQQConsole();")
    probe = tmp_path / "poll.mjs"
    probe.write_text(
        """
import assert from 'node:assert/strict';
const badge = { setAttribute() {} };
const document = { hidden: false, getElementById: () => badge };
let activeTab = 'live', expected = 2, reloads = 0;
let fetch = async () => ({ok:true, json:async () => ({pending:expected})});
"""
        + js
        + """
workshopModule = {
  pendingCount: 1,
  async refresh() { reloads++; this.pendingCount = expected; }
};
await updatePending();
assert.equal(badge.textContent, '2');
assert.equal(reloads, 0);
activeTab = 'stickers';
await updatePending();
await updatePending();
assert.equal(reloads, 1);
expected = 0;
await updatePending();
assert.equal(badge.textContent, '0');
assert.equal(reloads, 2);
let finish;
fetch = () => new Promise(resolve => { finish = resolve; });
const old = updatePending();
showPending(3);
finish({ok:true, json:async () => ({pending:0})});
await old;
assert.equal(badge.textContent, '3');
assert.equal(reloads, 2);
""",
        encoding="utf8",
    )
    subprocess.run([node, str(probe)], check=True, timeout=15)
