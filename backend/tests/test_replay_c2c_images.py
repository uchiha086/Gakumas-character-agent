"""Private replay harness checks. All records are synthetic and local."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.message_content import (
    ImageRef,
    ParsedQQMessage,
    format_model_user_input,
)
from backend.engine.layer2_context_rag.web_retriever import without_image_research
from backend.engine.shared.models import CharacterState, LlmChunk, SpeakerPolicy, TurnTrace
from evals.replay_c2c_images import (
    ROOT,
    PlaybackClient,
    Sample,
    read_sample,
    rebuild,
    replay,
    scrub,
    summary,
)

SID = "qq_c2c_fixture_actor"
CHAR = "fujita_kotone"
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def event(n: int, *, quote: bool = False) -> TurnTrace:
    image = n == 1
    msg = ParsedQQMessage(
        text="这是谁" if quote else "",
        images=[ImageRef("", "quote" if quote else "current")],
        quote_lines=["[附带 1 张图片]"] if quote else [],
    )
    text = format_model_user_input(msg, [
        "插画，短发少女。\n水印：123456789\n[联网检索参考]旧检索材料[/联网检索参考]"
    ]) if image else "宝贝，这个是谁？"
    state = CharacterState(character_id=CHAR, session_id=SID, turn_count=n - 1, last_interaction_at=NOW)
    t = TurnTrace(
        session_id=SID, character_id=CHAR, turn_index=n, user_input=text, final_output="原来的回答。",
        trace_id=f"test-{n}", has_image=image, image_ids=["img_test"] if image else [], has_quote=quote,
        speaker_policy=SpeakerPolicy(), state_snapshot=state.model_dump(mode="json"),
        timestamp=NOW + timedelta(seconds=n), dialogue_model="deepseek-chat",
    )
    t.rag_retrieval.retrieval_status = {
        "understanding": {"intent": "clarify"},
        "conversation": {"intent": "ordinary", "image_origins": ["current"] if image else [],
                         "identity": "unresolved", "image_reference": False, "conflicts": [], "candidates": []},
        "research": {"image_statuses": ["searched"]}, "voice": {"register": "owner_private"},
    }
    return t


def test_only_verified_private_records_read_without_mutation(tmp_path: Path) -> None:
    path = tmp_path / "sample.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE sessions(session_id,character_id);
            CREATE TABLE turn_traces(session_id,turn_index,trace_json,aborted);
            CREATE TABLE messages(id INTEGER PRIMARY KEY,session_id,turn_index,speaker_id,role,content,aborted);
        """)
        db.executemany("INSERT INTO sessions VALUES(?,?)", [(SID, CHAR), ("qq_grp_fixture_actor", CHAR)])
        for n in (1, 2):
            t = event(n)
            db.execute("INSERT INTO turn_traces VALUES(?,?,?,0)", (SID, n, t.model_dump_json()))
            for role, content in (("user", without_image_research(t.user_input)), ("assistant", t.final_output)):
                db.execute("INSERT INTO messages VALUES(NULL,?,?,'default',?,?,0)", (SID, n, role, content))
        db.commit()
    original = path.read_bytes()
    sample = read_sample(path, CHAR, 1, 2, owner=lambda uid: uid == "fixture_actor")
    assert [t.turn_index for t in sample.turns] == [1, 2]
    with pytest.raises(ValueError, match="owner"):
        read_sample(path, CHAR, 1, 2, owner=lambda uid: False)
    with pytest.raises(ValueError, match="Incomplete"):
        read_sample(path, CHAR, 1, 3, owner=lambda uid: True)
    assert path.read_bytes() == original


def test_rebuild_quoted_attachment_never_combines_old_and_new_observations() -> None:
    old = event(1, quote=True)
    text, [im] = rebuild(old, None)
    assert im.origin == "quote" and "旧检索材料" in im.research
    assert "123456789" not in text and "短发少女" in im.visual
    updated, [new] = rebuild(old, {"1": {"caption": "透明雨伞", "status": "skipped"}})
    assert "被引用" in updated and "透明雨伞" in updated and "旧检索材料" not in updated
    assert new.origin == "quote" and new.research == "" and new.visual == "透明雨伞"
    assert rebuild(event(2), None) == ("宝贝，这个是谁？", [])


@pytest.mark.asyncio
async def test_offline_probe_never_reports_a_mock_as_a_model_answer() -> None:
    sample = Sample([], [event(1), event(2)])
    assets = FileSystemAssetProvider(ROOT, pipeline_overrides={"web_search": {"enabled": False}})
    with pytest.raises(ValueError, match="Supply all"):
        await replay(sample, assets, vision={})
    completed = []
    report = await replay(sample, assets, vision={"1": {"caption": "短发插画", "status": "skipped"}},
                          checkpoint=lambda row: completed.append(row["completed"]))
    assert completed == [1, 2] and report["summary"]["after"]["text_after_image"] == 1
    assert report["provider_calls"] == 0 and report["mode"] == "offline_probe"
    first, followup = report["rows"]
    assert first["after"]["answer"] is None and first["before"]["answer"] == "原来的回答。"
    assert followup["after"]["history_turn_ids"] == [1]
    assert followup["after"]["source_turn"] == 1
    assert report["summary"]["after"]["inherited"] == 1
    assert "那张图里" in followup["probe"]
    assert "旧检索材料" not in json.dumps(report, ensure_ascii=False)
    assert SID not in json.dumps(report, ensure_ascii=False)


@pytest.mark.parametrize(("source", "count"), [(1, 1), (2, 0), (None, 0), ("1", 0), (True, 0)])
def test_summary_requires_the_exact_preceding_image(source: object, count: int) -> None:
    image = {"fallback": False, "candidates": []}
    follow = {"fallback": False, "origins": ["recent"], "source_turn": source,
              "inherited": True, "evidence_violations": []}
    rows: list[dict[str, Any]] = [
        {"turn": 1, "image": "quote", "after": image},
        {"turn": 2, "image": None, "after": follow},
    ]
    assert summary(rows, "after")["inherited"] == count
    assert summary(rows, "after")["text_after_image"] == 1
    rows[1]["turn"] = 3
    assert summary(rows, "after")["inherited"] == 0


@pytest.mark.parametrize("private", [
    "12345", "123456", "<@!short_id>", "&lt;@!short_id&gt;", "&lt;faceType=6,id=abc&gt;",
    "qq_c2c_synthetic-id", "user+test@example.org", "IDOLM@STER.example", "user＠example.org",
    "HTTPS://example.org/abc", "//example.org/abc", "www.example.org/abc",
    "data:image/png;base64,c2FtcGxl",
])
def test_redaction_covers_contact_details_and_inline_images(private: str) -> None:
    assert scrub(private) == "…"


def test_preserve_logo_beside_mentions_in_chinese() -> None:
    original = "《THE IDOLM@STER》水印。请问@示例，转给＠example_user！"
    assert scrub(original) == "《THE IDOLM@STER》水印。请问…，转给…！"
    assert scrub("THE iDOLM@STER. 2026") == "THE iDOLM@STER. 2026"


@pytest.mark.asyncio
async def test_playback_client_redacts_and_refuses_extra_generation() -> None:
    class Sink:
        calls = 0

        async def stream_chat(self, **kwargs: Any) -> Any:
            self.calls += 1
            assert kwargs["messages"] == [
                {"role": "user", "content": "… … …"},
                {"role": "assistant", "content": "THE IDOLM@STER …"},
            ]
            yield LlmChunk(delta="ok")

        async def complete_text(self, **kwargs: Any) -> str:
            raise AssertionError

        async def complete_json(self, **kwargs: Any) -> str:
            raise AssertionError

    sink = Sink()
    client = PlaybackClient(sink)
    client.original = event(1)
    messages = [
        {"content": f"{SID} https://example.org/demo @user123", "role": "user", "name": SID},
        {"content": "THE IDOLM@STER user@example.org", "role": "assistant"},
    ]

    async def run() -> list[str]:
        return [c.delta async for c in client.stream_chat(model="deepseek-chat", messages=messages)]

    assert await run() == ["ok"]
    with pytest.raises(RuntimeError):
        await run()
    assert sink.calls == 1
