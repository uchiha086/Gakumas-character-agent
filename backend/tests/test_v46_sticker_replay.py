"""All fixtures are synthetic. No production database, network or QQ SDK."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.delivery_ledger import digest
from backend.engine.shared.models import GroupContext, GroupMessageItem, TurnTrace
from evals.run_v46_stickers import (
    LOCAL,
    ROOT,
    Row,
    evaluate,
    messages,
    offline,
    queued,
    sample,
    solo_coverage,
    standalone_probe,
)

START = datetime(2026, 12, 28, tzinfo=LOCAL)
END = START + timedelta(hours=1)


def turn(key: str, text: str = "早上好", reply: str = "早上好呀！") -> TurnTrace:
    return TurnTrace(
        trace_id=key, delivery_key=key, delivery_complete=True, timestamp=START,
        session_id="qq_grp_room_actor", turn_index=1, character_id="fujita_kotone",
        user_input=text, final_output=reply,
        group_context=GroupContext(
            mode="group", group_scope="room", speaker_id="actor",
            trigger_message_id=key, mentioned_bot=True,
        ),
    )


def test_history_counts_repeated_windows_once_and_keeps_unverified_images_separate() -> None:
    image = GroupMessageItem(
        speaker_id="peer", speaker_name="external", is_bot=True, content="[附带1张图片]",
        message_id="a", timestamp=START.isoformat(),
    )
    line = image.model_copy(update={
        "message_id": "b", "content": "hello",
        "timestamp": (START + timedelta(seconds=4)).isoformat(),
    })
    history = [image, line, image, image.model_copy(update={"source": "backfill", "message_id": "c"}),
               line.model_copy(update={"message_id": "d", "timestamp": END.isoformat()}),
               image.model_copy(update={"message_id": "e", "content": "说明[附带1张图片]"})]
    assert messages(history[:-1], "peer", START, END) == {
        "unique_messages": 2, "peer_text": 1, "peer_image": 1, "peer_text_within_5s": 1,
        "peer_text_delay_median_s": 4,
    }
    assert messages(history, "peer", START, END)["peer_mixed"] == 1


def test_requires_matching_group_receipt_unless_explicit_trace_only(tmp_path: Path) -> None:
    aliases = {
        "members": {"peer": "莉莉娅"}, "member_names": {},
        "session_meta": {
            "qq_grp_room_peer": {"group_openid": "room", "actor_openid": "peer"},
            "qq_grp_room_actor": {"group_openid": "room", "actor_openid": "actor"},
        },
    }
    (tmp_path / "qq_aliases.json").write_text(json.dumps(aliases), "utf8")
    ok = turn("original")
    simulated, incomplete, aborted = turn("simulated"), turn("pending"), turn("aborted")
    simulated.dry_run, incomplete.delivery_complete, aborted.aborted = True, False, True
    with closing(sqlite3.connect(tmp_path / "agent.db")) as db, db:
        db.execute("CREATE TABLE turn_traces(session_id,created_at,trace_json)")
        for t in (ok, ok, turn("missing"), turn("foreign"), simulated, incomplete, aborted):
            db.execute("INSERT INTO turn_traces VALUES (?,?,?)",
                       (t.session_id, START.isoformat(), t.model_dump_json()))
    with closing(sqlite3.connect(tmp_path / "agent.db.delivery.sqlite3")) as db, db:
        db.execute("CREATE TABLE parts(k,kind,status,stamp)")
        db.execute("CREATE TABLE events(k,scope)")
        for t in (ok, turn("foreign"), simulated, incomplete, aborted):
            scope = digest("other" if t.delivery_key == "foreign" else t.session_id)
            db.execute("INSERT INTO events VALUES(?,?)", (t.delivery_key, scope))
            db.execute("INSERT INTO parts VALUES(?, 'text','confirmed', ?)",
                       (t.delivery_key, START.timestamp()))
    rows, summary = sample(tmp_path, START, END, False)
    assert [r.trace.delivery_key for r in rows] == ["original"]
    assert "actor" not in json.dumps(summary) and "room" not in json.dumps(summary)
    rows, summary = sample(tmp_path, START, END, True)
    assert len(rows) == 3 and summary["evidence"] == "trace_only" and summary["receipts"] is None


def test_solo_candidates_are_human_text_only_and_never_sent(tmp_path: Path) -> None:
    service = offline(FileSystemAssetProvider(ROOT), tmp_path)
    t = turn("sample")
    assert t.group_context
    hello = GroupMessageItem(
        speaker_id="person", speaker_name="human", content="早上好",
        timestamp=START.isoformat(), message_id="hello",
    )
    t.group_context.recent_messages = [
        hello, hello.model_copy(update={"message_id": "b", "is_bot": True}),
        hello.model_copy(update={"message_id": "c", "content": "[附带1张图片]"}),
        hello.model_copy(update={"message_id": "d", "content": "@小明 早上好"}),
        hello.model_copy(update={"message_id": "e", "reply_to_message_id": "abc"}),
        hello.model_copy(update={"message_id": "f", "content": "帮我解释一下怎么交作业"}),
    ]
    assert solo_coverage([Row(t, START, 1)] * 2, service, START, END) == {
        "observed_human_plain_text": 2, "lexical_candidates_before_participation": 1,
    }
    assert not service.events


@pytest.mark.asyncio
async def test_real_local_policy_honours_seed_cooldown_and_history_time(tmp_path: Path) -> None:
    folder = tmp_path / "qq_stickers"
    folder.mkdir()
    catalog = folder / "catalog.json"
    raw = json.dumps({"overrides": {"append_probability": 1.0, "strong_probability": 1.0}})
    catalog.write_text(raw, "utf8")
    service = offline(FileSystemAssetProvider(ROOT), tmp_path)
    rows = [Row(turn(str(i)), START + timedelta(seconds=offset), 1)
            for i, offset in enumerate((0, 2, 90))]
    report = await evaluate(rows, service, 3)
    assert report["images_per_run"] == 2
    assert report["skip_per_run"] == {"group_cooldown": 1}
    assert report["image_message_pct"] == 40.0
    assert report == await evaluate(rows, service, 3)
    assert catalog.read_text("utf8") == raw
    assert {p.name for p in tmp_path.rglob("*")} == {"qq_stickers", "catalog.json"}


@pytest.mark.asyncio
async def test_standalone_probe_does_not_count_the_same_exchange_twice(tmp_path: Path) -> None:
    folder = tmp_path / "qq_stickers"
    folder.mkdir()
    (folder / "catalog.json").write_text(
        json.dumps({"overrides": {"solo_probability": 1.0}}), encoding="utf8",
    )
    service = offline(FileSystemAssetProvider(ROOT), tmp_path)
    t = turn("answered")
    assert t.group_context
    joke = GroupMessageItem(
        speaker_id="person", speaker_name="human", content="哈哈哈哈！",
        timestamp=START.isoformat(), message_id="new",
    )
    t.group_context.recent_messages = [
        joke, joke, joke.model_copy(update={"message_id": "answered"}),
        joke.model_copy(update={"message_id": "bot", "is_bot": True}),
        joke.model_copy(update={"message_id": "quote", "reply_to_message_id": "new"}),
    ]
    result = await standalone_probe([Row(t, START, 1)], service, START, END, 2)
    assert result == {"unanswered_plain_matches": 1, "routed_mean": 1, "solo_mean_if_text_lost_and_idle": 1}
    assert service.events[0]["mode"] == "solo"


def test_recovery_of_historical_visuals_requires_single_unquoted_complete_source() -> None:
    from backend.engine.shared.models import GroupSocial

    t = turn("picture", (
        "[图片内容识别（仅供理解）]\n- 对方随消息附带的图片1（视觉说明）：卡通大笑表情包"
        "\n[本轮证据摘要（系统事实）] 可识别视觉说明=是，图片检索线索=无"
    ))
    assert t.group_context
    t.group_context.social = GroupSocial(reason="image_share", target="room", priority=True)
    t.has_image = True
    t.image_ids = ["image"]
    item = queued(Row(t, START, 1))
    assert item.attachments[0].visual == "卡通大笑表情包" and not item.msg.content
    t.image_ids.append("other")
    assert not queued(Row(t, START, 1)).attachments
    t.image_ids.pop()
    t.has_quote = True
    assert not queued(Row(t, START, 1)).attachments
    t.has_quote = False
    t.user_input = t.user_input.split("[本轮证据摘要")[0]
    assert not queued(Row(t, START, 1)).attachments
