"""v4.3 scoped work requests, character reactions, empty and ungrounded replies."""
from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import httpx
import pytest
from backend.adapters.qq_bot.bridge_delivery import is_fallback_text
from backend.app.main import create_app
from backend.engine.layer1_perception.understanding import select_topic
from backend.engine.layer1_perception.work_dialogue import resolve_work
from backend.engine.shared.models import GroupContext, GroupMessageItem
from backend.tests.conftest import FakeEmbeddingProvider, ScriptedLLMClient
from evals.run_v43 import ARMS, CID, Budget, assets_for, fixtures

assets = assets_for("A")
cfg = assets.get_config()
book = assets.get_lorebook(CID)
now = datetime(2026, 12, 29, 10, 0, tzinfo=UTC)


def room(*lines: str) -> GroupContext:
    return GroupContext(mode="group", speaker_id="a", recent_messages=[
        GroupMessageItem(speaker_name="甲" if i % 2 == 0 else "机器人", speaker_id="a" if i % 2 == 0 else "bot",
                         content=line, is_bot=bool(i % 2), authored_by_self=bool(i % 2))
        for i, line in enumerate(lines)
    ])


def resolve(q: str, group: GroupContext, *, day: bool = False):
    return resolve_work(q, group, select_topic(q, group, now, cfg), book, cfg, cross_day=day)


@pytest.mark.parametrize("q", ["可以开唱吧", "唱吧", "那就唱啊", "开始吧", "继续", "来一段", "好，那就开始吧。"])
def test_song_task_survives_short_confirmations(q):
    g = room("你的第二首个人曲叫什么？", "我知道。", "往前一首呢，能唱两句吗？", "文字发不了声音。")
    w = resolve(q, g)
    assert w.local and w.task.kind == "performance" and w.ordinal == 1
    assert resolve("最开始问的那首呢", g).ordinal == 2


def test_resume_boundaries_and_task_switch():
    g = room("能唱两句吗？", "文字发不了声音。")
    assert not resolve("继续", g, day=True).task.kind
    g.speaker_id = "b"
    assert not resolve("继续", g).task.kind
    g.speaker_id = "a"
    for change in ("不唱了", "那第一首诗呢", "明天的会议改到几点了？", "换个话题"):
        assert not resolve("继续", room("能唱两句吗？", "打字唱不了。", change, "嗯")).task.kind
    assert not resolve("继续", room()).task.kind
    assert not resolve("不用唱了，第一首歌名是？", g).task.kind
    assert not resolve("假设故事里有人开唱", g).task.kind
    assert resolve("继续", room("这首歌的第一句歌词是什么", "没核实。")).task.kind == "excerpt"


def test_reaction_uses_current_speaker_and_pack():
    g = room("出图特别慢", "嗯")
    assert resolve("不过免费", g).task.reaction == "tradeoff"
    g.speaker_id = "b"
    assert resolve("不过免费", g).task.reaction == "cost"
    cues = assets.get_character_card(CID).speech_style.reaction_cues
    for line, key in [("刚交了稿，终于做完了", "relief"), ("不用帮我想办法", "listen"),
                      ("你怎么又编了", "repair"), ("你好", "hello"), ("我看到你鞠躬", "noticed")]:
        assert resolve(line, g).task.reaction == key and cues[key]


@pytest.mark.asyncio
async def test_empty_completion_is_measured_and_rotates():
    llm = ScriptedLLMClient(responses=[[], []])
    app = create_app(db_path=":memory:", llm_client=llm, embedding_provider=FakeEmbeddingProvider())
    async with app.router.lifespan_context(app):
        engine = app.state.orchestrator
        await app.state.store.create_session(app.state.assets.get_initial_state(CID, "empty"))
        outputs = set()
        for _ in range(2):
            events = [e async for e in engine.run_turn_stream(session_id="empty", user_input="你好")]
            tr = next(e.data for e in events if e.event == "trace_complete")
            assert tr["post_gate"]["used_fallback"] and "empty_completion" in tr["post_gate"]["violations"]
            assert is_fallback_text(tr["final_output"], assets.get_character_card(CID))
            outputs.add(tr["final_output"])
            await engine.drain_session_jobs("empty")
        assert len(outputs) == 2


@pytest.mark.asyncio
async def test_performance_draft_does_not_reach_user():
    llm = ScriptedLLMClient(responses=[["[expr:happy]我已经发了语音。"], ["[expr:happy]下次当面唱给你。"]])
    app = create_app(db_path=":memory:", llm_client=llm, embedding_provider=FakeEmbeddingProvider())
    async with app.router.lifespan_context(app):
        engine = app.state.orchestrator
        await app.state.store.create_session(app.state.assets.get_initial_state(CID, "work"))
        outputs = []
        for question in ("第一首个人曲能唱两句吗？", "继续"):
            events = [e async for e in engine.run_turn_stream(session_id="work", user_input=question)]
            tr = next(e.data for e in events if e.event == "trace_complete")
            assert "work:unverified_performance" in tr["post_gate"]["evidence_violations"]
            text = tr["final_output"]
            assert all("发了语音" not in str(e.data) and "下次当面" not in str(e.data)
                       for e in events if e.event in ("message_replace", "token", "bubbles"))
            assert any(e.event == "message_replace" and e.data["final_text"] == text for e in events)
            outputs.append(text)
            await engine.drain_session_jobs("work")
        assert outputs[0] != outputs[1]


@pytest.mark.asyncio
async def test_real_slot_names_and_paid_duplicate_block(tmp_path):
    assert len([n for n in fixtures() if n.startswith("q")]) == 6
    for arm, model in ARMS.items():
        assert assets_for(arm).get_config().pipeline.models.dialogue_generator == "opencode-go/" + model
    budget = Budget(tmp_path / "test.db")
    try:
        budget.charge("final", "same", "opencode-go/glm-5.4", [])
        req = httpx.Request("POST", "https://example.com", json={"model":"glm-5.4"})
        await budget.before_send(req)
        with pytest.raises(sqlite3.IntegrityError):
            await budget.before_send(req)
    finally:
        budget.db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("request_text", "draft", "reason"), [
    ("你的第二首个人曲叫什么？", "《Yellow Big Bang！》！唱到那句……", "work:unsupported_quote"),
    ("只回第二首个人曲的歌名", "《Yellow Big Bang！》！我可记得哦。", "format:work_title"),
])
async def test_title_only_and_unsolicited_quotes(request_text, draft, reason):
    llm = ScriptedLLMClient(responses=[["[expr:happy]" + draft]])
    app = create_app(db_path=":memory:", llm_client=llm, embedding_provider=FakeEmbeddingProvider())
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(app.state.assets.get_initial_state(CID, "titles"))
        events = [e async for e in app.state.orchestrator.run_turn_stream(
            session_id="titles", user_input=request_text
        )]
        tr = next(e.data for e in events if e.event == "trace_complete")
        assert tr["final_output"] == "《Yellow Big Bang！》"
        gate = tr["post_gate"]
        assert reason in gate["observations"] + gate["evidence_violations"]
        assert all("那句" not in str(e.data) for e in events if e.event in ("token", "message_replace", "bubbles"))
