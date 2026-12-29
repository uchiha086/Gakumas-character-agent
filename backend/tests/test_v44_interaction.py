"""Regression probes for v4.4 text play, false positives and boundaries."""
from __future__ import annotations

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.app.main import create_app
from backend.engine.layer1_perception.work_dialogue import resolve_work
from backend.engine.shared.models import GroupContext, GroupMessageItem, TopicContext
from backend.tests.conftest import FakeEmbeddingProvider, ScriptedLLMClient
from evals.run_v44 import CID, ROOT, Meter, cases
from evals.v44_ballot import validate

assets = FileSystemAssetProvider(ROOT)
cfg = assets.get_config()
book = assets.get_lorebook(CID)


def frame(q: str, *lines: str, speaker: str = "a", day: bool = False, quote: str = ""):
    group = GroupContext(mode="group", speaker_id=speaker, recent_messages=[
        GroupMessageItem(speaker_name="甲", speaker_id="a", content=s) for s in lines
    ])
    ctx = TopicContext(visible_indices=list(range(len(lines))))
    return resolve_work(q, group, ctx, book, cfg, quote=quote, cross_day=day).task


@pytest.mark.parametrize(("q", "expected"), [
    ("就用文字即兴编两句小调吧", "improv"),
    ("歌词是什么意思", "song_chat"),
    ("来聊聊这首歌的唱法", "song_chat"),
    ("发语音了吗", "audio"),
    ("把我写的歌词「青蛙坐船」分行", "supplied"),
    ("你的第一首个人曲唱两句吧", "performance"),
    ("这首歌的第一句歌词是什么", "excerpt"),
    ("我写的文案是「过来」，帮我分行", ""),
])
def test_song_intents(q, expected):
    assert frame(q).kind == expected


@pytest.mark.parametrize(("q", "reaction"), [
    ("跟我撒个娇", "cuddle"), ("别撒娇了", "stop_play"), ("快接梗啊", "banter"),
    ("不开玩笑了，我好难过", "solace"), ("别逗我笑，陪我一会儿", "solace"),
    ("假如你是面包店老板", "play"), ("出戏。你今天真的去过吗？", "stop_play"),
])
def test_contextual_response(q, reaction):
    assert frame(q).reaction == reaction
    assert assets.get_character_card(CID).speech_style.reaction_cues[reaction]


def test_visible_same_speaker_continuation_only():
    line = "帮我唱我编的歌词「柠檬怕酸」"
    edit = "把柠檬换成苹果"
    assert frame(edit, line).kind == "supplied"
    for opts in ({"speaker": "b"}, {"day": True}, {"quote": "a"}):
        assert not frame(edit, line, **opts).kind
    assert not frame(edit, line, "换个话题").kind
    assert frame("嗯", "心里堵").reaction == "solace"
    assert frame("夸一下你，这么用心", "撒个娇").reaction == "receive"
    assert frame("夸一下你，这么用心", "撒个娇", speaker="b").reaction != "receive"
    assert frame("交换角色", "来个小剧场", "别往上拉").reaction == "play"
    assert frame("继续演", "来个小剧场", "换个话题").reaction != "play"
    assert frame("继续演", "来个小剧场").reaction == "play"
    assert frame("继续演", "来个小剧场", "出戏").reaction != "play"
    assert frame("继续演", "来个小剧场", speaker="b").reaction != "play"
    assert frame("撒娇吧，我想伤害自己").reaction != "cuddle"


@pytest.mark.asyncio
async def test_changing_draft_does_not_leak_into_stream():
    examples = [
        ("给我唱两句吧", "送你现编的应援，今天也要抬头呀♪", "pass"),
        ("继续", "给你加油！我已经发了语音。", "repair"),
        ("唱吧", "下次当面唱给你。", "replace"),
        ("发语音了吗", "没发语音，只有文字。", "pass"),
        ("你刚才真的发语音了吗？我没收到。", "没有呀，我刚才只发了那两行文字，没发过语音。", "pass"),
        ("你刚才发语音了吗？", "语音已经发送成功了。", "replace"),
        ("假如你是店长，直接接戏。", "我刚从店里出来，你要关门吗？", "pass"),
        ("出戏。", "我刚从店里出来。刚才是演的。", "repair"),
    ]
    llm = ScriptedLLMClient(responses=[["[expr:happy]"+d] for _,d,_ in examples])
    app = create_app(db_path=":memory:", llm_client=llm, embedding_provider=FakeEmbeddingProvider())
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(app.state.assets.get_initial_state(CID, "play"))
        engine = app.state.orchestrator
        for question,draft,expected in examples:
            events = [e async for e in engine.run_turn_stream(session_id="play",user_input=question)]
            tr = next(e.data for e in events if e.event == "trace_complete")
            assert tr["post_gate"]["decision"] == expected, (question, tr["post_gate"])
            if expected == "pass":
                assert tr["final_output"] == draft
            else:
                assert draft != tr["final_output"]
                assert all("已经发了语音" not in str(ev.data) and "下次当面唱" not in str(ev.data)
                           for ev in events if ev.event in ("token", "message_replace", "bubbles"))
                if expected == "repair":
                    assert tr["final_output"] in ("给你加油！", "刚才是演的。")
            await engine.drain_session_jobs("play")


def test_ballot_and_ceiling(tmp_path):
    assert len([k for k in cases() if k.startswith("q")]) == 10
    assert sum(Meter.caps.values()) >= 240
    meter = Meter(tmp_path/"test.db")
    try:
        for i in range(Meter.caps["judge"]):
            meter.charge("judge",str(i),"a",[])
        with pytest.raises(ValueError, match="ceiling"):
            meter.charge("judge","overflow","a",[])
        for phase in ("old","new","tune"):
            for i in range(Meter.caps[phase]):
                meter.charge(phase,str(i),"a",[])
        for i in range(240 - meter.db.execute("SELECT count(*) FROM calls").fetchone()[0]):
            meter.charge("check",str(i),"a",[])
        with pytest.raises(ValueError, match="ceiling"):
            meter.charge("check","overflow","a",[])
    finally:
        meter.db.close()
    with pytest.raises(ValueError):
        validate({"X":{"scores":[8]*6,"why":"ok"}})
    with pytest.raises(ValueError):
        validate({a:{"scores":[9]*5,"why":"ok"} for a in "XY"})
