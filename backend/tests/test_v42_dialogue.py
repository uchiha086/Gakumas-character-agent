"""Synthetic regression checks for the two voice switches and cross-turn references."""
from __future__ import annotations

import copy
from datetime import UTC, datetime

import pytest
from backend.engine.layer1_perception.understanding import select_topic
from backend.engine.layer1_perception.work_dialogue import resolve_work
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.shared.models import GroupContext, GroupMessageItem, RetrievalPlan, TopicContext
from evals.run_v42 import CID, Budget, assets_for, fixtures
from evals.v42_ballot import validate

assets = assets_for("D")
cfg = assets.get_config()
book = assets.get_lorebook(CID)
now = datetime(2026, 12, 29, 1, tzinfo=UTC)


def test_system_switch_is_reversible_and_pack_scoped():
    budget = cfg.pipeline.context_budget.model_copy(deep=True)
    ctx = ContextOrchestrator(budget_config=budget,
                              dialogue_template=assets.get_prompt_template("dialogue_generator"),
                              eviction_template=assets.get_prompt_template("block_eviction_summarizer"))
    card = assets.get_character_card(CID)
    original, h = ctx.build_static_system_prompt(card)
    assert "短日语" in original and "必须全程" not in original
    assert card.speech_style.private_cue("profile", verified=True) not in original
    budget.voice_anchor_rag.natural_bilingual = False
    old, prev = ctx.build_static_system_prompt(card)
    assert "必须全程" in old and h != prev
    budget.voice_anchor_rag.natural_bilingual = True
    assert ctx.build_static_system_prompt(card) == (original, h)


def test_voice_crossing_changes_only_two_axes():
    common = []
    for label in "ABCD":
        voice = assets_for(label).get_config().pipeline.context_budget.voice_anchor_rag.model_dump()
        assert voice.pop("private_library") == ("base" if label in "AC" else "profile")
        assert voice.pop("natural_bilingual") == (label in "CD")
        common.append(voice)
    assert all(item == common[0] for item in common)


def test_work_name_does_not_match_person_name_and_gates_are_respected():
    ret = LorebookRetriever(cfg.pipeline.context_budget.lorebook)
    state = assets.get_initial_state(CID, "synthetic")
    for text in ("第一首歌的名字", "你的第一首歌叫什么名字", "你的第二首歌叫什么名字"):
        got = ret.retrieve(lorebook=book, state=state, query=text)
        assert got and "姓名与官方译名" not in [e.title for e in got]
        expected = "2nd" if "第二" in text else "1st"
        assert any(e.title.startswith(expected) for e in got)
    got = ret.retrieve(lorebook=book, state=state, query="你的名字叫什么")
    assert "姓名与官方译名" in [e.title for e in got]
    restricted = copy.deepcopy(book)
    for row in restricted.entries:
        row.required_flags = ["sealed"]
    assert not ret.retrieve(lorebook=restricted, state=state, query="第一首歌的名字")
    assert not resolve_work("你的第一首歌叫什么", None, TopicContext(), restricted, cfg).title


def _room() -> GroupContext:
    return GroupContext(mode="group", speaker_id="p", recent_messages=[
        GroupMessageItem(speaker_name="甲", speaker_id="p", content="聊聊 Yellow Big Bang！"),
        GroupMessageItem(speaker_name="琴音", speaker_id="bot", is_bot=True, content="《Yellow Big Bang！》"),
        GroupMessageItem(speaker_name="甲", speaker_id="p", content="第一首叫什么"),
        GroupMessageItem(speaker_name="琴音", speaker_id="bot", is_bot=True, content="《世界一可愛い私》呀！"),
    ])


def test_newest_reply_beats_stale_reader_links_unless_explicitly_overridden():
    group = _room()
    topic = select_topic("怎么唱", group, now, cfg)
    bad = RetrievalPlan(intent="followup", confidence="high", query="Yellow Big Bang！", links=[0,1],
                        search_keywords=["Yellow Big Bang！"])
    work = resolve_work("怎么唱", group, topic, book, cfg)
    plan = work.bind(bad, topic)
    assert work.ordinal == 1 and work.lyrics_lookup and not work.local and plan and plan.links == [3]
    assert plan.query == "世界一可愛い私" and not plan.search_keywords
    assert bad.links == [0, 1]
    assert resolve_work("最开始问的那首", group, topic, book, cfg).ordinal == 2
    assert resolve_work("怎么唱", group, topic, book, cfg, quote="《Yellow Big Bang！》").ordinal == 2
    assert not resolve_work("怎么唱", group, topic, book, cfg, cross_day=True).title
    assert not resolve_work("《虚构的歌》怎么唱", group, topic, book, cfg).title
    assert not resolve_work("她的第一首歌呢", group, topic, book, cfg).title
    assert not resolve_work("第二首诗", None, TopicContext(), book, cfg).title
    group.speaker_id = "other"
    assert not resolve_work("怎么唱", group, topic, book, cfg).title


def test_change_of_medium_and_quoted_offsets_do_not_reuse_latest_song():
    group = _room()
    topic = select_topic("那第一首诗呢", group, now, cfg)
    for text in ("那第一首诗呢", "这首唐诗叫什么名字", "那首童谣呢", "这首钢琴曲呢"):
        assert not resolve_work(text, group, topic, book, cfg).title
    group.recent_messages.append(GroupMessageItem(speaker_id="p", speaker_name="甲", content="那第一首诗呢"))
    fresh = select_topic("它叫什么", group, now, cfg)
    assert not resolve_work("它叫什么", group, fresh, book, cfg).title
    assert resolve_work("上一首呢", group, fresh, book, cfg, quote="《Yellow Big Bang！》").ordinal == 1
    assert resolve_work("下一首呢", group, fresh, book, cfg, quote="《世界一可愛い私》").ordinal == 2
    assert not resolve_work("上一首呢", group, fresh, book, cfg, quote="《世界一可愛い私》").title


def test_resolving_a_title_is_not_evidence_for_its_credits():
    group = _room()
    topic = select_topic("这首歌谁作曲", group, now, cfg)
    plan = RetrievalPlan(intent="followup", confidence="high", knowledge_gap=True, search_keywords=["旧词"])
    work = resolve_work("这首歌谁作曲", group, topic, book, cfg)
    mapped = work.bind(plan, topic)
    assert work.ordinal == 1 and not work.local and mapped and mapped.knowledge_gap
    assert not mapped.search_keywords
    assert resolve_work("这首歌叫什么", group, topic, book, cfg).title == "世界一可愛い私"


def test_ambiguous_fragments_do_not_become_titles_or_live_observations():
    work_rain = resolve_work("窗外在下雨吗", None, TopicContext(), book, cfg)
    assert work_rain.cues and not work_rain.title
    work_lyric = resolve_work("窗外的天气下一句", None, TopicContext(), book, cfg)
    assert not work_lyric.title
    assert not any("看不到窗外" in cue for cue in work_lyric.cues)
    assert not resolve_work("假如窗外下雨了，写一段故事", None, TopicContext(), book, cfg).local


@pytest.mark.parametrize(("question", "expected"), [
    ("早呀，怎么今天这么得意？", "日程"),
    ("我最喜欢的并不是最后那个动作。", "身体感受"),
    ("你听到我这么说心里怎么想？", "自己的感受"),
    ("我刚才说反了，是小清主持，小叶分享，时间不变。", "对方在更正"),
    ("我也想听一句好听的", "别把话转回自己"),
])
def test_replies_avoid_inventing_reasons_or_assigning_blame(question, expected):
    result = resolve_work(question, None, TopicContext(), book, cfg)
    assert not result.title and any(expected in cue for cue in result.cues)
    assert not resolve_work("假设故事里的角色说：" + question, None, TopicContext(), book, cfg).cues


def test_meter_counts_before_send_and_ballots_require_all_labels(tmp_path):
    import sqlite3

    assert len([k for k in fixtures() if k.startswith("q")]) == 6
    b = Budget(tmp_path/"unit.db")
    try:
        b.charge("pre", "1", "fake", [])
        with pytest.raises(sqlite3.IntegrityError):
            b.charge("pre", "1", "fake", [])
        for i in range(2, 17):
            b.charge("pre", str(i), "fake", [])
        with pytest.raises(ValueError):
            b.charge("pre", "17", "fake", [])
    finally:
        b.db.close()
    with pytest.raises(ValueError):
        validate('{"W": {"scores":[10,10,10,10,10]}}')
