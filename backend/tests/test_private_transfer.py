"""Conversation cues never promote a prior claim or an old speaker into current facts."""
from __future__ import annotations

import pytest
from backend.engine.layer1_perception.private_voice import private_frame
from backend.engine.shared.models import TurnMessage
from evals.v4_voice_lab import CurrentAssets


@pytest.fixture(scope="module")
def assets():
    return CurrentAssets()


def user(text, idx=1, **kw):
    return TurnMessage(content=text, turn_index=idx, role="user", **kw)


def read(assets, question, turns, *, gap=False):
    cfg = assets.get_config()
    return private_frame(question, turns, "default", cfg.gates, cfg.pipeline.conversation, cross_day=gap)


@pytest.mark.parametrize("text", ["最难受的是有人反复播那个视频。", "偏偏还让我重新来一遍。"])
def test_prior_listening_is_short_lived(assets, text):
    history = [user("别教我，先听我说完。")]
    assert read(assets, text, history).listening
    assert not read(assets, text, history, gap=True).listening
    assert not read(assets, text, history + [user("换个话题", 2)]).listening
    for change in ("那你教我唱歌吧。", "你有过这种感觉吗？", "替我想个标题", "我先不说了，晚安。"):
        assert not read(assets, change, history).listening


def test_source_and_temporal_scope(assets):
    for row in (user("先听我说", speaker_id="other"), user("想吐槽", aborted=True),
                user("嗯[被引用的原消息内容]先听我说"), user("[图片内容识别]听我说"),
                TurnMessage(content="想吐槽", turn_index=1, role="assistant")):
        assert not read(assets, "我跟他说了这件事。", [row]).listening
    assert read(assets, "那要是没人来呢？", [user("假设我们在小剧场")]).imagined
    assert not read(assets, "那怎么办？", [user("假设在小剧场")], gap=True).imagined
    assert read(assets, "等等，我说错了，是同一场。", []).corrected
    assert read(assets, "结果是我放错地方了。", []).corrected
    assert read(assets, "哈哈，有点怀念。", [user("我就是想找人说说。")]).listening
    assert not read(assets, "先聊到这儿啦。", [user("只想找人说说")]).listening
    assert read(assets, "我实在太尴尬了。", []).distress
    assert read(assets, "写一句就行，只发能复制的那句。", []).finished_copy
    assert read(assets, "好，那我去赶车啦。", []).leaving
    assert not read(assets, "赶车的时候怎么放松？", []).leaving


def test_clear_request_takes_priority(assets):
    old = [user("听我说完，想吐槽")]
    assert read(assets, "我该怎么开口才不尴尬？", old).advice
    assert read(assets, "你也有过那种感觉吗？", old).perspective
    assert not read(assets, "先别教我怎么唱", []).advice
    assert read(assets, "先别教我怎么唱", []).listening


def test_recent_distress_is_tact_not_a_forced_mood(assets):
    old = [user("他们只在意成本，我一点都高兴不起来。")]
    now = "我想开开心心庆祝一下！"
    frame = read(assets, now, old)
    assert frame.recent_distress and not frame.distress and not frame.listening
    assert not read(assets, now, old, gap=True).recent_distress
    assert not read(assets, now, old + [user("换个话题", 2)]).recent_distress
    assert not read(assets, now, [user("委屈", speaker_id="other")]).recent_distress
    assert not read(assets, "先睡啦", old).recent_distress


def test_masks_balance_side_by_audience():
    from evals.run_v4_transfer import fixtures, mask, policies

    assert policies("sampling")["A"]["private_temperature"] is None
    assert policies("listening")["A"]["private_temperature"] == 0.82
    specs = fixtures("transfer")
    assert len(specs) == 20
    rows = [{"scene": scene, "turn": n, "user": q, "answer": "回答", "audience": spec["audience"],
             "model": "demo", "system_hash": "frozen", "arm": role}
            for scene, spec in specs.items() for n, q in enumerate(spec["turns"], 1) for role in ("A", "G")]
    panel, key = mask(rows, specs)
    for who in ("owner", "friend"):
        assert sum(x["left"] == "A" and x["audience"] == who for x in key.values()) == 5
    assert all(set(x) == {"audience", "turns"} for x in panel.values())
    with pytest.raises(ValueError, match="Incomplete"):
        mask(rows[1:], specs)
    rows[0]["system_hash"] = "changed"
    with pytest.raises(ValueError, match="Mismatched"):
        mask(rows, specs)


@pytest.mark.asyncio
async def test_no_live_without_stage_ceiling(tmp_path):
    from evals.run_v4_transfer import execute
    for yes, cap in [(False, 240), (True, 239), (True, 241)]:
        with pytest.raises(ValueError, match="ceiling"):
            await execute(tmp_path, "transfer", True, yes, cap)
    assert not any(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_private_policy_applies_only_to_opted_in_private_requests():
    from dataclasses import replace

    from evals.v4_c2c_cases import load_cases
    from evals.v4_c2c_replay import Replay

    current = CurrentAssets()
    case = replace(load_cases(history="empty")[0], text="先听我说完，别急着给我出主意。")
    group = replace(case, audience="group_owner")
    async with Replay(assets=current) as lab:
        current.activate("G")
        base, _ = await lab._run(case, "A")
        public, _ = await lab._run(group, "A")
        current.activate("A")
        default, _ = await lab._run(case, "A")
        current.options.private_temperature = 0.82
        current.options.private_attunement = True
        control, _ = await lab._run(case, "A")
        assert control["request_hash"] == default["request_hash"]
        current.activate("G")
        other, _ = await lab._run(group, "A")
        assert other["request_hash"] == public["request_hash"]
        for who in ("owner", "friend"):
            active, prompt = await lab._run(replace(case, audience=who), "A")
            assert active["sampling"]["temperature"] == 0.82
            assert active["voice_trace"]["intent"] == "listen"
            assert "listening" in active["voice_trace"]["frame"]
            assert "别盘问" in prompt.ephemeral_tail
        assert base["system_hash"] == active["system_hash"]
        assert base["sampling"]["temperature"] == 0.95


def test_newest_user_statement_limits_scheduling_and_cost_hints(assets):
    pending = user("我还没确认你周四的排班。")
    share = user("这是我俩合买的。")
    ask = "帮我拟一条回复吧"
    assert read(assets, ask, [pending]).availability
    assert not read(assets, ask, [pending, user("已经确认好了", 2)]).availability
    assert not read(assets, ask, [pending], gap=True).availability
    assert not read(assets, ask, [pending, user("换个话题", 2)]).availability
    assert not read(assets, ask, [user("还没拿到日程", speaker_id="other")]).availability
    assert read(assets, "整套只能卖八十，我能拿多少？", [share]).split_cost
    assert not read(assets, "这件事怎么处理？", [share], gap=True).split_cost


@pytest.mark.asyncio
async def test_prompt_handles_mixed_cues_without_fabricating_constraints():
    from dataclasses import replace

    from evals.v4_c2c_cases import load_cases
    from evals.v4_c2c_replay import Replay

    current = CurrentAssets()
    current.activate("G")
    current.options.private_attunement = True
    case = load_cases(history="empty")[0]
    async with Replay(assets=current) as lab:
        for text, intent, cue in [
            ("当时我还说挺好看，转头却想哭。", "upset", "别猜原因"),
            ("我明早自己来，先睡啦。", "closing", "道个别"),
            ("还没拿到行程，只发一句能直接复制的回复", "deliverable", "还要核对"),
            ("咱们平分吧，怎么跟她说？", "advice", "个人份额"),
        ]:
            row, prompt = await lab._run(replace(case, text=text), "A")
            assert row["voice_trace"]["intent"] == intent
            assert cue in prompt.ephemeral_tail
            if intent == "upset":
                assert not row["anchor_ids"]
        changed = replace(case, text="给我个建议吧。", history=("我真的有点难过。", "嗯，慢慢说。"))
        row, prompt = await lab._run(changed, "A")
        assert "recent_distress" in row["voice_trace"]["frame"]
        assert "别拿刚才" in prompt.ephemeral_tail
