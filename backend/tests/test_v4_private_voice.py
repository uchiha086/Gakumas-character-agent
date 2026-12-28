"""M2 only uses synthetic messages, authored examples and train-verified provenance."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from backend.engine.layer1_perception.private_voice import private_act
from backend.engine.layer2_context_rag.voice_anchor_selector import select_voice_anchors
from backend.engine.layer3_agent_loop.reply_plan import plan_reply
from backend.engine.shared.models import (
    ConversationState,
    GroupContext,
    VoiceAnchor,
    VoiceAnchorsPack,
)
from evals.run_v4_voice import _fixed, _manifest
from evals.v4_c2c_cases import CID, PACK, load_cases
from evals.v4_c2c_replay import Replay
from evals.v4_voice_lab import FOLLOWUPS, VARIANTS, CurrentAssets, followup, provenance
from scripts.asset_provenance import check_voice_sources
from scripts.build_private_anchors import reviewed_private_pack
from scripts.build_voice_anchors import update_kotone
from scripts.import_corpus import _assign_split


def test_review_reproducible_and_card_never_downgraded():
    old = json.loads((PACK / "voice_anchors.json").read_bytes())
    review = reviewed_private_pack(old)
    assert review == json.loads((PACK / "private_voice_anchors.json").read_bytes())
    decisions = {p["id"]: p for p in review["pairs"]}
    assert len(decisions) == 124
    assert all(p["source_kind"] == "authored" and not p.get("story_id") for p in review["pairs"])
    for row in old["pairs"]:
        revised = decisions[row["id"]]
        assert revised["review"] in {"keep", "rewrite", "disable", "restrict"}
        assert revised["enabled"] == (revised["review"] != "disable")
        assert (row["reply"] != revised["reply"]) == (revised["review"] == "rewrite")
    card = json.loads((PACK / "character_card.json").read_bytes())
    before = json.dumps(card)
    with pytest.raises(ValueError, match="refusing"):
        update_kotone(card)
    assert json.dumps(card) == before


@pytest.mark.parametrize("fault", ["split", "other_speaker", "wrong_character", "range", "source", "episode", None])
def test_adaptation_must_end_in_own_train_line(tmp_path: Path, fault: str | None):
    pack = tmp_path / "characters/test"
    pack.mkdir(parents=True)
    world = tmp_path / "shared_canon"
    world.mkdir()
    (world / "world_canon.json").write_text(json.dumps({"entities": [
        {"character_id": "test", "speaker_names": ["A"]},
    ]}))
    sid = next(str(n) for n in range(100) if _assign_split(str(n)) == "train")
    story = {"character_id": "test", "source_id": "s", "source_ref": "r", "split": "train",
             "lines": [{"speaker": "B"}, {"speaker": "A"}]}
    pair = dict(id="p", reply="yes", other="question", social_act="casual_banter", speaker="A",
                source_kind="train_adaptation", source_id="s", story_id=sid, episode_id="ep",
                source_ref="r:0-1", start_line=0, end_line=1)
    if fault == "split":
        story["split"] = "blind"
    if fault == "other_speaker":
        pair.update(end_line=0, source_ref="r:0-0")
    if fault == "wrong_character":
        pair.update(speaker="B", end_line=0, source_ref="r:0-0")
    if fault == "range":
        pair.update(end_line=3, source_ref="r:0-3")
    if fault == "source":
        pair.update(source_id="other")
    if fault == "episode":
        pair.update(episode_id="other")
    (pack / "voice_anchors.json").write_text(json.dumps({"pairs": [pair]}))
    ep = {"id": "ep", "story_id": sid, "split": "train"}
    (pack / "canon_episodes.json").write_text(json.dumps({"episodes": [ep]}))
    errors: list[str] = []
    check_voice_sources(pack, {sid: story}, {"s": {}}, errors)
    assert bool(errors) == bool(fault)


@pytest.fixture(scope="module")
def current():
    return CurrentAssets()


def _select(current, query, label="G", **kwargs):
    current.activate(label)
    audit = {}
    _, rows = select_voice_anchors(
        pack=kwargs.pop("pack", current.get_voice_anchors(CID)), query=query, turn_count=1,
        cfg=current.options, private_rules=current.get_config().gates.private_voice, audit=audit, **kwargs,
    )
    return rows, audit


def test_matrix_keeps_frozen_behavior_and_matches_every_direction(current):
    spec = json.loads(FOLLOWUPS.read_bytes())
    cases = load_cases(audience="all", history="all")
    assert len(_manifest(cases, spec, {"fixed_cases": 168})) == 168
    with pytest.raises(ValueError):
        _manifest([*cases[:-1], cases[0]], spec, {"fixed_cases": 168})
    for c in load_cases():
        base, _ = _select(current, c.text, "A")
        edited, _ = _select(current, c.text, "E")
        assert [p.model_dump(exclude={"reply"}) for p in base] == [p.model_dump(exclude={"reply"}) for p in edited]
        rows, audit = _select(current, c.text)
        expected = spec["fixed"][c.id.split(".")[0]]
        assert [r.intent for r in rows] == ([expected] if expected else [])
        assert all(audit["direction"] == r.direction for r in rows)
        assert [r.id for r in rows] == [p.id for p in _select(current, c.text, "F")[0]]


@pytest.mark.parametrize(("question", "expected"), [
    ("听你这么讲我都馋了", "appetite"), ("怎么烤好吃", ""), ("谁付这顿饭的钱？", ""),
    ("今天我不请客哦", ""), ("这次我请你！", "offer"), ("你早点睡，别熬夜了", "concern"),
    ("我这两天好累", "vent"), ("你要是累了就歇歇，我也有点累了", ""),
    ("给我看看这段 Python 报错", "technical"), ("Python 代码上火怎么办？", "technical"),
    ("心情有点紧张，晚安", "closing"), ("白色石头放在花盆里", ""),
    ("不想活了，陪我聊聊", ""), ("你有没有在听别人讲？", ""),
])
def test_neighbors(current, question, expected):
    rows, _ = _select(current, question)
    assert [p.intent for p in rows] == ([expected] if expected else [])


def test_identity_old_format_and_recent_tie_break(current):
    # A daytime goodbye must not receive a bedtime example.
    greeting, meta = _select(current, "心情有点紧张，拜拜")
    assert meta["intent"] == "closing" and greeting == []
    sample = VoiceAnchor(id="1", social_act="praise_fluster", reply="嗯嗯嗯", other="好听", intent="praise",
                         direction="to_character", trigger_keywords=["好听"], source_kind="authored")
    old = VoiceAnchorsPack(pairs=[sample])
    assert not _select(current, "好听", pack=old)[0]
    restricted = sample.model_copy(update={"audience": "owner_private"})
    private = VoiceAnchorsPack(pairs=[restricted])
    assert not _select(current, "好听", pack=private, owner=True)[0]
    assert _select(current, "好听", pack=private, verified_private=True)[0]
    assert not _select(current, "好听", pack=private, verified_private=True, group=GroupContext(mode="group"))[0]
    other = restricted.model_copy(update={"id": "2", "reply": "嘿嘿嘿"})
    tied = VoiceAnchorsPack(pairs=[restricted, other])
    first = _select(current, "好听", pack=tied, verified_private=True)[0][0]
    second, _ = _select(current, "好听", pack=tied, verified_private=True, recent_replies=[first.reply])
    assert [r.id for r in second] != [first.id]


def test_received_care_blocks_work_vent_and_rhythm(current):
    cfg = current.get_config()
    query = "你加班也好累吧，我真担心你。"
    act = private_act(query, current.options, cfg.gates.private_voice)
    profile = current.get_conversation_profile(CID)
    plan = plan_reply(query, ConversationState(), profile, None, cfg.pipeline.conversation, cfg.gates,
                      private_intent=act.intent, private_cross_day=True)
    text = "".join(plan.cues)
    assert "对方在照顾你" in text and "跨天" in text and "先站在对方" not in text


@pytest.mark.asyncio
async def test_control_matrix_scripted_and_saved_switches(tmp_path):
    lab_assets = CurrentAssets()
    story = json.loads(FOLLOWUPS.read_bytes())["scripts"]["care"]
    switches = tmp_path / "settings.json"
    switches.write_text('{"secret":"DO_NOT_PRINT","reply_enabled":false}')
    data = provenance(lab_assets, tuple(VARIANTS), False, switches)
    assert data["console_saved"] == {"reply_enabled": False}
    assert "DO_NOT_PRINT" not in json.dumps(data)
    assert len(set(data["effective"].values())) == len(VARIANTS)
    async with Replay(assets=lab_assets) as lab:
        case = load_cases(selector="care")[0]
        row = await _fixed(lab, lab_assets, case, tuple(VARIANTS), "concern")
        assert row["arms"]["G"]["match"]
        assert row["arms"]["G"]["voice"]["register"] == "owner_private"
        for identity in ("missing", "revoked"):
            data, _ = await lab._run(case, "A", identity=identity)
            assert data["register"] != "owner_private"
        group = replace(case, audience="member")
        group_row = await _fixed(lab, lab_assets, group, tuple(VARIANTS), "concern")
        assert len({a["request_hash"] for a in group_row["arms"].values()}) == 1
        checks = await followup(lab, case, "care", story, "G")
        assert len(checks) == 8
        assert [r["voice"]["intent"] for r in checks if r["checkpoint"]] == ["concern", "vent"]
        assert all(r["voice"]["register"] == "owner_private" for r in checks)


@pytest.mark.parametrize(("text", "intent"), [
    ("我能做的就是给你留瓶水。", "care_gesture"),
    ("我帮你泡杯茶。", "care_gesture"),
    ("我没有给你留瓶水。", ""),
    ("她会给你留瓶水吗？", ""),
    ("帮我想一个标题，解释为什么", ""),
    ("先别教我唱歌行吗，我就想抱怨两句。", "vent"),
    ("先别教我，听我说完。", "vent"),
    ("我想吐槽两句，不用给我建议", "vent"),
    ("这回不准说香。", "deliverable"),
    ("给我写一句广告词。", "deliverable"),
    ("帮我想一个标题，别提我同事", "deliverable"),
    ("哈哈，行，就到这吧。", "closing"),
    ("好，我先自己试两遍。", "closing"),
    ("先放着吧，我去忙啦。", "closing"),
    ("想听你教我唱歌。", "teach"),
    ("别只教我唱歌，还教我数拍子吧。", "teach"),
    ("你能教我两遍吗？", "teach"),
    ("今天就到这儿？还是再来一遍？", ""),
    ("我先自己试一遍，你帮我看一下？", ""),
    ("我到这家店了", ""),
    ("我刚到这儿。", ""),
])
def test_private_voice_respects_user_boundaries(current, text, intent):
    rows, audit = _select(current, text)
    assert audit["intent"] == intent
    if intent == "deliverable":
        assert not rows
    if intent == "vent":
        assert all(p.intent != "teach" for p in rows)
