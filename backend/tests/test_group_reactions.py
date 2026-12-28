"""Group authorship, non-factual callbacks and voice selection."""
from __future__ import annotations

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import _quoted_self
from backend.engine.layer2_context_rag.grounding import review_action
from backend.engine.layer2_context_rag.voice_anchor_selector import select_voice_anchors
from backend.engine.layer3_agent_loop.reply_plan import followup_cues
from backend.engine.layer4_post_gate.research_followup import corrected_reply, followup_issue
from backend.engine.shared.models import (
    EvidenceLedger,
    GroupContext,
    GroupMessageItem,
    ImageEvidence,
)
from backend.tests.conftest import REPO_ROOT

assets = FileSystemAssetProvider(REPO_ROOT)

cfg = assets.get_config()
pack = assets.get_world_canon()
joke = "要是他当场扑到脚边，我就服气。"
draft = "我只是随口说说。\n" + joke


def line(text: str, who: str = "bot", mid: str = "") -> GroupMessageItem:
    return GroupMessageItem(content=text, speaker_id=who, speaker_name=who, message_id=mid,
                            is_bot=who in {"bot", "external"})


def test_unique_group_quote_with_collapsed_whitespace() -> None:
    own = line("第一句。\n\n第二句。", mid="1")
    copy = line("第一句。 第二句。", "a", "2")
    assert _quoted_self([own], "", copy.content)
    assert not _quoted_self([own, copy], "", copy.content)
    assert _quoted_self([own, copy], "1", copy.content)
    assert not _quoted_self([own, copy], "2", copy.content)
    assert not _quoted_self([line(copy.content, "external")], "", copy.content)
    assert not _quoted_self([own], "", "第二句。")
    assert not _quoted_self([], "", copy.content)
    assert not _quoted_self([own], "", copy.content, "other", "self")


def room(*items: GroupMessageItem, **kwargs) -> GroupContext:
    return GroupContext(mode="group", group_scope="g", speaker_id="b", recent_messages=list(items), **kwargs)


def classify(text, group, ledger=None):
    return review_action(text, pack, cfg.gates, ledger or EvidenceLedger(), group, cfg.pipeline.conversation)


def test_reaction_provenance_and_non_escalation() -> None:
    assert classify(joke, room(line(draft))) == "self_echo"
    assert classify("我就服气", room(line(draft))) == ""
    assert classify("你永远是", room(line("你永远是", "a"), line("嗯？"))) == "peer_echo"
    assert classify("你永远是", room(line("你永远是", "b"))) == ""
    assert classify(joke, room(line(draft), line(joke, "a"))) != "self_echo"
    assert classify("如何评价他的行为", room(mentioned_names=["甲"])) == "member_review"
    assert classify("他说看到女声优软脚了", room()) == "reported_reaction"
    ctx = room(line(draft), reply_to_excerpt=draft, reply_to_is_bot=True)
    act = classify("还真有这样的人。", ctx)
    assert act == "hypothesis_reply"
    assert followup_cues(act)
    assert followup_issue("他摔倒又站起来了。", act, EvidenceLedger(), cfg.gates)
    assert not followup_issue("真有？我刚才只是开玩笑。", act, EvidenceLedger(), cfg.gates)
    assert classify("我亲眼看见他摔倒了。", ctx) != act
    assert classify("还真有这样的人。", room(reply_to_excerpt=draft)) != act


def test_photo_banter_and_repeated_address() -> None:
    img = ImageEvidence(origin="quote", visual="真人拿起蛋糕", research_status="skipped_photo")
    ledger = EvidenceLedger(has_image=True, images=[img], image_descriptions=[img.visual])
    act = classify("宝宝你吃这么大口", room(), ledger)
    assert act == "photo_banter"
    for text in ("是啊，照片里就是我。", "我什么时候吃过那么大口啊——那点心一口刚好。"):
        assert followup_issue(text, act, ledger, cfg.gates)
        assert "我吃" not in corrected_reply(act, ledger, text, cfg.gates)
    assert not followup_issue("要是我也会一口吃掉！", act, ledger, cfg.gates)
    assert classify("宝宝今天好忙啊", room(line("别叫宝宝啦。"))) == "familiar_address"
    assert classify("我家宝宝今天好忙啊", room()) == ""


@pytest.mark.parametrize("action,query,expected", [
    ("self_echo", joke, "banter_tease"), ("photo_banter", "宝宝你吃这么大口", "banter_tease"),
    ("comfort", "哄我一下", "tired_care"), ("wish", "祝我考试成功", "casual_banter"),
    ("familiar_address", "宝宝你今天真好看", "praise_fluster"),
])
def test_turn_voice(action: str, query: str, expected: str) -> None:
    anchors = assets.get_voice_anchors("fujita_kotone")
    bucket, selected = select_voice_anchors(
        pack=anchors, query=query, turn_count=2, cfg=cfg.pipeline.context_budget.voice_anchor_rag,
        action=action, group=room(), owner=False)
    assert bucket == expected and selected
    assert all(p in anchors.pairs and p.enabled for p in selected)


def test_preserve_negative_and_distinguish_quote_from_ack() -> None:
    rules = cfg.gates
    ledger = EvidenceLedger()
    assert not followup_issue("我没说他真的摔倒了。", "self_echo", ledger, rules)
    assert not followup_issue("真有？别摔倒呀！", "hypothesis_reply", ledger, rules)
    assert not followup_issue("他说扑倒了，我只是在复述。", "self_echo", ledger, rules)
    assert classify("他说他摔倒了才紧张", room()) != "reported_reaction"
    assert not followup_issue("我只是在复述「扑倒」这个词。", "self_echo", ledger, rules)
    assert corrected_reply("self_echo", ledger, "扶他", rules) != corrected_reply(
        "hypothesis_reply", ledger, "扶他", rules)
    assert classify("2500买一体值得吗", room()) == "clarify_item"


def test_owner_register_and_repeat_avoidance() -> None:
    anchors = assets.get_voice_anchors("fujita_kotone")
    options = cfg.pipeline.context_budget.voice_anchor_rag
    group = room()

    def choose(owner: bool):
        return select_voice_anchors(pack=anchors, query="宝宝今天怎么样", turn_count=3, cfg=options,
                                    action="familiar_address", group=group, owner=owner)

    assert choose(False)[0] == "casual_banter"
    bucket, first = choose(True)
    assert bucket == "sweet_affection"
    group.recent_messages = [line(first[0].reply)]
    assert choose(True)[1][0].id != first[0].id


def test_real_quote_negation_and_repeated_question() -> None:
    rules = cfg.gates
    ledger = EvidenceLedger()
    assert followup_issue("那还得看有没有人扶他起来吧。", "self_echo", ledger, rules)
    assert not followup_issue("没有人扶他，这是你的猜测。", "self_echo", ledger, rules)
    assert followup_issue("接自己那句都接不上了吗？", "peer_echo", ledger, rules)
    question = "2500买一体值得吗"
    assert classify(question, room(line(question, "a"))) == "clarify_item"
    assert classify("你吃饭了吗？", room(line("你吃饭了吗？", "a"))) == ""
