"""Offline, synthetic examples. A missing label should never prompt a lookalike."""

import pytest
from backend.adapters.qq_bot.sticker_emotion import group_cue, group_safe, prefer_first, solo_cue
from backend.adapters.qq_bot.sticker_policy import EMOJI, Cue
from backend.engine.shared.config import RuntimeConfig
from backend.tests.test_qq_stickers import settings


@pytest.fixture(scope="module")
def cfg() -> RuntimeConfig:
    return settings()


@pytest.mark.parametrize(
    "text,reply,expression,tag,first",
    [
        ("哈哈我偷吃你的蛋糕了", "还我蛋糕！", "annoyed", "生气", True),
        ("今天又在偷懒？", "哈！？我刚下班诶！", "annoyed", "震惊", True),
        ("逗你玩的呀", "又欺负我……", "sad", "委屈", True),
        ("哇，单抽就中了", "诶！？真的假的！", "surprised", "震惊", True),
        ("我今天居然得了奖", "哇！快让我看看！", "surprised", "惊喜", True),
        ("你也太可爱了", "哼哼，你还挺有眼光的嘛！", "happy", "得意", False),
        ("这身衣服很可爱", "……谢谢，夸得我都脸红了啦！", "shy", "感谢", True),
        ("你也太漂亮了", "别这么夸我啦，脸都红了……", "shy", "喜欢", True),
        ("这个梗真好笑", "噗哈哈哈，怎么想出来的！", "happy", "大笑", False),
        ("抽卡太惨了", "又是它……", "annoyed", "无语", False),
        ("刚过了决赛", "好耶，恭喜你！", "happy", "庆祝", False),
        ("明天要去面试", "加油！我看好你哦！", "happy", "加油", False),
        ("练了半天通过了", "坚持到最后，这下能松口气了。", "happy", "夸赞", False),
        ("你的新衣服真漂亮", "你这么夸得也太突然啦。", "shy", "喜欢", True),
    ],
)
def test_match_final_reaction(
    cfg: RuntimeConfig, text: str, reply: str, expression: str, tag: str, first: bool
) -> None:
    cue = group_cue(cfg, text, reply, expression, set(EMOJI))
    assert cue and cue.tag == tag
    assert prefer_first(cue, expression) is first
    assert not group_cue(cfg, text, reply, expression, set(EMOJI) - {tag})
    assert not group_cue(cfg, text, reply, expression, set(EMOJI), multi=True)


@pytest.mark.parametrize(
    "text,reply,expression",
    [
        ("哈哈哈", "知道了。", "happy"),
        ("你也太可爱了", "是嘛。", "shy"),
        ("今天吃了拉面", "原来如此。", "happy"),
        ("没错", "当然啦。", "happy"),
        ("你怎么不理我", "还我蛋糕！", "annoyed"),
        ("你怎么不理我", "哈！？我刚下班诶！", "annoyed"),
        ("哇", "恭喜啦！", "sad"),
        ("我这局输了", "哈哈哈！", "sad"),
        ("这个梗挺好笑", "我可没觉得好笑。", "happy"),
        ("说得不错", "哼哼，我可没答应。", "annoyed"),
        ("你这次过了吗", "恭喜你！", "happy"),
        ("给我比个心", "哼哼，当然啦。", "happy"),
        ("还好没出事", "这下终于放心了。", "happy"),
        ("打成红烧肉了", "哈哈哈，你想说的是红烧鱼吧？", "happy"),
    ],
)
def test_abstain_on_weak_or_conflicting_evidence(
    cfg: RuntimeConfig, text: str, reply: str, expression: str
) -> None:
    assert not group_cue(cfg, text, reply, expression, set(EMOJI))
    assert not prefer_first(Cue("惊喜"), expression)


@pytest.mark.parametrize(
    "text",
    [
        "抽卡歪了，真的有点撑不住了",
        "开个玩笑，我最近整晚都睡不着",
        "最近好心累，游戏都玩不进去",
        "这题我不会，能帮我看看吗",
        "哈哈哈我被裁了",
        "就安慰我一下吧",
        "我没开玩笑，心里好难受",
        "以后不要给我配图了",
        "帮我查一下这局游戏的战绩",
        "这次更新是什么时候",
        "手术很顺利，耶！",
        "丢脸死了，想哭",
    ],
)
def test_no_sticker_even_with_an_upbeat_draft(cfg: RuntimeConfig, text: str) -> None:
    assert not group_safe(cfg, text, "哈哈哈哈！")
    assert not group_cue(cfg, text, "哈哈哈哈！", "happy", set(EMOJI))
    assert not solo_cue(cfg, text)


@pytest.mark.parametrize(
    "text,tag",
    [
        ("哈哈哈", "大笑"),
        ("早安", "问候"),
        ("笑得我肚子疼！", "大笑"),
        ("蚌埠住了", "大笑"),
        ("我宣布今天开始戒抽卡", "震惊"),
        ("这波直接封神了！", "夸赞"),
        ("好耶又出金了", "庆祝"),
        ("好耶又出金了吗", None),
        ("明天怎么办啊", None),
        ("这个梗有什么好笑的", None),
        ("我宣布今天开始戒抽卡，别笑了", None),
        ("笑不活了，你帮我看看", None),
        ("笑得我肚子疼，真的很疼", None),
        ("他太丢脸了", None),
        ("我绷不住了", None),
        ("这波直接封神了？", None),
        ("哈哈哈\n别再发了", None),
    ],
)
def test_standalone_needs_an_unambiguous_whole_line(
    cfg: RuntimeConfig, text: str, tag: str | None
) -> None:
    cue = solo_cue(cfg, text)
    assert (cue.tag if cue else None) == tag


def test_happy_reply_may_lead_only_if_the_reader_also_chose_to_react(cfg: RuntimeConfig) -> None:
    cue = group_cue(cfg, "今天第一", "不愧是你！", "happy", set(EMOJI))
    assert cue and not prefer_first(cue, "happy", reacting=True)
    cue = group_cue(cfg, "哈哈", "哈哈哈！", "happy", set(EMOJI))
    assert cue and not prefer_first(cue, "happy")
    assert prefer_first(cue, "happy", reacting=True)


@pytest.mark.parametrize("reply,tag", [
    ("买一送三？这波血赚啦！", "得意"),
    ("魔法饭团是什么啦，吃了能飞起来吗？", "大笑"),
])
def test_light_jokes_require_aligned_intent_and_expression(
    cfg: RuntimeConfig, reply: str, tag: str,
) -> None:
    available = set(EMOJI)
    cue = group_cue(cfg, "哈哈哈", reply, "happy", available, reacting=True)
    assert cue and cue.tag == tag
    assert not group_cue(cfg, "哈哈哈", reply, "happy", available, reacting=False)
    assert not group_cue(cfg, "哈哈哈", reply, "neutral", available, reacting=True)
    assert not group_cue(cfg, "真的有点撑不住了", reply, "happy", available, reacting=True)
