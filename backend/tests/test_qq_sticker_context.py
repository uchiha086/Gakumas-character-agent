"""Natural QQ replies can suggest a picture without requesting or sending one."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from backend.adapters.qq_bot.sticker_policy import EMOJI, Cue, reply_sticker_cue
from backend.engine.shared.models import GroupMessageItem
from backend.tests.test_qq_stickers import settings


@pytest.mark.parametrize(
    "text,reply,expression,tag",
    [
        ("坐好了吗？", "哈哈哈，你又要讲冷笑话了吧！", "happy", "大笑"),
        ("不赖啊", "看来吃得挺香嘛。", "happy", "夸赞"),
        ("这波还真不错", "那可得记住这个感觉。", "happy", "夸赞"),
        ("做得很棒！", "下次也请多多关照啦。", "happy", "夸赞"),
        ("下午好呀", "你今天来得挺早啊。", "happy", "问候"),
        ("那个名额是我的了", "恭喜你！", "neutral", "庆祝"),
        ("明天轮到我上台", "加油，我看好你。", "happy", "加油"),
        ("我先撤了", "晚安，明天见。", "neutral", "晚安"),
        ("你也来吗？", "我等不及了！", "happy", "期待"),
        ("宝宝喜欢你", "这么直白啊……", "shy", "喜欢"),
        ("你真可爱", "那当然！", "happy", "得意"),
        ("你真可爱", "这么说我会脸红啦。", "shy", "喜欢"),
        ("可以比个心吗？", "那就给你一个吧。", "happy", "比心"),
        ("宝宝比个心", "好呀！", "shy", "比心"),
        ("能不能祝我明天考试顺利？", "一定能过的！", "happy", "加油"),
        ("能不能给我加油", "可以呀", "happy", "加油"),
        ("恭喜我一下嘛", "真为你高兴！", "happy", "庆祝"),
        ("约你一起吃饭好不好？", "说定了哦！", "happy", "期待"),
        ("刚才那一局游戏", "诶？！", "surprised", "震惊"),
        ("又来一个土味情话", "噫，好肉麻，收回去啦！", "annoyed", "嫌弃"),
        ("我的十连又歪了", "呜呜，我都替你的石头难过了……", "sad", "悲伤"),
    ],
)
def test_reply_tone_and_social_context(text: str, reply: str, expression: str, tag: str) -> None:
    cue = reply_sticker_cue(settings(), text, reply, expression, [], "actor", set(EMOJI))
    assert cue and cue.tag == tag


@pytest.mark.parametrize(
    "text,reply,expression",
    [
        ("你能查一下今天的天气吗？", "当然啦！", "happy"),
        ("哈哈，这个怎么设置？", "交给我吧。", "happy"),
        ("帮我解释一下比心是什么意思", "哈哈，当然啦！", "happy"),
        ("刚才比赛谁赢了？", "拿到第一名了！", "happy"),
        ("我的验证码到了", "收到！", "happy"),
        ("报警之后呢", "加油！", "happy"),
        ("这段是我们的秘密", "好呀！", "happy"),
        ("别给我配图啦", "好的。", "happy"),
        ("比个心好不好", "不行。", "neutral"),
        ("比个心好不好", "这次可不行。", "happy"),
        ("不要比心", "收到", "neutral"),
        ("生日快乐", "其实我今天很难过。", "sad"),
        ("这把游戏输了，真的不想活了", "呜呜", "sad"),
        ("我家人住院了", "加油啊。", "happy"),
        ("你可以安慰我吗", "加油！", "happy"),
        ("我好累", "早点休息。", "happy"),
        ("没觉得有多不错", "我明白。", "happy"),
        ("不赖我啊", "我明白。", "happy"),
        ("你真可爱", "你一点都不好笑。", "annoyed"),
        ("我先走了", "气鼓鼓。", "annoyed"),
        ("说到这里", "我知道了。", "happy"),
        ("嗯", "嗯。", "neutral"),
        ("", "早安", "happy"),
        ("早安", "", "happy"),
    ],
)
def test_declines_facts_distress_and_unrelated_tones(
    text: str,
    reply: str,
    expression: str,
) -> None:
    assert reply_sticker_cue(settings(), text, reply, expression, [], "actor", set(EMOJI)) is None


def test_matches_the_available_shelf_and_preserves_intensity() -> None:
    cfg = settings()
    for available in (set(), {"无语", "大笑"}, {"不存在的标签"}):
        assert reply_sticker_cue(cfg, "你好", "早安", "happy", [], "a", available) is None
    assert reply_sticker_cue(cfg, "可以比个心吗", "好呀！", "happy", [], "a", {"收到"}) is None
    assert reply_sticker_cue(cfg, "你真可爱", "谢谢你哦。", "shy", [], "a", {"喜欢"}) == Cue("喜欢")
    assert reply_sticker_cue(cfg, "过了！", "恭喜！！", "happy", [], "a", {"庆祝"}) == Cue(
        "庆祝", True
    )
    assert reply_sticker_cue(cfg, "我走了", "晚安", "neutral", [], "a", {"晚安"}) == Cue("晚安")
    opt = cfg.pipeline.stickers
    for text, reply in (
        ("哈" * (opt.max_input_chars + 1), "哈哈"),
        ("哈哈", "哈" * (opt.max_reply_chars + 1)),
    ):
        assert reply_sticker_cue(cfg, text, reply, "happy", [], "a", {"大笑"}) is None


def test_continuations_only_use_the_fresh_same_exchange() -> None:
    cfg = settings()
    prior = GroupMessageItem(
        content="我们赢了！",
        speaker_id="a",
        speaker_name="测试",
        timestamp=datetime.now(UTC).isoformat(),
    )

    def choose(line: GroupMessageItem) -> Cue | None:
        return reply_sticker_cue(cfg, "我也是", "太好了", "happy", [line], "a", {"庆祝"})

    assert choose(prior) == Cue("庆祝", True)
    old = datetime.now(UTC) - timedelta(seconds=cfg.pipeline.stickers.reference_seconds + 1)
    assert choose(prior.model_copy(update={"timestamp": old.isoformat()})) is None
    assert choose(prior.model_copy(update={"speaker_id": "other"})) is None
    assert choose(prior.model_copy(update={"content": "我们赢了（引用：来自别人）"})) is None
    assert choose(prior.model_copy(update={"content": "我昨晚住院了。"})) is None
