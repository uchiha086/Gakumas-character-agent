"""Group speech acts, attribution and voice, with an offline scripted reader."""
from __future__ import annotations

import pytest
from backend.engine.layer1_perception.understanding import interpret, select_topic
from backend.engine.orchestrator import select_opener_cues
from backend.engine.shared.models import GroupContext
from backend.tests.test_group_address import ASSETS, CFG, NOW, Reader, continuation, line, run


@pytest.mark.asyncio
async def test_progress_keeps_reply_chain_but_discards_an_invented_request() -> None:
    group = continuation()
    group.recent_messages[0].content = "还是看不见她说话，入口是双向的"
    group.recent_messages[1].content = "是权限没给到吗？"
    reader = Reader("难怪她没吭声，差点冤枉人家。", intent="followup", speech_act="continue",
                    links=[1, 0], topic="权限问题", query="权限问题导致看不到入口，怎么排查",
                    participation="engage")
    trace, _ = await run("哎呦权限问题", group, reader)
    audit = trace["rag_retrieval"]["retrieval_status"]["understanding"]
    assert audit["preferred"][:2] == [1, 0] and not audit["query"]
    tail = trace["ephemeral_tail"]
    assert "怎么排查" not in tail and "告诉你结果" in tail
    assert "群聊随口接一句就好" in tail
    assert "先说你愿不愿意" not in tail
    assert "是权限没给到吗" in str(reader.recorded_messages[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["权限问题怎么排查", "帮我想想办法", "给个排查思路", "那要咋弄"])
async def test_actual_requests_still_allow_help(text: str) -> None:
    ctx = select_topic(text, continuation(), NOW, CFG)
    reader = Reader(intent="followup", query="权限问题怎么排查", speech_act="continue")
    result = await interpret(reader, "角色", text, ctx, CFG)
    assert result.plan and result.plan.query == "权限问题怎么排查"


@pytest.mark.asyncio
async def test_room_speaker_and_self_quote_stay_distinct() -> None:
    group = GroupContext(
        mode="group", speaker_id="a", speaker_name="甲", mentioned_bot=True,
        reply_to_is_bot=True, reply_to_excerpt="[@乙] 写着什么，你念给我听嘛。",
        recent_messages=[line("bot", "answer", "写着什么，你念给我听嘛。", is_bot=True,
                              authored_by_self=True, source="delivered")],
    )
    trace, _ = await run("真拿你没办法", group, Reader("嘿嘿，谢啦。"))
    tail = trace["ephemeral_tail"]
    assert "引用你之前的回复" in tail and "[@乙]" in tail
    assert "先说你愿不愿意" not in tail and "最想听" not in tail
    register = ASSETS.get_character_card("fujita_kotone").speech_style.group_register
    assert register in tail and "开场变化" not in tail


def test_group_openings_only_correct_a_real_repeat_in_our_room_replies() -> None:
    rows = [line("bot", "self", "嗯，我知道了", is_bot=True, authored_by_self=True, source="delivered"),
            line("peer", "another", "嗯，好呀", is_bot=True),
            line("bot", "old", "嗯，知道啦", is_bot=True, authored_by_self=True, source="backfill")]
    assert select_opener_cues([], canon_lines=[], catchphrases=[], room=rows) == ([], "")
    rows.append(line("bot", "self2", "嗯，那好吧", is_bot=True, authored_by_self=True, source="delivered"))
    assert select_opener_cues([], canon_lines=[], catchphrases=[], room=rows) == (["嗯"], "")
    assert select_opener_cues([], canon_lines=[], catchphrases=["嗯"], room=rows) == ([], "")
    rows.append(line("bot", "self3", "好呀", is_bot=True, authored_by_self=True, source="delivered"))
    assert select_opener_cues([], canon_lines=[], catchphrases=[], room=rows) == ([], "")
