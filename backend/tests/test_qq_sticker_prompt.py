"""Keep QQ's optional sticker delivery distinct from the dialogue model's wording."""

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.shared.models import GroupContext, TimeDeltaInfo, TurnMessage
from backend.tests.conftest import REPO_ROOT


@pytest.fixture(scope="module")
def assets() -> FileSystemAssetProvider:
    return FileSystemAssetProvider(REPO_ROOT)


@pytest.mark.parametrize(
    "session_id,group",
    [("qq_c2c_member", False), ("qq_grp_room", True), ("qq_grp_room_member", True)],
)
def test_sticker_capability_only_in_matching_qq_author_note(
    assets: FileSystemAssetProvider, session_id: str, group: bool,
) -> None:
    ctx = ContextOrchestrator(
        budget_config=assets.get_config().pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    card = assets.get_character_card("fujita_kotone")
    state = assets.get_initial_state(card.id, session_id)
    state.rolling_summary = "之前聊到了旅行。"
    audience = GroupContext(
        mode="group", speaker_name="甲", mentioned_names=["乙"], mentioned_bot=True,
    ) if group else None

    def render(sid: str) -> tuple[list[dict[str, str]], str]:
        response = ctx.assemble(
            card=card, state=state.model_copy(update={"session_id": sid}),
            history=[
                TurnMessage(turn_index=0, role="user", content="早安"),
                TurnMessage(turn_index=0, role="assistant", content="[expr:happy]早上好呀"),
            ],
            user_input="你只能发文字吗？qq_grp_room", group_context=audience,
            time_delta=TimeDeltaInfo(
                elapsed_seconds=0, gap_bucket="continuous", local_time_of_day="morning",
            ),
            time_delta_text="早上", execution_path="fast_path", lorebook_hits=[],
            episodic_hits=[], deflect_in_character=False, next_turn_anchor="",
        )
        return response.messages[:-1], response.ephemeral_tail

    prefix, tail = render(session_id)
    note = tail.split("<author_note>")[1].split("</author_note>")[0]
    assert tail.count("启用表情包时") == 1 and "启用表情包时" in note
    assert "按语境" in note and "文字回复后单独发送" in note
    assert "别说自己只能发文字" in note and "别承诺或声称已发图" in note
    assert "表情包标签或附件占位符" in note and "这条台词只发文字" not in note
    for other in ("local", "qq_c2c_member" if group else "qq_grp_room"):
        other_prefix, other_tail = render(other)
        assert prefix == other_prefix
        assert "启用表情包时" not in other_tail
        assert ("这条台词只发文字" in other_tail) is group
