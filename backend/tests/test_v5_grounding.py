"""Offline V5 replays. Inputs are synthetic reproductions, never QQ identifiers."""
from __future__ import annotations

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.message_content import (
    ImageRef,
    ParsedQQMessage,
    attachment_evidence,
    format_model_user_input,
)
from backend.app.main import create_app
from backend.engine.layer1_perception.conversation import IntentMatcher, perceive
from backend.engine.layer2_context_rag.grounding import decide
from backend.engine.layer4_post_gate.conversation import fold_replies
from backend.engine.layer4_post_gate.evidence_gate import (
    build_evidence_ledger,
    grounding_violations,
)
from backend.engine.shared.models import (
    ConversationState,
    GroupContext,
    GroupImageItem,
    GroupMessageItem,
    ImageEvidence,
    TurnMessage,
)
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient

CAPTION = "玩偶\n- 头发：浅色\n- 衣服：橙色\n[联网检索参考]《闪耀色彩》的仓本千奈[/联网检索参考]"


def image_message() -> str:
    return format_model_user_input(
        ParsedQQMessage(text="这是谁", images=[ImageRef("", "quote")]), [CAPTION]
    )


def test_one_attachment_with_bullets_and_research() -> None:
    ledger = build_evidence_ledger(image_message())
    assert len(ledger.image_ids) == 1 and ledger.image_research_used
    assert not ledger.has_web_research
    assert "橙色" in ledger.image_descriptions[0] and "闪耀" not in ledger.image_descriptions[0]


@pytest.mark.asyncio
async def test_image_then_hint_then_invitation() -> None:
    llm = ScriptedLLMClient(responses=[
        ["[expr:neutral]这是《闪耀色彩》的仓本千奈。"],
        ["[expr:neutral]这肯定就是仓本千奈。"],
        ["[expr:happy]千奈挺可爱的。"],
        ["[expr:neutral]我家小得转个身都费劲。"],
    ])
    app = create_app(db_path=":memory:", llm_client=llm, embedding_provider=FakeEmbeddingProvider())
    async with app.router.lifespan_context(app):
        store, engine = app.state.store, app.state.orchestrator
        await store.create_session(app.state.assets.get_initial_state("fujita_kotone", "v5"))
        group = GroupContext(mode="group", group_scope="room", speaker_id="u", speaker_name="a", force_reply=True)
        for i, q in enumerate([image_message(), "提醒一下这是你同学", "你喜欢千奈吗", "下次你能不能带她去你家玩"]):
            group.recent_images = [
                GroupImageItem(image_id="old", caption=CAPTION, origin="adjacent", speaker_id="u")
            ] if i in {1, 2} else []
            events = [e async for e in engine.run_turn_stream(session_id="v5", user_input=q, group_context=group)]
            await engine.async_queue.drain_session("v5")
            group.recent_messages.append(GroupMessageItem(speaker_id="u", speaker_name="a", content=q))
            if i == 0:
                assert any(e.event == "message_replace" for e in events)
                assert "闪耀色彩" not in "".join(e.data["delta"] for e in events if e.event == "token")
        traces = sorted(await store.get_traces("v5", limit=4), key=lambda t: t.turn_index)
        first, hint, switched, invite = traces
        assert switched.group_context and not switched.group_context.recent_images
        assert not switched.image_research_used
        status = first.rag_retrieval.retrieval_status
        assert status["world"]["searched"] and not status["lorebook"]["searched"]
        assert status["conversation"]["conflicts"] and not first.injected_canon_ids
        assert "学园偶像大师" in first.ephemeral_tail.split("<trusted_canon_context>")[1].split("</")[0]
        assert "闪耀色彩" not in first.ephemeral_tail
        assert "闪耀色彩" not in (await store.get_messages("v5", from_turn=0))[0].content
        assert first.post_gate.evidence_gate_triggered and hint.post_gate.evidence_gate_triggered
        assert hint.rag_retrieval.retrieval_status["conversation"]["mode"] == "recheck"
        assert hint.image_research_available and not hint.image_ids
        assert hint.image_research_drop_reason == "conflict"
        assert not hint.image_research_delivered and not hint.image_research_used
        assert "image_research" not in hint.evidence_sources and "image_research_used=false" in hint.ephemeral_tail
        assert invite.rag_retrieval.retrieval_status["conversation"]["focus"] == ["仓本千奈"]
        assert "邀请" in invite.ephemeral_tail and invite.post_gate.evidence_gate_triggered
        assert "转个身" not in invite.output_bubbles[0].text
        assert len({t.system_prompt_hash for t in traces}) == 1


@pytest.fixture(scope="module")
def assets() -> FileSystemAssetProvider:
    return FileSystemAssetProvider(REPO_ROOT)


def test_real_attachment_boundaries_and_unreadable() -> None:
    parsed = ParsedQQMessage(images=[ImageRef("unused", "current"), ImageRef("unused", "quote")])
    attachments = attachment_evidence(parsed, [CAPTION + "\n- 图3：噪声", ""])
    ledger = build_evidence_ledger("裁剪后的文字", attachments=attachments)
    assert len(ledger.image_ids) == 2 and ledger.has_quote
    assert ledger.images[1].visual == "" and ledger.image_research_used and not ledger.has_web_research
    assert not build_evidence_ledger(image_message(), attachments=[]).has_image


def test_references_across_speakers_and_topic_changes(assets: FileSystemAssetProvider) -> None:
    cfg = assets.get_config()
    group = GroupContext(mode="group", speaker_id="a", recent_messages=[
        GroupMessageItem(speaker_name="甲", speaker_id="a", content="你喜欢千奈吗"),
        GroupMessageItem(speaker_name="甲", speaker_id="a", content="那她平时喜欢干什么？"),
        GroupMessageItem(speaker_name="乙", speaker_id="b", content="咲季呢？"),
    ])

    def focus() -> ConversationState:
        return perceive("下次带她来玩吧", [], group, cfg.pipeline.conversation, cfg.gates,
                        people=assets.get_world_canon().entities)

    assert focus().focus == ["仓本千奈"]
    group.speaker_id = "c"
    assert not focus().focus
    group.speaker_id = "a"
    group.recent_messages.append(GroupMessageItem(speaker_name="甲", speaker_id="a", content="换个话题"))
    assert not focus().focus
    group.recent_messages.append(GroupMessageItem(speaker_name="甲", speaker_id="a", content="千奈和咲季呢"))
    assert focus().ambiguous and not focus().focus
    group.reply_to_excerpt = "咲季呢？"
    assert focus().focus == ["花海咲季"]
    group.reply_to_is_bot = True
    assert not focus().focus


@pytest.mark.asyncio
async def test_semantic_intent_and_abstention(assets: FileSystemAssetProvider) -> None:
    cfg = assets.get_config().pipeline.conversation.model_copy(update={
        "semantic_examples": {"correction": ["提示"], "independent": ["天气"]},
    })
    matcher = IntentMatcher()
    embed = FakeEmbeddingProvider({"提示": [1., 0.], "漏看": [1., 0.], "天气": [0., 1.], "不清": [0.7, 0.7]})
    assert (await matcher.match("你漏看了一处", cfg, embed))[0] == "correction"
    assert not (await matcher.match("不清楚", cfg, embed))[0]
    assert embed.doc_calls == 1


def test_distinguish_identity_and_source_claims(assets: FileSystemAssetProvider) -> None:
    cfg = assets.get_config()
    state = ConversationState()
    ledger = build_evidence_ledger(image_message())
    ledger.decision = decide(state, ledger, assets.get_world_canon(), cfg.gates, question="这是谁")

    def check(text: str) -> list[str]:
        return grounding_violations(text, ledger, state, cfg.gates, "")

    assert "work_conflict" in check("千奈来自闪耀色彩。")
    assert not check("千奈不是《闪耀色彩》里的，她是《学园偶像大师》的角色。")
    assert not check("千奈就是《学园偶像大师》里的呀。")
    assert not check("这个玩偶有点像千奈。")
    assert not check("这是千奈吗？")
    assert "identity_unverified" in check("这只就是千奈。")
    outside = build_evidence_ledger("", attachments=[ImageEvidence(visual="玩偶", research="候选，未实际联网")])
    outside.decision = decide(state, outside, assets.get_world_canon(), cfg.gates, question="这是谁")
    assert "model_guess" in outside.decision.sources
    assert grounding_violations("这是《某作品》里的某某。", outside, state, cfg.gates, "")
    assert not grounding_violations("这是个玩偶。", outside, state, cfg.gates, "")


def test_hedges_and_unresolved_question_are_scoped(assets: FileSystemAssetProvider) -> None:
    cfg = assets.get_config()
    state = ConversationState(followup=True)
    rows = [TurnMessage(role="assistant", content=text, turn_index=i)
            for i, text in enumerate(["我不敢打包票。", "这个我也不确定。"], 1)]
    fold_replies(state, rows, "default", [], cfg.pipeline.conversation, cfg.gates)
    assert state.pending and state.repeated_hedge
    other = ConversationState(followup=True)
    fold_replies(other, rows, "someone", [], cfg.pipeline.conversation, cfg.gates)
    assert not other.pending and not other.repeated_hedge
