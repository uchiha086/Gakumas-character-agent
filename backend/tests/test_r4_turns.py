"""R4 regressions for media, knowledge gaps and same-room attribution."""
from __future__ import annotations

import base64
import io

import pytest
from backend.adapters.qq_bot.vision_caption import _image_to_jpeg_b64_data_url
from backend.engine.layer2_context_rag.turn_planning import public_question
from backend.engine.layer2_context_rag.web_retriever import should_auto_knowledge_lookup
from backend.engine.layer4_post_gate.research_followup import corrected_reply, followup_issue
from backend.engine.shared.models import (
    EvidenceLedger,
    ImageEvidence,
    ResearchBrief,
    RetrievalPlan,
    SearchHit,
    TopicContext,
)
from backend.tests.test_group_reactions import cfg, classify, line, room
from backend.tests.test_research_followup import assets, run, setup_case
from PIL import Image


@pytest.mark.parametrize("fmt", ["BMP", "TIFF", "ICO", "AVIF", "HEIF"])
def test_real_raster_conversion(fmt: str) -> None:
    if fmt == "HEIF":
        __import__("pillow_heif").register_heif_opener()
    if fmt == "AVIF" and "AVIF" not in Image.registered_extensions().values():
        __import__("pillow_avif")
    raw = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(raw, format=fmt)
    data = _image_to_jpeg_b64_data_url(raw.getvalue())
    with Image.open(io.BytesIO(base64.b64decode(data.split(",")[1]))) as decoded:
        assert decoded.format == "JPEG" and decoded.width == 32


def test_pixel_limit_before_conversion() -> None:
    raw = io.BytesIO()
    Image.new("RGB", (32, 32)).save(raw, format="BMP")
    with pytest.raises(ValueError, match="pixels"):
        _image_to_jpeg_b64_data_url(raw.getvalue(), max_pixels=100)


@pytest.mark.parametrize("text", ["什么是弱男", "什么叫做破防", "破防啥意思", "何为量子纠缠", "推し活是什么意思"])
def test_unknown_public_definition(text: str) -> None:
    assert should_auto_knowledge_lookup(text, cfg, [], None)[:2] == ("knowledge_gap", text)


def test_semantic_gap_never_forwards_proposed_query() -> None:
    plan = RetrievalPlan(intent="chat", confidence="medium", knowledge_gap=True, query="私下聊天和密码")
    for text in ("帮忙解释拉格朗日点", "黑洞吸积盘的成因"):
        assert public_question(text, TopicContext(), plan, room(), cfg) == (text, "public_info")
    for text in ("我的号码是多少", "什么是群友的私聊", "我叫什么", "昨天我说过什么"):
        assert public_question(text, TopicContext(), plan, room(), cfg)[1] == "private"


def test_partial_self_echo_not_a_knowledge_request() -> None:
    text = "弱男行为……到底是什么行为啊"
    ctx = room(line(text + "，你光丢个词我评价不了。"))
    assert classify(text, ctx) == "self_echo"
    assert classify(text + "，什么意思", ctx) != "self_echo"
    assert classify("到底是什么", ctx) != "self_echo"
    assert classify(text, room(line(text + "，你光丢个词我评价不了。"), line(text, "a"))) != "self_echo"


@pytest.mark.asyncio
async def test_image_error_and_followup() -> None:
    app, provider = setup_case("图片根本没传过来。", "可能是你漏发了。")
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        first = await run(app, "这是谁", attachments=[ImageEvidence(origin="quote", research_status="unreadable:format")])
        second = await run(app, "为啥加载不出来")
        assert first["final_output"] != second["final_output"]
        for tr in (first, second):
            assert "格式" in tr["final_output"] and "漏发" not in tr["final_output"]
        provider.research_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_public_term_lookup_without_opt_in() -> None:
    app, provider = setup_case("我猜是胆小的人。")
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        trace = await run(app, "什么是弱男")
        assert 1 <= provider.research_text.call_count <= 2
        assert all(c.args[0] == "什么是弱男" for c in provider.research_text.call_args_list)
        assert "我猜" not in trace["final_output"]


@pytest.mark.asyncio
async def test_reject_off_topic_then_deliver_sourced_answer_and_bind_usage() -> None:
    app, provider = setup_case("这个词在这里是个玩笑。", "这得看双方熟不熟。")
    provider.research_text.side_effect = [
        ResearchBrief(searched=True, summary="今天天气不错。", sources=[
            SearchHit(title="天气", url="https://example.org/weather", snippet="晴")]),
        ResearchBrief(searched=True, summary="青柠梗是用作调侃的虚构测试词。", sources=[
            SearchHit(title="青柠梗", url="https://example.org/meaning", snippet="合成释义")]),
    ]
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        first = await run(app, "什么是青柠梗")
        audit = first["rag_retrieval"]["retrieval_status"]["research"]
        assert [r["quality"] for r in audit["rounds"]] == ["off_topic", "sourced"]
        assert audit["delivered"] and "合成释义" not in first["final_output"]
        assert "虚构测试词" in first["ephemeral_tail"] and "今天天气不错" not in first["ephemeral_tail"]
        second = await run(app, "那这个词是骂人的吗")
        assert second["rag_retrieval"]["retrieval_status"]["research"]["followup"] == "term_usage"
        assert provider.research_text.call_count == 2


@pytest.mark.asyncio
async def test_no_search_for_partial_echo_or_explicit_opt_out() -> None:
    app, provider = setup_case("我猜是在说弱鸡吧。", "我不确定。")
    async with app.router.lifespan_context(app):
        await app.state.store.create_session(assets.get_initial_state("fujita_kotone", "case"))
        sentence = "弱男行为……到底是什么行为啊"
        tr = await run(app, sentence, group=room(line(sentence + "，你光丢个词我评价不了。"), force_reply=True))
        assert "弱鸡" not in tr["final_output"]
        await run(app, "别搜，什么是弱男")
        provider.research_text.assert_not_awaited()


def test_ab_drafts_keep_good_question_and_acknowledge_self_quote() -> None:
    ledger = EvidenceLedger()
    rules = cfg.gates
    answer = "小蓝又怎么了？\n先说说她都干了些什么呀，光丢一句“迷惑行为”来，我可没法接话！"
    assert followup_issue(answer, "member_review", ledger, rules)
    assert corrected_reply("member_review", ledger, answer, rules) == "小蓝又怎么了？"
    assert not followup_issue("这回又怎么啦？", "member_review", ledger, rules)
    quote = "这回又是哪门子比赛呀"
    assert classify(quote, room(line(quote + "，先让我猜猜看。"))) == "self_echo"
    assert followup_issue("诶——？我什么时候提过比赛了？", "self_echo", ledger, rules)
    assert not followup_issue("你怎么把我刚才的原话还给我了！", "self_echo", ledger, rules)
    assert classify("小蓝说他见到偶像紧张到手抖", room()) == "reported_reaction"
    assert classify("小蓝说他见到偶像紧张到手抖，该怎么办", room()) != "reported_reaction"
