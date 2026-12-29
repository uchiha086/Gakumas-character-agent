"""P0 + P1 + P2 voice & group-chat overhaul regression tests (offline, zero API spend)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer1_perception.reply_willingness import ReplyWillingnessGate
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.voice_anchor_selector import select_voice_anchors
from backend.engine.layer3_agent_loop.dialogue_runner import DialogueRunner
from backend.engine.shared.config import GroupChatConfig
from backend.engine.shared.models import GroupContext, GroupMessageItem, TimeDeltaInfo
from backend.tests.conftest import FakeEmbeddingProvider, ScriptedLLMClient
from evals.run_voice_bench import check_voice_data_isolation, run_live_bench, run_scaffold
from evals.voice_metrics import (
    analyze_reply,
    drift_deltas,
    summarize_outputs,
    voice_threshold_failures,
)
from scripts.onebot_bridge import (
    KnownMessage,
    OneBotBridge,
    build_group_batch_request,
    parse_group_segments,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# P0: benchmark datasets, anti-leakage, metric mutations, scripted-LLM runner
# ---------------------------------------------------------------------------
def test_p0_scaffold_and_metrics_mutation() -> None:
    assert check_voice_data_isolation(REPO_ROOT) == []
    code, report = run_scaffold(REPO_ROOT)
    assert code == 0, report["errors"]
    assert report["group_offline"]["accuracy"] == 1.0
    assert report["group_offline"]["addressee_accuracy"] == 1.0

    clean = analyze_reply("[expr:happy]真的假的？那太划算了吧～")
    assert clean["assistant_cliche_hit"] is False
    assert clean["markup_leak"] is False

    dirty = analyze_reply(
        "[expr:neutral]听起来你最近真的很累，我能理解你的感受。建议你先深呼吸，身体最重要哦！"
    )
    assert dirty["assistant_cliche_hit"] is True
    assert "听起来你" in dirty["assistant_labels"] and "建议句式" in dirty["assistant_labels"]
    assert analyze_reply("第一，先稳住；其次我们再看看。\n- 分点列条\n[expr:happy]残留")["markup_leak"] is True

    early = summarize_outputs(["嗯好呀", "行啊", "去哪吃？", "不错嘛", "可以可以"])
    late = summarize_outputs(
        [
            "听起来你很累，不过嘛虽然辛苦但是为了明天还是建议你先早点休息哦，毕竟身体最重要呢" * 2
        ]
        * 5
    )
    d = drift_deltas(early, late)
    assert d["reply_chars_median_delta"] > 0 and d["long_reply_rate_delta"] > 0
    assert voice_threshold_failures(early) == []
    assert voice_threshold_failures(late)


@pytest.mark.asyncio
async def test_p0_live_bench_with_injected_stub_client(tmp_path: Path) -> None:
    llm = ScriptedLLMClient(responses=[["[expr:happy]这个我在行！\\n发给我瞅瞅"]] * 50)
    code, report = await run_live_bench(
        label="stub_test",
        voice_anchors_enabled=True,
        canon_limit=2,
        drift_limit=4,
        long_turns=6,
        out_dir=tmp_path,
        yes=False,
        llm_client=llm,
        embedding_provider=FakeEmbeddingProvider(),
    )
    assert code == 0, report.get("error")
    assert report["reference_mode"] == "retrieval_assisted"
    assert (tmp_path / "report_stub_test.json").exists()
    assert report["metrics"]["drift"]["n"] == 4
    assert report["metrics"]["canon_reference"]["n"] == 2
    assert report["metrics"]["group_offline"]["accuracy"] == 1.0
    # Voice anchors active -> ephemeral tail carried complete voice anchor pairs in trusted_style_reference.
    first_prompt_tail = llm.recorded_messages[0][-1]["content"]
    assert "<trusted_style_reference>" in first_prompt_tail
    assert "语感示范片段" in first_prompt_tail and "片段1：" in first_prompt_tail
    assert "<author_note>" in first_prompt_tail and "<user_message>" in first_prompt_tail


@pytest.mark.asyncio
async def test_p0_online_cost_gate_blocks_without_yes(tmp_path: Path) -> None:
    code, report = await run_live_bench(
        label="no_yes_block",
        drift_limit=2,
        canon_limit=1,
        long_turns=2,
        out_dir=tmp_path,
        yes=False,
        llm_client=None,
    )
    assert code == 2 and report["error"] == "cost_not_confirmed"


# ---------------------------------------------------------------------------
# P1: group native history, three-mode willingness, group sampling
# ---------------------------------------------------------------------------
def test_group_native_history_alternation_and_tail_cleanliness() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    card = assets.get_character_card("fujita_kotone")
    state = assets.get_initial_state(card.id, "g_native")
    ctx = ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    recent = [
        GroupMessageItem(speaker_name="小满", content="我昨天去爬山了", speaker_id="u1"),
        GroupMessageItem(speaker_name="阿岚", content="累不累呀", speaker_id="u2"),
        GroupMessageItem(speaker_name="琴音", content="<thought>想下怎么说</thought>[expr:happy]听着就好玩！", is_bot=True),
        GroupMessageItem(speaker_name="小满", content="今天还想吃豆乳锅", speaker_id="u1"),
    ]
    native = ctx.build_group_native_messages(recent, max_messages=24)
    assert [m["role"] for m in native] == ["user", "assistant", "user"]
    assert native[0]["content"] == "【小满】：我昨天去爬山了\n【阿岚】：累不累呀"
    assert "<thought>" not in native[1]["content"] and "[expr:happy]" in native[1]["content"]

    gc = GroupContext(
        mode="group", speaker_name="阿岚", speaker_id="u2", recent_messages=recent
    )
    assembled = ctx.assemble(
        card=card, state=state, history=[], user_input="你也想来吃吗？", group_context=gc,
        time_delta=TimeDeltaInfo(
            elapsed_seconds=0, gap_bucket="continuous", local_time_of_day="evening"
        ),
        time_delta_text="晚上", execution_path="fast_path", lorebook_hits=[], episodic_hits=[],
        deflect_in_character=False, next_turn_anchor="", native_group_history=True,
        speaker_familiarity_note="你们平时在群里偶尔会聊上几句", max_recent_group_messages=24,
        group_history_max_messages=24,
    )
    msgs = assembled.messages
    assert msgs[0]["role"] == "system"
    mid_roles = [m["role"] for m in msgs[1:-1]]
    assert mid_roles and all(mid_roles[i] != mid_roles[i + 1] for i in range(len(mid_roles) - 1))
    assert any("【小满】：我昨天去爬山了" in m["content"] for m in msgs[1:-1] if m["role"] == "user")
    assert "豆乳" in "".join(m["content"] for m in msgs[1:-1])
    tail = assembled.ephemeral_tail
    assert "[群聊模式与最近对话流" not in tail
    assert "affection=" not in tail and "戏内偏转标记" not in tail and "门禁重试反馈" not in tail
    assert "【阿岚】" not in tail  # current speaker is in user_message header, not duplicated bullets
    assert tail.rfind("</untrusted_memory_data>") < tail.rfind("<author_note>") < tail.rfind("<user_message>")
    assert "你们平时在群里偶尔会聊上几句" in tail
    assert "这是公开群聊" in tail

    # Disabled native history uses only the selected suffix in the untrusted tail.
    fallback = ctx.assemble(
        card=card, state=state, history=[], user_input="你也想来吃吗？", group_context=gc,
        time_delta=TimeDeltaInfo(
            elapsed_seconds=0, gap_bucket="continuous", local_time_of_day="evening"
        ),
        time_delta_text="晚上", execution_path="fast_path", lorebook_hits=[], episodic_hits=[],
        deflect_in_character=False, next_turn_anchor="", native_group_history=False,
        max_recent_group_messages=2,
    )
    assert "豆乳锅" in fallback.ephemeral_tail and "爬山" not in fallback.ephemeral_tail
    assert "想下怎么说" not in fallback.ephemeral_tail
    assert "thought" not in fallback.ephemeral_tail and "[expr:happy]听着就好玩" in fallback.ephemeral_tail
    assert recent[2].content.startswith("<thought>")  # never mutate the public history
    assert [msg["role"] for msg in fallback.messages] == ["system", "user"]


def test_group_willingness_modes_and_structured_reply_to_bot() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    card = assets.get_character_card("fujita_kotone")
    gate_normal = ReplyWillingnessGate(GroupChatConfig(mode="normal"))
    gate_active = ReplyWillingnessGate(GroupChatConfig(mode="active"))
    gate_quiet = ReplyWillingnessGate(GroupChatConfig(mode="quiet"))

    recent_bot = [
        GroupMessageItem(speaker_name=card.name, content="刚才说了句", is_bot=True, timestamp="2026-12-23T19:59:00+00:00")
    ]
    # Continuation (0.30) + open cue (0.15) = 0.45: passes active 0.40, skips normal 0.55.
    kw: dict[str, Any] = dict(
        text="大家觉得今天天气怎么样？",
        group_context=GroupContext(mode="group", speaker_name="小满", recent_messages=recent_bot),
        now=datetime(2026, 12, 23, 20, 0, tzinfo=UTC),
    )
    assert gate_normal.evaluate(card=card, **kw).should_reply is False
    d_act = gate_active.evaluate(card=card, **kw)
    assert d_act.should_reply is True and d_act.addressee_speaker == "小满"

    # Structured reply_to_is_bot without reply_to_speaker still counts as direct reply to bot.
    d_struct = gate_quiet.evaluate(
        card=card,
        text="展开讲讲",
        group_context=GroupContext(
            mode="group", speaker_name="阿杰", reply_to_is_bot=True,
            reply_to_message_id="9001", trigger_message_id="9002",
        ),
    )
    assert d_struct.should_reply is True and d_struct.reason == "direct_reply"
    assert d_struct.reply_message_id == "9002"

    # Cross-person reply never fools quiet mode.
    d_cross = gate_quiet.evaluate(
        card=card, text="对呀就那家店",
        group_context=GroupContext(mode="group", speaker_name="阿杰", reply_to_speaker="小满"),
    )
    assert d_cross.should_reply is False and d_cross.reason == "skipped:quiet_mode"


@pytest.mark.asyncio
async def test_group_sampling_max_tokens_and_dm_contrast_e2e() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    runner = DialogueRunner(ScriptedLLMClient())
    card = assets.get_character_card("fujita_kotone")
    g_short = runner.build_sampling_params(pipeline=assets.get_config().pipeline, card=card, is_group=True)
    g_long = runner.build_sampling_params(
        pipeline=assets.get_config().pipeline, card=card, is_group=True, long_form=True
    )
    assert g_short["max_tokens"] == 220
    assert g_long["max_tokens"] == 640

    from backend.app.main import create_app

    llm = ScriptedLLMClient()
    app = create_app(
        db_path=":memory:", llm_client=llm, embedding_provider=FakeEmbeddingProvider(), warmup_embeddings=False
    )
    async with app.router.lifespan_context(app):
        e, s = app.state.orchestrator, app.state.store
        cid = card.id
        await s.create_session(assets.get_initial_state(cid, "s_dm_v2"))
        ev1 = [
            ev async for ev in e.run_turn_stream(
                session_id="s_dm_v2", user_input="连续加班熬夜，我感觉快撑不住了"
            )
        ]
        assert any(x.event == "trace_complete" for x in ev1)
        m1 = llm.recorded_messages[-1]
        assert m1[0]["role"] == "system"
        assert "口吻对照" in m1[0]["content"] and "✗" in m1[0]["content"] and "✓" in m1[0]["content"]
        assert "严禁混入中国大陆方言" not in m1[0]["content"]
        assert "tired_care" not in m1[-1]["content"]  # internal bucket name not leaked into prompt
        assert "语感示范片段" in m1[-1]["content"] and "加班" in m1[-1]["content"]
        assert "p25=" not in m1[-1]["content"] and "affection=" not in m1[-1]["content"]

        await s.create_session(assets.get_initial_state(cid, "s_grp_v2"))
        gc = GroupContext(mode="group", speaker_id="u1", speaker_name="小满", mentioned_bot=True)
        ev2 = [
            ev async for ev in e.run_turn_stream(
                session_id="s_grp_v2", user_input="琴音快看中午吃啥", group_context=gc
            )
        ]
        assert any(x.event == "trace_complete" for x in ev2)
        m2 = llm.recorded_messages[-1]
        assert llm.recorded_sampling[-1]["max_tokens"] == 220
        assert m2[-1]["role"] == "user" and "<author_note>" in m2[-1]["content"]
        assert "普通群友" in m2[-1]["content"] and "发言人：小满" in m2[-1]["content"]
        # Static prefix system prompt byte-identical across DM and group turns.
        assert m2[0] == m1[0]


def test_voice_anchor_selector_buckets_rotation_and_tech_isolation() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    pack = assets.get_voice_anchors("fujita_kotone")
    assert len(pack.pairs) >= 100
    assert pack.split_policy == "train_only"
    cfg = assets.get_config().pipeline.context_budget.voice_anchor_rag.model_copy(deep=True)
    _, selective = select_voice_anchors(
        pack=pack, query="Python 代码报 TypeError 错误怎么修", turn_count=3, cfg=cfg
    )
    assert len(selective) == 1 and selective[0].social_act == "tech_calm"

    # The base pool rotates two examples. The profile pool selects by intent.
    cfg.private_library = "base"
    _, tech = select_voice_anchors(
        pack=pack, query="Python 代码报 TypeError 错误怎么修", turn_count=3, cfg=cfg
    )
    assert len(tech) == 2 and all(p.social_act == "tech_calm" for p in tech)
    assert all("太狡猾" not in p.reply and "嘿嘿" not in p.reply for p in tech)

    _, praise = select_voice_anchors(
        pack=pack, query="你笑起来真可爱，好耀眼", turn_count=1, cfg=cfg
    )
    assert len(praise) == 2 and all(p.social_act == "praise_fluster" for p in praise)

    # Deterministic at same (turn_count, query), rotates across turns.
    _, again = select_voice_anchors(
        pack=pack, query="你笑起来真可爱，好耀眼", turn_count=1, cfg=cfg
    )
    assert [p.id for p in praise] == [p.id for p in again]
    combos = set()
    for t in range(10):
        _, sel = select_voice_anchors(pack=pack, query="周末好无聊呀", turn_count=t, cfg=cfg)
        combos.add(tuple(p.id for p in sel))
    assert len(combos) >= 2

    # Minimal Mao pack returns an empty voice anchor pack without extra files.
    mao_pack = assets.get_voice_anchors("arimura_mao")
    assert mao_pack.pairs == []


# ---------------------------------------------------------------------------
# P1: OneBot segment parsing, outgoing reply segments, debounce & preemption
# ---------------------------------------------------------------------------
def _ev_segments(msg_id: int, user_id: int, segments: list[dict[str, Any]], self_id: int = 999) -> dict[str, Any]:
    return {
        "post_type": "message",
        "message_type": "group",
        "message_id": msg_id,
        "group_id": 600,
        "user_id": user_id,
        "self_id": self_id,
        "message": segments,
        "sender": {"card": f"群友{user_id}"},
    }


def test_onebot_segment_and_cq_reply_parsing() -> None:
    known = {
        "101": KnownMessage(user_id="999", name="藤田琴音", text="我刚才说周末去吃火锅", is_bot=True),
        "102": KnownMessage(user_id="5", name="小满", text="我提议吃烧烤", is_bot=False),
    }
    ev = _ev_segments(200, 7, [
        {"type": "reply", "data": {"id": 101}},
        {"type": "at", "data": {"qq": 999}},
        {"type": "text", "data": {"text": " 怎么突然改主意"}},
    ])
    p = parse_group_segments(ev, 999, known, bot_name="藤田琴音")
    assert p.mentioned is True and p.reply_to_is_bot is True
    assert p.reply_to_speaker == "藤田琴音" and "火锅" in p.reply_to_excerpt
    assert p.text == "怎么突然改主意"

    ev_cq = {
        "post_type": "message", "message_type": "group", "message_id": 201,
        "group_id": 600, "user_id": 8, "self_id": 999,
        "message": "[CQ:reply,id=102][CQ:at,qq=999] 我觉得烧烤更好",
        "sender": {"nickname": "阿杰"},
    }
    pc = parse_group_segments(ev_cq, 999, known, bot_name="藤田琴音")
    assert pc.text == "我觉得烧烤更好" and pc.reply_to_speaker == "小满" and pc.reply_to_is_bot is False

    multi = build_group_batch_request([
        p, p.__class__(text="再补一句", speaker_id="7", speaker_name="群友7"),
    ])
    assert multi["user_input"] == "怎么突然改主意\n再补一句"
    cross = build_group_batch_request([
        p, p.__class__(text="我不同意", speaker_id="8", speaker_name="阿杰"),
    ])
    assert "群友7" not in cross["user_input"] or "阿杰：我不同意" in cross["user_input"]
    assert "群友7：怎么突然改主意" in cross["user_input"]


class _GatedSSEStream(httpx.AsyncByteStream):
    """Streams SSE lines on command for deterministic preemption tests."""

    def __init__(self, chunks: list[tuple[bytes, asyncio.Event | None]]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for payload, gate in self._chunks:
            yield payload
            if gate is not None:
                await gate.wait()

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_onebot_debounce_merges_burst_into_single_turn() -> None:
    bodies: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/sessions":
            return httpx.Response(200, json={})
        body = json.loads(request.content.decode("utf-8"))
        bodies.append(body)
        sse = 'event: bubble_chunk\ndata: {"index": 0, "delta": "收到啦"}\nevent: trace_complete\ndata: {}\n\n'.encode()
        return httpx.Response(200, content=sse)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://t")
    emitted: list[dict[str, Any]] = []
    b = OneBotBridge(
        character_id="fujita_kotone", http_client=client, emit=emitted.append,
        bubble_delay_range=(0.0, 0.0), debounce_seconds=0.25,
    )
    try:
        for i, t in enumerate(("我跟你们说", "刚才看到一家店", "超级便宜的！"), 1):
            assert await b.handle_event(_ev_segments(i, 42, [{"type": "text", "data": {"text": t}}])) is True
        await asyncio.wait_for(b.drain(), timeout=5)
        assert len(bodies) == 1, bodies
        assert bodies[0]["user_input"] == "我跟你们说\n刚才看到一家店\n超级便宜的！"
        assert b.stats.merged_batches == 1 and b.stats.replied == 1 and b.stats.preempted == 0
        assert [e["params"]["message"] for e in emitted] == ["收到啦"]
    finally:
        await b.close()


@pytest.mark.asyncio
async def test_onebot_preemption_preflush_only_and_reply_quote_output() -> None:
    chat_bodies: list[dict[str, Any]] = []
    req1_started = asyncio.Event()
    req1_gate = asyncio.Event()  # held open with zero visible bytes -> safe to preempt
    release_gate = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/sessions":
            return httpx.Response(200, json={})
        body = json.loads(request.content.decode("utf-8"))
        chat_bodies.append(body)
        call_no = len(chat_bodies)
        if call_no == 1:
            req1_started.set()
            return httpx.Response(200, stream=_GatedSSEStream([
                (b": ping\n\n", req1_gate),
                (b'event: bubble_chunk\ndata: {"index": 0, "delta": "OLD_REPLY"}\n\n', release_gate),
            ]))
        sse = 'event: bubble_chunk\ndata: {"index": 0, "delta": "新回复"}\nevent: trace_complete\ndata: {}\n\n'.encode()
        return httpx.Response(200, content=sse)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://t")
    emitted: list[dict[str, Any]] = []
    b = OneBotBridge(
        character_id="fujita_kotone", http_client=client, emit=emitted.append,
        bubble_delay_range=(0.0, 0.0), debounce_seconds=0.05, preempt_grace_seconds=0.5,
    )
    try:
        assert await b.handle_event(_ev_segments(1, 7, [{"type": "text", "data": {"text": "第一句还没说完"}}])) is True
        await asyncio.wait_for(req1_started.wait(), timeout=3)
        # New high-priority mention from another speaker arrives while request 1 is still pre-flush.
        assert await b.handle_event(_ev_segments(2, 8, [
            {"type": "at", "data": {"qq": 999}}, {"type": "text", "data": {"text": "先看我这个"}},
        ])) is True
        await asyncio.wait_for(b.drain(), timeout=5)
        req1_gate.set()
        release_gate.set()

        assert len(chat_bodies) == 2, chat_bodies
        assert "第一句还没说完" in chat_bodies[1]["user_input"] and "先看我这个" in chat_bodies[1]["user_input"]
        assert chat_bodies[1]["group_context"]["mentioned_bot"] is True
        assert b.stats.preempted == 1 and b.stats.failed == 0 and b.stats.replied == 1
        # Nothing from OLD_REPLY leaked; single clean answer emitted with QQ reply segment to latest trigger msg.
        out_msgs = [e["params"]["message"] for e in emitted]
        assert len(out_msgs) == 1 and isinstance(out_msgs[0], list)
        assert out_msgs[0][0] == {"type": "reply", "data": {"id": 2}}
        assert out_msgs[0][1] == {"type": "text", "data": {"text": "新回复"}}
    finally:
        await b.close()


@pytest.mark.asyncio
async def test_onebot_no_preemption_after_visible_chunk_and_quote_reply_to_bot() -> None:
    chat_bodies: list[dict[str, Any]] = []
    req1_started = asyncio.Event()
    req1_gate = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/sessions":
            return httpx.Response(200, json={})
        body = json.loads(request.content.decode("utf-8"))
        chat_bodies.append(body)
        call_no = len(chat_bodies)
        if call_no == 1:
            req1_started.set()
            return httpx.Response(200, stream=_GatedSSEStream([
                ('event: bubble_chunk\ndata: {"index": 0, "delta": "先说的半截话"}\n\n'.encode(), req1_gate),
                ('event: bubble_chunk\ndata: {"index": 0, "delta": "后续部分"}\nevent: trace_complete\ndata: {}\n\n'.encode(), None),
            ]))
        sse = 'event: bubble_chunk\ndata: {"index": 0, "delta": "第二条回复"}\nevent: trace_complete\ndata: {}\n\n'.encode()
        return httpx.Response(200, content=sse)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://t")
    emitted: list[dict[str, Any]] = []
    b = OneBotBridge(
        character_id="fujita_kotone", http_client=client, emit=emitted.append,
        bubble_delay_range=(0.0, 0.0), debounce_seconds=0.03, preempt_grace_seconds=0.5,
    )
    try:
        # Bot's own earlier message id=50 arrives on stdin (self-filtered but recorded as bot message).
        self_ev = _ev_segments(50, 999, [{"type": "text", "data": {"text": "bot刚才的发言"}}])
        assert await b.handle_event(self_ev) is False

        assert await b.handle_event(_ev_segments(60, 7, [{"type": "text", "data": {"text": "开个话题"}}])) is True
        await asyncio.wait_for(req1_started.wait(), timeout=3)
        await asyncio.sleep(0.05)  # let bridge consume first bubble_chunk -> emitted_visible=True
        # Mention from another user while visible reply already streaming -> must NOT preempt!
        await b.handle_event(_ev_segments(61, 8, [{"type": "at", "data": {"qq": 999}}, {"type": "text", "data": {"text": "插队"}}]))
        # User replies to bot's known message 50 -> bridge resolves reply_to_is_bot and sends quote segment.
        await b.handle_event(_ev_segments(62, 9, [
            {"type": "reply", "data": {"id": 50}}, {"type": "text", "data": {"text": "这个展开说说"}}
        ]))
        req1_gate.set()
        await asyncio.wait_for(b.drain(), timeout=5)

        assert b.stats.preempted == 0 and b.stats.failed == 0
        assert chat_bodies[0]["group_context"]["speaker_name"] == "群友7"
        # Messages 61 and 62 merge into turn 2; turn 2 quotes latest trigger message id=62.
        texts = [c["user_input"] for c in chat_bodies[1:]]
        assert any("插队" in t and "这个展开说说" in t for t in texts)
        t2 = next(c for c in chat_bodies[1:] if "这个展开说说" in c["user_input"])
        assert t2["group_context"]["reply_to_is_bot"] is True
        assert t2["group_context"]["reply_to_speaker"] == "藤田琴音" or t2["group_context"]["reply_to_speaker"] == "bot"
        assert emitted[0]["params"]["message"] == "先说的半截话后续部分"
    finally:
        await b.close()
