"""Independent baseline acceptance regressions for the group-chat experience overhaul.

Synthetic, offline tests only: real production functions, real config/character pack,
no network, no paid model, no user data.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.bridge_delivery import guard_reply
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.formatter import sanitize_for_qq
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.shared.models import Lorebook, StreamEvent, TimeDeltaInfo

REPO_ROOT = Path(__file__).resolve().parents[2]
FALLBACK = "这条只回文字，没附图哦。"


class _FakeQueue:
    def add_event_listener(self, callback: Callable[[Any], None]) -> None:
        return None

    async def drain_session(self, session_id: str, timeout: float = 0.0) -> None:
        return None


class _Turns:
    def __init__(self, reply: str = "好呀，我在听呢。") -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []
        self.async_queue = _FakeQueue()

    async def run_turn_stream(self, **kwargs: Any) -> AsyncIterator[StreamEvent]:
        self.calls.append(kwargs)
        yield StreamEvent(event="token", data={"delta": self.reply})


class _Sender:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> str:
        self.sent.append(text)
        return f"sim-{msg.msg_id}-{msg_seq}"


def _group_msg(
    msg_id: str,
    text: str,
    *,
    mentioned: bool = False,
    sender_name: str = "小夜",
) -> QQIncomingMessage:
    return QQIncomingMessage(
        channel_type="group",
        msg_id=msg_id,
        content=text,
        group_openid="g_acceptance",
        member_openid="u_acceptance",
        sender_name=sender_name,
        mentioned=mentioned,
        attachments=[],
    )


async def _new_bridge(
    tmp_path: Path,
    turns: _Turns,
    rng: Callable[[], float],
) -> tuple[QQBotBridge, SQLiteSessionStore, _Sender]:
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    sender = _Sender()
    bridge = QQBotBridge(
        config=QQBotConfig(
            bindings_file="",
            aliases_file="",
            runtime_settings_file="",
            sticker_dir=str(tmp_path / "stickers"),
            vision_enabled=False,
            group_session_scope="per_user",
            random_reply_enabled=True,
        ),
        assets=FileSystemAssetProvider(REPO_ROOT),
        store=store,
        orchestrator=turns,  # type: ignore[arg-type]
        sender=sender,
        rng=rng,
    )
    bridge.stickers.roll = lambda: 0.9999
    return bridge, store, sender


def _tagged(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, flags=re.DOTALL)
    assert match, f"missing <{tag}> in prompt"
    return match.group(1)


# --- Symptom 1: QQ final message leaks expression tags or line-leading speaker names ---


def test_sanitize_for_qq_strips_cute_and_happy_tags_but_keeps_text() -> None:
    cleaned = sanitize_for_qq("[cute] 嘿嘿，[happy] 今天也一起加油吧！")
    assert "[cute]" not in cleaned and "[happy]" not in cleaned
    assert "嘿嘿" in cleaned and "今天也一起加油吧" in cleaned


def test_sanitize_for_qq_keeps_ordinary_brackets_and_emoji() -> None:
    normal = "[套餐A] 这个挺划算的，[注意事项] 看清楚日期。😊"
    assert sanitize_for_qq(normal) == normal


@pytest.mark.asyncio
async def test_delivered_qq_message_hides_tags_and_leading_speaker_names(tmp_path: Path) -> None:
    reply = (
        "[小夜] 早上好呀[cute]\n"
        "[注意事项] 这个方案挺划算的，[套餐A] 也挺好[happy]😊"
    )
    turns = _Turns(reply)
    bridge, store, sender = await _new_bridge(tmp_path, turns, lambda: 0.0)
    try:
        await bridge.handle_incoming(_group_msg("m1", "琴音早上好", mentioned=True))
        await bridge.drain_all()
    finally:
        await bridge.shutdown()
        await store.close()
    assert len(sender.sent) == 1
    text = sender.sent[0]
    assert "[cute]" not in text and "[happy]" not in text
    assert "小夜" not in text
    assert "早上好呀" in text and "这个方案挺划算的" in text
    assert "[注意事项]" in text and "[套餐A]" in text and "😊" in text


# --- Symptom 2: unaddressed "don't reply" must silence before sampling ---


@pytest.mark.asyncio
@pytest.mark.parametrize("line", ["别回了", "先别回复了", "别回复了", "先别回我了"])
async def test_unaddressed_stop_request_silences_before_sampling(tmp_path: Path, line: str) -> None:
    rolls: list[float] = []

    def rng() -> float:
        rolls.append(0.0)
        return 0.0

    turns = _Turns()
    bridge, store, sender = await _new_bridge(tmp_path, turns, rng)
    try:
        await bridge.handle_incoming(_group_msg("stop", line, mentioned=False))
        await bridge.drain_all()
        audit = bridge.social.snapshot()[-1]
        after = dict(bridge._participation.stats)
    finally:
        await bridge.shutdown()
        await store.close()
    assert not audit["selected"] and audit["status"] == "skipped"
    assert not turns.calls and not sender.sent
    assert rolls == []
    assert not any(
        key.startswith(("seen_", "sampled_out")) or key == "candidates" for key in after
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "line",
    ["别不回我", "别不回复我", "不要不理我", "我没说别回复啊"],
)
async def test_negated_stop_request_still_reaches_sampling(tmp_path: Path, line: str) -> None:
    rolls: list[float] = []

    def rng() -> float:
        rolls.append(0.0)
        return 0.0

    turns = _Turns()
    bridge, store, sender = await _new_bridge(tmp_path, turns, rng)
    try:
        await bridge.handle_incoming(_group_msg("neg", line, mentioned=False))
        await bridge.drain_all()
        audit = bridge.social.snapshot()[-1]
    finally:
        await bridge.shutdown()
        await store.close()
    assert audit["selected"] and audit["status"] == "sent"
    assert len(rolls) == 1
    assert len(turns.calls) == 1 and len(sender.sent) == 1


# --- Symptom 3: Kotone nickname / first Solo recall work title, no invented lyrics ---


@pytest.mark.parametrize(
    "query",
    [
        "世界第一可爱",
        "世界第一可爱的歌是哪首",
        "你首支Solo是什么",
        "琴音本人首支Solo是哪首",
    ],
)
def test_kotone_nickname_and_first_solo_recall_own_work(query: str) -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    lorebook = Lorebook.model_validate(
        json.loads(
            (REPO_ROOT / "characters/fujita_kotone/lorebook.json").read_text(encoding="utf-8")
        )
    )
    state = assets.get_initial_state("fujita_kotone", "s_accept_song")
    retriever = LorebookRetriever(cfg.pipeline.context_budget.lorebook)
    hits = retriever.retrieve(lorebook=lorebook, state=state, query=query)
    recalled = "\n".join(f"{hit.title}\n{hit.content}" for hit in hits)
    assert hits, query
    assert "世界一可愛い私" in recalled, (query, [hit.title for hit in hits])


def test_lyric_request_recalls_own_song_and_forbids_invented_lyrics() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    card = assets.get_character_card("fujita_kotone")
    state = assets.get_initial_state("fujita_kotone", "s_accept_lyric")
    lorebook = Lorebook.model_validate(
        json.loads(
            (REPO_ROOT / "characters/fujita_kotone/lorebook.json").read_text(encoding="utf-8")
        )
    )
    retriever = LorebookRetriever(cfg.pipeline.context_budget.lorebook)
    orchestrator = ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    for query in (
        "世界第一可爱这首歌的歌词是什么，唱两句来听听",
        "你的首支Solo是什么歌，唱两句歌词来听听",
    ):
        hits = retriever.retrieve(lorebook=lorebook, state=state, query=query)
        prompt = orchestrator.assemble(
            card=card,
            state=state,
            history=[],
            user_input=query,
            time_delta=TimeDeltaInfo(elapsed_seconds=0),
            time_delta_text="夜晚",
            execution_path="fast_path",
            lorebook_hits=hits,
            episodic_hits=[],
            deflect_in_character=False,
            next_turn_anchor="",
        )
        trusted = _tagged(prompt.ephemeral_tail, "trusted_canon_context")
        note = _tagged(prompt.ephemeral_tail, "author_note")
        system_text = "\n".join(
            str(message.get("content", ""))
            for message in prompt.messages
            if message.get("role") == "system"
        )
        assert "世界一可愛い私" in trusted, (query, [hit.title for hit in hits])
        guard_text = "\n".join((system_text, trusted, note))
        assert "歌词" in guard_text, query
        assert re.search(
            r"(?:不|别|勿|不要|不能|不可|禁止|没有)[^。\n]{0,24}歌词|"
            r"歌词[^。\n]{0,24}(?:不|别|勿|不要|不能|不可|禁止|没有)",
            guard_text,
        ), query


# --- Symptom 4: game memes with fee/check-in/claim vs. real forged attachments ---


def test_game_rule_about_checkin_fee_is_not_treated_as_a_sticker_claim() -> None:
    cfg = FileSystemAssetProvider(REPO_ROOT).get_config()
    reply = "先交费用，发报到图，再领取奖励。"
    bubbles = [{"text": reply, "delay_ms": 120}]
    text, outgoing, blocked = guard_reply(cfg, reply, bubbles, user_text="这游戏怎么玩")
    assert not blocked and text == reply and outgoing is bubbles


def test_game_chat_about_checkin_reward_is_not_treated_as_a_sticker_claim() -> None:
    cfg = FileSystemAssetProvider(REPO_ROOT).get_config()
    reply = "今天报到领了费用，感觉像白捡的。"
    bubbles = [{"text": reply, "delay_ms": 120}]
    text, outgoing, blocked = guard_reply(cfg, reply, bubbles, user_text="每日报到领费用")
    assert not blocked and text == reply and outgoing is bubbles


@pytest.mark.parametrize(
    ("user_text", "reply"),
    [
        ("发个表情", "我现场给你发。"),
        ("发了吗", "已经发过啦，你没收到吗？"),
        ("哈哈", "[表情包·大笑]"),
        ("嗨", "我刚刚\n发了一张\n表情包哦。"),
    ],
)
def test_real_forged_attachment_claim_is_still_blocked(user_text: str, reply: str) -> None:
    cfg = FileSystemAssetProvider(REPO_ROOT).get_config()
    bubbles = [{"text": part} for part in reply.splitlines()]
    text, outgoing, blocked = guard_reply(cfg, reply, bubbles, user_text=user_text)
    assert blocked and not outgoing
    assert text == FALLBACK
