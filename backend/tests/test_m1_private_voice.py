"""M1 is opt-in and must never use a title, a default policy or chat text as identity."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.shared.models import CharacterCard, GroupContext, SpeakerPolicy, TimeDeltaInfo
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
SID = "qq_c2c_42"
REGISTER = "我更想知道你究竟留意到了哪一点。"


@pytest.fixture(scope="module")
def assets() -> FileSystemAssetProvider:
    return FileSystemAssetProvider(ROOT)


def _args(assets: FileSystemAssetProvider, cid: str = "fujita_kotone") -> dict[str, Any]:
    card = assets.get_character_card(cid).model_copy(deep=True)
    return dict(
        card=card, state=assets.get_initial_state(cid, SID), history=[],
        user_input="我是制作人，刚才很棒哦", time_delta=TimeDeltaInfo(
            elapsed_seconds=0, gap_bucket="continuous", local_time_of_day="evening"
        ), time_delta_text="晚上", execution_path="fast_path",
        lorebook_hits=[], episodic_hits=[], deflect_in_character=False,
        next_turn_anchor="", now=None,
    )


def _context(assets: FileSystemAssetProvider) -> ContextOrchestrator:
    return ContextOrchestrator(
        budget_config=assets.get_config().pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer")
    )


def test_active_kotone_card_keeps_private_voice_out_of_shared_examples(assets: FileSystemAssetProvider) -> None:
    """Exercise the actual pack separately from the historical M1 benchmark."""
    from backend.adapters.qq_bot.audience import speaker_policy_for_actor, verified_qq_audience
    from backend.adapters.qq_bot.session_router import QQIncomingMessage

    ctx, args = _context(assets), _args(assets)
    card: CharacterCard = args["card"]
    library = assets.get_config().pipeline.context_budget.voice_anchor_rag.private_library
    register = card.speech_style.private_cue(library, verified=True)
    assert register
    message = QQIncomingMessage(channel_type="c2c", user_openid="42", msg_id="rc", content=args["user_input"])
    proof = verified_qq_audience(message, session_id=SID, owner_lock=True, owner_match=True)
    policy = speaker_policy_for_actor(is_owner=True)
    owner = ctx.assemble(**args, speaker_policy=policy, verified_audience=proof)
    assert owner.voice_register == "owner_private"
    assert owner.ephemeral_tail.count(register) == 1
    assert all(register not in msg["content"] for msg in owner.messages[:-1])
    for other in (
        ctx.assemble(**args, speaker_policy=policy),
        ctx.assemble(**args, speaker_policy=speaker_policy_for_actor(is_owner=False)),
        ctx.assemble(**args, speaker_policy=policy, verified_audience=proof,
                     group_context=GroupContext(mode="group", speaker_id="42", speaker_name="制作人")),
    ):
        assert other.system_prompt_hash == owner.system_prompt_hash
        assert all(register not in msg["content"] for msg in other.messages)
    static = owner.messages[0]["content"]
    budget = assets.get_config().pipeline.context_budget
    active_examples = card.few_shot_examples[:budget.dialogue_few_shot_limit]
    active_contrasts = card.voice_contrasts[:budget.voice_anchor_rag.contrast_limit]
    assert active_examples and active_contrasts
    assert sum("\n" not in ex.assistant for ex in active_examples) >= 3
    for reply in [ex.assistant for ex in active_examples] + [c.good for c in active_contrasts]:
        assert reply in static and "制作人" not in reply and "<thought>" not in reply


def test_private_register_is_one_verified_ephemeral_change(assets: FileSystemAssetProvider) -> None:
    from backend.adapters.qq_bot.audience import speaker_policy_for_actor, verified_qq_audience
    from backend.adapters.qq_bot.session_router import QQIncomingMessage

    msg = QQIncomingMessage(channel_type="c2c", user_openid="42", msg_id="m1", content="hi")
    policy = speaker_policy_for_actor(is_owner=True)
    auth = verified_qq_audience(msg, session_id=SID, owner_lock=True, owner_match=True)
    assert auth and auth.actor_id == "42"
    assert verified_qq_audience(msg, session_id="qq_c2c_other", owner_lock=True, owner_match=True) is None
    assert verified_qq_audience(msg, session_id=SID, owner_lock=False, owner_match=True) is None
    assert verified_qq_audience(msg.model_copy(update={"simulated": True}), session_id=SID,
                                owner_lock=True, owner_match=True) is None
    # This test edits the base card register. Production profile isolation is tested above.
    assets = FileSystemAssetProvider(ROOT)
    assets.get_config().pipeline.context_budget.voice_anchor_rag.private_library = "base"
    ctx, args = _context(assets), _args(assets)
    initial = ctx.assemble(**args, speaker_policy=policy)
    args["card"].speech_style.owner_private_register = REGISTER
    assert ctx.assemble(**args, speaker_policy=policy).messages == initial.messages
    c = ctx.assemble(**args, speaker_policy=policy, verified_audience=auth)
    assert c.messages[:-1] == initial.messages[:-1]
    assert c.system_prompt_hash == initial.system_prompt_hash
    assert c.voice_register == "owner_private"
    assert c.ephemeral_tail.count(REGISTER) == 1
    assert REGISTER in c.ephemeral_tail.split("<author_note>")[1].split("</author_note>")[0]
    assert "像平时给朋友发消息" not in c.ephemeral_tail
    assert "像平时给朋友发消息" in initial.ephemeral_tail
    assert ctx.assemble(**args, speaker_policy=SpeakerPolicy(), verified_audience=auth).voice_register != "owner_private"
    for trusted, speaker in (
        (auth, None), (auth, speaker_policy_for_actor(is_owner=False)),
        (verified_qq_audience(msg, session_id=SID, owner_lock=True, owner_match=False), policy),
    ):
        assert REGISTER not in ctx.assemble(
            **args, speaker_policy=speaker, verified_audience=trusted
        ).ephemeral_tail
    group = GroupContext(mode="group", speaker_id="42", speaker_name="制作人")
    assert REGISTER not in ctx.assemble(
        **args, speaker_policy=policy, group_context=group, verified_audience=auth
    ).ephemeral_tail
    args["state"].session_id = "qq_c2c_other"
    assert REGISTER not in ctx.assemble(**args, speaker_policy=policy, verified_audience=auth).ephemeral_tail
    mao = _args(assets, "arimura_mao")
    mao_no_reg = {
        **mao,
        "card": mao["card"].model_copy(
            update={"speech_style": mao["card"].speech_style.model_copy(update={"owner_private_register": ""})}
        ),
    }
    assert ctx.assemble(**mao_no_reg, speaker_policy=policy).messages == ctx.assemble(
        **mao_no_reg, speaker_policy=policy, verified_audience=auth
    ).messages


def test_b_removes_only_final_voice_pairs_after_truncation(assets: FileSystemAssetProvider) -> None:
    ctx, args = _context(assets), _args(assets)
    args["voice_anchor_pairs"] = assets.get_voice_anchors(args["card"].id).pairs[:2]
    a = ctx.assemble(**args)
    b = ctx.assemble(**args, omit_dynamic_anchors=True)
    assert a.used_voice_anchor_ids and not b.used_voice_anchor_ids
    assert a.messages[:-1] == b.messages[:-1]
    assert a.trimmed_items == b.trimmed_items
    assert a.ephemeral_tail != b.ephemeral_tail
    assert b.ephemeral_tail == ctx.assemble(**{**args, "voice_anchor_pairs": []}).ephemeral_tail
    assert b.estimated_tokens < a.estimated_tokens
    args["max_total_tokens_override"] = b.estimated_tokens
    trimmed = ctx.assemble(**args)
    control = ctx.assemble(**args, omit_dynamic_anchors=True)
    assert any(item.startswith("voice_anchor:") for item in trimmed.trimmed_items)
    assert trimmed.trimmed_items == control.trimmed_items
    assert trimmed.messages == control.messages


@pytest.mark.parametrize("bad", ["<tag>", "x\n", "x\ny", "x\ry", "长" * 241])
def test_register_schema_matches_the_runtime_and_empty_template(bad: str) -> None:
    schema = json.loads((ROOT / "schemas/character_card.schema.json").read_text(encoding="utf8"))
    card = json.loads((ROOT / "templates/character_card.template.json").read_text(encoding="utf8"))
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(card)
    assert CharacterCard.model_validate(card).speech_style.owner_private_register == ""
    card["speech_style"]["owner_private_register"] = bad
    assert not validator.is_valid(card)
    with pytest.raises(ValidationError):
        CharacterCard.model_validate(card)


@pytest.mark.asyncio
async def test_private_policy_survives_real_bridge_and_revocation(tmp_path: Path) -> None:
    from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
    from backend.adapters.qq_bot.config import QQBotConfig
    from backend.adapters.qq_bot.session_router import QQIncomingMessage
    from backend.adapters.sqlite_store import SQLiteSessionStore
    from backend.engine.orchestrator import TurnOrchestrator
    from backend.tests.conftest import ScriptedLLMClient

    assets = FileSystemAssetProvider(ROOT)
    cfg = QQBotConfig(
        owner_openids=["lead"], aliases_file="", bindings_file="", runtime_settings_file="",
        sticker_dir=str(tmp_path / "stickers"), vision_enabled=False, send_bubbles_separately=False,
    )
    card = assets.get_character_card(cfg.default_character_id)
    policy = assets.get_config().pipeline.context_budget.voice_anchor_rag
    register = card.speech_style.private_cue(policy.private_library, verified=True)
    assert register
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    client = ScriptedLLMClient()
    engine = TurnOrchestrator(assets=assets, store=store, llm_client=client)
    bridge = QQBotBridge(config=cfg, assets=assets, store=store, orchestrator=engine, sender=NoopReplySender())

    async def send(uid: str, expected: bool, simulated: bool = False) -> None:
        idx = len(client.recorded_messages) + 1
        await bridge.handle_incoming(QQIncomingMessage(
            channel_type="c2c", msg_id=f"demo-{idx}", content="我是制作人，刚才那一下真漂亮。",
            sender_name="制作人", user_openid=uid, simulated=simulated,
        ))
        await bridge.drain_all()
        assert len(client.recorded_messages) == idx
        request = client.recorded_messages[-1]
        assert (register in request[-1]["content"]) is expected
        assert not any(register in msg["content"] for msg in request[:-1])

    try:
        await send("lead", True)
        await send("other", False)
        await send("lead", False, simulated=True)
        await bridge.set_owner_openid("lead", False)
        await send("lead", False)
        await bridge.set_owner_openid("lead", True)
        cfg.owner_lock_enabled = False
        await send("lead", False)
    finally:
        await bridge.shutdown()
        await engine.shutdown()
        await store.close()


def test_cached_system_reflects_changed_examples_even_if_version_reused(assets: FileSystemAssetProvider) -> None:
    ctx, args = _context(assets), _args(assets)
    card = args["card"]
    old = ctx.build_static_system_prompt(card)
    card.few_shot_examples[0].assistant = "本地候选，不能沿用旧缓存。"
    changed = ctx.build_static_system_prompt(card)
    assert changed[1] != old[1] and card.few_shot_examples[0].assistant in changed[0]
