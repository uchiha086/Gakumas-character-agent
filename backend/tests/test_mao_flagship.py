"""Flagship pack parity verification for arimura_mao (有村麻央)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.qq_bot.audience import speaker_policy_for_actor
from backend.app.main import create_app
from backend.engine.layer2_context_rag.voice_anchor_selector import select_voice_anchors
from backend.engine.shared.models import GroupContext
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient
from evals.run_acceptance import resolve_asset_profile


def test_mao_flagship_assets_load_and_have_no_lyrics() -> None:
    assert resolve_asset_profile("arimura_mao") == "full"
    assets = FileSystemAssetProvider(REPO_ROOT)
    card = assets.get_character_card("arimura_mao")
    assert card.speech_style.use_action_narration is False
    assert card.speech_style.owner_private_register
    assert len(card.few_shot_examples) >= 8
    assert len(card.voice_contrasts) >= 10

    lore = assets.get_lorebook("arimura_mao")
    assert len(lore.entries) >= 21
    raw_lore = (REPO_ROOT / "characters" / "arimura_mao" / "lorebook.json").read_text(encoding="utf-8")
    assert "绝不编造未给出的歌词" not in raw_lore

    episodes = assets.get_canon_episodes("arimura_mao")
    assert len(episodes.episodes) >= 300
    assert any(ep.episode_kind == "macro" for ep in episodes.episodes)

    scenes = assets.get_canon_scenes("arimura_mao")
    assert len(scenes.scenes) >= 1000

    styles = assets.get_style_exemplars("arimura_mao")
    assert len(styles.exemplars) >= 150

    anchors = assets.get_voice_anchors("arimura_mao")
    assert len(anchors.pairs) >= 80
    _, sel = select_voice_anchors(
        pack=anchors, query="前辈笑起来真的很可爱啊", turn_count=1, cfg=assets.get_config().pipeline.context_budget.voice_anchor_rag
    )
    assert sel

    p_pack = json.loads((REPO_ROOT / "characters" / "arimura_mao" / "private_voice_profile.json").read_text(encoding="utf-8"))
    assert p_pack["character_id"] == "arimura_mao" and len(p_pack["examples"]) >= 6

    store = InMemoryCanonStore(assets=assets, embedding_provider=FakeEmbeddingProvider(), tokenizer=PerCharacterJiebaTokenizer())
    store.reload_character("arimura_mao", episodes)
    assert len(episodes.episodes) >= 300


@pytest.mark.asyncio
async def test_mao_flagship_e2e_dm_and_group_boundary(tmp_path: Path) -> None:
    llm = ScriptedLLMClient(
        responses=[
            ["[expr:happy]小时候看歌剧时那位王子太耀眼了，从那时候起我就一直想站上舞台。"],
            ["[expr:neutral]又在拿我打趣了？正常聊天随时欢迎。"],
        ]
    )
    app = create_app(
        db_path=tmp_path / "mao_flagship.db",
        llm_client=llm,
        embedding_provider=FakeEmbeddingProvider(),
        warmup_embeddings=False,
    )
    async with app.router.lifespan_context(app):
        store, engine, assets = app.state.store, app.state.orchestrator, app.state.assets
        await store.create_session(assets.get_initial_state("arimura_mao", "mao_dm_test"))
        dm_events = [
            ev async for ev in engine.run_turn_stream(
                session_id="mao_dm_test",
                user_input="麻央前辈，跟我聊聊你小时候看歌剧和白草月花的事吧",
            )
        ]
        await engine.async_queue.drain_session("mao_dm_test")
        dm_trace = next(ev.data for ev in dm_events if ev.event == "trace_complete")
        assert dm_trace["injected_canon_ids"] or dm_trace["injected_canon_scene_ids"] or dm_trace["injected_lore_ids"]
        assert "歌剧" in dm_trace["final_output"]

        await store.create_session(assets.get_initial_state("arimura_mao", "mao_grp_test"))
        grp = GroupContext(mode="group", speaker_id="u2", speaker_name="秋至", force_reply=True)
        grp_events = [
            ev async for ev in engine.run_turn_stream(
                session_id="mao_grp_test",
                user_input="宝宝没骂你",
                group_context=grp,
                speaker_policy=speaker_policy_for_actor(is_owner=False, member_alias="秋至"),
            )
        ]
        await engine.async_queue.drain_session("mao_grp_test")
        grp_trace = next(ev.data for ev in grp_events if ev.event == "trace_complete")
        assert "当你宝宝" in grp_trace["ephemeral_tail"]
        assert "疼我" in grp_trace["ephemeral_tail"]
