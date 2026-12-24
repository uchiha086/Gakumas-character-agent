"""Colloquial->canon synonym recall, parent-episode anchors, and scene budget floors."""

from __future__ import annotations

from pathlib import Path
from typing import cast

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.canon_retriever import (
    CanonStoryRetriever,
    _apply_query_synonyms,
)
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.shared.models import (
    CanonEpisode,
    CanonLineHit,
    CanonSceneHit,
    CharacterState,
    TimeDeltaInfo,
)
from backend.engine.shared.protocols import CanonStoreProtocol

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

COLLOQUIAL = "你刚开始见面的时候和saki比跳舞你忘了吗"


def _retriever(assets: FileSystemAssetProvider) -> CanonStoryRetriever:
    cfg = assets.get_config()
    return CanonStoryRetriever(
        config=cfg.pipeline.context_budget.canon_story_rag,
        canon_store=cast(CanonStoreProtocol, None),
        scene_pack_loader=assets.get_canon_scenes,
    )


def test_synonym_normalization_maps_colloquial_to_canon_terms() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    mapping = assets.get_config().pipeline.context_budget.canon_story_rag.query_synonym_map
    out = _apply_query_synonyms(COLLOQUIAL, mapping)
    assert "舞蹈对决" in out and "比跳舞" not in out
    assert "初遇" in out


def test_colloquial_query_recalls_dance_off_scenes() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    r = _retriever(assets)
    st = assets.get_initial_state("fujita_kotone", "s_scene")
    cfg = assets.get_config().pipeline.context_budget.canon_scene_rag
    hits, _ = r.retrieve_scene_evidence(
        character_id="fujita_kotone", state=st, query=COLLOQUIAL, config=cfg
    )
    assert hits, "colloquial dance query must recall dance-off scenes after synonym normalization"
    assert all(h.story_id.startswith("adv_unit_01-01") for h in hits)
    assert any("舞蹈对决" in h.title for h in hits)


def test_scene_hits_attach_parent_episode_anchor_first() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    r = _retriever(assets)
    st = assets.get_initial_state("fujita_kotone", "s_scene")
    cfg = assets.get_config().pipeline.context_budget.canon_scene_rag
    hits, _ = r.retrieve_scene_evidence(
        character_id="fujita_kotone", state=st, query=COLLOQUIAL, config=cfg
    )
    parent_ids = list(dict.fromkeys(h.episode_id for h in hits))[:2]
    eps = {e.id: e for e in assets.get_canon_episodes("fujita_kotone").episodes}
    anchors = [eps[i] for i in parent_ids if i in eps]
    assert anchors
    # The dance-off arc summary must mention the duel (outcome lives in the arc summaries).
    assert any("舞蹈" in e.summary or "对决" in e.summary for e in anchors)


def test_tight_budget_keeps_scene_floor_and_outcome_summary() -> None:
    import asyncio

    from backend.adapters.canon_store import InMemoryCanonStore
    from backend.adapters.embedding_provider import FastEmbedProvider
    from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer

    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    emb_cfg = cfg.pipeline.embeddings

    async def _run() -> tuple[
        list[CanonEpisode], list[CanonSceneHit], list[CanonLineHit], CharacterState
    ]:
        emb = FastEmbedProvider(emb_cfg)
        store = InMemoryCanonStore(
            assets=assets, embedding_provider=emb,
            tokenizer=PerCharacterJiebaTokenizer(),
            cache_dir=REPO_ROOT / "data" / "canon_cache_test",
        )
        r = CanonStoryRetriever(
            config=cfg.pipeline.context_budget.canon_story_rag,
            canon_store=store, embedding_provider=emb,
            scene_pack_loader=assets.get_canon_scenes,
        )
        st = assets.get_initial_state("fujita_kotone", "s_scene")
        qv = await emb.embed_query(COLLOQUIAL)
        eps_hits, _, _ = await r.retrieve_with_pool(
            character_id="fujita_kotone", state=st, query=COLLOQUIAL,
            precomputed_query_vector=qv,
        )
        hits, lines = r.retrieve_scene_evidence(
            character_id="fujita_kotone", state=st, query=COLLOQUIAL,
            config=cfg.pipeline.context_budget.canon_scene_rag,
            picked_episode_ids=[e.id for e in eps_hits],
        )
        parent_ids = list(dict.fromkeys(h.episode_id for h in hits))[:2]
        eps = {e.id: e for e in assets.get_canon_episodes("fujita_kotone").episodes}
        have = {e.id for e in eps_hits}
        anchors = [eps[i] for i in parent_ids if i in eps and i not in have]
        canon_hits = [*anchors, *eps_hits]
        chapters = {h.story_id.rsplit("_", 1)[0] for h in hits}
        canon_hits = sorted(
            canon_hits,
            key=lambda ep: 0 if ep.story_id.rsplit("_", 1)[0] in chapters else 1,
        )[:5]
        return canon_hits, hits, lines, st

    canon_hits, hits, lines, st = asyncio.run(_run())
    cfg = assets.get_config()
    tight = cfg.pipeline.context_budget.model_copy(update={"max_total_tokens": 5200})
    orch = ContextOrchestrator(
        budget_config=tight,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    card = assets.get_character_card("fujita_kotone")
    out = orch.assemble(
        card=card, state=st, history=[], user_input=COLLOQUIAL,
        time_delta=TimeDeltaInfo(), time_delta_text="", execution_path="fast_path",
        lorebook_hits=[], episodic_hits=[], canon_hits=canon_hits,
        canon_scene_hits=hits, canon_line_hits=lines,
        deflect_in_character=False, next_turn_anchor="",
    )
    assert out.used_canon_scene_ids, (out.trimmed_items, out.estimated_tokens)
    assert "[原作剧情场景与台词节选]" in out.ephemeral_tail
    assert out.used_canon_ids, "parent episode summary anchor must survive trimming"
    # The arc's outcome summary (咲季认输) must survive tight-budget trimming.
    assert "ep_adv_unit_01-01_09" in out.used_canon_ids
    assert "认输" in out.ephemeral_tail
