"""Regressions for P0 (glyph/surname/possessive/P) and P1#3 (lore->canon episode linking).

Grounded in QQ bot traces T9 / T23 / T77:
- 666不是说隐退前不让我谈恋爱吗 (lore hit, canon=[] because admission wall blocked it)
- 你知道黑井的三围吗 (黑井 unmatched -> self three_size wrongly injected)
- P和女朋友约会被我拍到了 (P filtered by 1-char rules + only in prohibition text)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.canon_retriever import resolve_lore_linked_episodes
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.layer2_context_rag.world_canon_retriever import WorldCanonRetriever
from backend.engine.shared.config import (
    CanonStoryRagConfig,
    LorebookBudgetConfig,
    WorldCanonRagConfig,
)
from backend.engine.shared.models import Lorebook, LorebookEntry
from backend.tests.conftest import FakeEmbeddingProvider, ScriptedLLMClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_kuroi_surname_and_glyph_variant_resolve_without_self_three_size_hijack() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    pack = assets.get_world_canon()
    view = assets.get_knowledge_view("fujita_kotone")
    self_id = view.self_entity_id
    st = assets.get_initial_state("fujita_kotone", "s_kuroi_fix")
    ret = WorldCanonRetriever(WorldCanonRagConfig(enabled=True))

    # Traditional/JP glyph in alias vs simplified short surname in query.
    for q in ("你知道黑井的三围吗", "你知道黒井的三围吗", "黒井崇男的三围是多少"):
        sel = ret.retrieve(pack=pack, view=view, state=st, query=q, character_id="fujita_kotone")
        ctx_ids = {e.id for e in sel.context_entities}
        assert "npc_kuroi_takao" in ctx_ids, q
        assert not any(
            f.subject_entity_id == self_id and f.fact_layer == "profile_stat" for f in sel.facts
        ), q
        assert not any("藤田琴音:three_size" in t.title for t in sel.traces), q

    # Unknown 2+ char possessive owner also suppresses self bio default fallback.
    sel_unknown = ret.retrieve(
        pack=pack, view=view, state=st, query="你知道王芳的三围吗", character_id="fujita_kotone"
    )
    assert not any(
        f.subject_entity_id == self_id and f.fact_layer == "profile_stat" for f in sel_unknown.facts
    )

    # Positive control: asking her OWN three-size still retrieves her profile stat.
    sel_self = ret.retrieve(
        pack=pack, view=view, state=st, query="你的三围是多少", character_id="fujita_kotone"
    )
    assert any(
        f.subject_entity_id == self_id and f.predicate == "three_size" for f in sel_self.facts
    )


def test_single_ascii_p_token_boundary_and_producer_concept_in_pack() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    pack = assets.get_world_canon()
    view = assets.get_knowledge_view("fujita_kotone")
    self_id = view.self_entity_id
    st = assets.get_initial_state("fujita_kotone", "s_p_fix")
    wc_cfg = assets.get_config().pipeline.context_budget.world_canon_rag
    assert wc_cfg.abbr_entity_map.get("P") == "term_producer"
    ret = WorldCanonRetriever(wc_cfg)

    sel = ret.retrieve(
        pack=pack, view=view, state=st, query="P和女朋友约会被我拍到了", character_id="fujita_kotone"
    )
    subj_ids = {f.subject_entity_id for f in sel.facts} | {e.id for e in sel.context_entities}
    producer_subj = "term_producer"
    assert producer_subj in subj_ids

    # In-memory pack with direct 1-char ASCII alias also uses token boundaries (never Python).
    p_ent = next(e for e in pack.entities if e.id == "term_producer").model_copy(
        update={"aliases": ["P"]}
    )
    syn_pack = pack.model_copy(update={"entities": [*pack.entities, p_ent]})
    assert not any(
        f.subject_entity_id == self_id and f.fact_layer == "profile_stat" for f in sel.facts
    )

    # English words containing the letter must NOT trigger P alias.
    for ep_pack in (pack, syn_pack):
        sel_en = ret.retrieve(
            pack=ep_pack, view=view, state=st, query="Python和API也太难了吧", character_id="fujita_kotone"
        )
        assert producer_subj not in {f.subject_entity_id for f in sel_en.facts}
    # Direct alias on synthetic pack does match "P和..." via boundary branch.
    ret_plain = WorldCanonRetriever(WorldCanonRagConfig(enabled=True))
    sel_syn = ret_plain.retrieve(
        pack=syn_pack, view=view, state=st, query="P和女朋友约会被我拍到了", character_id="fujita_kotone"
    )
    assert producer_subj in {f.subject_entity_id for f in sel_syn.facts}


def test_lorebook_self_profile_only_possessive_guard() -> None:
    cfg = LorebookBudgetConfig(max_entries=5, min_trigger_chars=2, context_scan_depth=0)
    ret = LorebookRetriever(cfg)
    entry = LorebookEntry(
        id="lore_self_body",
        title="本人体格档案",
        triggers=["三围"],
        content="角色本人的三围数值档案。",
        self_profile_only=True,
    )
    lb = Lorebook(entries=[entry])
    st = FileSystemAssetProvider(REPO_ROOT).get_initial_state("fujita_kotone", "s_lb_guard")

    assert ret.retrieve(lorebook=lb, state=st, query="你知道黑井的三围吗", self_terms=["藤田琴音"]) == []
    assert ret.retrieve(lorebook=lb, state=st, query="你的三围是多少", self_terms=["藤田琴音"]) == [entry]
    assert ret.retrieve(lorebook=lb, state=st, query="琴音的三围呢", self_terms=["藤田琴音", "琴音"]) == [entry]

    # Real fujita_kotone pack regression.
    assets = FileSystemAssetProvider(REPO_ROOT)
    real_lb = assets.get_lorebook("fujita_kotone")
    real_hits = ret.retrieve(
        lorebook=real_lb, state=st, query="你知道黑井的三围吗", self_terms=["藤田琴音", "琴音"]
    )
    assert "lore_profile_birthday_origin" not in {e.id for e in real_hits}


def test_resolve_lore_linked_episodes_explicit_refs_and_content_story_ids() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    episodes = assets.get_canon_episodes("fujita_kotone").episodes
    st = assets.get_initial_state("fujita_kotone", "s_link_res")
    cfg = CanonStoryRagConfig(enabled=True, lore_story_link_enabled=True, lore_story_link_max=3)

    other_train = next(
        ep for ep in episodes
        if ep.split == "train" and ep.story_id != "adv_dear_fktn_037"
    )
    e1 = LorebookEntry(
        id="l1", title="约定", triggers=["谈恋爱"], content="正文提到 adv_dear_fktn_037。",
        story_refs=[other_train.story_id],
    )
    linked = resolve_lore_linked_episodes(lore_hits=[e1], episodes=episodes, config=cfg, state=st)
    assert [ep.story_id for ep in linked] == [other_train.story_id, "adv_dear_fktn_037"]

    # Flag-gated linked episodes stay locked when flags are missing.
    ep_target = next(ep for ep in episodes if ep.story_id == "adv_dear_fktn_037")
    e_flag = LorebookEntry(
        id="l2", title="锁", triggers=["锁"], content="", story_refs=[ep_target.id]
    )
    locked_cfg = cfg.model_copy(update={"respect_flag_gates": True})
    # Use an episode that requires flags if one exists, else verify enabled=False is filtered.
    ep_disabled = ep_target.model_copy(update={"enabled": False})
    assert resolve_lore_linked_episodes(
        lore_hits=[e_flag], episodes=[ep_disabled], config=locked_cfg, state=st
    ) == []
    assert cfg.lore_story_link_max == 3
    assert resolve_lore_linked_episodes(
        lore_hits=[e1], episodes=episodes, config=cfg, state=st
    )[:2]  # non-empty sanity


@pytest.mark.asyncio
async def test_orchestrator_injects_linked_canon_when_vector_admission_empty(tmp_path: Path) -> None:
    from backend.app.main import create_app

    class EmptyCanonRetriever:
        def __init__(self) -> None:
            self._config = CanonStoryRagConfig(enabled=True)

        def update_config(self, config: CanonStoryRagConfig) -> None:
            self._config = config

        async def retrieve_with_pool(self, **kwargs):  # type: ignore[no-untyped-def]
            return [], [], []

    real_lore = FileSystemAssetProvider(REPO_ROOT).get_lorebook("fujita_kotone")
    promise_entry = next(
        e for e in real_lore.entries if e.id == "lore_idol_retirement_romance_promise"
    )
    assert promise_entry.story_refs == ["adv_dear_fktn_037"]
    assert "adv_dear_fktn_018" not in json.dumps(real_lore.model_dump(), ensure_ascii=False)

    llm = ScriptedLLMClient(
        responses=[["[expr:embarrassed]呜哇，那种事你居然还记得……我、我才没有真立规矩啦！"]]
    )
    app = create_app(
        db_path=tmp_path / "link.db",
        llm_client=llm,
        embedding_provider=FakeEmbeddingProvider(),
        warmup_embeddings=False,
    )
    async with app.router.lifespan_context(app):
        orch = app.state.orchestrator
        orch._canon_retriever = EmptyCanonRetriever()
        st = app.state.assets.get_initial_state("fujita_kotone", "s_link_turn")
        await app.state.store.create_session(st)
        evs = [
            ev
            async for ev in orch.run_turn_stream(
                session_id="s_link_turn", user_input="666不是说隐退前不让我谈恋爱吗"
            )
        ]
        tr = next(e.data for e in evs if e.event == "trace_complete")
        linked_ids = {h["episode_id"] for h in tr["rag_retrieval"]["canon_story_hits"]}
        assert "ep_adv_dear_fktn_037" in linked_ids
        assert "ep_adv_dear_fktn_018" not in linked_ids
        assert "[原作过往剧情]" in tr["ephemeral_tail"]
        assert "一番星与封印的恋心" in tr["ephemeral_tail"]
