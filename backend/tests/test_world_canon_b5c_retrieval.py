"""B5c characterization tests for WorldCanonRetriever and orchestrator scene-parent linkage."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer2_context_rag.world_canon_retriever import WorldCanonRetriever
from backend.engine.orchestrator import (
    TurnOrchestrator,
    _build_world_alias_pairs,
    _link_scene_parent_episodes,
)
from backend.engine.shared.config import WorldCanonRagConfig
from backend.engine.shared.models import (
    CanonDialogueTurn,
    CanonEpisode,
    CanonEpisodesPack,
    CanonHitTrace,
    CanonLineHit,
    CanonSceneHit,
    CharacterKnowledgeView,
    CharacterState,
    EntityKnowledgeView,
    EntityRelation,
    WorldCanonEvent,
    WorldCanonPack,
    WorldCanonSelection,
    WorldEntity,
    WorldFact,
)
from backend.tests.conftest import REPO_ROOT, FakeEmbeddingProvider, ScriptedLLMClient

FIXED_NOW = datetime(2026, 12, 24, 15, 30, 0, tzinfo=UTC)


def _synthetic_world() -> tuple[WorldCanonPack, CharacterKnowledgeView, CharacterState]:
    e_self = WorldEntity(
        id="ent_self", entity_type="person", name_ja="自分A", name_zh="主角甲",
        aliases=["小甲"], character_id="char_self", summary_zh="一年级偶像。",
    )
    e_close = WorldEntity(
        id="ent_close", entity_type="person", name_ja="親友B", name_zh="挚友乙",
        aliases=["小乙"], summary_zh="同班挚友。",
    )
    e_stranger = WorldEntity(
        id="ent_stranger", entity_type="person", name_ja="他人C", name_zh="外校丙",
        aliases=["外校丙同学"], summary_zh="外校角色，仅在漫画登场。",
    )
    e_school = WorldEntity(
        id="ent_school", entity_type="school", name_ja="初星", name_zh="初星学园",
        aliases=["初星"], summary_zh="偶像养成学园。",
    )
    facts = [
        WorldFact(
            id="f_self_stat", subject_entity_id="ent_self", predicate="height",
            fact_text="主角甲身高156cm。", fact_layer="profile_stat", keywords=["身高"],
        ),
        WorldFact(
            id="f_close_stat", subject_entity_id="ent_close", predicate="height",
            fact_text="挚友乙身高162cm。", fact_layer="profile_stat", keywords=["身高"],
        ),
        WorldFact(
            id="f_stranger_stat", subject_entity_id="ent_stranger", predicate="height",
            fact_text="外校丙身高170cm。", fact_layer="profile_stat", keywords=["身高"],
        ),
        WorldFact(
            id="f_stranger_priv", subject_entity_id="ent_stranger", predicate="secret",
            fact_text="外校丙的私下烦恼。", fact_layer="private_event", keywords=["烦恼"],
        ),
        WorldFact(
            id="f_stranger_manga", subject_entity_id="ent_stranger", predicate="official_summary",
            fact_text="外校丙在漫画线登场。", fact_layer="entity_bio",
            continuity="manga_gold_rush", keywords=["漫画"],
        ),
        WorldFact(
            id="f_rule_vec", subject_entity_id="ent_school", predicate="rule",
            fact_text="学园规定定期考核成绩。", fact_layer="world_rule", keywords=["考核"],
        ),
        WorldFact(
            id="f_school_extra", subject_entity_id="ent_school", predicate="overview",
            fact_text="初星学园有大型排练馆与舞台设施。" * 4, fact_layer="world_rule", keywords=["设施"],
        ),
    ]
    relations = [
        EntityRelation(
            id="rel_pair", subject_entity_id="ent_self", predicate="friend",
            object_entity_id="ent_close", fact_text="主角甲和挚友乙是同班搭档。", priority=80,
        ),
        EntityRelation(
            id="rel_other", subject_entity_id="ent_close", predicate="alumni",
            object_entity_id="ent_school", fact_text="挚友乙就读于初星学园。", priority=50,
        ),
    ]
    events = [
        WorldCanonEvent(
            id="ev_exp", story_id="st_exp", title="共同排练", story_category="main",
            summary="两人完成排练。", participant_entity_ids=["ent_self", "ent_close"],
            keywords=["排练"],
        ),
        WorldCanonEvent(
            id="ev_pub", story_id="st_pub", title="公开公演", story_category="live",
            summary="学园公开公演。", participant_entity_ids=["ent_close"],
            keywords=["公演"], publicly_announced=True,
        ),
        WorldCanonEvent(
            id="ev_priv_other", story_id="st_hidden", title="他人私事", story_category="side",
            summary="未公开的他人私下剧情。", participant_entity_ids=["ent_stranger"],
            keywords=["私下"], publicly_announced=False,
        ),
    ]
    pack = WorldCanonPack(
        work_aliases=["学园偶像大师"],
        work_members=["ent_self", "ent_close", "ent_stranger"],
        entities=[e_self, e_close, e_stranger, e_school],
        facts=facts,
        relations=relations,
        events=events,
    )
    view = CharacterKnowledgeView(
        character_id="char_self",
        self_entity_id="ent_self",
        experienced_story_ids=["st_exp"],
        public_known_story_ids=["st_pub"],
        entity_views=[
            EntityKnowledgeView(
                entity_id="ent_close", familiarity="close", allow_profile_stat=True, relation_summary="很熟"
            ),
            EntityKnowledgeView(
                entity_id="ent_stranger", familiarity="unfamiliar", allow_profile_stat=False, relation_summary="没交集"
            ),
        ],
    )
    state = CharacterState(character_id="char_self", session_id="s")
    return pack, view, state


def _dump_sel(sel: WorldCanonSelection) -> dict[str, Any]:
    return {
        "fact_ids": [f.id for f in sel.facts],
        "relation_ids": [r.id for r in sel.relations],
        "event_ids": [e.id for e in sel.events],
        "entity_ids": [e.id for e in sel.context_entities],
        "fact_labels": sel.fact_labels,
        "event_labels": sel.event_labels,
        "entity_labels": sel.entity_labels,
        "traces": [t.model_dump(mode="json") for t in sel.traces],
    }


async def _capture_scene_linkage_replay(*, with_scene_hits: bool) -> dict[str, Any]:
    assets = FileSystemAssetProvider(REPO_ROOT)
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    await store.create_session(assets.get_initial_state("fujita_kotone", "b5c_link"))

    all_eps = [
        CanonEpisode(id="ep_anchor", story_id="arcA_01", story_category="main", title="锚点A", summary="锚点结果"),
        CanonEpisode(id="ep_same_arc", story_id="arcA_02", story_category="main", title="同章A2", summary="同章过程"),
        CanonEpisode(id="ep_other_1", story_id="arcB_01", story_category="main", title="他章B1", summary="无关1"),
        CanonEpisode(id="ep_other_2", story_id="arcC_01", story_category="main", title="他章C1", summary="无关2"),
        CanonEpisode(id="ep_other_3", story_id="arcD_01", story_category="main", title="他章D1", summary="无关3"),
        CanonEpisode(id="ep_other_4", story_id="arcE_01", story_category="main", title="他章E1", summary="无关4"),
    ]
    load_calls = 0

    class _WrapAssets:
        def get_config(self) -> Any:
            cfg = assets.get_config().model_copy(deep=True)
            cfg.pipeline.conversation.event_recall = False
            cfg.pipeline.understanding.enabled = False
            return cfg

        def get_canon_episodes(self, character_id: str) -> CanonEpisodesPack:
            nonlocal load_calls
            load_calls += 1
            return CanonEpisodesPack(character_id=character_id, episodes=all_eps)

        def __getattr__(self, name: str) -> Any:
            return getattr(assets, name)

    class _StubCanon:
        async def retrieve_with_pool(self, **kwargs: Any) -> tuple[list[CanonEpisode], list[CanonHitTrace], list[Any]]:
            hits = [all_eps[2], all_eps[3], all_eps[4], all_eps[5], all_eps[1]]
            traces = [
                CanonHitTrace(episode_id=e.id, story_id=e.story_id, title=e.title, raw_cosine=0.8, score=0.8)
                for e in hits
            ]
            return hits, traces, []

        def retrieve_scene_evidence(self, **kwargs: Any) -> tuple[list[CanonSceneHit], list[CanonLineHit]]:
            if not with_scene_hits:
                return [], []
            return [
                CanonSceneHit(
                    scene_id="sc_a1",
                    episode_id="ep_anchor",
                    story_id="arcA_01",
                    title="锚点场景",
                    start_line=1,
                    end_line=2,
                    turns=[CanonDialogueTurn(line_index=1, speaker="角色", jp_text="よし！", zh_ref="好！")],
                )
            ], []

    orch = TurnOrchestrator(
        assets=_WrapAssets(),  # type: ignore[arg-type]
        store=store,
        llm_client=ScriptedLLMClient(responses=[["[expr:happy]记着呢。"]]),
        memory_store=store,
        embedding_provider=FakeEmbeddingProvider(),
        canon_store=None,
    )
    orch._canon_retriever = _StubCanon()  # type: ignore[assignment]
    trace_data: dict[str, Any] = {}
    try:
        async for evt in orch.run_turn_stream(
            session_id="b5c_link", user_input="那场演出结果如何", now=FIXED_NOW
        ):
            if evt.event == "trace_complete":
                trace_data = evt.data
        await orch.async_queue.drain_session("b5c_link")
    finally:
        await store.close()
    return {
        "injected_canon_ids": trace_data.get("injected_canon_ids"),
        "injected_canon_scene_ids": trace_data.get("injected_canon_scene_ids"),
        "load_calls": load_calls,
    }


def collect_b5c_replays() -> dict[str, Any]:
    assets = FileSystemAssetProvider(REPO_ROOT)
    real_cfg = assets.get_config().pipeline.context_budget.world_canon_rag
    real_ret = WorldCanonRetriever(real_cfg)
    real_pack = assets.get_world_canon()
    out: dict[str, Any] = {}

    for cid in ("fujita_kotone", "arimura_mao"):
        view = assets.get_knowledge_view(cid)
        st = assets.get_initial_state(cid, f"s_{cid}")
        for idx, q in enumerate(
            [
                "初星学园是什么地方",
                "藤田琴音和花海咲季认识吗",
                "你身高多少",
                "黑井是谁",
            ]
        ):
            out[f"real_{cid}_{idx}"] = _dump_sel(
                real_ret.retrieve(pack=real_pack, view=view, state=st, query=q, character_id=cid)
            )
        out[f"real_{cid}_identity"] = _dump_sel(
            real_ret.retrieve(
                pack=real_pack, view=view, state=st, query="花海咲季和藤田琴音", character_id=cid, identity_only=True
            )
        )

    pack, view, st = _synthetic_world()
    syn_cfg = WorldCanonRagConfig(
        enabled=True, vector_supplement_enabled=True, vector_min_cosine=0.7, vector_max_extra_facts=1
    )
    syn_ret = WorldCanonRetriever(syn_cfg)
    out["syn_identity"] = _dump_sel(
        syn_ret.retrieve(pack=pack, view=view, state=st, query="挚友乙和外校丙", character_id="char_self", identity_only=True)
    )
    out["syn_privacy_block"] = _dump_sel(
        syn_ret.retrieve(pack=pack, view=view, state=st, query="外校丙身高多少，有什么烦恼", character_id="char_self")
    )
    out["syn_close_stat_allowed"] = _dump_sel(
        syn_ret.retrieve(pack=pack, view=view, state=st, query="挚友乙身高多少", character_id="char_self")
    )
    out["syn_self_possessive_blocked"] = _dump_sel(
        syn_ret.retrieve(pack=pack, view=view, state=st, query="路人甲的身高是多少", character_id="char_self")
    )
    out["syn_vector_supplement"] = _dump_sel(
        syn_ret.retrieve(
            pack=pack, view=view, state=st, query="学园有什么规定吗？", character_id="char_self",
            vector_scores={"f_rule_vec": 0.85, "f_school_extra": 0.82},
        )
    )
    out["syn_events_epistemic"] = _dump_sel(
        syn_ret.retrieve(pack=pack, view=view, state=st, query="挚友乙和外校丙排练公演私下", character_id="char_self")
    )
    out["syn_events_meta_plot"] = _dump_sel(
        syn_ret.retrieve(pack=pack, view=view, state=st, query="原作剧情里外校丙私下怎么了", character_id="char_self")
    )
    tight_ret = WorldCanonRetriever(WorldCanonRagConfig(enabled=True, max_total_chars=220))
    out["syn_char_budget"] = _dump_sel(
        tight_ret.retrieve(
            pack=pack, view=view, state=st, query="主角甲和挚友乙在初星学园排练公演设施", character_id="char_self"
        )
    )
    out["link_with_scene"] = asyncio.run(_capture_scene_linkage_replay(with_scene_hits=True))
    out["link_without_scene"] = asyncio.run(_capture_scene_linkage_replay(with_scene_hits=False))
    return out


def test_b5c_world_canon_privacy_and_linkage() -> None:
    replays = collect_b5c_replays()
    # Cross-character privacy counterexamples
    priv = replays["syn_privacy_block"]
    assert "f_stranger_stat" not in priv["fact_ids"]
    assert "f_stranger_priv" not in priv["fact_ids"]
    # Strongly named manga person can surface public_bio tagged by continuity
    assert "f_stranger_manga" in priv["fact_ids"]

    assert "f_close_stat" in replays["syn_close_stat_allowed"]["fact_ids"]
    assert "f_self_stat" not in replays["syn_self_possessive_blocked"]["fact_ids"]

    # Vector supplement respects vector_max_extra_facts=1
    assert "f_rule_vec" in replays["syn_vector_supplement"]["fact_ids"]
    assert len(replays["syn_vector_supplement"]["fact_ids"]) <= 2

    # Epistemic event gating
    assert "ev_exp" in replays["syn_events_epistemic"]["event_ids"]
    assert "ev_pub" in replays["syn_events_epistemic"]["event_ids"]
    assert "ev_priv_other" not in replays["syn_events_epistemic"]["event_ids"]
    assert "ev_priv_other" in replays["syn_events_meta_plot"]["event_ids"]

    # Identity only returns no facts/relations/events
    assert replays["syn_identity"]["fact_ids"] == []
    assert len(replays["syn_identity"]["entity_ids"]) == 2

    # Scene-parent linkage: anchor prepended + same chapter sorted ahead + lazy loader
    assert replays["link_with_scene"]["injected_canon_ids"][:2] == ["ep_anchor", "ep_same_arc"]
    assert len(replays["link_with_scene"]["injected_canon_ids"]) == 5
    assert replays["link_with_scene"]["load_calls"] == 1
    assert replays["link_without_scene"]["load_calls"] == 0


def test_b5c_orchestrator_helpers_direct() -> None:
    pack, _, _ = _synthetic_world()
    pairs = _build_world_alias_pairs(pack)
    assert ("主角甲", "自分A") in pairs
    assert ("小甲", "自分A") in pairs
    assert ("主角甲", "小甲") in pairs
    assert ("初星", "初星") not in pairs

    ep_a = CanonEpisode(id="a", story_id="arc1_01", story_category="main", title="A", summary="s")
    ep_b = CanonEpisode(id="b", story_id="arc2_01", story_category="main", title="B", summary="s")
    sc_a = CanonSceneHit(scene_id="s1", episode_id="a", story_id="arc1_01")
    ln_b = CanonLineHit(line_id="l1", scene_id="s2", episode_id="b", story_id="arc2_01", speaker="x", jp_text="y", line_index=1)
    calls = 0

    def _loader() -> list[CanonEpisode]:
        nonlocal calls
        calls += 1
        return [ep_a, ep_b]

    # event_match_active filters scene/line hits without calling loader
    h, scs, lns = _link_scene_parent_episodes(
        canon_hits=[ep_a], canon_scene_hits=[sc_a], canon_line_hits=[ln_b],
        event_match_active=True, load_all_episodes=_loader,
    )
    assert calls == 0 and h == [ep_a] and scs == [sc_a] and lns == []

    # non-event_match prepends parent anchor lazily
    h2, scs2, lns2 = _link_scene_parent_episodes(
        canon_hits=[ep_b], canon_scene_hits=[sc_a], canon_line_hits=[ln_b],
        event_match_active=False, load_all_episodes=_loader,
    )
    assert calls == 1 and [e.id for e in h2] == ["a", "b"] and scs2 == [sc_a] and lns2 == [ln_b]


if __name__ == "__main__":
    out_path = Path(sys.argv[1])
    data = collect_b5c_replays()
    out_path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    print(f"Wrote {len(data)} B5c replays to {out_path}")
