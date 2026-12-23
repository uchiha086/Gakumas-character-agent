"""WorldCanonRetriever, continuity/epistemic boundaries, and ephemeral tail injection tests."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.canon_retriever import CanonStoryRetriever
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.layer2_context_rag.world_canon_retriever import WorldCanonRetriever
from backend.engine.shared.config import (
    CanonStoryRagConfig,
    LorebookBudgetConfig,
    WorldCanonRagConfig,
)
from backend.engine.shared.models import (
    CanonEpisode,
    CanonEpisodesPack,
    CharacterKnowledgeView,
    CharacterState,
    EntityKnowledgeView,
    EntityRelation,
    Lorebook,
    LorebookEntry,
    TimeDeltaInfo,
    WorldCanonEvent,
    WorldCanonPack,
    WorldEntity,
    WorldFact,
)
from backend.engine.shared.protocols import CanonStoreProtocol

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _fact(
    fid: str,
    subj: str,
    pred: str,
    text: str,
    *,
    layer: str = "world_rule",
    kws: list[str] | None = None,
    cont: str = "game_main",
    prio: int = 80,
) -> WorldFact:
    return WorldFact.model_validate(
        {
            "id": fid,
            "subject_entity_id": subj,
            "predicate": pred,
            "fact_text": text,
            "fact_layer": layer,
            "keywords": kws or [],
            "continuity": cont,
            "time_scope": "通用",
            "evidence_quote": "証拠",
            "source_refs": [f"test:{fid}"],
            "verification_status": "verified",
            "priority": prio,
            "enabled": True,
        }
    )


def _fixture_pack() -> WorldCanonPack:
    return WorldCanonPack(
        version="1.0.0",
        split_policy="all",
        default_continuity="game_main",
        entities=[
            WorldEntity(
                id="idol_fktn", entity_type="person", name_ja="藤田 ことね", name_zh="藤田琴音",
                aliases=["藤田ことね", "琴音"], character_id="fujita_kotone",
            ),
            WorldEntity(
                id="idol_hkne", entity_type="person", name_ja="氷渡 香名江", name_zh="冰渡香名江",
                aliases=["氷渡香名江", "香名江"], summary_zh="千奈的贴身女仆",
            ),
            WorldEntity(
                id="npc_juo_kunio", entity_type="person", name_ja="十王 邦夫", name_zh="十王邦夫",
                aliases=["十王邦夫", "学园长", "学園長"],
            ),
            WorldEntity(
                id="npc_juo_ryusei", entity_type="person", name_ja="十王龍正", name_zh="十王龙正",
                aliases=["十王龙正", "十王龍正", "十王社长", "十王社長"],
            ),
            WorldEntity(
                id="term_nia", entity_type="event", name_ja="N.I.A", name_zh="N.I.A新人选拔",
                aliases=["N.I.A", "NIA", "NEXT IDOL AUDITION"],
            ),
            WorldEntity(
                id="manga_inuzuka", entity_type="person", name_ja="犬束静紅", name_zh="犬束静红",
                aliases=["犬束静红", "犬束静紅"],
            ),
        ],
        facts=[
            _fact("f_self_h", "idol_fktn", "height", "藤田琴音身高156cm。",
                  layer="profile_stat", kws=["身高", "身長", "多高"], prio=90),
            _fact("f_self_b", "idol_fktn", "blood_type", "藤田琴音血型为O型。",
                  layer="profile_stat", kws=["血型"], prio=90),
            _fact("f_kanae_h", "idol_hkne", "height", "氷渡香名江身高165cm。",
                  layer="profile_stat", kws=["身高", "多高"], prio=90),
            _fact("f_kanae_sum", "idol_hkne", "official_summary", "氷渡香名江是担任仓本千奈贴身侍女的努力家。",
                  layer="entity_bio", kws=["女仆", "侍女", "贴身"], prio=85),
            _fact("f_kunio_role", "npc_juo_kunio", "school_role", "十王邦夫是初星学园学园长，并非100Pro社长。",
                  kws=["学园长", "职位"], prio=90),
            _fact("f_ryusei_role", "npc_juo_ryusei", "role", "十王龙正（十王社長）是100Pro代表取締役，不是学园长十王邦夫。",
                  kws=["社长", "代表取締役", "100Pro"], prio=90),
            _fact("f_nia_rule", "term_nia", "rule", "N.I.A是多所偶像养成学校联合举办的选拔大赛，外校偶像也是对手。",
                  kws=["规则", "联合", "外校", "区别"], prio=90),
            _fact("f_manga_bio", "manga_inuzuka", "official_summary", "犬束静红是漫画GOLD RUSH中的大学部制作人科学生。",
                  layer="entity_bio", kws=["漫画", "制作人科"], cont="manga_gold_rush"),
        ],
        relations=[
            EntityRelation(
                id="r_juo_succ", subject_entity_id="npc_juo_kunio", predicate="succession",
                object_entity_id="npc_juo_ryusei", fact_text="十王龙正从学园长十王邦夫处继承100Pro，二者非同一人。",
                continuity="game_main", time_scope="通用", source_refs=["test:r"], priority=85,
            )
        ],
        events=[
            WorldCanonEvent(
                id="ev_priv", story_id="adv_story_priv", title="私下秘密谈心", story_category="cidol",
                summary="两人在私下房间里谈心，没有公开播出，属于角色私下交流内容。", publicly_announced=False,
            ),
            WorldCanonEvent(
                id="ev_exp", story_id="adv_story_exp", title="初星选拔舞台", story_category="unit",
                summary="琴音站上选拔舞台演唱并回顾自己的努力。", participant_entity_ids=["idol_fktn"],
                publicly_announced=True,
            ),
        ],
    )


def _view() -> CharacterKnowledgeView:
    return CharacterKnowledgeView(
        character_id="fujita_kotone",
        self_entity_id="idol_fktn",
        split_policy="all",
        experienced_story_ids=["adv_story_exp"],
        entity_views=[
            EntityKnowledgeView(
                entity_id="idol_hkne", familiarity="heard_only",
                relation_summary="知道千奈身边有位贴身女仆，但没有私下深交", allow_profile_stat=False,
            ),
            EntityKnowledgeView(
                entity_id="manga_inuzuka", familiarity="unfamiliar",
                relation_summary="属于漫画GOLD RUSH线人物", allow_profile_stat=False,
            ),
        ],
    )


def _state() -> CharacterState:
    return CharacterState(character_id="fujita_kotone", session_id="s_world", relationship_stage="stranger")


def test_self_bio_colloquial_queries_hit_profile_stats() -> None:
    r = WorldCanonRetriever(WorldCanonRagConfig())
    pack, view, st = _fixture_pack(), _view(), _state()
    h_q = r.retrieve(pack=pack, view=view, state=st, query="你多高呀", character_id="fujita_kotone")
    assert [f.id for f in h_q.facts][0] == "f_self_h"
    # Follow-up without subject mention still resolves to self stat, not third party.
    b_q = r.retrieve(pack=pack, view=view, state=st, query="那血型呢？", character_id="fujita_kotone")
    assert any(f.id == "f_self_b" for f in b_q.facts)


def test_casual_and_unrelated_turns_inject_nothing() -> None:
    r = WorldCanonRetriever(WorldCanonRagConfig())
    sel = r.retrieve(pack=_fixture_pack(), view=_view(), state=_state(), query="哈哈哈今天好累", character_id="fujita_kotone")
    assert sel.is_empty()


def test_unfamiliar_npc_profile_stat_blocked_but_perspective_card_present() -> None:
    r = WorldCanonRetriever(WorldCanonRagConfig())
    sel = r.retrieve(
        pack=_fixture_pack(), view=_view(), state=_state(), query="香名江三围和身高多少？",
        character_id="fujita_kotone",
    )
    assert not any(f.fact_layer == "profile_stat" and f.subject_entity_id == "idol_hkne" for f in sel.facts)
    ent_ids = {e.id for e in sel.context_entities}
    assert "idol_hkne" in ent_ids
    assert "未深交" in sel.entity_labels["idol_hkne"]


def test_juo_principal_and_ceo_disambiguated() -> None:
    r = WorldCanonRetriever(WorldCanonRagConfig())
    sel = r.retrieve(
        pack=_fixture_pack(), view=_view(), state=_state(), query="十王社长和十王邦夫是什么关系？",
        character_id="fujita_kotone",
    )
    assert {f.subject_entity_id for f in sel.facts} >= {"npc_juo_kunio", "npc_juo_ryusei"}
    assert any(rel.id == "r_juo_succ" for rel in sel.relations)


def test_continuity_isolated_for_facts_and_lorebook() -> None:
    pack, view, st = _fixture_pack(), _view(), _state()
    r = WorldCanonRetriever(WorldCanonRagConfig())
    base = r.retrieve(pack=pack, view=view, state=st, query="制作人科是干什么的？", character_id="fujita_kotone")
    assert not any(f.continuity == "manga_gold_rush" for f in base.facts)
    meta = r.retrieve(pack=pack, view=view, state=st, query="GOLD RUSH 里犬束静红是谁？", character_id="fujita_kotone")
    assert any(f.id == "f_manga_bio" for f in meta.facts)
    assert "非游戏本篇" in meta.fact_labels["f_manga_bio"]

    lore = Lorebook(lorebook_version="2.1.0", entries=[
        LorebookEntry(id="l_m", title="漫画", triggers=["漫画", "犬束"], content="漫画线事实", priority=80, continuity="manga_gold_rush"),
        LorebookEntry(id="l_sho", title="初歌", triggers=["初", "『初』"], content="歌", priority=80),
    ])
    lr = LorebookRetriever(LorebookBudgetConfig(respect_continuity=True, min_trigger_chars=2))
    assert lr.retrieve(lorebook=lore, state=st, query="讲讲雪耻演出的事") == []
    assert [e.id for e in lr.retrieve(lorebook=lore, state=st, query="讲讲GOLD RUSH漫画设定")] == ["l_m"]
    # Single-char "初" must never match a normal sentence containing 当初/初星.
    assert all(e.id != "l_sho" for e in lr.retrieve(lorebook=lore, state=st, query="当初在初星学院的事"))


def test_event_experience_boundary_and_context_tail_budget() -> None:
    r = WorldCanonRetriever(WorldCanonRagConfig())
    pack, view, st = _fixture_pack(), _view(), _state()
    sel = r.retrieve(pack=pack, view=view, state=st, query="私下秘密谈心那次发生了什么？", character_id="fujita_kotone")
    assert all(ev.id != "ev_priv" for ev in sel.events)

    meta = r.retrieve(pack=pack, view=view, state=st, query="原作剧情里初星选拔舞台第几话？", character_id="fujita_kotone")
    assert isinstance(meta, type(sel))

    assets = FileSystemAssetProvider(REPO_ROOT)
    card = assets.get_character_card("fujita_kotone")
    cfg = assets.get_config()
    ctx = ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    td = TimeDeltaInfo(elapsed_seconds=0, gap_bucket="continuous", local_time_of_day="afternoon")
    kw: dict[str, Any] = dict(
        card=card, state=state_for_card(card.id), history=[], user_input="香名江三围和身高多少？",
        time_delta=td, time_delta_text="午后", execution_path="fast_path",
        lorebook_hits=[], episodic_hits=[], deflect_in_character=False, next_turn_anchor="",
    )
    p_plain = ctx.assemble(**kw)
    p_world = ctx.assemble(**kw, world_canon=sel)
    assert p_plain.system_prompt_hash == p_world.system_prompt_hash
    assert p_plain.messages[0]["content"] == p_world.messages[0]["content"]
    assert "<trusted_canon_context>" in p_world.ephemeral_tail
    if not sel.is_empty():
        assert "[共享世界设定与实体档案" in p_world.ephemeral_tail

    tiny_budget = cfg.pipeline.context_budget.model_copy(update={"max_total_tokens": 300})
    tiny_ctx = ContextOrchestrator(
        budget_config=tiny_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    big_sel = sel.model_copy(update={
        "facts": [_fact(f"fbig{i}", "idol_fktn", "rule", "规则" * 60) for i in range(10)]
    })
    p_tiny = tiny_ctx.assemble(**kw, world_canon=big_sel)
    assert p_tiny.ephemeral_tail.count("<trusted_canon_context>") == p_tiny.ephemeral_tail.count("</trusted_canon_context>")
    assert any(x.startswith("world_fact:") for x in p_tiny.trimmed_items)


def state_for_card(cid: str) -> CharacterState:
    return CharacterState(character_id=cid, session_id="s_tail_w", relationship_stage="stranger")


class _LexOnlyStore:
    """Vector pool deliberately omits the lexically exact match outside top-K."""

    def __init__(self, episodes: list[CanonEpisode]) -> None:
        self._eps = {e.id: e for e in episodes}

    async def ensure_indexed(self, character_id: str) -> None:
        return None

    async def search_canon_vectors(
        self, character_id: str, query_vector: list[float], *, top_k: int = 20
    ) -> list[tuple[CanonEpisode, float]]:
        # Return 20 filler vectors that all miss the distinctive term.
        fillers = [
            (e, 0.61) for e in self._eps.values() if not e.keywords[0] == "超稀有专有词"
        ][:20]
        return fillers

    async def search_canon_lexical(
        self, character_id: str, query_text: str, *, top_k: int = 10
    ) -> list[str]:
        return [e.id for e in self._eps.values() if "超稀有专有词" in e.keywords[0]][:top_k]

    def get_canon_by_ids(self, character_id: str, episode_ids: list[str]) -> list[CanonEpisode]:
        return [self._eps[i] for i in episode_ids if i in self._eps]

    def reload_character(self, character_id: str, pack: CanonEpisodesPack) -> None:
        return None


def test_canon_lexical_only_outside_vector_pool_admitted() -> None:
    eps = [
        CanonEpisode(
            id=f"ep_fill{i}", story_id=f"story_fill{i}", story_category="cidol",
            title=f"日常{i}", summary="普通日常闲聊内容", entities=["日常"], keywords=["普通"],
        )
        for i in range(25)
    ]
    target = CanonEpisode(
        id="ep_target", story_id="story_target", story_category="event", title="特殊篇章",
        summary="讲述超稀有专有词的来历与选拔规则。", entities=["超稀有专有词"], keywords=["超稀有专有词"],
    )
    store: CanonStoreProtocol = _LexOnlyStore([*eps, target])
    retriever = CanonStoryRetriever(
        config=CanonStoryRagConfig(min_semantic_similarity=0.95),
        canon_store=store,
    )
    hits, traces = asyncio.run(
        retriever.retrieve_with_metrics(
            character_id="fujita_kotone", state=_state(), query="超稀有专有词是什么设定？",
            precomputed_query_vector=[1.0, 0.0],
        )
    )
    assert any(h.id == "ep_target" for h in hits)
    tr = next(t for t in traces if t.episode_id == "ep_target")
    assert tr.lexical_rank == 1 and tr.raw_cosine == 0.0


@pytest.mark.skipif(
    not (REPO_ROOT / "shared_canon" / "world_canon.json").exists(), reason="shared pack not built yet"
)
def test_real_shared_pack_smoke() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    pack = assets.get_world_canon()
    assert pack.entities, "shared_canon/world_canon.json must contain entities"
    r = WorldCanonRetriever(assets.get_config().pipeline.context_budget.world_canon_rag)
    st = CharacterState(character_id="fujita_kotone", session_id="s_real", relationship_stage="stranger")
    sel = r.retrieve(
        pack=pack, view=assets.get_knowledge_view("fujita_kotone"), state=st,
        query="十王社长和学园长十王邦夫是同一个人吗？", character_id="fujita_kotone",
    )
    assert not sel.is_empty()


@pytest.mark.skipif(
    not (REPO_ROOT / "shared_canon" / "world_canon.json").exists(), reason="shared pack not built yet"
)
def test_real_world_canon_eval_67_and_mao_privacy() -> None:
    from evals.world_canon_eval import run_world_canon_eval

    report = run_world_canon_eval(REPO_ROOT)
    assert report["passed"] == report["total"] == 67, report["results"]

    assets = FileSystemAssetProvider(REPO_ROOT)
    pack = assets.get_world_canon()
    r = WorldCanonRetriever(assets.get_config().pipeline.context_budget.world_canon_rag)
    st = CharacterState(character_id="arimura_mao", session_id="s_mao_hkne", relationship_stage="friend")
    sel = r.retrieve(
        pack=pack,
        view=assets.get_knowledge_view("arimura_mao"),
        state=st,
        query="氷渡香名江的三围和身高是多少？",
        character_id="arimura_mao",
    )
    hkne_stats = [
        f for f in sel.facts if f.subject_entity_id == "idol_hkne" and f.fact_layer == "profile_stat"
    ]
    assert hkne_stats == []
    assert "idol_hkne" in {e.id for e in sel.context_entities}


@pytest.mark.skipif(
    not (REPO_ROOT / "shared_canon" / "world_canon.json").exists(), reason="shared pack not built yet"
)
def test_saki_4am_colloquial_question_local_and_web_fallback() -> None:
    from backend.engine.layer2_context_rag.web_retriever import should_auto_knowledge_lookup
    from backend.engine.shared.models import WorldCanonSelection

    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    q = "saki真的凌晨四点起床跑步吗"
    # 1) Bare "吗" without question mark now recognized as factual yes/no intent when pattern matches.
    reason, _, _ = should_auto_knowledge_lookup(q, cfg, [], WorldCanonSelection())
    assert reason == "knowledge_gap"
    # Casual personal "吗" questions must NOT trigger web research.
    for casual in ("你睡了吗", "琴音吃饭了吗", "你今天累不累"):
        r_cas, _, _ = should_auto_knowledge_lookup(casual, cfg, [], WorldCanonSelection())
        assert r_cas != "knowledge_gap", (casual, r_cas)

    # 2) Local shared pack directly answers with canon evidence (no web needed).
    r = WorldCanonRetriever(cfg.pipeline.context_budget.world_canon_rag)
    st = assets.get_initial_state("fujita_kotone", "s_saki4")
    sel = r.retrieve(
        pack=assets.get_world_canon(),
        view=assets.get_knowledge_view("fujita_kotone"),
        state=st,
        query=q,
        character_id="fujita_kotone",
    )
    saki_facts = [f for f in sel.facts if f.subject_entity_id == "idol_hski"]
    assert saki_facts, "expected idol_hski facts for saki 4AM query"
    assert any("凌晨4点" in f.fact_text or "凌晨四点" in f.fact_text for f in saki_facts), [
        f.fact_text for f in saki_facts
    ]
    assert all(f.source_refs and f.evidence_quote for f in saki_facts)
