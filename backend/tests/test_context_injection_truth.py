"""Regression tests for P0/P1 retrieval-to-prompt truth, budget floors, dedup and vector supplement."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.app.main import create_app
from backend.engine.layer2_context_rag.canon_retriever import CanonStoryRetriever
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.layer2_context_rag.web_retriever import should_auto_knowledge_lookup
from backend.engine.layer2_context_rag.world_canon_retriever import WorldCanonRetriever
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.config import (
    CanonStoryRagConfig,
    LorebookBudgetConfig,
    WorldCanonRagConfig,
)
from backend.engine.shared.models import (
    AddressForms,
    CanonEpisode,
    CanonHitTrace,
    CharacterState,
    GroupContext,
    GroupMessageItem,
    Lorebook,
    LorebookEntry,
    RelationshipEntry,
    TimeDeltaInfo,
    TurnMessage,
    WorldCanonPack,
    WorldCanonSelection,
    WorldEntity,
    WorldFact,
)
from backend.tests.conftest import ScriptedLLMClient

ROOT = Path(__file__).resolve().parents[2]


def _lore_entry(eid: str, title: str, content: str, priority: int = 50) -> LorebookEntry:
    return LorebookEntry(id=eid, title=title, content=content, triggers=[title[:4]], priority=priority)


def test_lorebook_dedupes_near_identical_titles_and_content() -> None:
    lr = LorebookRetriever(LorebookBudgetConfig(max_entries=5, min_trigger_chars=2))
    e1 = LorebookEntry(
        id="a", title="1st个人曲《世界一可愛い私》", content="琴音1st个人曲介绍",
        triggers=["个人曲", "第一首"], priority=80,
    )
    e2 = LorebookEntry(
        id="b", title="1st 个人曲《世界一可愛い私》", content="琴音1st个人曲介绍（补充）",
        triggers=["个人曲", "单曲"], priority=65,
    )
    e3 = LorebookEntry(
        id="c", title="2nd个人曲《Yellow》", content="琴音2nd个人曲",
        triggers=["个人曲", "Yellow"], priority=60,
    )
    lib = Lorebook(entries=[e2, e1, e3])
    st = CharacterState(character_id="x_char", session_id="s1")
    out = lr.retrieve(lorebook=lib, state=st, query="你的第一首个人曲是什么？")
    assert len(out) == 2, [e.title for e in out]
    assert out[0].id == "a"


def _world_fixture() -> WorldCanonPack:
    return WorldCanonPack(
        entities=[
            WorldEntity(
                id="idol_amao", entity_type="person", name_ja="有村麻央", name_zh="有村麻央",
                aliases=["麻央", "amao"], character_id="arimura_mao",
            ),
            WorldEntity(
                id="idol_hkne", entity_type="person", name_ja="氷渡香名江", name_zh="冰渡香名江",
                aliases=["香名江"], character_id="",
            ),
        ],
        facts=[
            WorldFact(
                id="f_habit", subject_entity_id="idol_amao", predicate="lifestyle",
                fact_text="麻央早晨有固定的舞蹈与形体拉伸习惯，喜欢在安静时段练舞。",
                fact_layer="entity_bio", keywords=["晨练习惯xyz"], source_refs=["ref1"],
            ),
            WorldFact(
                id="f_hkne_bwh", subject_entity_id="idol_hkne", predicate="three_size",
                fact_text="香名江的三围档案数值。",
                fact_layer="profile_stat", keywords=["三围"], source_refs=["ref1"],
            ),
            WorldFact(
                id="f_rule", subject_entity_id="idol_amao", predicate="definition",
                fact_text="学园祭是初星学园定期举办的校内庆典活动。",
                fact_layer="world_rule", keywords=["庆典规则xyz"], source_refs=["ref1"],
            ),
        ],
    )


def test_world_vector_supplement_obeys_gates_and_non_question_skip() -> None:
    pack = _world_fixture()
    wcfg = WorldCanonRagConfig(vector_min_cosine=0.58)
    ret = WorldCanonRetriever(wcfg)
    st = CharacterState(character_id="arimura_mao", session_id="s_vec")
    # Pure paraphrase with no lexical keywords hit -> admitted by vector supplement.
    q_vec_only = "那她平时清晨喜欢做什么？"
    no_vec = ret.retrieve(pack=pack, view=None, state=st, query=q_vec_only, character_id="arimura_mao")
    with_vec = ret.retrieve(
        pack=pack, view=None, state=st, query=q_vec_only, character_id="arimura_mao",
        vector_scores={"f_habit": 0.72, "f_hkne_bwh": 0.95},
    )
    assert all(f.id != "f_habit" for f in no_vec.facts)
    assert "f_habit" in {f.id for f in with_vec.facts}
    # profile_stat never enters via vector supplement when privacy/lexical binding fails.
    assert all(f.id != "f_hkne_bwh" for f in with_vec.facts)

    # Non-question casual statement with high vector similarity must not pull facts.
    casual = ret.retrieve(
        pack=pack, view=None, state=st, query="今天阳光真舒服，出门散步真开心。",
        character_id="arimura_mao", vector_scores={"f_rule": 0.95},
    )
    assert all(f.id != "f_rule" for f in casual.facts)
    assert wcfg.vector_supplement_enabled is True


def test_budget_trim_order_and_floors_protect_world_facts() -> None:
    assets = FileSystemAssetProvider(ROOT)
    cfg = assets.get_config().pipeline.context_budget.model_copy(
        update={"max_total_tokens": 6000, "protected_min_world_facts": 2}
    )
    orch = ContextOrchestrator(
        budget_config=cfg,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    card = assets.get_character_card("fujita_kotone")
    st = assets.get_initial_state("fujita_kotone", "s_trim")
    st.rolling_summary = "过往摘要。" * 30
    history = [
        TurnMessage(
            turn_index=i, role=("user" if i % 2 == 1 else "assistant"), content="我们聊了很多日常话题。" * 10
        )
        for i in range(1, 25)
    ]
    rel = RelationshipEntry(
        id="r_saki", target_name="花海咲季",
        relation_type="同班同学兼Re;IRIS队友", affiliation="初星学园",
        how_met_or_interacted="同班同学", attitude_and_vibe="爱拌嘴又佩服她的体力与认真。" * 4,
        explicit_boundaries=["不是青梅竹马关系，不能编造初中同校往事"] * 4,
        address_forms=AddressForms(self_calls_other="咲季", other_calls_self="ことね"),
    )
    facts = [
        WorldFact(
            id=f"wf_{i}", subject_entity_id="idol_fktn", predicate="lifestyle",
            fact_text=f"关于琴音的第{i}条关键设定事实，包含明确数字{i}号与具体作息细节。",
            fact_layer="entity_bio", keywords=[f"设定{i}"], source_refs=["ref"], priority=90,
        )
        for i in range(5)
    ]
    sel = WorldCanonSelection(
        facts=facts,
        fact_labels={f.id: "游戏本篇｜设定" for f in facts},
    )
    out = orch.assemble(
        card=card, state=st, history=history, user_input="告诉我那些设定事实",
        time_delta=TimeDeltaInfo(), time_delta_text="", execution_path="fast_path",
        lorebook_hits=[], episodic_hits=[], deflect_in_character=False, next_turn_anchor="",
        relationship_hits=[rel], world_canon=sel,
    )
    assert out.used_world_fact_ids, (out.trimmed_items, out.estimated_tokens)
    for fid in out.used_world_fact_ids:
        idx = int(fid.split("_")[1])
        assert f"第{idx}条关键设定事实" in out.ephemeral_tail, (fid, out.trimmed_items)
    # Every fact still in cur_world appears in tail; no phantom fact IDs reported.
    assert set(out.used_world_fact_ids) <= {f.id for f in facts}


def test_web_decider_uses_canon_hits_and_blocks_vague_followup() -> None:
    assets = FileSystemAssetProvider(ROOT)
    cfg = assets.get_config().model_copy(deep=True)
    cfg.pipeline.web_search.auto_knowledge_lookup = True
    r_vague, _, _ = should_auto_knowledge_lookup("真的吗", cfg, [], None)
    assert r_vague == "too_vague"
    ep = CanonEpisode(
        id="ep1", story_id="adv_unit_01-02_03", story_category="unit",
        title="三人同居与凌晨四点作息规则",
        summary="咲季要求宿舍成员每天凌晨四点起床并晨跑，琴音当场吐槽四点太早。",
        keywords=["凌晨四点", "起床"],
    )
    q = "琴音说凌晨四点起床晨跑是真的吗"
    r_cov, _, _ = should_auto_knowledge_lookup(q, cfg, [], None, canon_hits=[ep])
    assert r_cov == "kb_covered"


class _TwoEpStore:
    def __init__(self, eps: list[CanonEpisode]) -> None:
        self._eps = eps

    async def search_canon_vectors(
        self, character_id: str, q_vec: list[float], top_k: int = 20
    ) -> list[tuple[CanonEpisode, float]]:
        return [(e, 0.62) for e in self._eps]

    async def search_canon_lexical(
        self, character_id: str, q: str, top_k: int = 10
    ) -> list[str]:
        return []

    def get_canon_by_ids(self, character_id: str, ids: list[str]) -> list[CanonEpisode]:
        return [e for e in self._eps if e.id in ids]

    async def ensure_indexed(self, character_id: str) -> None:
        return None

    def reload_character(self, character_id: str, pack: Any) -> None:
        return None


def test_canon_focus_person_penalty_downweights_tangential_episode() -> None:
    cfg = CanonStoryRagConfig(
        min_semantic_similarity=0.5, intent_semantic_floor=0.45, character_question_intent="谁|认识"
    )
    e_focus = CanonEpisode(
        id="e_focus", story_id="s1", story_category="cidol",
        title="十王龙正登场谈事务所",
        summary="十王龙正说明100Pro社长职责。", entities=["十王龍正"],
    )
    e_tang = CanonEpisode(
        id="e_tang", story_id="s2", story_category="unit",
        title="星南登顶与演出誓言",
        summary="星南与队友讨论H.I.F目标与决心。", entities=["十王星南"],
    )
    retr = CanonStoryRetriever(config=cfg, canon_store=_TwoEpStore([e_tang, e_focus]))
    st = CharacterState(character_id="fujita_kotone", session_id="s_c")

    async def _go() -> Any:
        return await retr.retrieve_with_pool(
            character_id="fujita_kotone", state=st, query="十王龙正是谁",
            precomputed_query_vector=[0.1, 0.2], focus_person_names=["十王龙正", "十王龍正"],
        )

    import asyncio

    picked, traces, _ = asyncio.run(_go())
    assert picked[0].id == "e_focus"
    tmap: dict[str, CanonHitTrace] = {t.episode_id: t for t in traces}
    assert tmap["e_focus"].score > tmap["e_tang"].score


def test_followup_retrieval_query_strips_web_and_image_noise() -> None:
    gc = GroupContext(
        mode="group",
        recent_messages=[
            GroupMessageItem(speaker_name="群友A", content="那个娃娃是长崎素世吗？[图片内容识别]玩偶描述[联网检索参考]fumo"),
            GroupMessageItem(speaker_name="群友B", content="这是谁"),
            GroupMessageItem(speaker_name="群友A", content="那个娃娃是长崎素世吗"),
        ],
    )
    out = TurnOrchestrator._followup_retrieval_query("那是真的吗", [], gc)
    assert "长崎素世" in out and "fumo" not in out and "联网检索参考" not in out


@pytest.mark.asyncio
async def test_full_turn_trace_records_post_trim_truth_and_validates_schema(tmp_path: Path) -> None:
    llm = ScriptedLLMClient(responses=[["[expr:neutral]收到，今天也很普通地过。"]])
    app = create_app(db_path=tmp_path / "t.db", llm_client=llm, warmup_embeddings=False)
    async with app.router.lifespan_context(app):
        orch, assets, store = app.state.orchestrator, app.state.assets, app.state.store
        st = assets.get_initial_state("arimura_mao", "s_trace_truth")
        await store.create_session(st)
        events = [
            ev async for ev in orch.run_turn_stream(session_id="s_trace_truth", user_input="今天排练辛苦啦")
        ]
        traces = [e.data for e in events if e.event == "trace_complete"]
        assert traces, "expected trace_complete"
        tr = traces[0]
        assert "trimmed_items" in tr and "injected_context_counts" in tr and "search_reason" in tr
        schema = json.loads((ROOT / "schemas" / "turn_trace.schema.json").read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(schema).validate(tr)
