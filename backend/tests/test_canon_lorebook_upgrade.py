"""Regression tests for lorebook secondary/exclude/scan-depth/vector upgrades, canon multi-lane RAG, GS/AE, and pack enrichment."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer2_context_rag.canon_retriever import (
    CanonStoryRetriever,
    build_guided_selection_messages,
    parse_guided_selection,
    should_retrieve_canon,
)
from backend.engine.layer2_context_rag.lorebook import (
    LorebookRetriever,
    compute_lore_vector_scores,
)
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.config import CanonStoryRagConfig, LorebookBudgetConfig
from backend.engine.shared.models import (
    CanonEpisode,
    CanonEpisodesPack,
    CharacterState,
    Lorebook,
    LorebookEntry,
)
from backend.tests.conftest import ScriptedLLMClient
from evals.eval_gates import offline_threshold_failures
from jsonschema import Draft202012Validator
from scripts.enrich_canon_pack import (
    enrich_canon_episodes,
    enrich_character_card,
    enrich_lorebook,
    is_usable_fact,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _lore_cfg(**kw: Any) -> LorebookBudgetConfig:
    return LorebookBudgetConfig(max_entries=kw.pop("max_entries", 5), **kw)


def _state(flags: dict[str, bool] | None = None) -> CharacterState:
    return CharacterState(
        character_id="c_test",
        session_id="s_test",
        relationship_stage="stranger",
        custom_flags=flags or {},
    )


def test_lorebook_min_chars_secondary_exclude_and_scan_depth() -> None:
    lore = Lorebook(
        entries=[
            LorebookEntry(id="one", title="初", triggers=["初"], content="x"),
            LorebookEntry(
                id="sec",
                title="可爱招牌",
                triggers=["可爱"],
                secondary_triggers=["招牌", "为什么"],
                content="slogan",
            ),
            LorebookEntry(
                id="neg",
                title="猪排",
                triggers=["猪排"],
                exclude_triggers=["减肥"],
                content="pork",
            ),
            LorebookEntry(
                id="ctx",
                title="手毬",
                triggers=["手毬"],
                scan_depth=2,
                content="temari",
            ),
        ]
    )
    ret = LorebookRetriever(_lore_cfg(context_scan_depth=0))
    st = _state()
    assert ret.retrieve(lorebook=lore, state=st, query="这个初字怎么写") == []
    assert ret.retrieve(lorebook=lore, state=st, query="你好可爱") == []
    assert [e.id for e in ret.retrieve(lorebook=lore, state=st, query="你为什么把可爱挂嘴边")] == ["sec"]
    assert [e.id for e in ret.retrieve(lorebook=lore, state=st, query="想吃炸猪排")] == ["neg"]
    assert ret.retrieve(lorebook=lore, state=st, query="减肥能吃炸猪排吗") == []
    assert ret.retrieve(lorebook=lore, state=st, query="她后来为什么生气") == []
    hits_ctx = ret.retrieve(
        lorebook=lore,
        state=st,
        query="她后来为什么生气",
        context_texts=["前面聊到月村手毬的训练"],
    )
    assert [e.id for e in hits_ctx] == ["ctx"]
    # Injected content remains strictly pack entry content, never raw context text.
    assert hits_ctx[0].content == "temari"


def test_lorebook_keyword_beats_vector_only_and_continuity() -> None:
    lore = Lorebook(
        entries=[
            LorebookEntry(
                id="vec",
                title="向量条目",
                triggers=["向量"],
                content="v",
                priority=99,
                vectorized=True,
            ),
            LorebookEntry(
                id="kw",
                title="关键词条目",
                triggers=["关键词"],
                content="k",
                priority=30,
                vectorized=False,
            ),
            LorebookEntry(
                id="manga",
                title="漫画角色",
                triggers=["静红"],
                content="m",
                continuity="manga_gold_rush",  # type: ignore[arg-type]
            ),
        ]
    )
    ret = LorebookRetriever(_lore_cfg(max_entries=1, vector_min_cosine=0.6))
    st = _state()
    vscores = {e.id: (0.95 if e.id == "vec" else 0.1) for e in lore.entries}
    # Keyword match must win even against higher-priority, higher-cosine vector-only entry.
    hits = ret.retrieve(lorebook=lore, state=st, query="说说关键词", vector_scores=vscores)
    assert [e.id for e in hits] == ["kw"]
    # Without keyword hit, vector-only entry activates above threshold.
    hits_vec = ret.retrieve(lorebook=lore, state=st, query="随便聊聊", vector_scores=vscores)
    assert [e.id for e in hits_vec] == ["vec"]
    # Continuity gate blocks non-game_main entry unless continuity is referenced or flagged.
    assert all(e.id != "manga" for e in ret.retrieve(lorebook=lore, state=st, query="静红是谁"))
    assert any(
        e.id == "manga" for e in ret.retrieve(lorebook=lore, state=st, query="漫画里的静红是谁")
    )
    assert any(
        e.id == "manga"
        for e in ret.retrieve(
            lorebook=lore, state=_state({"continuity_manga_gold_rush": True}), query="静红是谁"
        )
    )
    scores = compute_lore_vector_scores(query_vector=[1.0, 0.0], entry_vectors={"a": [1.0, 0.0]})
    assert math.isclose(scores["a"], 1.0)


class _AxisEmbedder:
    """Deterministic 4-axis embedder for offline store indexing."""

    async def warmup(self) -> None:
        return None

    def _vec(self, text: str) -> list[float]:
        if "甲故事" in text or "紧张" in text:
            return [1.0, 0.0, 0.0, 0.0]
        if "乙故事" in text or "乙事件" in text:
            return [0.0, 0.0, 1.0, 0.0]
        if "丙故事" in text or "丙特征词" in text:
            return [0.0, 0.0, 0.0, 1.0]
        return [0.25, 0.25, 0.25, 0.25]

    async def embed_query(self, query: str) -> list[float]:
        return self._vec(query)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


def _sample_canon_pack() -> CanonEpisodesPack:
    return CanonEpisodesPack(
        version="1.0.0",
        character_id="c_test",
        split_policy="all",
        episodes=[
            CanonEpisode(
                id="ep_alpha_1",
                story_id="st_1",
                story_category="dear",
                title="甲故事",
                summary="甲故事的具体经历内容，包含深夜便利店门口的对话细节与成长约定。",
                participants=["角色甲"],
                entities=["甲实体"],
                keywords=["甲专属词"],
                emotional_arc="忐忑→坚定",
                priority=60,
            ),
            CanonEpisode(
                id="ep_beta_2",
                story_id="st_2",
                story_category="unit",
                title="乙故事",
                summary="乙故事的具体经历内容，关于组合排练与成员误会解开。",
                participants=["角色乙"],
                entities=["乙实体"],
                keywords=["乙专属词"],
                emotional_arc="误会→释然",
                priority=50,
            ),
            CanonEpisode(
                id="ep_gamma_3",
                story_id="st_3",
                story_category="event",
                title="丙故事",
                summary="丙故事的具体经历内容，丙特征词 是解谜关键。",
                participants=["角色丙"],
                entities=["丙实体"],
                keywords=["丙特征词"],
                emotional_arc="困惑→惊喜",
                priority=50,
            ),
        ],
    )


@pytest.mark.asyncio
async def test_canon_multilane_and_policy_without_keyword_pregate() -> None:
    tok = PerCharacterJiebaTokenizer()
    assets = FileSystemAssetProvider(REPO_ROOT)
    pack = _sample_canon_pack()
    emb = _AxisEmbedder()
    store = InMemoryCanonStore(assets=assets, embedding_provider=emb, tokenizer=tok)
    store.reload_character("c_test", pack)

    cfg = CanonStoryRagConfig(
        min_semantic_similarity=0.56,
        intent_semantic_floor=0.50,
        character_question_intent=r"为什么|吗",
        canon_query_intent=r"原作",
    )
    ret = CanonStoryRetriever(config=cfg, canon_store=store, embedding_provider=emb)
    st = _state()

    # Query vector [0.52, sqrt(1-0.52^2), 0, 0] gives cos(ep_alpha) ~0.52 and cos(ep_beta)=0.
    c = 0.52
    qvec = [c, math.sqrt(1 - c * c), 0.0, 0.0]
    hits_no_intent, _ = await ret.retrieve_with_metrics(
        character_id="c_test", state=st, query="今天外面天气真不错", precomputed_query_vector=qvec
    )
    assert hits_no_intent == []
    hits_char_q, traces = await ret.retrieve_with_metrics(
        character_id="c_test", state=st, query="你当时为什么会那样决定呀", precomputed_query_vector=qvec
    )
    assert [h.id for h in hits_char_q] == ["ep_alpha_1"]
    assert traces[0].raw_cosine > 0.5

    # Production gate policy: no keyword/intent regex required to run canon search.
    assert should_retrieve_canon(
        config=cfg, has_retriever=True, deflect_in_character=False, is_meta_attack=False, phatic=False
    )
    assert not should_retrieve_canon(
        config=cfg, has_retriever=True, deflect_in_character=False, is_meta_attack=False, phatic=True
    )
    assert not should_retrieve_canon(
        config=cfg, has_retriever=True, deflect_in_character=False, is_meta_attack=True, phatic=False
    )

    # Strong >=3-char specific term rescue lane admits matching keyword even at cos ~0.48.
    c2 = 0.48
    qvec_kw = [c2, math.sqrt(1 - c2 * c2), 0.0, 0.0]
    hits_b, _ = await ret.retrieve_with_metrics(
        character_id="c_test", state=st, query="甲专属词是什么来由", precomputed_query_vector=qvec_kw
    )
    assert [h.id for h in hits_b] == ["ep_alpha_1"]


def test_guided_selection_parse_and_messages() -> None:
    pack = _sample_canon_pack()
    pool = pack.episodes
    msgs = build_guided_selection_messages(query="甲故事讲了什么", pool=pool, max_picked=2)
    assert len(msgs) == 2 and "1." in msgs[1]["content"] and "3." in msgs[1]["content"]

    picked, hint = parse_guided_selection(
        raw='```json\n{"picked": [2, 99, true, 1], "attribute_hint": "务实<努力>\\n"}\n```',
        pool=pool,
        max_picked=3,
    )
    assert picked is not None and [e.id for e in picked] == ["ep_beta_2", "ep_alpha_1"]
    assert hint == "务实努力"

    empty_pick, _ = parse_guided_selection(raw='{"picked": []}', pool=pool, max_picked=2)
    assert empty_pick == []
    bad, _ = parse_guided_selection(raw="无法判断", pool=pool, max_picked=2)
    assert bad is None
    missing_key, _ = parse_guided_selection(raw='{"foo": 1}', pool=pool, max_picked=2)
    assert missing_key is None


class _GSRecordingClient(ScriptedLLMClient):
    """Routes GS reranker prompts separately from post-turn analyzer JSON calls."""

    def __init__(self, gs_outputs: list[str], **kw: Any) -> None:
        super().__init__(**kw)
        self.gs_outputs = list(gs_outputs)
        self.gs_calls = 0

    async def complete_json(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        timeout_seconds: float,
    ) -> str:
        if messages and "检索精排器" in messages[0].get("content", ""):
            self.gs_calls += 1
            return self.gs_outputs.pop(0) if self.gs_outputs else "{}"
        return await super().complete_json(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )


@pytest.mark.asyncio
async def test_orchestrator_gs_enabled_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    tok = PerCharacterJiebaTokenizer()
    assets = FileSystemAssetProvider(REPO_ROOT)
    base_cfg = assets.get_config()
    gs_cfg = base_cfg.pipeline.context_budget.canon_story_rag.model_copy(
        update={
            "guided_selection_enabled": True,
            "guided_selection_pool_size": 4,
            "guided_selection_pool_min_cosine": 0.05,
        }
    )
    cb_cfg = base_cfg.pipeline.context_budget.model_copy(update={"canon_story_rag": gs_cfg})
    pl_cfg = base_cfg.pipeline.model_copy(update={"context_budget": cb_cfg})
    from backend.engine.shared.config import RuntimeConfig

    patched_runtime = RuntimeConfig(pipeline=pl_cfg, gates=base_cfg.gates)
    monkeypatch.setattr(assets, "get_config", lambda: patched_runtime)

    cid = "fujita_kotone"
    pack = CanonEpisodesPack(
        version="1.0.0",
        character_id=cid,
        split_policy="all",
        episodes=_sample_canon_pack().episodes,
    )
    emb = _AxisEmbedder()
    store = InMemoryCanonStore(assets=assets, embedding_provider=emb, tokenizer=tok)
    store.reload_character(cid, pack)

    llm = _GSRecordingClient(
        gs_outputs=[
            '{"picked": [1], "attribute_hint": "不服输、很努力"}',
            "not valid json at all",
        ],
        responses=[["[expr:neutral]记得呀，那时候挺难的。"], ["[expr:neutral]嗯，继续聊。"]],
    )
    sqlite_store = SQLiteSessionStore(":memory:", wal_mode=False, tokenizer=tok)
    await sqlite_store.initialize()
    orch = TurnOrchestrator(
        assets=assets,
        store=sqlite_store,
        llm_client=llm,
        memory_store=sqlite_store,
        embedding_provider=emb,
        canon_store=store,
    )
    state = assets.get_initial_state(cid, "gs_s1")
    await sqlite_store.create_session(state)

    # Turn 1: valid GS JSON -> picked item + attribute hint injected into trusted canon block.
    ev1 = [
        ev
        async for ev in orch.run_turn_stream(
            session_id="gs_s1", user_input="为什么那次甲故事让你紧张了很久？"
        )
    ]
    await orch.async_queue.drain_session("gs_s1")
    trace1 = ev1[-1].data
    assert llm.gs_calls == 1
    assert "这些经历体现出的性格倾向：不服输、很努力" in trace1["ephemeral_tail"]
    assert "<trusted_canon_context>" in trace1["ephemeral_tail"]
    assert "[原作过往剧情]" in trace1["ephemeral_tail"]

    # Turn 2: malformed GS output -> best-effort fallback to local retrieval, turn still succeeds.
    ev2 = [
        ev
        async for ev in orch.run_turn_stream(
            session_id="gs_s1", user_input="为什么乙故事你印象这么深？"
        )
    ]
    await orch.async_queue.drain_session("gs_s1")
    trace2 = ev2[-1].data
    assert llm.gs_calls == 2
    assert trace2["rag_retrieval"]["canon_story_hits"]

    await orch.shutdown()
    await sqlite_store.close()


def test_enrich_script_idempotent_and_schema_valid() -> None:
    lore_in: dict[str, Any] = {
        "lorebook_version": "2.1.0",
        "entries": [
            {
                "id": "old_1",
                "title": "生日档案（信任解锁）",
                "triggers": ["初", "生日"],
                "content": "4月29日生。",
                "priority": 50,
            }
        ],
    }
    card_in: dict[str, Any] = {
        "id": "c_test",
        "version": "1.0.0",
        "identity": {"summary": "s", "background": "原有背景。", "personality_traits": []},
    }
    canon_in: dict[str, Any] = {
        "version": "1.0.0",
        "character_id": "c_test",
        "split_policy": "all",
        "episodes": _sample_canon_pack().model_dump()["episodes"],
    }
    fact_rows: list[dict[str, Any]] = [
        {
            "id": "id_basic_stats",
            "category": "profile",
            "title": "基础身体资料",
            "fact": "年龄16岁，生日5月1日，身高158cm，血型A型。",
            "entities": ["5月1日", "158cm"],
        },
        {
            "id": "wf_bad_tool",
            "category": "home_voice_status",
            "title": "主界面语音提取说明",
            "fact": "通过 GkmasObjectManager 提取 sud_vo_system_xxx 字幕文件路径说明文字。",
            "entities": ["GkmasObjectManager"],
        },
        {
            "id": "wf_step1",
            "category": "game_story_structure",
            "title": "主线 STEP1 梗概",
            "fact": "STEP1 讲述她第一次上台前克服紧张并决定努力成为偶像的过程与心态变化。",
            "entities": ["STEP1", "初"],
        },
    ]
    assert not is_usable_fact(fact_rows[1])
    l1 = enrich_lorebook(lore_in, fact_rows, [])
    l2 = enrich_lorebook(l1, fact_rows, [])
    assert l1 == l2
    for e in l1["entries"]:
        assert all(len(t.strip()) >= 2 for t in e["triggers"])
        assert "解锁" not in e["title"]

    c1 = enrich_character_card(card_in, fact_rows, [])
    c2 = enrich_character_card(c1, fact_rows, [])
    assert c1["identity"]["background"] == c2["identity"]["background"]
    assert c1["version"] == c2["version"]
    assert "年龄16岁" in c1["identity"]["background"]
    assert "GkmasObjectManager" not in c1["identity"]["background"]

    ce1 = enrich_canon_episodes(canon_in, fact_rows, "角色甲")
    ce2 = enrich_canon_episodes(ce1, fact_rows, "角色甲")
    assert len(ce1["episodes"]) == len(ce2["episodes"])
    assert sum(1 for e in ce1["episodes"] if e["episode_kind"] == "macro") == 1

    canon_schema = json.loads(
        (REPO_ROOT / "schemas" / "canon_episode.schema.json").read_text(encoding="utf-8")
    )
    Draft202012Validator(canon_schema).validate(ce1)
    lore_schema = json.loads(
        (REPO_ROOT / "schemas" / "memory_item.schema.json").read_text(encoding="utf-8")
    )["properties"]["lorebook_entry"]
    lv = Draft202012Validator(lore_schema)
    for e in l1["entries"]:
        lv.validate(e)


def test_offline_thresholds_check_paraphrase_when_present() -> None:
    base = {
        "recall_at_2": 1.0,
        "casual_fp_rate": 0.0,
        "paraphrase_recall_at_k": 0.80,
        "hard_casual_fp_rate": 0.0,
    }
    th = {"offline": {"canon_paraphrase_recall_min": 0.72, "canon_hard_casual_fp_max": 0.05}}
    assert offline_threshold_failures({"canon_story_rag": base}, th) == []
    bad = {**base, "paraphrase_recall_at_k": 0.5, "hard_casual_fp_rate": 0.2}
    fails = offline_threshold_failures({"canon_story_rag": bad}, th)
    assert len(fails) == 2
