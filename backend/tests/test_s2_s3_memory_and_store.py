"""S2 & S3 tests: relaxed clause-level memory evidence, normalization, coreference,
explicit forget/correction, vectorized numpy search/consolidation, LRU bounds, and RW connection separation."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer4_post_gate.memory_evidence import ground_analysis
from backend.engine.shared.models import (
    EpisodicMemory,
    EpisodicMemoryProposal,
    ForgetProposal,
    PostTurnAnalysisResult,
    ProfileSlotUpdateProposal,
    UserProfileSlot,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _patterns() -> dict[str, re.Pattern[str]]:
    cfg = FileSystemAssetProvider(REPO_ROOT).get_config()
    return {
        "question": re.compile(cfg.gates.memory_question),
        "consent": re.compile(cfg.gates.memory_consent),
        "refusal": re.compile(cfg.gates.memory_refusal),
        "unsafe": re.compile(cfg.gates.memory_unsafe),
    }


def test_memory_evidence_clause_level_question_and_normalization() -> None:
    pats = _patterns()
    today = date(2026, 12, 22)

    # 1. Statement + trailing question must be admitted when evidence is the statement clause
    a1 = PostTurnAnalysisResult(
        profile_slot_updates=[
            ProfileSlotUpdateProposal(
                key="user.disliked_food",
                value="香菜",
                evidence="我最讨厌香菜了",
            )
        ],
        new_episodic_memories=[
            EpisodicMemoryProposal(
                content="用户最讨厌吃香菜",
                evidence="我最讨厌香菜了",
                category="preference",
                source="user_fact",
            )
        ],
    )
    ground_analysis(a1, "我最讨厌香菜了，你呢？", today, prior_reply="", reply="我也不太喜欢～", **pats)
    assert len(a1.profile_slot_updates) == 1
    assert a1.profile_slot_updates[0].value == "香菜"
    assert len(a1.new_episodic_memories) == 1
    assert a1.new_episodic_memories[0].content == "用户最讨厌吃香菜"

    # 2. Pure question must STILL be rejected
    a2 = PostTurnAnalysisResult(
        profile_slot_updates=[
            ProfileSlotUpdateProposal(key="user.food", value="香菜", evidence="你喜欢香菜吗？")
        ]
    )
    ground_analysis(a2, "你喜欢香菜吗？", today, prior_reply="", reply="还行吧", **pats)
    assert a2.profile_slot_updates == []

    # 3. Normalized profile slot value ("我写 Python 的" -> "程序员") is allowed when evidence is verbatim
    a3 = PostTurnAnalysisResult(
        profile_slot_updates=[
            ProfileSlotUpdateProposal(key="user.occupation", value="程序员", evidence="我写 Python 的")
        ]
    )
    ground_analysis(a3, "平时我写 Python 的", today, prior_reply="", reply="听起来很厉害呀", **pats)
    assert len(a3.profile_slot_updates) == 1
    assert a3.profile_slot_updates[0].value == "程序员"

    # 4. Short multi-turn answer ("蓝莓吧") preserves LLM coreference-resolved content
    a4 = PostTurnAnalysisResult(
        new_episodic_memories=[
            EpisodicMemoryProposal(
                content="用户最喜欢的水果是蓝莓",
                evidence="蓝莓吧",
                category="preference",
                source="user_fact",
            )
        ]
    )
    ground_analysis(a4, "蓝莓吧", today, prior_reply="你最喜欢什么水果？", reply="蓝莓挺好的呢", **pats)
    assert len(a4.new_episodic_memories) == 1
    assert a4.new_episodic_memories[0].content == "用户最喜欢的水果是蓝莓"

    # 5. Forget proposals require explicit forget intent in verbatim evidence
    a5 = PostTurnAnalysisResult(
        forget_profile_keys=[
            ForgetProposal(target="user.favorite_drink", evidence="忘掉我喜欢喝咖啡")
        ],
        forget_memories=[
            ForgetProposal(target="咖啡", evidence="忘掉我喜欢喝咖啡")
        ],
    )
    ground_analysis(a5, "帮我忘掉我喜欢喝咖啡吧", today, prior_reply="", reply="好啦，忘掉了～", **pats)
    assert len(a5.forget_profile_keys) == 1
    assert len(a5.forget_memories) == 1


@pytest.mark.asyncio
async def test_sqlite_forget_vectorized_search_lru_and_rw_separation(tmp_path: Path) -> None:
    db_file = tmp_path / "rw_test.db"
    tok = PerCharacterJiebaTokenizer()
    store = SQLiteSessionStore(db_file, wal_mode=True, tokenizer=tok, max_cached_sessions=16)
    await store.initialize()
    try:
        assert store._read_conn is not None
        assets = FileSystemAssetProvider(REPO_ROOT)
        cid = assets.list_characters()[0].id
        await store.create_session(assets.get_initial_state(cid, "s_rw"))

        # Profile slot upsert + explicit delete
        await store.upsert_profile_slot(
            UserProfileSlot(character_id=cid, session_id="s_rw", key="user.drink", value="美式咖啡")
        )
        assert len(await store.list_profile_slots(cid, "s_rw")) == 1
        assert await store.delete_profile_slot(cid, "s_rw", "user.drink") is True
        assert await store.list_profile_slots(cid, "s_rw") == []

        # Episodic vectorized search + consolidation + forget
        m1 = EpisodicMemory(id="m1", character_id=cid, session_id="s_rw", content="用户喜欢冰美式咖啡")
        m2 = EpisodicMemory(id="m2", character_id=cid, session_id="s_rw", content="用户超爱冰美式")
        m3 = EpisodicMemory(id="m3", character_id=cid, session_id="s_rw", content="用户周末想去爬山")
        await store.add_episodic_memory(m1, [1.0, 0.0, 0.0, 0.0])
        await store.add_episodic_memory(m2, [0.99, 0.14, 0.0, 0.0])
        await store.add_episodic_memory(m3, [0.0, 0.0, 1.0, 0.0])

        vec_hits = await store.search_episodic_vectors(cid, "s_rw", [1.0, 0.0, 0.0, 0.0], top_k=2)
        assert vec_hits[0][0].id == "m1"
        assert vec_hits[0][1] == pytest.approx(1.0, abs=1e-4)

        merged = await store.consolidate_memories(cid, "s_rw", min_cosine=0.90)
        assert merged == 1

        forgotten = await store.deactivate_episodic_memories(cid, "s_rw", "冰美式")
        assert forgotten == 1
        remaining = await store.list_episodic_memories(cid, "s_rw")
        assert [m.id for m in remaining] == ["m3"]

        # Bounded LRU cache never exceeds max_cached_sessions
        for i in range(25):
            sid = f"lru_{i}"
            await store.create_session(assets.get_initial_state(cid, sid))
            await store._load_vec_entries(cid, sid)
        assert len(store._vec_cache) <= 16
        assert len(store._locks) <= 16
    finally:
        await store.close()
