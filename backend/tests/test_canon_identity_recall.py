"""Regression: non-main-line character bios must not be misread by the LLM as 'unheard of' (踩坑即入库)."""

from __future__ import annotations

from pathlib import Path

import yaml
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.layer2_context_rag.world_canon_retriever import WorldCanonRetriever
from backend.engine.shared.config import PipelineConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env():
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = PipelineConfig.model_validate(
        yaml.safe_load((REPO_ROOT / "configs/pipeline.config.yaml").read_text(encoding="utf-8"))
    )
    state = assets.get_initial_state("fujita_kotone", "test_inuzuka_sess")
    return assets, cfg, state


def test_lorebook_unlocks_manga_bio_by_surname_but_keeps_daily_street_guard() -> None:
    assets, cfg, state = _env()
    lb = LorebookRetriever(cfg.context_budget.lorebook)
    lorebook = assets.get_lorebook("fujita_kotone")

    for q in ("你认识犬束吗", "犬束 静紅 是谁", "犬束静红是谁"):
        ids = [e.id for e in lb.retrieve(lorebook=lorebook, state=state, query=q)]
        assert "lore_inuzuka" in ids, f"lorebook missed manga_inuzuka for {q!r}: {ids}"

    # Generic daily mention of 'shopping street' must NOT unlock GOLD RUSH plot cards.
    street_ids = [e.id for e in lb.retrieve(lorebook=lorebook, state=state, query="今天去商店街逛街好累")]
    assert "lore_revenge_live_4koma" not in street_ids
    assert "lore_inuzuka" not in street_ids


def test_world_canon_label_and_tail_prompt_explicitly_separate_bio_from_private_acquaintance() -> None:
    assets, cfg, state = _env()
    wc = WorldCanonRetriever(cfg.context_budget.world_canon_rag)
    sel = wc.retrieve(
        pack=assets.get_world_canon(),
        view=assets.get_knowledge_view("fujita_kotone"),
        state=state,
        query="你认识犬束吗",
        character_id="fujita_kotone",
    )
    assert [f.id for f in sel.facts] == ["f_manga_lore_lore_inuzuka"]

    bio_label = sel.fact_labels["f_manga_lore_lore_inuzuka"]
    assert bio_label.count("漫画GOLD RUSH线") == 1
    assert "非现实私交·勿编造深交" in bio_label
    assert "角色不熟" not in bio_label

    co = ContextOrchestrator(
        budget_config=cfg.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    tail = co.build_ephemeral_tail(
        user_input="你认识犬束吗",
        state=state,
        time_delta_text="测试时段",
        execution_path="fast_path",
        lorebook_hits=[],
        episodic_hits=[],
        deflect_in_character=False,
        next_turn_anchor="",
        world_canon=sel,
    )
    assert "绝不代表你没听过这个名字" in tail
    assert "官方漫画《GOLD RUSH》中的大学部制作人科天才学生" in tail
    assert "游戏本篇里的琴音不认识他" not in tail


def test_solo_song_lorebook_triggers_on_best_song_questions() -> None:
    assets, cfg, state = _env()
    lb = LorebookRetriever(cfg.context_budget.lorebook)
    lorebook = assets.get_lorebook("fujita_kotone")

    for q in ("你的哪首歌最好听", "你最喜欢哪首", "哪首歌最代表你", "まじで是你的歌吗"):
        entries = lb.retrieve(lorebook=lorebook, state=state, query=q)
        assert "lore_solo_song_overview" in [e.id for e in entries], f"missed song lorebook for {q!r}"
        body = next(e.content for e in entries if e.id == "lore_solo_song_overview")
        assert "清单之外的词" in body and "《世界一可愛い私》" in body
