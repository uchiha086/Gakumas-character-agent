"""Regression tests for the P0 knowledge-routing / lorebook / weather / grammar remediation.

Grounded in real chat trace failures on session sess_cf1b0a2a65 (screenshots reported by user).
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.web_search import PublicSearch
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.layer2_context_rag.relationship_retriever import RelationshipRetriever
from backend.engine.layer2_context_rag.web_retriever import lookup_public, search_observation_line
from backend.engine.layer2_context_rag.world_canon_retriever import WorldCanonRetriever
from backend.engine.shared.config import (
    LorebookBudgetConfig,
    RelationshipsBudgetConfig,
    WorldCanonRagConfig,
)
from backend.engine.shared.models import (
    Lorebook,
    LorebookEntry,
    TimeDeltaInfo,
    WorldCanonPack,
    WorldEntity,
    WorldFact,
)
from backend.tests.conftest import FakeEmbeddingProvider, ScriptedLLMClient
from jsonschema import Draft202012Validator
from scripts.enrich_canon_pack import _unclosed_bracket, load_holdout_prompts

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _lore_cfg() -> LorebookBudgetConfig:
    return LorebookBudgetConfig(
        max_entries=5, min_trigger_chars=2, context_scan_depth=0, vector_min_cosine=0.54
    )


def test_relationship_role_labels_and_surname_coverage() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    pack = assets.get_relationships("fujita_kotone")
    st = assets.get_initial_state("fujita_kotone", "s_rel_fix")
    ret = RelationshipRetriever(RelationshipsBudgetConfig())

    ex, fz = ret.retrieve_with_hints(pack=pack, state=st, query="十王邦夫是谁啊")
    assert [e.target_name for e in ex] == ["学园长"]
    assert fz == []  # 十王社长 / 十王星南 must NOT be labeled as user typos

    ex2, fz2 = ret.retrieve_with_hints(pack=pack, state=st, query="你为什么一直打工")
    assert ex2 == [] and fz2 == []  # role label "打工前辈" surname "打工" never fuzzy-fires

    ex3, fz3 = ret.retrieve_with_hints(pack=pack, state=st, query="十王龙正是谁啊")
    assert [e.target_name for e in ex3] == ["十王社长"] and fz3 == []


def test_world_canon_def_topic_does_not_dump_global_definitions() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    st = assets.get_initial_state("fujita_kotone", "s_wc_fix")

    def _fact(fid: str, subj: str, text: str, kws: list[str]) -> WorldFact:
        return WorldFact.model_validate(
            {
                "id": fid, "subject_entity_id": subj, "predicate": "definition",
                "fact_text": text, "fact_layer": "world_rule", "keywords": kws,
                "continuity": "game_main", "source_refs": ["test:x"],
                "verification_status": "verified", "priority": 80, "enabled": True,
            }
        )

    pack = WorldCanonPack(
        version="1.0.0",
        split_policy="all",
        default_continuity="game_main",
        entities=[
            WorldEntity(
                id="term_hif", entity_type="term", name_ja="H.I.F", name_zh="H.I.F",
                aliases=["H.I.F", "ハツボシ"],
            ),
            WorldEntity(
                id="term_nia", entity_type="term", name_ja="N.I.A", name_zh="N.I.A",
                aliases=["N.I.A"],
            ),
        ],
        facts=[
            _fact("f_hif_def", "term_hif", "H.I.F是初星学园偶像祭的简称。", ["H.I.F", "偶像祭"]),
            _fact("f_nia_def", "term_nia", "N.I.A是新人选拔赛的简称。", ["N.I.A", "新人选拔"]),
        ],
    )
    ret = WorldCanonRetriever(WorldCanonRagConfig(enabled=True))
    sel = ret.retrieve(pack=pack, view=None, state=st, query="你的第二首单曲是什么", character_id="c_test")
    assert sel.facts == []

    # Positive control: explicit mention / specific keyword still retrieves its definition.
    sel2 = ret.retrieve(pack=pack, view=None, state=st, query="H.I.F的偶像祭是什么", character_id="c_test")
    assert any(f.id == "f_hif_def" for f in sel2.facts)

    # Real shared pack regression on the exact screenshot follow-up query.
    wc_path = REPO_ROOT / "shared_canon" / "world_canon.json"
    if wc_path.exists():
        real_pack = WorldCanonPack.model_validate(json.loads(wc_path.read_text(encoding="utf-8")))
        real_sel = WorldCanonRetriever(WorldCanonRagConfig(enabled=True)).retrieve(
            pack=real_pack, view=None, state=st, query="你的第二首单曲是什么", character_id="fujita_kotone"
        )
        got_ids = {f.id for f in real_sel.facts}
        assert not ({"f_cur_definition_017", "f_cur_definition_022", "f_cur_definition_027"} & got_ids)


def test_lorebook_song_overview_ordinal_and_graduation_tease() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    assert cfg.pipeline.context_budget.lorebook.context_scan_depth == 0
    lb = Lorebook.model_validate(
        json.loads((REPO_ROOT / "characters/fujita_kotone/lorebook.json").read_text(encoding="utf-8"))
    )
    st = assets.get_initial_state("fujita_kotone", "s_lb_fix")
    ret = LorebookRetriever(_lore_cfg())

    q_all = ret.retrieve(lorebook=lb, state=st, query="你都有什么歌")
    assert q_all and "世界一可愛い私" in q_all[0].content and "Yellow Big Bang" in q_all[0].content

    q_first = ret.retrieve(lorebook=lb, state=st, query="你的第一首单曲")
    assert q_first and "世界一可愛い私" in q_first[0].content
    assert all("全体曲与组合曲参演清单" != e.title for e in q_first)
    assert all("世界一可愛い私" in (e.title + e.content) for e in q_first)

    q_second = ret.retrieve(lorebook=lb, state=st, query="你的第二首单曲是什么")
    assert q_second and "Yellow Big Bang" in q_second[0].content

    q_grad = ret.retrieve(lorebook=lb, state=st, query="你是不是让我等你到毕业")
    assert any("引退" in e.content and "恋人" in e.content for e in q_grad)

    for neg in ("雨夜燕什么时候毕业", "毕业典礼要穿哪件衣服"):
        neg_hits = ret.retrieve(lorebook=lb, state=st, query=neg)
        assert all(not ("引退" in e.content and "恋人" in e.content) for e in neg_hits)

    # Schema + clean triggers + enrichment idempotency on on-disk pack.
    import scripts.enrich_canon_pack as m

    facts = [
        *m._read_jsonl(REPO_ROOT / "corpus/fujita_kotone/canon/identity.jsonl"),
        *m._read_jsonl(REPO_ROOT / "corpus/fujita_kotone/canon/world_facts.jsonl"),
    ]
    raw_lb = json.loads(
        (REPO_ROOT / "characters/fujita_kotone/lorebook.json").read_text(encoding="utf-8")
    )
    assert m.enrich_lorebook(raw_lb, facts, load_holdout_prompts(REPO_ROOT)) == raw_lb
    lore_schema = json.loads(
        (REPO_ROOT / "schemas/memory_item.schema.json").read_text(encoding="utf-8")
    )["properties"]["lorebook_entry"]
    validator = Draft202012Validator(lore_schema)
    for e in raw_lb["entries"]:
        validator.validate(e)
        for t in e["triggers"]:
            assert len(t.strip()) >= 2 and not _unclosed_bracket(t)


def test_empty_fact_context_no_denial_author_note_and_prefix_frozen() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    cfg = assets.get_config()
    ctx = ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    card = assets.get_character_card("fujita_kotone")
    st = assets.get_initial_state(card.id, "s_note_fix")
    kw: dict[str, Any] = dict(
        card=card, state=st, history=[], time_delta=TimeDeltaInfo(elapsed_seconds=0),
        time_delta_text="夜晚", execution_path="fast_path", lorebook_hits=[], episodic_hits=[],
        deflect_in_character=False, next_turn_anchor="",
    )
    p_empty = ctx.assemble(user_input="你以前答应过给我写诗吗", **kw)
    assert "不要断言" in p_empty.ephemeral_tail and "从来没说过" in p_empty.ephemeral_tail

    p_code = ctx.assemble(user_input="帮我解释一下 Python 递归为什么栈溢出", **kw)
    assert "不要断言" not in p_code.ephemeral_tail

    lore_entry = LorebookEntry(id="le_t", title="测试条目", triggers=["写诗"], content="这是设定事实。")
    kw_with_lore = {k: v for k, v in kw.items() if k != "lorebook_hits"}
    p_lore = ctx.assemble(user_input="你以前答应过给我写诗吗", lorebook_hits=[lore_entry], **kw_with_lore)
    assert "不要断言" not in p_lore.ephemeral_tail
    assert p_empty.system_prompt_hash == p_code.system_prompt_hash == p_lore.system_prompt_hash


def test_search_observation_lines_distinguish_transient_from_missing_detail() -> None:
    assert search_observation_line("ok") == "" and search_observation_line("not_requested") == ""
    transient = search_observation_line("unavailable")
    assert "临时查询失败" in transient and "刚才没查出来" in transient
    assert "当前无法核实实时信息" not in transient
    assert "缺明确" in search_observation_line("needs_detail") or "缺少" in search_observation_line("needs_detail")


class _FakeResp:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            req = httpx.Request("GET", "https://wttr.in/test")
            resp = httpx.Response(self.status_code, request=req)
            raise httpx.HTTPStatusError("http error", request=req, response=resp)

    def json(self) -> dict[str, Any]:
        return self._payload


class _FlakyWeatherClient:
    def __init__(self, failures: list[Exception], payload: dict[str, Any] | None = None) -> None:
        self.failures = list(failures)
        self.payload = payload or {}
        self.timeouts: list[float] = []

    async def get(self, url: str, **kwargs: Any) -> _FakeResp:
        self.timeouts.append(float(kwargs.get("timeout", 0.0)))
        if self.failures:
            raise self.failures.pop(0)
        return _FakeResp(self.payload)


_WTTR_JSON = {
    "nearest_area": [{"areaName": [{"value": "Nanjing"}]}],
    "weather": [{"date": "2026-12-23", "mintempC": "3", "maxtempC": "7", "hourly": [{"chanceofrain": "22"}]}],
    "current_condition": [],
}


@pytest.mark.asyncio
async def test_public_search_default_client_direct_and_end_of_stream_retry() -> None:
    import anyio

    default_ps = PublicSearch(timeout_seconds=5.0)
    try:
        assert default_ps._get_client().trust_env is False
    finally:
        await default_ps.aclose()

    eos_client = _FlakyWeatherClient([anyio.EndOfStream()], _WTTR_JSON)
    ps = PublicSearch(timeout_seconds=5.0, client=eos_client)  # type: ignore[arg-type]
    hits = await ps.search("南京 天气 2026-12-23", limit=3)
    assert len(hits) == 1 and len(eos_client.timeouts) == 2


@pytest.mark.asyncio
async def test_public_search_weather_transient_retry_and_budget() -> None:
    req = httpx.Request("GET", "https://wttr.in/x")
    err503 = httpx.HTTPStatusError(
        "503", request=req, response=httpx.Response(503, request=req)
    )
    client = _FlakyWeatherClient([err503], _WTTR_JSON)
    ps = PublicSearch(timeout_seconds=5.0, client=client)  # type: ignore[arg-type]
    hits = await ps.search("南京 天气 2026-12-23", limit=3)
    assert len(hits) == 1 and "22%" in hits[0].snippet
    assert len(client.timeouts) == 2 and sum(client.timeouts) <= 3.31

    # Persistent transient failure: gives up after 2 short attempts and surfaces non-ok status.
    cfg = FileSystemAssetProvider(REPO_ROOT).get_config()
    dead = _FlakyWeatherClient([httpx.ConnectError("down", request=req)] * 5)
    ps_dead = PublicSearch(timeout_seconds=5.0, client=dead)  # type: ignore[arg-type]
    status, got = await lookup_public("南京现在天气怎么样", cfg, ps_dead, date(2026, 12, 23))
    assert status in ("unavailable", "timeout") and got == []
    assert len(dead.timeouts) == 2 and sum(dead.timeouts) <= 3.31
    assert search_observation_line(status) != ""

    # Non-retryable 4xx stops immediately on first attempt (no wasted retry budget).
    not_found = httpx.HTTPStatusError(
        "404", request=req, response=httpx.Response(404, request=req)
    )
    nf_client = _FlakyWeatherClient([not_found, not_found])
    ps_nf = PublicSearch(timeout_seconds=5.0, client=nf_client)  # type: ignore[arg-type]
    nf_status, _ = await lookup_public("南京现在天气怎么样", cfg, ps_nf, date(2026, 12, 23))
    assert nf_status in ("unavailable", "client_error") and len(nf_client.timeouts) == 1


@pytest.mark.asyncio
async def test_orchestrator_weather_failure_tail_uses_transient_wording() -> None:
    from backend.app.main import create_app

    class DownProvider:
        async def search(self, query: str, *, limit: int) -> list[Any]:
            raise httpx.ConnectError("network unreachable")

    embed = FakeEmbeddingProvider({"拉面": [1.0, 0.0, 0.0, 0.0]})
    llm = ScriptedLLMClient()
    app = create_app(
        db_path=":memory:",
        llm_client=llm,
        embedding_provider=embed,
        web_search=DownProvider(),
    )
    async with app.router.lifespan_context(app):
        engine = app.state.orchestrator
        store = app.state.store
        assets = app.state.assets
        cid = "fujita_kotone"
        await store.create_session(assets.get_initial_state(cid, "s_weather_down"))
        ev = [
            e
            async for e in engine.run_turn_stream(
                session_id="s_weather_down", user_input="南京现在天气怎么样"
            )
        ]
        trace = next(e.data for e in reversed(ev) if e.event == "trace_complete")
        assert trace["search_status"] in ("unavailable", "client_error", "timeout")
        assert "临时查询失败" in trace["ephemeral_tail"]
        assert "当前无法核实实时信息" not in trace["ephemeral_tail"]
        await engine.shutdown()
