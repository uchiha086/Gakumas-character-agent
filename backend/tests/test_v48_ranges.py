"""Measurements are evidence at their stated precision and for their stated time only."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.web_facts import (
    canonical_value,
    covers_value,
    evaluate_web,
    extract_values,
)
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import SearchHit
from backend.engine.shared.web_facts import FactField


@pytest.fixture(scope="module")
def cfg() -> RuntimeConfig:
    config = FileSystemAssetProvider(Path(__file__).resolve().parents[2]).get_config().model_copy(deep=True)
    config.pipeline.web_search.reliability_mode = "guide"
    return config


def measurement(cfg: RuntimeConfig, question: str, *snippets: str) -> FactField:
    sources = [SearchHit(title="青空塔资料", url=f"https://source{n}.example.org/", snippet=snippet)
               for n, snippet in enumerate(snippets)]
    result = evaluate_web(question, sources, cfg=cfg, today=date(2026, 12, 30))
    return next(f for f in result.fields if f.name == "number")


@pytest.mark.parametrize("spelling", [
    "45–50厘米", "45到50厘米", "45-50 cm", "45-50cm", "45 -50 cm",
    "45 至 50 厘米", "45厘米-50厘米", "45厘米至50 cm", "45 cm to 50 cm",
    "45.0—50.00 厘米", "45～50厘米", "45 ~ 50 cm", "45cm -50cm",
])
def test_range_preserves_both_boundaries(cfg: RuntimeConfig, spelling: str) -> None:
    assert extract_values("number", "长" + spelling + "左右。", cfg) == [spelling]
    assert canonical_value("number", spelling) == "45cm..50cm"
    result = measurement(cfg, "青空塔 多高", "青空塔高45–50厘米。", f"青空塔约有{spelling}高。")
    assert result.status == "supported" and len(result.values) == 1


@pytest.mark.parametrize("claim", ["45厘米", "50厘米", "48厘米", "-50厘米", "45到51厘米", "45到50米"])
def test_a_range_does_not_authorize_a_point_or_another_range(cfg: RuntimeConfig, claim: str) -> None:
    source = canonical_value("number", "45–50厘米")
    assert not covers_value("number", source, canonical_value("number", claim))
    result = measurement(cfg, "青空塔 多高", "青空塔高45-50厘米。", f"青空塔高{claim}。")
    assert result.status == "conflict" and not result.values


@pytest.mark.parametrize(("text", "expected"), [
    ("最低 -5℃。", ["-5°c"]),
    ("-10--5℃", ["-10°c..-5°c"]),
    ("-10到-5摄氏度", ["-10°c..-5°c"]),
    ("航程 1,200–1,500 公里。", ["1200km..1500km"]),
    ("周期在90到93分钟。", ["90分钟..93分钟"]),
    ("每趟 90 minutes。", ["90分钟"]),
    ("水位45厘米、50厘米。", ["45cm", "50cm"]),
    ("宽45cm，长50厘米。", ["45cm", "50cm"]),
    ("2026-12-01 发布 2.1.0 版，售价68元。", []),
])
def test_signs_units_and_unrelated_context(cfg: RuntimeConfig, text: str, expected: list[str]) -> None:
    assert [canonical_value("number", v) for v in extract_values("number", text, cfg)] == expected


@pytest.mark.parametrize(("question", "snippet", "status", "expected"), [
    ("多高", "青空塔建成时高80米。", "stale", []),
    ("高度", "青空塔一度达到81米。", "stale", []),
    ("多高", "2020年，青空塔高82米。", "stale", []),
    ("高度", "青空塔2020年高83米。", "stale", []),
    ("高度", "青空塔2028年高84米。", "unknown", []),
    ("2020年多高", "青空塔2020年高85米，2024年高88米。", "supported", ["85米"]),
    ("2020年多高", "青空塔2021年高85米。", "unknown", []),
    ("落成时多高", "青空塔落成时高86米，而现在高99米。", "supported", ["86米"]),
    ("多高", "青空塔落成时高86米，而现在高99米。", "supported", ["99米"]),
    ("多高", "青空塔高98到100米。", "supported", ["98到100米"]),
    ("以前多高", "青空塔过去高88米。", "supported", ["88米"]),
    ("现在多高", "青空塔建成时高80米，最新测量于2026年12月25日，高96米。", "supported", ["96米"]),
])
def test_event_measurements_do_not_become_timeless_facts(
    cfg: RuntimeConfig, question: str, snippet: str, status: str, expected: list[str],
) -> None:
    result = measurement(cfg, "青空塔 " + question, snippet)
    assert result.status == status and result.values == expected


def test_historical_slot_is_independent_from_ordinary_range(cfg: RuntimeConfig) -> None:
    current = "青空塔常规开放高度约为90至95米。"
    old = "青空塔2021年临时开放高度53.4米。"
    assert measurement(cfg, "青空塔 高度", old, current).values == ["90至95米"]
    assert measurement(cfg, "青空塔 2021年高度", old, current).values == ["53.4米"]
