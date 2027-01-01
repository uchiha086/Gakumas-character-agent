"""Exercise failures observed on the first release candidate with unrelated synthetic evidence."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.web_facts_extract import canonical_value, extract_values
from backend.engine.layer2_context_rag.web_support import _links, assess_research
from backend.engine.layer4_post_gate.web_review import WebVerifier
from backend.engine.shared.config import ReliabilityMode, RuntimeConfig
from backend.engine.shared.models import EvidenceLedger, SearchHit


@pytest.fixture(params=["balanced", "enforce"], scope="module")
def cfg(request: Any) -> RuntimeConfig:
    mode: ReliabilityMode = request.param
    config = FileSystemAssetProvider(Path.cwd()).get_config()
    web = config.pipeline.web_search
    web.trusted_domains = ["fair.example.org"]
    web.reliability_mode = mode
    return config


def make(cfg: RuntimeConfig, question: str, *pages: str) -> WebVerifier:
    audit: dict[str, Any] = dict(attempted=True, query=question, status="ok", quality="sourced", rounds=[])
    hits = [SearchHit(title="青河展", url=url, snippet=text)
            for url, text in zip(("https://fair.example.org/", "https://news.example.com/s"), pages, strict=False)]
    support = assess_research(question, hits, "", "\n".join(pages), audit, cfg, date(2026, 12, 30))
    assert support
    ledger = EvidenceLedger(web_state="delivered", web_searched=True)
    support.bind(ledger, True)
    return WebVerifier(support, ledger, cfg, question)


@pytest.mark.parametrize("value", ["两元", "五十美元", "十二块钱", "99元"])
def test_currency_stream_guard(cfg: RuntimeConfig, value: str) -> None:
    review = make(cfg, "青河展票价", "青河展门票30元。")
    assert review.sensitive("门票" + value)
    assert value not in review.finish("门票" + value + "哦。")[0]


def test_false_confirmation(cfg: RuntimeConfig) -> None:
    review = make(cfg, "青河展票价", "青河展门票30元。")
    review.question = "门票是五十元吗？"
    assert review.sensitive("没错！") and "contradiction" in review.finish("没错！")[1]
    review.question = "门票是30元吗？"
    assert not review.finish("没错！")[1]
    assert "88元" not in review.finish("门票是88元，贵不贵呢？")[0]
    assert not review.finish("你说门票是88元吗？")[1]


def test_each_value_needs_its_own_attribution(cfg: RuntimeConfig) -> None:
    review = make(cfg, "青河展开放日期和门票价格", "青河展2027年3月6日开放。", "青河展门票45元。")
    assert not review.finish("官方已经确认3月6日开放。")[1]
    assert "unverified_official" in review.finish("官方已经确认票价45元。")[1]
    assert not review.finish("门票45元。")[1]


def test_url_metadata_is_not_visible(cfg: RuntimeConfig) -> None:
    review = make(cfg, "青河展价格", "青河展门票30元。")
    assert "unsupported_url" in review.finish("看这里 https://fair.example.org/")[1]
    for value in ("https://unknown.example.org/card?a=6", "https://news.example.com/s?token=private",
                  "https://fair.example.org@nosuchdomain.com/"):
        assert value not in review.finish(f"看这里 {value} ！")[0]


def test_homepage_requested_and_delivered(cfg: RuntimeConfig) -> None:
    review = make(cfg, "青河展官网", "青河展官方网站，可以查看开幕日期。")
    assert "https://fair.example.org/" in review.support.observation
    assert not review.finish("给你 https://fair.example.org/")[1]
    review.ledger.web_state = "not_delivered"
    review.support.bind(review.ledger, False)
    assert "unsupported_url" in review.finish("给你 https://fair.example.org/")[1]


def test_preserve_conflict_report(cfg: RuntimeConfig) -> None:
    review = make(cfg, "青河展开放日期", "青河展2027年2月12日开放。", "青河展2027年2月14日开放。")
    text = "一份写的是2月12日，另一份写的是2月14日。两份资料对不上，先别订票呀。"
    assert review.finish(text)[:2] == (text, [])
    assert "unsupported_date" in review.finish("确定2月12日开放。")[1]
    assert "2月18日" not in review.finish("一份写的是2月18日。两份有冲突。")[0]


def test_no_orphan_after_repair(cfg: RuntimeConfig) -> None:
    review = make(cfg, "青河展开放日期", "青河展开放日期另行通知。")
    assert review.finish("我查到的公开资料里，青河展3月1日开放。先等等吧！")[0] == "先等等吧！"
    assert "晚了" not in review.finish("顺便一提，青河展3月1日开放，晚了一个月。")[0]


def test_separate_measurements(cfg: RuntimeConfig) -> None:
    for body, good, bad in [
        ("青河展纪念品重量含包装750克，净重650克。", "净重650克，毛重750克。", "净重750克。"),
        ("青河展展台主体高12米，总高度15米。", "主体高12米，总高15米。", "主体15米。"),
    ]:
        review = make(cfg, "青河展重量和高度", body)
        assert not review.finish(good)[1]
        assert "wrong_scope" in review.finish(bad)[1]


def test_verified_arithmetic(cfg: RuntimeConfig) -> None:
    review = make(cfg, "青河展价格", "青河展月卡80元，年卡720元。")
    assert not review.finish("年卡折合每月60元，可以省下240元。")[1]
    assert not review.finish("按月卡买一年是960元。")[1]
    for claim in ["年卡折合每月60美元。", "平均每月59元。", "省下了600元。", "官方确认票价60元。"]:
        assert review.finish(claim)[1]


def test_conditional_version_is_not_a_confirmation(cfg: RuntimeConfig) -> None:
    review = make(cfg, "青河展版本号", "青河展版本号见应用内。")
    review.question = "听说更新成9.1.2了。"
    answer = "应用里也写着9.1.2，才算对上了。"
    assert not review.finish(answer)[1]
    assert review.finish("现在确定是9.1.2。")[1]


def test_two_claims_in_one_sentence(cfg: RuntimeConfig) -> None:
    review = make(cfg, "青河展开放日期", "青河展2027年2月12日开放。", "青河展2027年2月14日开放。")
    text = "日期有两种说法，2月12日和2月14日。先等等吧。"
    assert review.finish(text)[:2] == (text, [])
    assert review.finish("日期有两种说法，不过确定是2月14日。")[1]


@pytest.mark.parametrize("suffix,accepted", [
    ("lang=zh_cn", True), ("locale=ja-JP", True), ("lang=en&token=unsafe", False),
    ("locale=notalocale", False), ("redirect=unrelated", False),
])
def test_localized_homepage(cfg: RuntimeConfig, suffix: str, accepted: bool) -> None:
    url = "https://public.example.org/?" + suffix
    hit = SearchHit(title="青河展", url=url, snippet="青河展官方网站。")
    observation, shown = _links("青河展官网", [hit], hit.snippet, cfg)
    assert (url in observation) is accepted
    assert (url in shown) is accepted


def test_platform_labels_and_undated_versions(cfg: RuntimeConfig) -> None:
    docs = ("青河展安卓最新版本号为7.6.5。", "青河展苹果端最新版本号为7.4.1。")
    review = make(cfg, "青河展 iOS版 版本号", *docs)
    assert review.fields[0].scope == "iOS版"
    assert review.finish("苹果端版本号是7.4.1。")[1] == []
    assert review.finish("苹果端版本号是7.6.5。")[1]
    review = make(cfg, "青河展最新版本号", *docs)
    assert review.finish("苹果端最新版本是7.4.1。")[1]
    if cfg.pipeline.web_search.reliability_mode == "balanced":
        assert not review.finish("页面列的苹果端版本是7.4.1。")[1]
        assert review.finish("页面列的苹果端版本是7.6.5。")[1]


@pytest.mark.parametrize(("text", "expected"), [
    ("展区有两个入口。", "2个"), ("共十一人。", "11人"), ("合计二十四枚。", "24枚"),
    ("合计三十项。", "30项"), ("含有两颗星。", "2颗"), ("共有十个站点。", "10个"),
    ("已经有一个月了。", ""), ("活动共有一百个人。", ""), ("只有一个半小时。", ""),
    ("希望我明天能有两个星期的假期！", ""),
])
def test_explicit_small_counts(cfg: RuntimeConfig, text: str, expected: str) -> None:
    values = extract_values("number", text, cfg)
    assert [canonical_value("number", v) for v in values] == ([expected] if expected else [])
